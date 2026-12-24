'''Base class for all Rune type classes'''
import contextvars
import copy
import importlib
import json
import logging
from collections.abc import Generator, Mapping, MutableSequence
from contextlib import contextmanager
from decimal import Decimal
from enum import Enum
from functools import cache
from types import UnionType
from typing import (
    Annotated,
    Any,
    ForwardRef,
    Literal,
    Self,
    Union,
    cast,
    get_args,
    get_origin,
)

from pydantic import (
    BaseModel,
    ConfigDict,
    ModelWrapValidatorHandler,
    PlainSerializer,
    TypeAdapter,
    ValidationError,
    ValidationInfo,
    WrapSerializer,
    model_serializer,
    model_validator,
)
from pydantic.main import IncEx
from pydantic_core import ErrorType, InitErrorDetails, PydanticCustomError  # type: ignore

from rune.runtime.conditions import ConditionViolationError, _get_conditions
from rune.runtime.metadata import (
    _CHECK_STORED,
    _REFS_CONTAINER,
    _RUNE_OBJ_MAPS,
    Reference,
    _BaseMetaDataMixin,
    _BaseReference,
    _ComplexTypeMetaDataMixin,
    _MetadataRule,
    _RuneValueValidator,
    _UnresolvedReference,
)
from rune.runtime.metadata_list import _MetadataList
from rune.runtime.reference_list import _ReferenceList
from rune.runtime.utils import _rune_unwrap_proxy

__all__ = ['BaseDataClass']

_logger = logging.getLogger(__name__)

_ROOT_CONTAINER = '__rune_root_metadata'
_LIST_INDICES = TypeAdapter(list[int])
_JSON_INPUT = contextvars.ContextVar('rune_json_input', default=False)


@contextmanager
def _rune_json_input(enabled: bool = True) -> Generator[None, None, None]:
    '''Scope wire validation, allowing explicit native constructors and builders.'''
    token = _JSON_INPUT.set(enabled)
    try:
        yield
    finally:
        _JSON_INPUT.reset(token)


def _annotation_contains(annotation: Any, base_types: tuple[type, ...], *, unknown: bool = False) -> bool:
    '''Inspect union and collection annotations, treating unknown types conservatively.'''
    if annotation is Any or annotation is object or isinstance(annotation, (str, ForwardRef)):
        return unknown
    if isinstance(annotation, type) and issubclass(annotation, base_types):
        return True
    return any(_annotation_contains(arg, base_types, unknown=unknown) for arg in get_args(annotation))


def _metadata_annotation(annotation: Any, metadata) -> tuple[bool, _MetadataRule | None]:
    '''Find the validator around the field or its item, through optional/reference unions.'''
    is_list = False
    while origin := get_origin(annotation):
        args = get_args(annotation)
        if origin is Annotated:
            metadata = (*metadata, *args[1:])
            annotation = args[0]
        elif origin is list and args:
            is_list = True
            annotation = args[0]
        elif origin in (UnionType, Union):
            members = [arg for arg in args if arg not in (type(None), _BaseReference)]
            if len(members) != 1:
                break
            annotation = members[0]
        else:
            break
    rule = next((marker._rule for marker in metadata
                 if isinstance(marker, _RuneValueValidator) and marker._rule is not None), None)
    return is_list, rule


def _allows_none(annotation: Any, *, item: bool = False) -> bool:
    '''Distinguish a nullable list from a list of nullable items.'''
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin is Annotated:
        return _allows_none(args[0], item=item)
    if origin in (UnionType, Union):
        return any(_allows_none(member, item=item) for member in args)
    if item and origin is list:
        return _allows_none(args[0])
    return not item and annotation is type(None)


class _RuneModelMeta(type(BaseModel)):
    '''Distinguish explicit Python calls from Pydantic's nested wire validation.'''
    def __call__(cls, *args, **kwargs):
        if not _JSON_INPUT.get():
            return super().__call__(*args, **kwargs)
        with _rune_json_input(False):
            return super().__call__(*args, **kwargs)


class BaseDataClass(BaseModel, _ComplexTypeMetaDataMixin, metaclass=_RuneModelMeta):
    ''' A base class for all cdm generated classes. It is derived from
        `pydantic.BaseModel` which provides type checking at object creation
        for all cdm classes. It provides as well the `validate_model`,
        `validate_conditions` and `validate_attribs` methods which perform the
        conditions, cardinality and type checks as specified in the rune
        type model. The method `validate_model` is not invoked automatically,
        but is left to the user to determine when to check the validity of the
        cdm model.
    '''
    model_config = ConfigDict(extra='ignore',
                              revalidate_instances='always',
                              arbitrary_types_allowed=True)

    @classmethod
    @cache
    def _metadata_rules(cls) -> tuple[dict[str, _MetadataRule], dict[str, _MetadataRule]]:
        '''Separate scalar and list conversions after deferred annotations have resolved.'''
        scalars, lists = {}, {}
        for name, field in cls.model_fields.items():
            is_list, rule = _metadata_annotation(field.annotation, field.metadata)
            if rule is not None:
                (lists if is_list else scalars)[name] = rule
        return scalars, lists

    @classmethod
    @cache
    def _reference_fields(cls) -> tuple[str, ...]:
        '''Cache fields that declare reference permissions or reference tokens.'''
        return tuple(name for name, field in cls.model_fields.items()
                     if any(tag.startswith('@ref') for tag in cls._reference_constraints(name))
                     or _annotation_contains(field.annotation, (_BaseReference,), unknown=True))

    @classmethod
    @cache
    def _containment_fields(cls) -> tuple[str, ...]:
        '''Skip primitive-only fields during parent wiring and graph traversal.'''
        return tuple(name for name, field in cls.model_fields.items()
                     if _annotation_contains(field.annotation, (_BaseMetaDataMixin, _BaseReference, Enum),
                                             unknown=True))

    @classmethod
    def model_rebuild(cls, *, force: bool = False, raise_errors: bool = True,
                      _parent_namespace_depth: int = 2,
                      _types_namespace: Mapping[str, Any] | None = None) -> bool | None:
        '''Invalidate field caches when deferred annotations or constraints change.'''
        cls._reference_fields.cache_clear()
        cls._metadata_rules.cache_clear()
        cls._containment_fields.cache_clear()
        cls._reference_constraints.cache_clear()
        cls._choice_option_class.cache_clear()
        return super().model_rebuild(force=force, raise_errors=raise_errors,
                                     _parent_namespace_depth=_parent_namespace_depth + 1,
                                     _types_namespace=_types_namespace)

    def __setattr__(self, name: str, value: Any) -> None:
        old = self.__dict__.get(name)
        if isinstance(value, Reference):
            self._bind_property_to(name, value)
        else:
            refs = self._get_rune_refs_container()
            scalars, _ = type(self)._metadata_rules()
            rule = scalars.get(name)
            if rule is not None:
                previous = None if name in refs else old
                value = rule._convert(value, previous)
            elif isinstance(value, (MutableSequence, tuple)):
                # Augmented assignment writes the already-mutated list back.
                if isinstance(value, _MetadataList) and value is old:
                    self.__pydantic_fields_set__.add(name)
                    return
                value = self._prepare_list(name, value)
            # Only clear an old binding once the replacement has been prepared.
            if name in refs:
                self._remove_rune_ref(name)
            # A reused primitive wrapper can still belong to its source.
            if (isinstance(value, _BaseMetaDataMixin)
                    and (rule is None or value._get_rune_parent() is None)):
                value._set_rune_parent(self)  # type: ignore
            super().__setattr__(name, value)
        if isinstance(old, _MetadataList) and old._owner is self and old is not value:
            old._owner = None
        if isinstance(value, _ReferenceList):
            self._resolve_references(ignore_dangling=True, recurse=False)

    def __delattr__(self, name: str) -> None:
        old = self.__dict__.get(name)
        super().__delattr__(name)
        if isinstance(old, _MetadataList) and old._owner is self:
            old._owner = None

    def _prepare_list(self, name: str, value: Any, *, validated: bool = False) -> Any:
        '''Take ownership of list storage using the destination field's rules.'''
        items = _rune_unwrap_proxy(value)
        _, lists = type(self)._metadata_rules()
        rule = lists.get(name)
        if any(tag.startswith('@ref') for tag in self._reference_constraints(name)):
            container = _ReferenceList
        elif rule is not None:
            container = _MetadataList
        elif ((isinstance(items, _ReferenceList) and items._has_references())
              or any(isinstance(item, _BaseReference) for item in items)):
            # A transferred occurrence must still pass this field's permissions.
            container = _ReferenceList
        else:
            return list(items) if isinstance(items, _MetadataList) else value
        # Pydantic converted the inline values already, except for defaults
        # that bypass field validation. Install the rule for future mutations.
        result = container(items, owner=self, field=name, converter=None if validated else rule)
        result._converter = rule
        return result

    def _contained_values(self):
        '''Yield containment children, skipping scalar and list reference edges.'''
        refs = self._get_rune_refs_container()
        for name in type(self)._containment_fields():
            if name in refs:
                continue
            value = self.__dict__.get(name)
            if isinstance(value, _ReferenceList):
                yield from value._contained_values()
            elif isinstance(value, (MutableSequence, tuple)):
                yield from value
            else:
                yield value

    def __eq__(self, other: object) -> bool:
        if isinstance(other, BaseModel):
            # Align with Pydantic's equality semantics but avoid parent recursion
            self_type = self.__pydantic_generic_metadata__['origin'] or self.__class__
            other_type = other.__pydantic_generic_metadata__['origin'] or other.__class__

            if not (
                self_type == other_type
                and getattr(self, '__pydantic_private__', None)
                == getattr(other, '__pydantic_private__', None)
                and self.__pydantic_extra__ == other.__pydantic_extra__
            ):
                return False

            model_fields = type(self).__pydantic_fields__.keys()
            if not model_fields:
                return True
            _missing = object()
            self_vals = tuple(self.__dict__.get(k, _missing) for k in model_fields)
            other_vals = tuple(other.__dict__.get(k, _missing) for k in model_fields)
            return self_vals == other_vals

        return NotImplemented

    @classmethod
    def _unwrap_cow_validation_input(cls, data: Any) -> Any:
        '''Prepare model inputs by removing COW proxies.

        This intentionally leaves already-materialized BaseDataClass instances
        untouched so model graphs and parent/reference wiring are not walked
        during validation. Nested model fields are handled by their own
        validators when pydantic descends into them.
        '''
        if isinstance(data, BaseDataClass):
            return data

        data = _rune_unwrap_proxy(data)
        if isinstance(data, BaseDataClass):
            return {
                name: getattr(data, name)
                for name in type(data).__pydantic_fields__
            }
        return data

    @model_validator(mode='before')
    @classmethod
    def _unwrap_cow_inputs(cls, data: Any) -> Any:
        '''Unwrap copy-on-write proxies before pydantic validation.'''
        return cls._unwrap_cow_validation_input(data)

    @model_serializer(mode='wrap')
    def _serialize_rune_model(self, serializer, info):
        '''Serialize fields, replace references, flatten choices, and add root metadata.'''
        refs = self._get_rune_refs_container()
        reference_fields = type(self)._reference_fields()
        root_metadata = self.__dict__.get(_ROOT_CONTAINER)
        if not refs and not reference_fields:
            result = serializer(self)
            if self._is_rune_choice():
                result = self._flatten_choice(result, info)
            return root_metadata | result if root_metadata else result
        updates = {}
        list_fields = {}
        for name in dict.fromkeys((*reference_fields, *refs)):
            if name not in self.__dict__:
                continue
            if info.include is not None and name not in info.include:
                continue
            if (info.exclude is not None and name in info.exclude
                    and (not isinstance(info.exclude, dict)
                         or info.exclude[name] is True or info.exclude[name] is ...)):
                continue
            value = getattr(self, name)
            if isinstance(value, _ReferenceList):
                pending = any(isinstance(child, (Reference, _UnresolvedReference)) for child in value)
                if not value._has_references() and not pending and info.include is None and info.exclude is None:
                    continue
                for child, reference in value._reference_items():
                    self._check_reference(name, child, reference[1], child, already_bound=True)
                indices = self._serialized_list_indices(name, len(value), info)
                selected = set(indices)
                list_fields[name] = (value, indices)
                updates[name] = [None if index not in selected or value._reference_at(index) else child
                                 for index, child in enumerate(value)]
                pending = (value[index] for index in indices)
            else:
                pending = (value,)
                if name in refs and isinstance(value, BaseDataClass):
                    # Avoid traversing the target before replacing it with @ref.
                    updates[name] = type(value).model_construct()
            if any(isinstance(child, (Reference, _UnresolvedReference)) for child in pending):
                raise ValueError(f'Unbound reference in {name!r}; '
                                 'call resolve_references() before serialization')

        projected = self.model_copy(update=updates) if updates else self
        if updates:
            object.__setattr__(projected, '__pydantic_fields_set__',
                               self.__pydantic_fields_set__.copy())
        res = serializer(projected)
        for property_nm, (key, ref_type) in refs.items():
            output_name = self._serialized_field_name(property_nm, info)
            if output_name in res:
                res[output_name] = {ref_type.rune_ref_tag: key}
        for name, (values, indices) in list_fields.items():
            output_name = self._serialized_field_name(name, info)
            if output_name not in res:
                continue
            written = res[output_name]
            # Whole-list plain serializers bypass Pydantic's item selection.
            if len(written) == len(values):
                written = [written[index] for index in indices]
            for position, index in enumerate(indices):
                if reference := values._reference_at(index):
                    key, key_type = reference
                    written[position] = {key_type.rune_ref_tag: key}
            res[output_name] = written
        if self._is_rune_choice():
            res = self._flatten_choice(res, info)
        return root_metadata | res if root_metadata else res

    @staticmethod
    def _serialized_list_indices(name: str, length: int, info) -> list[int]:
        '''Map filtered output positions back to their original list indices.'''
        include = info.include.get(name) if isinstance(info.include, dict) else None
        exclude = info.exclude.get(name) if isinstance(info.exclude, dict) else None

        if include is True or include is ...:
            include = None
        return _LIST_INDICES.dump_python(list(range(length)), include=include,
                                         exclude=exclude)

    def _serialized_field_name(self, name: str, info) -> str:
        '''Use the same field alias as the wrapped Pydantic serializer.'''
        by_alias = info.by_alias
        if by_alias is None:
            by_alias = self.model_config.get('serialize_by_alias', False)
        field = type(self).model_fields[name]
        return (field.serialization_alias or name) if by_alias else name

    @classmethod
    @cache
    def _choice_option_class(cls, name: str) -> type['BaseDataClass'] | None:
        '''Find the declared data/choice class of the selected field only.'''
        def find(annotation):
            if isinstance(annotation, type) and issubclass(annotation, BaseDataClass):
                return annotation
            for argument in get_args(annotation):
                if result := find(argument):
                    return result
            return None
        return find(cls.model_fields[name].annotation)

    @classmethod
    def _choice_dispatch(cls) -> dict[str, str]:
        '''Return generated dispatch metadata, raising RuntimeError when absent.'''
        dispatch = getattr(cls, '_CHOICE_DISPATCH', None)
        if dispatch is None:
            raise RuntimeError(f'Choice {cls._fqrtn()} is missing _CHOICE_DISPATCH. '
                               'Regenerate the model with an updated Rune Python generator.')
        return dispatch

    @classmethod
    def _choice_to_fields(cls, data: dict[str, Any]) -> dict[str, Any]:
        '''Route a wire discriminator to its immediate generated option field.

        Raise TypeError for malformed discriminator/wrapper types and ValueError
        for missing or unsupported values. RuntimeError indicates missing
        generated dispatch metadata.
        '''
        if '@type' not in data:
            if any(key.startswith('@ref') for key in data):
                return data
            if '@data' in data:
                if not isinstance(data['@data'], dict):
                    raise TypeError("Choice '@data' must contain an object")
                metadata = {key: value for key, value in data.items() if key != '@data'}
                return metadata | cls._choice_to_fields(data['@data'])
            raise ValueError(f"Missing required '@type' for choice {cls._fqrtn()}")

        tag = data['@type']
        if not isinstance(tag, str):
            raise TypeError("Choice '@type' must be a string")
        dispatch = cls._choice_dispatch()
        if tag not in dispatch:
            raise ValueError(f"'{tag}' is not an option of choice {cls._fqrtn()}")
        name = dispatch[tag]
        option_class = cls._choice_option_class(name)
        body = {key: value for key, value in data.items() if key != '@type'}
        if option_class is None:
            wrapped = any(isinstance(item, (PlainSerializer, WrapSerializer))
                          for item in cls.model_fields[name].metadata)
            if '@data' in body and body['@data'] is None:
                raise ValueError(f'Choice option {tag} must have a non-null value')
            if '@data' not in body and not (wrapped and any(key.startswith('@ref') for key in body)):
                raise ValueError(f"Missing required '@data' for choice option {tag}")
            if wrapped:
                value = body
            else:
                value = body['@data']
        elif tag == option_class._fqrtn():
            value = body
        elif option_class._is_rune_choice():
            value = data
        else:
            raise ValueError(f"'{tag}' does not match declared option {option_class._fqrtn()}")
        return {name: value}

    def _flatten_choice(self, serialized: dict[str, Any], info) -> dict[str, Any]:
        '''Write the selected leaf, retaining valid option metadata/reference wrappers.'''
        dispatch = type(self)._choice_dispatch()
        selected = [name for name in type(self).model_fields
                    if self.__dict__.get(name) is not None]
        if not selected:
            return {}
        if len(selected) > 1:
            raise ValueError(f'Multiple choice options selected for {self._fqrtn()}: {selected}')
        name = selected[0]
        output_name = self._serialized_field_name(name, info)
        if output_name not in serialized:
            return {}
        option = serialized[output_name]
        option_class = type(self)._choice_option_class(name)
        if option_class is None:
            tags = [tag for tag, field in dispatch.items()
                    if field == name]
            if len(tags) != 1:
                raise ValueError(f'Missing or ambiguous discriminator for choice option {name}')
            if isinstance(option, dict) and ('@data' in option
                                            or any(key.startswith('@ref') for key in option)):
                return {'@type': tags[0]} | option
            return {'@type': tags[0], '@data': option}

        value = _rune_unwrap_proxy(self.__dict__[name])
        if isinstance(value, BaseDataClass) and type(value) is not option_class:
            raise ValueError(f'Choice option {name} must be exactly {option_class._fqrtn()}')
        if option_class._is_rune_choice():
            if '@type' not in option and ('@data' in option
                                         or any(key.startswith('@ref') for key in option)):
                return {'@type': option_class._fqrtn()} | option
            if isinstance(value, BaseDataClass) and not any(
                    value.__dict__.get(field) is not None for field in type(value).model_fields):
                raise ValueError(f'Nested choice {option_class._fqrtn()} has no selected option')
            return option
        return option | {'@type': option_class._fqrtn()}

    @model_validator(mode='wrap')
    @classmethod
    def _deserialize_rune_model(cls, data: Any,
                                handler: ModelWrapValidatorHandler[Self], info: ValidationInfo) -> Self:
        '''Decode choices, validate fields, and initialize parents, keys, and references.'''
        if info.context is _CHECK_STORED:
            # Run the field schemas without constructing a second Rune graph.
            return handler(data)
        if info.mode == 'json' and not _JSON_INPUT.get():
            # TypeAdapter.validate_json also needs to mark nested Python revalidation.
            with _rune_json_input():
                return cls._deserialize_rune_model(data, handler, info) # type: ignore
        metadata = {}
        if isinstance(data, dict):
            if cls._is_rune_choice() and (
                    _JSON_INPUT.get() or '@type' in data or '@data' in data
                    or any(key.startswith('@ref') for key in data)):
                data = cls._choice_to_fields(data)
            metadata = {k: v for k, v in data.items() if k.startswith('@')}
            if aux := cls._create_unresolved_ref(metadata):
                return aux  # type: ignore
        obj = handler(data)
        # Pydantic instances have writable dictionaries; Pyright can infer the
        # metaclass's MappingProxyType instead (microsoft/pyright#11548).
        obj_state = cast(dict[str, Any], obj.__dict__)
        # Pydantic may replace a list during revalidation. Keep occurrence
        # metadata before wiring parents so reference targets are not reparented.
        source = data if isinstance(data, (dict, BaseDataClass)) else cls._unwrap_cow_validation_input(data)
        if isinstance(source, dict):
            original_lists = ((name, _rune_unwrap_proxy(value)) for name, value in source.items()
                              if name in obj_state and isinstance(value, MutableSequence))
        elif isinstance(source, BaseDataClass):
            original_lists = ((name, source.__dict__.get(name)) for name in cls._reference_fields())
        else:
            original_lists = ()
        for name, original in original_lists:
            if isinstance(original, _ReferenceList):
                # Even a plain list[str] schema can accept the exposed targets
                # and silently discard all evidence of reference occurrences.
                if name not in cls._reference_fields():
                    if original._has_references():
                        raise ValueError(f'Reference not allowed for {name}')
                    continue
                obj_state[name] = original._with_values(getattr(obj, name))
        if (isinstance(source, BaseDataClass)
                and (original_refs := source._get_rune_refs_container())):
            obj_state[_REFS_CONTAINER] = dict(original_refs)
        if isinstance(source, BaseDataClass) and source is not obj:
            obj_state[_RUNE_OBJ_MAPS] = {
                key_type: dict(objects)
                for key_type, objects in source.__dict__.get(_RUNE_OBJ_MAPS, {}).items()
            }
        obj._init_rune_parent(source if isinstance(source, BaseDataClass) else None)
        if isinstance(data, dict):
            # Deferred annotations can bypass the field metadata validator.
            # Retain target keys before resolving references to this model.
            keys = {k: v for k, v in metadata.items() if k.startswith('@key')}
            if keys:
                # Field-level validators handle allowed metadata, including
                # scoped keys that are not declared on the target class.
                obj.set_meta(check_allowed=False, **keys)
                obj._register_keys(keys)  # pylint: disable=protected-access
        if cls._reference_fields():
            obj._resolve_references(ignore_dangling=True, recurse=False)
        return obj

    def _init_rune_parent(self, original: 'BaseDataClass | None' = None):
        '''sets the rune parent in all properties'''
        state = cast(dict[str, Any], self.__dict__)
        if not self._get_rune_parent() and _RUNE_OBJ_MAPS not in state:
            state[_RUNE_OBJ_MAPS] = {}

        _, lists = type(self)._metadata_rules()
        # A list transferred into a containment-only field can still carry
        # reference occurrences. Apply the destination rules before adoption.
        for name in dict.fromkeys((*type(self)._reference_fields(), *lists, *type(self)._containment_fields())):
            values = getattr(self, name)
            if isinstance(values, (MutableSequence, tuple)):
                validated = (original is not None or name in self.model_fields_set
                             or type(self).model_fields[name].validate_default)
                state[name] = self._prepare_list(name, values, validated=bool(validated))
        if not type(self)._containment_fields():
            return
        original_children = {id(child) for child in original._contained_values()} if original else set()
        for child in self._contained_values():
            if isinstance(child, _BaseMetaDataMixin):
                # Field validators can retain existing instances on revalidation.
                # Do not move those shared children out of the original graph.
                if id(child) in original_children or child._get_rune_parent() is self:
                    continue
                child._set_rune_parent(self)  # pylint: disable=protected-access

    def rune_serialize(
        self,
        *,
        validate_model: bool = True,
        check_rune_constraints: bool = True,
        strict: bool = True,
        raise_validation_errors: bool = True,
        indent: int | None = None,
        include: IncEx | None = None,
        exclude: IncEx | None = None,
        exclude_unset: bool = True,
        exclude_defaults: bool = True,
        exclude_none: bool = False,
        round_trip: bool = False,
        warnings: bool | Literal['none', 'warn', 'error'] = True,
        serialize_as_any: bool = False,
    ) -> str:
        '''Rune conform serialization to json string. To be invoked on the model
        root.

        #### Args:
            `validate_model (bool, optional):` Validate the model prior
            serialization. It checks also all Rune type constraints.
            Defaults to True.

            `check_rune_constraints (bool, optional):` If `validate_model` is
            set to `True`, executes all model defined Rune constraints after
            deserialization. Defaults to True.

            `strict (bool, optional):` Perform strict attribute validation. 
            Defaults to True.

            `raise_validation_errors (bool, optional):` Raise an exception in
            case a validation error has occurred. Defaults to True.

            `indent (int | None, optional):` Indentation to use in the JSON
            output. If None is passed, the output will be compact. Defaults to
            None.

            `include (IncEx | None, optional):` Field(s) to include in the JSON
            output. Defaults to None.

            `exclude (IncEx | None, optional):` Field(s) to exclude from the
            JSON output. Defaults to None.

            `exclude_unset (bool, optional):` Whether to exclude fields that
            have not been explicitly set. Defaults to True.

            `exclude_defaults (bool, optional):` Whether to exclude fields that
            are set to their default value. Defaults to True.

            `exclude_none (bool, optional):` Whether to exclude fields that have
            a value of `None`. Defaults to False.

            `round_trip (bool, optional):` If True, dumped values should be
            valid as input for non-idempotent types such as Json[T]. Defaults to
            False.

            `warnings (bool | Literal['none', 'warn', 'error'], optional):` How
            to handle serialization errors. False/"none" ignores them,
            True/"warn" logs errors, "error" raises a
            `PydanticSerializationError`. Defaults to True.

            `serialize_as_any (bool, optional):` Whether to serialize fields
            with duck-typing serialization behavior. Defaults to False.

        #### Returns:
            `str:` A Rune conforming JSON string representation of the model.
        '''
        try:
            if validate_model:
                self.validate_model(
                    check_rune_constraints=check_rune_constraints,
                    strict=strict,
                    raise_exc=raise_validation_errors)

            root_meta = self.__dict__.setdefault(_ROOT_CONTAINER, {})  # type: ignore
            # root_meta['@type'] = self._FQRTN
            # root_meta['@model'] = self._FQRTN.split('.', maxsplit=1)[0]
            root_meta['@type'] = self._fqrtn()
            root_meta['@model'] = self._fqrtn().split('.', maxsplit=1)[0]
            root_meta['@version'] = self.get_model_version()
            # The top-level object isn't held in a field, so no field
            # serializer writes its own metadata
            if not self._is_rune_choice():
                root_meta |= self._serialise_meta()  # type: ignore

            return self.model_dump_json(indent=indent,
                                        include=include,
                                        exclude=exclude,
                                        exclude_unset=exclude_unset,
                                        exclude_defaults=exclude_defaults,
                                        exclude_none=exclude_none,
                                        round_trip=round_trip,
                                        warnings=warnings,
                                        serialize_as_any=serialize_as_any)
        finally:
            self.__dict__.pop(_ROOT_CONTAINER, None)  # type: ignore

    @classmethod
    def rune_deserialize(cls,
                         rune_data: str | dict[str, Any],
                         validate_model: bool = True,
                         check_rune_constraints: bool = True,
                         strict: bool = False,
                         raise_validation_errors: bool = True,
                         namespace_prefix: str | None = None) -> BaseModel:
        # pylint: disable=line-too-long
        '''Rune compliant deserialization

        #### Args:
            `rune_json (str):` A JSON string.

            `validate_model (bool, optional):` Validate the model after
            deserialization. It checks also all Rune type constraints. Defaults
            to True.

            `check_rune_constraints (bool, optional):` If `validate_model` is
            set to `True`, executes all model defined Rune constraints after
            deserialization. Defaults to True.

            `strict (bool, optional):` Perform strict attribute validation.
            Defaults to False.

            `raise_validation_errors (bool, optional):` Raise an exception in
            case a validation error has occurred. Defaults to True.

            `namespace_prefix (str | None, optional):` Prefix to prepend to
            the Rune `@type` value when resolving Python import paths during
            deserialization when called via `BaseDataClass`. Concrete
            generated root classes use the prefix from their own package.
            Defaults to None.

        #### Returns:
            `BaseModel:` The Rune model.
        '''
        if isinstance(rune_data, str):
            # Decimal keeps every digit; a float would round long numbers
            rune_dict = json.loads(rune_data, parse_float=Decimal)
            # NOTE: json.loads will not create the right atomic types
            # (e.g. date, datetime, time etc) and the strict model validate
            # will not attempt to convert them.
            strict = False
        elif not isinstance(rune_data, dict):
            raise TypeError(f'rune_data is of type {type(rune_data)}, '
                             'alas it has to be either dict or str!')
        else:
            rune_dict = copy.deepcopy(rune_data)
        rune_dict.pop('@version', None)
        rune_dict.pop('@model', None)
        rune_prefix = cls._get_rune_namespace_prefix()
        if rune_prefix is None and cls is BaseDataClass:
            rune_prefix = namespace_prefix
        rune_cls = cls if cls._is_rune_choice() else cls._type_to_cls(
            rune_dict, namespace_prefix=rune_prefix)
        with _rune_json_input():
            model = rune_cls.model_validate(rune_dict, strict=strict)
        model.resolve_references(ignore_dangling=False, recurse=True)
        if validate_model:
            model.validate_model(
                check_rune_constraints=check_rune_constraints,
                strict=strict,
                raise_exc=raise_validation_errors)
        return model

    @classmethod
    def model_validate_json(cls,
                            json_data: str | bytes | bytearray,
                            *,
                            strict: bool | None = None,
                            extra: Any = None,
                            context: Any | None = None,
                            by_alias: bool | None = None,
                            by_name: bool | None = None) -> Self:
        '''Like pydantic's `model_validate_json`, but JSON numbers are read
        as `Decimal`, so none are rounded.

        Pydantic parses JSON numbers with a fraction or exponent as binary
        floats, which round values beyond about 15 to 17 significant digits.

        With `strict=True`, pydantic's own JSON parsing is kept, so strict
        validation behaves as before. Validating parsed values strictly would
        reject some JSON forms that are accepted today, such as an enum's
        value or a UUID string.
        '''
        if strict:
            return super().model_validate_json(json_data,
                                               strict=strict,
                                               extra=extra,
                                               context=context,
                                               by_alias=by_alias,
                                               by_name=by_name)
        # Decimal keeps every digit; a float would round long numbers
        data = json.loads(json_data, parse_float=Decimal)
        with _rune_json_input():
            return cls.model_validate(data,
                                      strict=strict,
                                      extra=extra,
                                      context=context,
                                      by_alias=by_alias,
                                      by_name=by_name)

    def resolve_references(self, ignore_dangling=False, recurse=True):
        '''resolves all attributes which are references'''
        self._refresh_rune_parents(recurse=recurse)
        self._resolve_references(ignore_dangling=ignore_dangling, recurse=recurse)

    def _refresh_rune_parents(self, *, recurse: bool) -> None:
        '''Register newly added containment before resolving any forward references.'''
        for child in self._contained_values():
            if (isinstance(child, _BaseMetaDataMixin) and child is not self
                    and child._get_rune_parent() is None):
                child._set_rune_parent(self)
            if recurse and isinstance(child, BaseDataClass) and type(child)._containment_fields():
                child._refresh_rune_parents(recurse=True)

    def _resolve_references(self, *, ignore_dangling: bool, recurse: bool) -> None:
        '''Resolve tokens without repeating parent wiring during model validation.'''
        if recurse and type(self)._containment_fields():
            for child in self._contained_values():
                if isinstance(child, BaseDataClass):
                    child._resolve_references(ignore_dangling=ignore_dangling, recurse=True)

        refs = []
        for prop_nm in type(self)._reference_fields():
            obj = self.__dict__.get(prop_nm)
            candidates = enumerate(obj) if isinstance(obj, _ReferenceList) else ((None, obj),)
            for index, candidate in candidates:
                if isinstance(candidate, (_UnresolvedReference, Reference)):
                    try:
                        refs.append((prop_nm, index, candidate._get_reference(self)))
                    except KeyError:
                        if not ignore_dangling:
                            raise

        for prop_nm, index, ref in refs:
            self._bind_property_to(prop_nm, ref, index)

    def validate_model(self,
                       check_rune_constraints=True,
                       recursively: bool = True,
                       raise_exc: bool = True,
                       strict: bool = True) -> list:
        ''' This method performs full model validation. It will validate all
            attributes and it will also invoke `validate_conditions` to check
            all conditions and the cardinality of all attributes of this object.
            The parameter `raise_exc` controls whether an exception should be
            thrown if a validation or condition is violated or if a list with
            all encountered violations should be returned instead.
        '''
        try:
            self._disable_meta_checks()
            att_errors = self.validate_attribs(raise_exc=raise_exc,
                                               strict=strict)
            if check_rune_constraints:
                att_errors.extend(
                    self.validate_conditions(recursively=recursively,
                                             raise_exc=raise_exc))
            return att_errors
        finally:
            self._enable_meta_checks()

    def _stored_metadata_errors(self, path: tuple, active: set[int]) -> Generator[InitErrorDetails, None, None]:
        '''Inspect retained containment children even when a field decoder returns them as-is.'''
        if id(self) in active:
            return
        active.add(id(self))
        scalars, lists = type(self)._metadata_rules()
        refs = self._get_rune_refs_container()
        for name in type(self)._containment_fields():
            if name in refs:
                continue
            value = self.__dict__.get(name)
            if name in lists and not isinstance(value, list):
                if value is not None or (path and not _allows_none(type(self).model_fields[name].annotation)):
                    yield InitErrorDetails(type='list_type', loc=(*path, name), input=value)
                continue
            if isinstance(value, (list, tuple)) and name not in scalars:
                items = enumerate(value)
                rule = lists.get(name)
            else:
                items = ((None, value),)
                rule = scalars.get(name)
            for index, item in items:
                # The top-level schema checks nullability. Retained children
                # bypass their own schema during parent validation.
                if item is None and (not path or rule is None or
                                     _allows_none(type(self).model_fields[name].annotation, item=index is not None)):
                    continue
                if (index is not None and isinstance(value, _ReferenceList)
                        and index < len(value._references) and value._reference_at(index)):
                    continue
                loc = (*path, name) if index is None else (*path, name, index)
                if isinstance(item, _BaseReference):
                    error = PydanticCustomError('rune_reference', 'Unbound Rune reference')
                elif rule is not None and not rule._matches(item):
                    enum = issubclass(rule._value_type, Enum)
                    error = PydanticCustomError('rune_enum_type' if enum else 'rune_metadata_type',
                                                'Expected stored {value_type} wrapper',
                                                {'value_type': rule._value_type.__name__})
                elif rule is not None:
                    try:
                        rule._check_metadata(item)  # type: ignore
                    except ValueError as exc:
                        yield InitErrorDetails(type='value_error', loc=loc, input=item, ctx={'error': exc})
                    continue
                else:
                    if isinstance(item, BaseDataClass):
                        yield from item._stored_metadata_errors(loc, active)
                    continue
                yield InitErrorDetails(type=error, loc=loc, input=item)
        active.remove(id(self))

    def validate_attribs(self,
                         raise_exc: bool = True,
                         strict: bool = True) -> list:
        ''' This method performs attribute type validation.
            The parameter `raise_exc` controls whether an exception should be
            thrown if a validation or condition is violated or if a list with
            all encountered violations should be returned instead.
        '''
        errors = list(self._stored_metadata_errors((), set()))
        try:
            self.model_validate(self, strict=strict, context=_CHECK_STORED)
        except ValidationError as exc:
            if not errors:
                if raise_exc:
                    raise
                return [exc]
            # A malformed wrapper can also fail its schema. Keep the precise
            # storage error once while retaining failures on unrelated fields.
            stored = {error['loc'] for error in errors}  # type: ignore
            for detail in exc.errors(include_url=False):
                loc = detail['loc']
                # Unions add a branch label below the failing item.
                if any(loc[:n] in stored for n in range(1, len(loc) + 1)):
                    continue
                kind = detail['type']
                line = InitErrorDetails(type=kind, loc=loc, input=detail['input'])
                if kind not in get_args(ErrorType):
                    line['type'] = PydanticCustomError(kind, detail['msg'], detail.get('ctx'))  # type: ignore
                elif 'ctx' in detail:
                    line['ctx'] = detail['ctx']
                errors.append(line)
        if not errors:
            return []
        validation_error = ValidationError.from_exception_data(type(self).__name__, errors)
        if raise_exc:
            raise validation_error
        return [validation_error]

    def validate_conditions(self,
                            recursively: bool = True,
                            raise_exc: bool = True) -> list:
        ''' This method will check all conditions and the cardinality of all
            attributes of this object. This includes conditions and cardinality
            of properties specified in the base classes. If the parameter
            `recursively` is set to `True`, it will invoke the validation on the
            rune defined attributes of this object too.
            The parameter `raise_exc` controls whether an exception should be
            thrown if a condition is not met or if a list with all encountered
            condition violations should be returned instead.
        '''
        self_rep = object.__repr__(self)
        _logger.info('Checking conditions for %s ...', self_rep)
        exceptions = []
        for name, condition in _get_conditions(self.__class__, BaseDataClass):
            _logger.info('Checking condition %s for %s...', name, self_rep)
            if not condition(self):
                msg = f'Condition "{name}" for {self!r} failed!'
                _logger.error(msg)
                exc = ConditionViolationError(msg)
                if raise_exc:
                    raise exc
                exceptions.append(exc)
            else:
                _logger.info('Condition %s for %s satisfied.', name, self_rep)
        if recursively:
            for value in self._contained_values():
                exceptions += _validate_conditions_recursively(
                    value, raise_exc=raise_exc)
        err = f'with {len(exceptions)}' if exceptions else 'without'
        _logger.info('Done conditions checking for %s %s errors.', self_rep, err)
        return exceptions

    @classmethod
    def get_model_version(cls):
        ''' Attempt to obtain the Rune model version, in case of a failure,
            0.0.0 will be returned
        '''
        try:
            module = importlib.import_module(
                cls.__module__.split('.', maxsplit=1)[0])
            return getattr(module, 'rune_model_version', '0.0.0')
        # pylint: disable=bare-except
        except:  # noqa
            return '0.0.0'


def _validate_conditions_recursively(obj, raise_exc=True):
    '''Helper to execute conditions recursively on a model.'''
    obj = _rune_unwrap_proxy(obj)
    if not obj:
        return []
    if isinstance(obj, BaseDataClass):
        return obj.validate_conditions(
            recursively=True,  # type:ignore
            raise_exc=raise_exc)
    if isinstance(obj, (tuple, MutableSequence)):
        exc = []
        for item in obj:
            exc += _validate_conditions_recursively(item, raise_exc=raise_exc)
        return exc
    return []

# EOF
