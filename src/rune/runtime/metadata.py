# Copyright (c) 2023-2026 CLOUDRISK Limited and FT Advisory LLC
# SPDX-License-Identifier: Apache-2.0

'''Classes representing annotated basic Rune types'''
import copy
import datetime
import importlib
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import Enum
from functools import cache, lru_cache, partial, reduce
from operator import or_
from types import UnionType
from typing import Annotated, Any, Self, Union, get_args, get_origin

from pydantic import (
    GetCoreSchemaHandler,
    PlainSerializer,
    PlainValidator,
    ValidationInfo,
    ValidatorFunctionWrapHandler,
    WrapSerializer,
    WrapValidator,
)
from pydantic_core import CoreSchema, PydanticCustomError

from rune.runtime.reference_list import _ReferenceList
from rune.runtime.utils import rune_unwrap_proxy

# from rune.runtime.object_registry import get_object

DEFAULT_META = '_ALLOWED_METADATA'
META_CONTAINER = '__rune_metadata'
REFS_CONTAINER = '__rune_references'
PARENT_PROP = '__rune_parent'
RUNE_OBJ_MAPS = '__rune_object_maps'
_CHECK_STORED = object()


def _replaceable(prop):
    return isinstance(prop, (BaseMetaDataMixin, UnresolvedReference, Reference))


def _py_to_ser_key(key: str) -> str:
    if key[0] == '@':
        return key
    return '@' + key.replace('_', ':')


def _get_basic_type(annotated_type):
    embedded_type = get_args(annotated_type)
    if embedded_type:
        return _get_basic_type(embedded_type[0])
    return annotated_type


class KeyType(Enum):
    '''Enum for the currently supported by Rune external keys/refs'''
    INTERNAL = 'internal'
    EXTERNAL = 'external'
    SCOPED = 'scoped'

    @property
    def key_tag(self):
        '''the key tag as used internally'''
        if self == KeyType.INTERNAL:
            return 'key'
        return f'key_{self.value}'

    @property
    def rune_key_tag(self):
        '''the key tag as represented in rune'''
        if self == KeyType.INTERNAL:
            return '@key'
        return f'@key:{self.value}'

    @property
    def ref_tag(self):
        '''the ref tag as used internally'''
        if self == KeyType.INTERNAL:
            return 'ref'
        return f'ref_{self.value}'

    @property
    def rune_ref_tag(self):
        '''the ref tag as represented in rune'''
        if self == KeyType.INTERNAL:
            return '@ref'
        return f'@ref:{self.value}'

    @classmethod
    def from_rune(cls, rune_item: str):
        '''returns an enum instance for the passed in rune key/ref'''
        rune_consts = rune_item.split(':')
        rune_type = rune_consts[-1] if len(rune_consts) > 1 else 'internal'
        return KeyType(rune_type)


class BaseReference:
    ''' A base class allowing for Refrence and UnresolvedReference to be used 
        in model construction
    '''


class Reference(BaseReference):
    '''Reference a target using an explicit key or an inferred key.

    Inferred references prefer an existing external key, otherwise reusing or
    creating an internal key. An explicit INTERNAL key type selects the latter.
    '''
    def __init__(self,
                 target: str | Any,
                 ext_key: str | None = None,
                 key_type: KeyType | None = None,
                 parent=None):
        target = rune_unwrap_proxy(target)
        parent = rune_unwrap_proxy(parent)
        if not isinstance(target, BaseMetaDataMixin) and ext_key:
            raise ValueError('Need to pass an object as target when specifying '
                             'an external key!')
        if ext_key:
            key_type = key_type or KeyType.EXTERNAL
            target.set_external_key(ext_key, key_type)  # type: ignore
            self.target = target
            self.target_key = ext_key
            self.key_type = key_type
        elif isinstance(target, BaseMetaDataMixin):
            if key_type and key_type != KeyType.INTERNAL:
                raise ValueError('key_type should be None or INTERNAL when '
                                 'passing in an object without a key!')
            self.target = target
            if key_type is None and (external_key := target.get_meta('@key:external')):
                self.target_key = external_key
                self.key_type = KeyType.EXTERNAL
            else:
                self.target_key = target.get_or_create_key()
                self.key_type = KeyType.INTERNAL
        else:
            key_type = key_type or KeyType.EXTERNAL
            self.target_key = target
            self.key_type = key_type
            if not parent:
                raise ValueError('When creating a reference only with an '
                                 'external key, a parent object must be '
                                 'specified!')
            self.target = parent.get_object_by_key(target, key_type)

    def get_reference(self, _):
        '''returns itself reference'''
        return self


class UnresolvedReference(BaseReference):
    '''used by the deserialization to hold temporarily unresolved references'''
    def __init__(self, key):
        rune_type, self.key = next(iter(key.items()))
        self.key_type = KeyType.from_rune(rune_type)

    def get_reference(self, parent):
        '''convert to a resolved reference'''
        return Reference(self.key, key_type=self.key_type, parent=parent)


class BaseMetaDataMixin:
    '''Base class for the meta data support of basic amd complex types'''
    _DEFAULT_SCOPE_TYPE = 'cdm.event.common.TradeState'
    __meta_check_disabled = False

    @classmethod
    def _fqrtn(cls):
        '''returns the fully qualified'''
        if explicit_fqrtn := getattr(cls, '_FQRTN', None):
            return explicit_fqrtn

        module_name = cls.__module__
        if prefix := cls._get_rune_namespace_prefix():
            prefixed_module = prefix + '.'
            if module_name.startswith(prefixed_module):
                return module_name[len(prefixed_module):]
        return module_name

    @classmethod
    def _get_rune_namespace_prefix(cls) -> str | None:
        try:
            module = importlib.import_module(
                cls.__module__.split('.', maxsplit=1)[0])
            return getattr(module, 'rune_namespace_prefix', None)
        # pylint: disable=bare-except
        except:  # noqa
            return None

    @classmethod
    def enable_meta_checks(cls):
        '''enables the metadata checks in deserialize'''
        BaseMetaDataMixin.__meta_check_disabled = False

    @classmethod
    def disable_meta_checks(cls):
        '''disables the metadata checks in deserialize'''
        BaseMetaDataMixin.__meta_check_disabled = True

    @classmethod
    def meta_checks_enabled(cls):
        '''is metadata checked during deserialize'''
        return not BaseMetaDataMixin.__meta_check_disabled

    def is_scope_instance(self):
        '''is this object a scope for `scoped` keys/references'''
        if not (scope := self._get_rune_scope_type()):
            scope = self._DEFAULT_SCOPE_TYPE
        # if not (fqcn := getattr(self, '_FQRTN', None)):
        #     fqcn = f'{self.__class__.__module__}.{self.__class__.__qualname__}'
        # return fqcn == scope
        return self._fqrtn() == scope

    def set_meta(self, check_allowed=True, **kwds):
        '''set some/all metadata properties'''
        props = {_py_to_ser_key(k): v for k, v in kwds.items()}
        if check_allowed:
            self._check_props_allowed(props)
        meta = self.__dict__.setdefault(META_CONTAINER, {})
        meta |= props

    def get_meta(self, name: str):
        '''get a metadata property'''
        return self._get_meta_container().get(_py_to_ser_key(name))

    def serialise_meta(self) -> dict:
        '''used as serialisation method with pydantic'''
        metadata = self._get_meta_container()
        return {key: value for key, value in metadata.items() if value}

    def get_or_create_key(self) -> str:
        '''gets or creates the key associated with this object'''
        if not (key := self.get_meta('key')):
            key = str(uuid.uuid4())
            self.set_meta(key=key)
            try:
                self._get_object_map(KeyType.INTERNAL)[key] = self
            except:
                self.set_meta(key=None)
                raise
        return key

    def set_external_key(self,
                         key: str,
                         key_type: KeyType = KeyType.EXTERNAL) -> Self:
        '''registers this object under the provided external key'''
        aux = self.get_meta(key_type.key_tag)
        if aux and aux != key:
            raise ValueError(f'This object already has an external key {aux}!'
                             f'Can\'t change it to {key}')
        if aux == key:
            return self

        self.set_meta(check_allowed=True, **{key_type.key_tag: key})
        try:
            self._get_object_map(key_type)[key] = self
        except:
            self.set_meta(check_allowed=True, **{key_type.key_tag: None})
            raise
        return self

    def get_object_by_key(self, key: str, key_type: KeyType):
        '''retrieve an object with a key an key type'''
        return self._get_object_map(key_type)[key]

    def get_rune_parent(self) -> Self | None:
        '''the parent object'''
        return self.__dict__.get(PARENT_PROP)

    def resolve_ref_key(self, property_name: str, index: int | None = None) -> Any:
        '''Return a scalar reference key, or the key at a given list index.'''
        if index is not None:
            values = getattr(self, property_name, None)
            if isinstance(values, _ReferenceList):
                ref = values.reference_at(index)
                return ref[0] if ref else None
            return None
        refs = self._get_rune_refs_container()
        return refs.get(property_name, [None])[0]

    def _get_meta_container(self) -> dict[str, Any]:
        return self.__dict__.get(META_CONTAINER, {})

    def _merged_allowed_meta(
            self, allowed_meta: set[str] | Iterable[str]) -> set[str]:
        default_meta: set[str] = getattr(self, DEFAULT_META, set())
        return set(allowed_meta) | default_meta

    def _check_props_allowed(self, props: dict[str, Any]):
        if not props:
            return
        allowed = self._merged_allowed_meta(self._get_meta_container().keys())
        prop_keys = set(props.keys())
        if not prop_keys.issubset(allowed):
            raise ValueError('Not allowed metadata provided: '
                             f'{prop_keys - allowed}')

    def _check_populated_meta(self, allowed_meta: Iterable[str]) -> set[str]:
        '''Check the populated metadata and return the permitted tags without adding slots.

        None-valued slots can record permissions from an earlier field use;
        they are unset metadata and do not restrict reuse in another field.
        '''
        allowed_meta = self._merged_allowed_meta(allowed_meta)
        meta = self._get_meta_container()
        populated_meta = {name for name, value in meta.items() if value is not None}
        if not populated_meta.issubset(allowed_meta):
            raise ValueError(f'Allowed meta {allowed_meta} differs from the '
                             f'currently populated metadata: {populated_meta}')
        return allowed_meta

    def _init_meta(self, allowed_meta: Iterable[str]) -> None:
        '''Validate populated metadata and initialize missing allowed slots.'''
        allowed = self._check_populated_meta(allowed_meta)
        meta = self.__dict__.setdefault(META_CONTAINER, {})
        meta |= {k: None for k in allowed - meta.keys()}

    @classmethod
    @cache
    def _reference_constraints(cls, property_nm: str) -> frozenset[str]:
        '''Find inherited constraints while honoring explicit constraint overrides.'''
        for base in cls.__mro__:
            constraints = base.__dict__.get('_KEY_REF_CONSTRAINTS', {})
            owns_constraints = '_KEY_REF_CONSTRAINTS' in base.__dict__
            private = base.__dict__.get('__private_attributes__', {}).get('_KEY_REF_CONSTRAINTS')
            if private is not None and not any(
                    private is getattr(parent, '__private_attributes__', {}).get('_KEY_REF_CONSTRAINTS')
                    for parent in base.__bases__):
                constraints = private.default
                owns_constraints = True
            if property_nm in constraints:
                return frozenset(constraints[property_nm])
            if owns_constraints and property_nm in getattr(base, '__annotations__', {}):
                return frozenset()
        return frozenset()

    def _check_reference(self, property_nm: str, target: Any, key_type: KeyType,
                         old_val: Any, already_bound: bool = False) -> None:
        '''Check field permissions and target type before binding an occurrence.'''
        allowed_ref_types = self._reference_constraints(property_nm)
        if key_type.rune_ref_tag not in allowed_ref_types:
            raise ValueError(f'Ref of type {key_type} '
                             f'not allowed for {property_nm}. Allowed types '
                             f'are: {allowed_ref_types}')

        # Pydantic includes inherited fields and resolves their annotations.
        field_type = type(self).model_fields[property_nm].annotation  # type: ignore
        allowed_type = _get_basic_type(field_type)
        typed_target = target.enum_instance if isinstance(target, _EnumWrapper) else target
        if not (isinstance(allowed_type, str)
                or isinstance(typed_target, allowed_type)):
            raise TypeError("Can't set reference. Incompatible types: "
                            f"expected {allowed_type}, "
                            f"got {target.__class__}")

        if not already_bound:
            # not a reference - check if allowed to replace with one
            if not _replaceable(old_val):
                raise ValueError(f'Property {property_nm} of type '
                                 f"{type(old_val)} can't be a reference")
            # pylint: disable=protected-access
            if isinstance(old_val, BaseMetaDataMixin):
                old_val._check_props_allowed({key_type.rune_ref_tag: ''})

    def _bind_property_to(self, property_nm: str, ref: Reference,
                          index: int | None = None):
        '''Set a scalar field or list occurrence to a reference target.'''
        values = getattr(self, property_nm)
        old_val = values if index is None else values[index]
        already_bound = (property_nm in self._get_rune_refs_container()
                         if index is None else values.reference_at(index) is not None)
        self._check_reference(property_nm, ref.target, ref.key_type,
                              old_val, already_bound)

        if index is None:
            self.__dict__[property_nm] = ref.target  # NOTE: avoid here setattr
            refs = self.__dict__.setdefault(REFS_CONTAINER, {})
            refs[property_nm] = (ref.target_key, ref.key_type)
        else:
            getattr(self, property_nm).bind(index, ref.target, ref.target_key,
                                           ref.key_type)

    def _register_keys(self, metadata):
        keys = {
            k: v
            for k, v in metadata.items() if k.startswith('@key') and v
        }
        for key_t, key_v in keys.items():
            self._get_object_map(KeyType.from_rune(key_t))[key_v] = self

    def _get_object_map(self, key_type: KeyType) -> dict[str, Any]:
        if not self.get_rune_parent():
            object_maps = self.__dict__.setdefault(RUNE_OBJ_MAPS, {})
            return object_maps.setdefault(key_type, {})
        if local_map := self.__dict__.get(RUNE_OBJ_MAPS, {}).get(key_type):
            return local_map
        # pylint: disable=protected-access
        return self.get_rune_parent()._get_object_map(key_type)  # type:ignore

    def _set_rune_parent(self, parent: Self):
        '''sets the parent object'''
        self.__dict__[PARENT_PROP] = parent
        if obj_maps := self.__dict__.pop(RUNE_OBJ_MAPS, None):
            # pylint: disable=protected-access
            self._update_object_maps(obj_maps)

    def _extract_scoped_map(self, maps):
        scoped = None
        if self.is_scope_instance():
            scoped = maps.pop(KeyType.SCOPED, None)
        return scoped, maps

    def _update_object_maps(self, new_maps):
        if parent := self.get_rune_parent():
            scoped, reduced_maps = self._extract_scoped_map(new_maps)
            # pylint: disable=protected-access
            parent._update_object_maps(reduced_maps)
            if not scoped:
                return
            new_maps = {KeyType.SCOPED: scoped}

        obj_maps = self.__dict__.setdefault(RUNE_OBJ_MAPS, {})
        for map_type, new_map in new_maps.items():
            local_map = obj_maps.setdefault(map_type, {})
            if dup_keys := set(local_map.keys()).intersection(
                    set(new_map.keys())):
                raise ValueError('Duplicated keys detected in updating the '
                                 f'object map {map_type}. '
                                 f'Duplicated keys {dup_keys}')
            local_map |= new_map

    def _get_rune_refs_container(self):
        '''return the dictionary of the refs held'''
        return self.__dict__.get(REFS_CONTAINER, {})

    def _remove_rune_ref(self, name):
        '''remove a reference'''
        return self.__dict__[REFS_CONTAINER].pop(name)

    @classmethod
    def _create_unresolved_ref(cls, metadata) -> UnresolvedReference | None:
        if ref := {k: v for k, v in metadata.items() if k.startswith('@ref')}:
            if len(ref) != 1:
                ref.pop(KeyType.INTERNAL.rune_ref_tag, None)
                if len(ref) != 1:
                    ref.pop(KeyType.EXTERNAL.rune_ref_tag, None)
                    if len(ref) != 1:
                        raise ValueError(f'Multiple references found: {ref}!')
            return UnresolvedReference(ref)
        return None

    @classmethod
    @lru_cache
    def _get_rune_scope_type(cls):
        ''' Attempt to obtain the name of the rune scoping type,
            in case of a failure, None will be returned.
        '''
        try:
            module = importlib.import_module(
                cls.__module__.split('.', maxsplit=1)[0])
            return getattr(module, 'rune_scope_type', None)
        # pylint: disable=bare-except
        except:  # noqa
            return None


class ComplexTypeMetaDataMixin(BaseMetaDataMixin):
    '''metadata support for complex types'''
    @classmethod
    def _is_rune_choice(cls) -> bool:
        '''Whether the generator explicitly marked this type as a Rune choice.'''
        return getattr(cls, '_RUNE_CHOICE', False)

    @classmethod
    def _type_to_cls(cls,
                     metadata:dict[str, Any],
                     namespace_prefix: str | None = None):
        if rune_type:= metadata.pop('@type', None):
            rune_class_name = rune_type.rsplit('.', maxsplit=1)[-1]
            import_path = rune_type
            prefix = namespace_prefix
            if prefix is None:
                prefix = cls._get_rune_namespace_prefix()
            if prefix and not rune_type.startswith(prefix + '.'):
                import_path = prefix + '.' + rune_type
            rune_module = importlib.import_module(import_path)
            return getattr(rune_module, rune_class_name)
        return cls  # support for legacy json

    @classmethod
    def serialise(cls, obj) -> dict | list:
        '''used as serialisation method with pydantic'''
        # The serializer of a multi-cardinality field wraps the whole list
        if isinstance(obj, list):
            return [None if item is None else cls.serialise(item) for item in obj]
        res = obj.serialise_meta()
        dumped = obj.model_dump(exclude_unset=True, exclude_defaults=True)
        if obj._is_rune_choice():
            return res | {'@data': dumped} if res else dumped
        res |= dumped
        if cls != obj.__class__:
            # pylint: disable=protected-access
            # res = {'@type': obj._FQRTN} | res
            res = {'@type': obj._fqrtn()} | res
        return res

    @classmethod
    def _deserialize_scalar(cls, obj, allowed_meta: set[str]):
        '''Decode one unwrapped model value; field schemas handle containers and nulls.'''
        if isinstance(obj, cls):
            if cls.meta_checks_enabled():
                obj._init_meta(allowed_meta)  # pylint: disable=protected-access
            return obj

        if isinstance(obj, Reference):
            return obj

        if not isinstance(obj, dict):
            raise PydanticCustomError('Input Validation Error',
                                      'Expected either {my_type} or dict but '
                                      'got {type}.',
                                      {'type': type(obj), 'my_type': cls})
        metadata, fields = {}, {}
        for k, v in obj.items():
            (metadata if k.startswith('@') else fields)[k] = v

        # References deserialization treatment
        is_choice = cls._is_rune_choice()
        if not (is_choice and '@type' in metadata) and (
                aux := cls._create_unresolved_ref(metadata)):
            return aux

        rune_cls = cls
        if is_choice:
            if '@data' in metadata and '@type' not in metadata:
                fields = metadata.pop('@data')
            else:
                fields = obj
                metadata = {}
        else:
            rune_cls = cls._type_to_cls(metadata)
            if rune_cls != cls and not issubclass(rune_cls, cls):
                raise ValueError(f'{rune_cls} has to be a child class of {cls}!')

        # Concrete models also inherit Pydantic's BaseModel, which supplies model_validate.
        model = rune_cls.model_validate(fields)  # pyright: ignore[reportAttributeAccessIssue]
        model.__dict__[META_CONTAINER] = metadata
        if cls.meta_checks_enabled():
            model._init_meta(allowed_meta)  # pylint: disable=protected-access

        # Keys deserialization treatment
        model._register_keys(metadata)  # pylint: disable=protected-access
        return model

    @classmethod
    @lru_cache
    def serializer(cls):
        '''should return the validator for the specific class'''
        return PlainSerializer(cls.serialise, return_type=Any,
                               when_used='unless-none')

    @classmethod
    @lru_cache
    def validator(cls, allowed_meta: tuple[str, ...] = ()) -> '_RuneValueValidator':
        '''Keep field structure validation while decoding individual Rune values.'''
        allowed = set(allowed_meta)

        def decode(value: Any, info: ValidationInfo) -> Any:
            if info.context is _CHECK_STORED and isinstance(value, cls):
                return value
            return cls._deserialize_scalar(rune_unwrap_proxy(value), allowed)

        return _RuneValueValidator(cls, PlainValidator(decode, json_schema_input_type=dict))


@dataclass(frozen=True)
class _MetadataRule:
    '''The native value factory and permissions declared by a generated field.'''

    value_type: type
    allowed_meta: frozenset[str]

    def matches(self, value: Any) -> bool:
        if issubclass(self.value_type, Enum):
            return isinstance(value, _EnumWrapper) and isinstance(value.enum_instance, self.value_type)
        return isinstance(value, self.value_type)

    def check_metadata(self, value: BaseMetaDataMixin) -> None:
        '''Validate an inline wrapper without changing its metadata permissions.'''
        value._check_populated_meta(self.allowed_meta)

    def convert(self, value: Any, previous: Any = None) -> Any:
        '''Convert only native input. Explicit wrappers supply all their own metadata.'''
        if value is None or isinstance(value, BaseReference):
            return value
        if self.matches(value):
            value._init_meta(self.allowed_meta)
            return value
        try:
            wrapped = self.value_type._from_native(value)
        except (ValueError, InvalidOperation, OverflowError):
            # A malformed date, number or enum remains visible to validate_attribs.
            return value
        if wrapped is value:
            return value
        wrapped._init_meta(self.allowed_meta)
        if '@scheme' in self.allowed_meta and self.matches(previous):
            wrapped.set_meta(scheme=previous.get_meta('scheme'))
        return wrapped


@dataclass(frozen=True)
class _RuneValueValidator:
    '''Expose the generated field decoder and any native metadata conversion rule.'''

    value_type: type
    decoder: PlainValidator | WrapValidator
    rule: _MetadataRule | None = None

    def __get_pydantic_core_schema__(self, source_type: Any, handler: GetCoreSchemaHandler) -> CoreSchema:
        '''Require the declared type to occur in the completed field annotation.'''
        if issubclass(self.value_type, BasicTypeMetaDataMixin):
            # Keep primitive decoding outside field constraints. A pending
            # reference cannot be checked for e.g. decimal places until bound.
            return self.decoder.__get_pydantic_core_schema__(source_type, handler)
        annotated, matched = self._annotate_values(source_type)
        if not matched:
            field = f'field {handler.field_name!r}' if handler.field_name else 'the annotation'
            raise TypeError(f'{self.value_type.__name__}.validator() found no matching type '
                            f'in {field} ({source_type!r})')
        return handler(annotated)

    def _annotate_values(self, source_type: Any) -> tuple[Any, bool]:
        '''Return the field annotation and whether a matching value received a decoder.'''
        if source_type is self.value_type:
            return Annotated[source_type, self.decoder], True

        origin = get_origin(source_type)
        arguments = get_args(source_type)
        if origin is list and arguments:
            item, matched = self._annotate_values(arguments[0])
            if matched:
                return Annotated[list[item], WrapValidator(self._validate_list)], True
        if origin in (Union, UnionType):
            # The Rune decoder already handles both inline values and references.
            # A separate BaseReference branch accepts unbound tokens and adds spurious errors.
            if BaseReference in arguments:
                reference_type = self.value_type | BaseReference
                if source_type in (reference_type, reference_type | None):
                    arguments = tuple(arg for arg in arguments if arg is not BaseReference)
            members = [self._annotate_values(arg) for arg in arguments]
            return reduce(or_, (member for member, _ in members)), any(found for _, found in members)
        if origin is Annotated:
            value, matched = self._annotate_values(arguments[0])
            return Annotated[value, *arguments[1:]], matched
        return source_type, False

    @staticmethod
    def _validate_list(value: Any, handler: ValidatorFunctionWrapHandler) -> Any:
        '''Validate the container while keeping reference occurrence metadata.'''
        original = rune_unwrap_proxy(value)
        validated = handler(original)
        return original.with_values(validated) if isinstance(original, _ReferenceList) else validated


class BasicTypeMetaDataMixin(BaseMetaDataMixin):
    '''holds the metadata associated with an instance'''
    _INPUT_TYPES: Any | tuple[Any, ...] = str  # to be overridden by subclasses
    _OUTPUT_TYPE: Any = str  # to be overridden by subclasses
    _JSON_OUTPUT = str | dict

    @classmethod
    def _check_type(cls, value):
        if not isinstance(value, cls._INPUT_TYPES):
            raise TypeError(f'{cls.__name__} can be instantiated only with '
                            f'one of the following type(s): {cls._INPUT_TYPES},'
                            f' however the value is of type {type(value)}')

    @classmethod
    def serialise(cls, obj, base_type) -> dict | list:
        '''used as serialisation method with pydantic'''
        # The serializer of a multi-cardinality field wraps the whole list
        if isinstance(obj, list):
            return [None if item is None else cls.serialise(item, base_type)
                    for item in obj]
        res = obj.serialise_meta()
        res['@data'] = base_type(obj)
        return res

    @classmethod
    def _from_native(cls, value, base_types=None):
        # Another wrapper can supply a compatible primitive, e.g. IntWithMeta for a number.
        if isinstance(value, base_types or cls._INPUT_TYPES) and not isinstance(value, cls):
            return cls(value)  # type: ignore
        return value

    @classmethod
    def deserialize(cls, obj, handler, base_types, allowed_meta: set[str]):
        '''method used as pydantic `validator`'''
        obj = rune_unwrap_proxy(obj)
        if obj is None:
            return handler(None)
        if isinstance(obj, (Reference, UnresolvedReference)):
            return obj
        if isinstance(obj, BaseReference):
            raise PydanticCustomError('rune_reference', 'Unbound Rune reference')
        if isinstance(obj, list):
            def identity(value):
                return value

            processed = [cls.deserialize(item, identity, base_types, allowed_meta) for item in obj]
            processed = handler(processed)
            return obj.with_values(processed) if isinstance(obj, _ReferenceList) else processed
        if isinstance(obj, dict):
            if ref := cls._create_unresolved_ref(obj):
                return ref
            data = obj['@data']
            metadata = {k: v for k, v in obj.items() if k != '@data'}
            model = cls(data, **metadata)  # type: ignore
            model._register_keys(metadata)
        else:
            model = cls._from_native(obj, base_types)
        if cls.meta_checks_enabled():
            model._init_meta(allowed_meta)  # pylint: disable=protected-access
        return handler(model)

    @classmethod
    @lru_cache
    def serializer(cls):
        '''should return the validator for the specific class'''
        ser_fn = partial(cls.serialise, base_type=cls._OUTPUT_TYPE)
        return PlainSerializer(ser_fn, return_type=Any,
                               when_used='unless-none')

    @classmethod
    @lru_cache
    def validator(cls, allowed_meta: tuple[str]):
        '''default validator for the specific class'''
        allowed = set(allowed_meta)

        def decode(value: Any, handler: ValidatorFunctionWrapHandler, info: ValidationInfo) -> Any:
            if info.context is _CHECK_STORED:
                return handler(value)
            return cls.deserialize(value, handler, cls._INPUT_TYPES, allowed)

        return _RuneValueValidator(cls, WrapValidator(decode, json_schema_input_type=cls._JSON_OUTPUT),
                                   _MetadataRule(cls, frozenset(allowed)))


class _DateTimeCopyMixin:
    '''Copy temporal values without using their bytes-based pickle protocol.'''

    def __copy__(self) -> Self:
        '''Copy the value and share its attribute values.'''
        clone = type(self)(self)  # type: ignore
        clone.__dict__.update(self.__dict__)
        return clone

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        '''Deep-copy attributes while preserving cycles and shared values.'''
        clone = type(self)(self)  # type: ignore
        memo[id(self)] = clone
        clone.__dict__.update(copy.deepcopy(self.__dict__, memo))
        return clone


class DateWithMeta(datetime.date, _DateTimeCopyMixin, BasicTypeMetaDataMixin):
    '''date with metadata'''
    _INPUT_TYPES = (datetime.date, str)

    def __new__(cls, value, **kwds):  # pylint: disable=signature-differs
        cls._check_type(value)
        if isinstance(value, str):
            value = datetime.date.fromisoformat(value)
        ymd = value.timetuple()[:3]
        obj = datetime.date.__new__(cls, *ymd)
        obj.set_meta(check_allowed=False, **kwds)
        return obj


class TimeWithMeta(datetime.time, _DateTimeCopyMixin, BasicTypeMetaDataMixin):
    '''annotated time'''
    _INPUT_TYPES = (datetime.time, str)

    def __new__(cls, value, **kwds):  # pylint: disable=signature-differs
        cls._check_type(value)
        if isinstance(value, str):
            value = datetime.time.fromisoformat(value)
        obj = datetime.time.__new__(cls,
                                    value.hour,
                                    value.minute,
                                    value.second,
                                    value.microsecond,
                                    value.tzinfo,
                                    fold=value.fold)
        obj.set_meta(check_allowed=False, **kwds)
        return obj


class DateTimeWithMeta(datetime.datetime, _DateTimeCopyMixin, BasicTypeMetaDataMixin):
    '''annotated datetime'''
    _INPUT_TYPES = (datetime.datetime, str)

    def __new__(cls, value, **kwds):  # pylint: disable=signature-differs
        cls._check_type(value)
        if isinstance(value, str):
            value = datetime.datetime.fromisoformat(value)
        obj = datetime.datetime.__new__(cls,
                                        value.year,
                                        value.month,
                                        value.day,
                                        value.hour,
                                        value.minute,
                                        value.second,
                                        value.microsecond,
                                        value.tzinfo,
                                        fold=value.fold)
        obj.set_meta(check_allowed=False, **kwds)
        return obj

    def __str__(self):
        return self.isoformat()


class StrWithMeta(str, BasicTypeMetaDataMixin):
    '''string with metadata'''
    def __new__(cls, value, **kwds):
        obj = str.__new__(cls, value)
        obj.set_meta(check_allowed=False, **kwds)
        return obj


class IntWithMeta(int, BasicTypeMetaDataMixin):
    '''annotated integer'''
    _INPUT_TYPES = int
    _OUTPUT_TYPE = int
    _JSON_OUTPUT = int | dict

    def __new__(cls, value, **kwds):
        obj = int.__new__(cls, value)
        obj.set_meta(check_allowed=False, **kwds)
        return obj


class NumberWithMeta(Decimal, BasicTypeMetaDataMixin):
    '''annotated number'''
    _INPUT_TYPES = (Decimal, float, int, str)
    _OUTPUT_TYPE = Decimal
    _JSON_OUTPUT = float | int | str | dict

    def __new__(cls, value, **kwds):
        # NOTE: it could be necessary to convert the value to str if it is a
        # float
        obj = Decimal.__new__(cls, value)
        obj.set_meta(check_allowed=False, **kwds)
        return obj


class _EnumWrapperDefaultVal(Enum):
    '''marker for not set value in enum wrapper'''
    NOT_SET = "NOT_SET"


class _EnumWrapper(BaseMetaDataMixin):
    '''wrapper for enums with metadata'''
    def __init__(self, enum_instance=_EnumWrapperDefaultVal.NOT_SET):
        if not isinstance(enum_instance, Enum):
            raise TypeError("enum_instance must be an instance of an Enum")
        self._enum_instance = enum_instance

    @property
    def enum_instance(self):
        '''the actual enum instance'''
        return self._enum_instance

    @property
    def name(self):
        '''enum name - pass through'''
        return self._enum_instance.name

    @property
    def value(self):
        '''enum value  - pass through'''
        return self._enum_instance.value

    def __str__(self):
        return str(self._enum_instance)

    def __repr__(self):
        return repr(self._enum_instance)

    def __eq__(self, other):
        if isinstance(other, _EnumWrapper):
            return self._enum_instance == other._enum_instance
        return self._enum_instance == other

    def __hash__(self):
        return hash(self._enum_instance)


class EnumWithMetaMixin:
    '''holds the metadata associated with a Rune Enum'''
    @classmethod
    def serialise(cls, obj, handler) -> dict | list:
        '''used as serialisation method with pydantic'''
        # The serializer of a multi-cardinality field wraps the whole list,
        # so the handler, which serializes the list's type, can't be used
        # for one of its items.
        if isinstance(obj, list):
            return [None if item is None
                    else item.serialise_meta() | {'@data': item.enum_instance.value}
                    for item in obj]
        res = obj.serialise_meta()
        res['@data'] = handler(obj.enum_instance)
        return res

    @classmethod
    def deserialize(cls, obj, allowed_meta: set[str]):
        '''Build enum values for generated with-meta expressions and direct callers.'''
        obj = rune_unwrap_proxy(obj)
        if isinstance(obj, list):
            processed = [cls.deserialize(item, allowed_meta) for item in obj]
            return obj.with_values(processed) if isinstance(obj, _ReferenceList) else processed
        return cls._deserialize_scalar(obj, allowed_meta)

    @classmethod
    def _from_native(cls, value):
        if isinstance(value, (str, cls)):
            return _EnumWrapper(cls(value))  # type: ignore
        return value

    @classmethod
    def _deserialize_scalar(cls, obj, allowed_meta: set[str]):
        '''Decode one unwrapped enum value, preserving existing wrappers and references.'''
        if isinstance(obj, Reference):
            return obj
        if isinstance(obj, dict):
            # pylint: disable=protected-access
            if ref := _EnumWrapper._create_unresolved_ref(obj):
                return ref
            data = obj['@data']
            metadata = {k: v for k, v in obj.items() if k != '@data'}
            model = _EnumWrapper(cls(data))  # type: ignore
            model.set_meta(check_allowed=False, **metadata)
            model._register_keys(metadata)  # pylint: disable=protected-access
        else:
            model = cls._from_native(obj)
        if not isinstance(model, _EnumWrapper) or not isinstance(model.enum_instance, cls):
            raise PydanticCustomError(
                'rune_enum_type',
                'Expected {enum_type}, its string value or a Rune metadata object',
                {'enum_type': cls.__name__},
            )
        if _EnumWrapper.meta_checks_enabled():
            model._init_meta(allowed_meta)  # pylint: disable=protected-access
        return model

    @classmethod
    @lru_cache
    def serializer(cls):
        '''Serialize metadata only for non-null enum values.'''
        return WrapSerializer(cls.serialise, return_type=Any,
                              when_used='unless-none')

    @classmethod
    @lru_cache
    def validator(cls, allowed_meta: tuple[str, ...] = ()) -> _RuneValueValidator:
        '''Decode each enum while retaining the field's list and nullable schemas.'''
        allowed = set(allowed_meta)

        def decode(value: Any, _handler: ValidatorFunctionWrapHandler, info: ValidationInfo) -> Any:
            if info.context is _CHECK_STORED:
                if isinstance(value, _EnumWrapper) and isinstance(value.enum_instance, cls):
                    return value
                raise PydanticCustomError('rune_enum_type', 'Expected stored {enum_type} wrapper',
                                          {'enum_type': cls.__name__})
            return cls._deserialize_scalar(rune_unwrap_proxy(value), allowed)

        # WrapValidator retains the enum serializer used by serialise() for scalar fields.
        return _RuneValueValidator(cls, WrapValidator(decode, json_schema_input_type=str | dict),
                                   _MetadataRule(cls, frozenset(allowed)))

# EOF
