'''Utility functions (runtime) for rune models.'''
from __future__ import annotations

import datetime
import inspect
import keyword
from collections.abc import Callable, Iterable, MutableSequence
from enum import Enum
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dateutil import parser

from rune.runtime.reference_list import _ReferenceList

__all__ = ['rune_sorted']


def _rune_unwrap_proxy(value: Any) -> Any:
    '''Unwrap one level through a callable `_unwrap` hook, if present.

    Ordinary values are returned unchanged. Nested proxies and containers are
    not traversed, and exceptions raised by the hook propagate to the caller.
    '''
    unwrap = getattr(value, '_unwrap', None)
    return unwrap() if callable(unwrap) else value


def _if_cond_fn(ifexpr: bool, thenexpr: Callable, elseexpr: Callable) -> Any:
    ''' A helper to return the value of the ternary operator
        (functional version).
    '''
    expr = thenexpr if ifexpr else elseexpr
    return expr()


def _is_rune_list_like(obj: Any) -> bool:
    '''Return whether an object should follow Rune list semantics.'''
    return isinstance(obj, (tuple, MutableSequence))


def _to_list(obj: Any) -> tuple[Any, ...] | MutableSequence[Any]:
    if _is_rune_list_like(obj):
        return obj
    return (obj, )


def _rune_mangle_name(attrib: str) -> str:
    ''' Mangle any attrib that is a Python keyword, is a Python soft keyword
        or begins with _
    '''
    if (keyword.iskeyword(attrib) or keyword.issoftkeyword(attrib)
            or attrib.startswith('_')):
        return 'rune_attr_' + attrib
    return attrib


def _rune_resolve_attr(obj: Any | None, attrib: str) -> Any | list[Any] | None:
    ''' rune semantics compliant attribute resolver.
        Lists and mangled attributes are treated as defined by
        the rune definition (list flattening).
    '''
    if obj is None:
        return None

    if isinstance(obj, (list, tuple)):
        res = [
            item for elem in obj
            for item in _to_list(_rune_resolve_attr(elem, attrib))
            if item is not None
        ]
        return res if res else None

    attrib = _rune_mangle_name(attrib)

    if inspect.isframe(obj):
        return obj.f_locals.get(attrib)
    elif isinstance(obj, dict):
        return obj.get(attrib)
    elif hasattr(obj, '_rune_get_attr'):
        # Custom resolver hook for draft-like objects.
        return obj._rune_get_attr(attrib)

    return getattr(obj, attrib, None)


def _rune_resolve_deep_attr(obj: Any | None,
                              attrib: str) -> Any | list[Any] | None:
    ''' Resolves a "deep path" attribute. If the attribute or the object is
        not a "deep path" one, the function falls back to the regular
        `rosetta_resolve_attr`.
    '''
    # pylint: disable=protected-access
    if obj is None:
        return None
    # if not a "deep path" object or attribute, fall back to the std function
    if (not hasattr(obj, '_CHOICE_ALIAS_MAP')
            or attrib not in obj._CHOICE_ALIAS_MAP):
        return _rune_resolve_attr(obj, attrib)

    for container_nm, getter_fn in obj._CHOICE_ALIAS_MAP[attrib]:
        if container_obj := _rune_resolve_attr(obj, container_nm):
            return getter_fn(container_obj, attrib)
    return None


def _rune_resolve_attr_values(
    items: Iterable[Any] | None,
    attrib: str,
) -> list[Any]:
    """Resolve an attribute once per item and omit None results."""
    source = () if items is None else items

    return [
        value
        for item in source
        if (value := _rune_resolve_attr(item, attrib)) is not None
    ]


def _rune_check_one_of(obj, *attr_names, necessity=True) -> bool:
    '''Checks that one and only one attribute is set.'''
    if inspect.isframe(obj):
        vals = [obj.f_locals.get(n) for n in attr_names]
    else:
        vals = [getattr(obj, n, None) for n in attr_names]
    n_attr = sum(1 for v in vals if _rune_attr_exists(v))
    if necessity and n_attr != 1:
        return False
    return not (not necessity and n_attr > 1)


def _rune_count(obj: Any | None) -> int:
    '''Implements the lose count semantics of the rune DSL'''
    if not obj:
        return 0
    try:
        return len(obj)
    except TypeError:
        return 1


def _rune_attr_exists(val: Any) -> bool:
    '''Implements the rune semantics of property existence'''
    if val is None:
        return False
    return not (isinstance(val, MutableSequence) and len(val) == 0)


def _rune_only_exists(parent: Any | None, all_attrs: Iterable[str], required: Iterable[str]) -> bool:
    """Check that exactly the required Rune attributes are set on the parent.

    Use the declared type's attributes from `all_attrs`, with names resolved
    as in `_rune_resolve_attr`. Required names outside `all_attrs` always fail.
    A missing parent or empty parent list fails. Every item of a non-empty
    parent list must pass.

    A list-valued field is set if it has a non-None item. A scalar Rune model
    is set when it is not None, even if all its fields are empty, as with
    `exists` and with Java's built objects. A draft (`ObjectBuilder`), which
    plays the role of Java's builders, is set if it contains a populated
    field. Other non-None scalars are set even when falsey.
    """
    # Draft classes also import utilities from this module.
    from rune.runtime.object_builder import ObjectBuilder

    field_names = set(all_attrs)
    required_names = set(required)

    def is_set(value: Any, seen_drafts: set[int]) -> bool:
        value = _rune_unwrap_proxy(value)
        if _is_rune_list_like(value):
            return any(item is not None for item in value)
        if not isinstance(value, ObjectBuilder):
            return value is not None

        if id(value) in seen_drafts:
            return False
        seen_drafts.add(id(value))
        return any(is_set(field, seen_drafts) for field in value._data.values())

    def matches(obj: Any | None) -> bool:
        if obj is None:
            return False

        populated = {
            name for name in field_names
            if is_set(_rune_resolve_attr(obj, name), set())
        }
        return populated == required_names

    parents = _to_list(parent)
    return len(parents) > 0 and all(matches(item) for item in parents)


def _rune_str(x: Any) -> str:
    '''Convert a Rune value to text, using the enum value even with metadata.'''
    # metadata imports _rune_unwrap_proxy from this module.
    from rune.runtime.metadata import _EnumWrapper

    if isinstance(x, (Enum, _EnumWrapper)):
        x = x.value
    return str(x)


def _rune_zoned_date_time(dt_str: str) -> datetime.datetime:
    """
    Return a `datetime` parsed from *dt_str*.

    The input may contain:
      • a bare date-time,  
      • a numeric UTC offset (e.g. “+02:00”),  
      • an IANA time-zone name (e.g. “Europe/Paris”), or  
      • both offset **and** zone (the offset is validated against the zone).

    Parameters
    ----------
    dt_str : str
        Date/time string such as  
        “2024-06-01 12:34:56 +05:30 Asia/Kolkata”.

    Returns
    -------
    datetime.datetime
        Time-zone-aware when an offset or zone is supplied, otherwise naive.

    Raises
    ------
    ValueError
        If the supplied offset contradicts the IANA zone.

    Notes
    -----
    Parsing is delegated to `dateutil.parser.parse`; any of its
    `ParserError`s propagate unchanged for malformed date fragments.
    """
    dt: datetime.datetime
    extras: list[Any]
    dt, extras = parser.parse(dt_str, fuzzy_with_tokens=True)  # type: ignore

    # Try every leftover token (strip commas/periods) for a ZoneInfo name
    zone = None
    for tok in extras:
        tok = tok.strip(' ,.;')
        if not tok:
            continue
        try:
            if tok:
                zone = ZoneInfo(tok)
                break
        except ZoneInfoNotFoundError:
            continue

    if zone:
        # Same offset-matching logic as before …
        if dt.tzinfo and dt.utcoffset() != dt.astimezone(zone).utcoffset():
            raise ValueError("Offset mismatch …")
        dt = dt.astimezone(zone) if dt.tzinfo else dt.replace(tzinfo=zone)

    return dt


class _Multiprop(list):
    ''' A class allowing for dot access to a attribute of all elements of a
        list.
    '''
    def __getattr__(self, attr):
        # return multiprop(getattr(x, attr) for x in self)
        res = _Multiprop()
        for x in self:
            if isinstance(x, _Multiprop):
                res.extend(x.__getattr__(attr))
            else:
                res.append(getattr(x, attr))
        return res


def _cmp_operand(v):
    '''Unwrap proxies and normalize `None` for Rune comparisons.'''
    if v is None:
        return _rune_wrap_none(v)
    return _rune_wrap_none(_rune_unwrap_proxy(v))


_cmp = {
    '=': lambda x, y: _cmp_operand(x) == _cmp_operand(y),
    '<>': lambda x, y: _cmp_operand(x) != _cmp_operand(y),
    '>=': lambda x, y: _cmp_operand(x) >= _cmp_operand(y),  # type: ignore
    '<=': lambda x, y: _cmp_operand(x) <= _cmp_operand(y),  # type: ignore
    '>': lambda x, y: _cmp_operand(x) > _cmp_operand(y),  # type: ignore
    '<': lambda x, y: _cmp_operand(x) < _cmp_operand(y)  # type: ignore
}


def _rune_all_elements(lhs, op, rhs) -> bool:
    '''Checks that two lists have the same elements'''
    cmp = _cmp[op]
    op1 = _to_list(lhs)
    op2 = _to_list(rhs)

    return all(
        cmp(el1, el2)
        for el1, el2 in zip(op1, op2)) if len(op1) == len(op2) else False


def _rune_disjoint(op1, op2):
    '''Checks if two lists have no common elements'''
    op1 = set(_to_list(op1))
    op2 = set(_to_list(op2))
    return not op1 & op2


def _rune_contains(op1, op2):
    ''' Checks if op2 is contained in op1
        (e.g. every element of op2 is in op1)
    '''
    op1 = set(_to_list(op1))
    op2 = set(_to_list(op2))

    return op2.issubset(op1)


def _rune_join(lst, sep=''):
    ''' Joins the string representation of the list elements, optionally
        separated.
    '''
    return sep.join([str(el) for el in lst])


def _rune_any_elements(lhs, op, rhs) -> bool:
    '''Checks whether any element pair satisfies the comparison.'''
    cmp = _cmp[op]
    op1 = _to_list(lhs)
    op2 = _to_list(rhs)

    return any(cmp(el1, el2) for el1 in op1 for el2 in op2)


def _rune_check_cardinality(prop, inf: int, sup: int | None = None) -> bool:
    ''' If the supremum is not supplied (e.g. is None), the property is
        unbounded (e.g. it corresponds to (x..*) in rune).
    '''
    if not prop:
        prop_card = 0
    elif _is_rune_list_like(prop):
        prop_card = len(prop)
    else:
        prop_card = 1

    if sup is None:
        sup = prop_card

    return inf <= prop_card <= sup


def _rune_get_only_element(collection):
    ''' Returns the single element of a collection, if the list contains more
        more than one element or is empty, None is returned.
    '''
    if _is_rune_list_like(collection) and len(collection) == 1:
        return collection[0]
    return None


def _rune_flatten_list(nested_list):
    '''flattens the list of lists (no-recursively)'''
    return [
        item for sublist in _to_list(nested_list) for item in _to_list(sublist)
    ]


def _rune_filter(items, filter_func):
    '''
    Filters a list of items based on a specified filtering criteria provided as
    a boolean lambda function.

    :param items: List of items to be filtered.
    :param filter_func: A lambda function representing the boolean expression
        for filtering.
    :param item_name: The name used to refer to each item in the boolean
        expression.
    :return: Filtered list.
    '''
    return [item for item in (items or []) if filter_func(item)]


def rune_sorted(values: Iterable[Any], *, key: Callable[[Any], Any] | None = None,
                reverse: bool = False, skip_none: bool = False) -> list[Any]:
    '''Return a stable, shallow sorted copy, preserving reference occurrences.

    Reference lists retain their metadata. Other iterables produce a plain list.
    COW inputs retain their item proxies, so subsequent object edits still use
    copy-on-write. Sorting does not change the input collection's order.
    With skip_none=True, None entries are removed before evaluating the key.
    '''
    current = _rune_unwrap_proxy(values)
    if isinstance(current, _ReferenceList):
        result = current.copy() if current is values else current._with_values(values)
        if skip_none:
            result._remove_none()
    else:
        result = [value for value in values if value is not None] if skip_none else list(values)
    result.sort(key=key, reverse=reverse)
    return result


def _rune_add_to_list(rune_list: list, value: Any) -> None:
    '''
    Append a present scalar or extend with all items of a supplied sequence.
    '''
    if isinstance(rune_list, MutableSequence):
        if isinstance(value, MutableSequence):
            rune_list.extend(value)
        elif value is not None:
            rune_list.append(value)
    else:
        raise TypeError(
            "The rune_list for _rune_add_to_list has to be an instance of list "
            "and cannot be None.")


def _rune_distinct(values: Any) -> list[Any]:
    '''Return the first of each equal item, in the original order.

    Unlike `==`, items are equal only if their metadata is equal too, at every
    level of an object. This follows the `equals` method of the Java classes.
    Numbers are compared by value, so 1.0 and 1.00 are equal. None items are
    dropped, as in Java.

    COW proxies are compared by their current value and returned as they are.
    A reference list retains its reference occurrences.
    '''
    current = _rune_unwrap_proxy(values)
    references = current._references if isinstance(current, _ReferenceList) else None
    items = [] if values is None else list(_to_list(values))

    seen = set()
    kept = []
    for index, item in enumerate(items):
        if item is None:
            continue
        key = _distinct_key(item, references[index] if references else None)
        if key not in seen:
            seen.add(key)
            kept.append(index)

    if references is None:
        return [items[index] for index in kept]
    # Filter the values and their references together, outside the owning model.
    result = type(current)(converter=current._converter)
    list.extend(result, (items[index] for index in kept))
    result._references = [references[index] for index in kept]
    return result


def _distinct_key(value: Any, reference: Any = None, active: tuple[int, ...] = ()) -> Any:
    '''Return a hashable key which is equal for equal values with equal metadata.

    `reference` is the key and type of a reference to the value. `active` holds
    the ids of the enclosing objects, as a reference can point back to one.
    '''
    # These modules import utilities from this module.
    from rune.runtime.base_data_class import BaseDataClass
    from rune.runtime.metadata import (
        Reference,
        _BaseMetaDataMixin,
        _EnumWrapper,
        _UnresolvedReference,
    )
    from rune.runtime.object_builder import ObjectBuilder

    value = _rune_unwrap_proxy(value)
    if isinstance(value, Reference):
        reference, value = (value.target_key, value.key_type), value.target
    elif isinstance(value, _UnresolvedReference):
        reference, value = (value._key, value._key_type), None
    if reference is not None:
        return ('reference', reference, _distinct_key(value, active=active))
    if _is_rune_list_like(value):
        # An empty list is the same as an absent one.
        references = value._references if isinstance(value, _ReferenceList) else [None] * len(value)
        return tuple(_distinct_key(item, ref, active) for item, ref in zip(value, references)) or None

    metadata = None
    if isinstance(value, _BaseMetaDataMixin):
        # Allowed but unset metadata is stored as None.
        metadata = frozenset((name, item) for name, item in value._get_meta_container().items()
                             if item is not None) or None

    if isinstance(value, (BaseDataClass, ObjectBuilder)):
        if id(value) in active:
            return ('enclosing', active.index(id(value)))
        active = (*active, id(value))
        if isinstance(value, ObjectBuilder):
            model, fields, refs = value._model_cls, value._data, {}
        else:
            model, refs = type(value), value._get_rune_refs_container()
            fields = {name: value.__dict__.get(name) for name in model.model_fields}
        keys = ((name, _distinct_key(field, refs.get(name), active)) for name, field in fields.items())
        return (model, metadata, frozenset((name, key) for name, key in keys if key is not None))

    if isinstance(value, _EnumWrapper):
        value = value.enum_instance
    return value if metadata is None else (value, metadata)


class _NullObject:
    '''
    Replicates the rune null comparison behaviour as defined in:
    https://github.com/finos/rune-dsl/blob/main/docs/rune-modelling-component.md#comparison-operator-and-null
    '''
    def __eq__(self, other):
        return False

    def __ne__(self, other):
        return True

    def __gt__(self, other):
        return False

    def __ge__(self, other):
        return False

    def __lt__(self, other):
        return True

    def __le__(self, other):
        return True


_NULLOBJECT = _NullObject()


def _rune_wrap_none(item):
    """
    Return a comparison-safe sentinel for `None` values.

    If `item` is `None`, this returns `NULLOBJECT`; otherwise it returns
    `item` unchanged.
    """
    if item is None:
        return _NULLOBJECT
    return item

# EOF
