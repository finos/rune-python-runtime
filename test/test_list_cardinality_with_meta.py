'''Tests for (0..*) cardinality fields whose element types carry metadata.

The enum and basic type factories support direct list calls and initialize
metadata on each item. Generated enum and complex fields use a decoder per
item, leaving the list schema to Pydantic.
'''
import json
import pickle
from enum import Enum
from typing import Annotated

import pytest
from pydantic import Field, PrivateAttr

from rune.runtime.base_data_class import BaseDataClass
from rune.runtime.metadata import (
    KeyType,
    StrWithMeta,
    _BaseReference,
    _EnumWithMetaMixin,
    _EnumWrapper,
)


class Color(_EnumWithMetaMixin, Enum):
    '''test enum with metadata support'''
    RED = 'RED'
    BLUE = 'BLUE'
    GREEN = 'GREEN'


# ---------------------------------------------------------------------------
# _EnumWithMetaMixin._deserialize
# ---------------------------------------------------------------------------

def test_enum_deserialize_list_does_not_raise():
    '''The public enum factory still accepts a list of values.'''
    result = Color._deserialize(['RED', 'BLUE'], allowed_meta=set())
    assert isinstance(result, list)
    assert len(result) == 2


def test_enum_deserialize_list_elements_wrapped():
    '''each element in the returned list must be an _EnumWrapper'''
    result = Color._deserialize(['RED', 'GREEN'], allowed_meta=set())
    assert all(isinstance(item, _EnumWrapper) for item in result)
    assert result[0] == Color.RED
    assert result[1] == Color.GREEN


def test_enum_deserialize_list_single_element():
    '''single-element list works correctly'''
    result = Color._deserialize(['BLUE'], allowed_meta=set())
    assert isinstance(result, list)
    assert len(result) == 1
    assert result[0] == Color.BLUE


def test_enum_deserialize_empty_list():
    '''empty list returns an empty list without error'''
    result = Color._deserialize([], allowed_meta=set())
    assert result == []


def test_enum_deserialize_scalar_still_works():
    '''scalar string input is unaffected by the fix'''
    result = Color._deserialize('RED', allowed_meta=set())
    assert isinstance(result, _EnumWrapper)
    assert result == Color.RED


def test_enum_deserialize_dict_still_works():
    '''dict input (with @data key) is unaffected by the fix'''
    result = Color._deserialize({'@data': 'BLUE'}, allowed_meta=set())
    assert isinstance(result, _EnumWrapper)
    assert result == Color.BLUE


# ---------------------------------------------------------------------------
# _BasicTypeMetaDataMixin._deserialize
# ---------------------------------------------------------------------------

def test_strwithmeta_deserialize_list_does_not_raise():
    '''StrWithMeta._deserialize must not raise when obj is a list'''
    handler = lambda x: x  # identity handler; Pydantic provides this in practice
    result = StrWithMeta._deserialize(
        [{'@data': 'alpha'}, {'@data': 'beta'}],
        handler=handler,
        base_types=StrWithMeta._INPUT_TYPES,
        allowed_meta=set(),
    )
    assert isinstance(result, list)
    assert len(result) == 2


def test_strwithmeta_deserialize_list_elements_deserialized():
    '''each element in the list must be a StrWithMeta after deserialization'''
    handler = lambda x: x
    result = StrWithMeta._deserialize(
        [{'@data': 'hello'}, {'@data': 'world'}],
        handler=handler,
        base_types=StrWithMeta._INPUT_TYPES,
        allowed_meta=set(),
    )
    assert all(isinstance(item, StrWithMeta) for item in result)
    assert result[0] == 'hello'
    assert result[1] == 'world'


def test_strwithmeta_deserialize_scalar_still_works():
    '''scalar string input is unaffected by the fix'''
    handler = lambda x: x
    result = StrWithMeta._deserialize(
        'EUR',
        handler=handler,
        base_types=StrWithMeta._INPUT_TYPES,
        allowed_meta=set(),
    )
    assert isinstance(result, StrWithMeta)
    assert result == 'EUR'


# ---------------------------------------------------------------------------
# Complex fields with generated serializer and validator annotations
# ---------------------------------------------------------------------------

class SimpleItem(BaseDataClass):
    '''minimal complex type with metadata support for testing'''
    value: str = Field(...)


class SimpleHolder(BaseDataClass):
    '''Generated-style fields for multi-valued and single-valued items.'''
    items: Annotated[list[SimpleItem | None] | None, SimpleItem._serializer(), SimpleItem._validator()] = None
    item: Annotated[SimpleItem | None, SimpleItem._serializer(), SimpleItem._validator()] = None


def test_complex_deserialize_list_does_not_raise():
    '''A list field accepts a list of dictionaries.'''
    result = SimpleHolder.model_validate({'items': [{'value': 'a'}, {'value': 'b'}]}).items
    assert isinstance(result, list)
    assert len(result) == 2


def test_complex_deserialize_list_elements_are_instances():
    '''each element in the returned list must be a SimpleItem'''
    result = SimpleHolder.model_validate({'items': [{'value': 'x'}, {'value': 'y'}]}).items
    assert result is not None
    first, second = result
    assert isinstance(first, SimpleItem) and first.value == 'x'
    assert isinstance(second, SimpleItem) and second.value == 'y'


def test_complex_deserialize_empty_list():
    '''empty list returns an empty list without error'''
    result = SimpleHolder.model_validate({'items': []}).items
    assert result == []


def test_complex_deserialize_scalar_dict_still_works():
    '''single dict input is unaffected by the fix'''
    result = SimpleHolder.model_validate({'item': {'value': 'z'}}).item
    assert isinstance(result, SimpleItem)
    assert result.value == 'z'


class Codes(BaseDataClass):
    '''Both field types can own keyed strings. Only refs allows references.'''
    values: Annotated[list[StrWithMeta], StrWithMeta._serializer(),
                      StrWithMeta._validator(('@scheme', '@key:external'))] = Field(default_factory=list)
    refs: Annotated[list[StrWithMeta | _BaseReference], StrWithMeta._serializer(),
                    StrWithMeta._validator(('@scheme', '@key:external', '@ref:external'))] = Field(default_factory=list)
    _KEY_REF_CONSTRAINTS = PrivateAttr(default={'refs': {'@ref:external'}})


def _keyed(code: str, key: str) -> StrWithMeta:
    value = StrWithMeta(code, key_external=None)
    value.set_external_key(key)
    return value


@pytest.mark.parametrize('field', ['values', 'refs'])
@pytest.mark.parametrize('operation', ['append', 'insert', 'index', 'slice', 'extend', 'assign'])
def test_duplicate_key_failure_is_atomic(field, operation):
    data = [{'@key:external': 'eur', '@data': 'EUR'}]
    data.append({'@ref:external': 'eur'} if field == 'refs' else {'@data': 'GBP'})
    model = Codes.rune_deserialize({field: data})
    original = getattr(model, field)
    before = model.rune_serialize()
    valid = _keyed('USD', 'usd')
    duplicate = _keyed('CAD', 'eur')

    with pytest.raises(ValueError, match='Duplicated keys'):
        if operation == 'append':
            original.append(duplicate)
        elif operation == 'insert':
            original.insert(0, duplicate)
        elif operation == 'index':
            original[1] = duplicate
        elif operation == 'slice':
            original[1:] = [valid, duplicate]
        elif operation == 'extend':
            original.extend([valid, duplicate])
        else:
            setattr(model, field, [valid, duplicate])

    assert getattr(model, field) is original
    assert model.rune_serialize() == before
    assert model.get_object_by_key('eur', KeyType.EXTERNAL) is original[0]
    with pytest.raises(KeyError):
        model.get_object_by_key('usd', KeyType.EXTERNAL)
    for value, key in [(valid, 'usd'), (duplicate, 'eur')]:
        assert value._get_rune_parent() is None
        assert value.get_object_by_key(key, KeyType.EXTERNAL) is value


def test_batch_conflict_rolls_back_parent_registry_and_fields_set():
    class Root(BaseDataClass):
        codes: Annotated[Codes, Codes._validator()]

    root = Root(codes=Codes())
    first, second = _keyed('USD', 'k'), _keyed('GBP', 'k')
    with pytest.raises(ValueError, match='Duplicated keys'):
        root.codes.refs.extend([first, second])
    assert root.codes.refs == []
    assert root.codes.model_fields_set == set()
    with pytest.raises(KeyError):
        root.get_object_by_key('k', KeyType.EXTERNAL)
    root.codes.refs.append(first)
    assert root.get_object_by_key('k', KeyType.EXTERNAL) is first


@pytest.mark.parametrize('field', ['values', 'refs'])
@pytest.mark.parametrize('operation', ['replace', 'delete'])
def test_replaced_list_cannot_register_keys(field, operation):
    model = Codes()
    old = getattr(model, field)
    if operation == 'replace':
        setattr(model, field, [])
    else:
        delattr(model, field)
    old.append(_keyed('USD', 'usd'))
    assert old[0]._get_rune_parent() is None
    with pytest.raises(KeyError):
        model.get_object_by_key('usd', KeyType.EXTERNAL)
    assert getattr(model, field, []) == []


@pytest.mark.parametrize('field', ['values', 'refs'])
def test_failed_extended_slice_does_not_keep_new_children(field):
    model = Codes(**{field: ['a', 'b', 'c']})
    codes = getattr(model, field)
    item = _keyed('USD', 'usd')
    with pytest.raises(ValueError, match='extended slice'):
        codes[::2] = [item]
    assert item._get_rune_parent() is None
    assert codes == ['a', 'b', 'c']
    with pytest.raises(KeyError):
        model.get_object_by_key('usd', KeyType.EXTERNAL)


def test_nonempty_metadata_lists_can_be_unpickled():
    data = {'values': [{'@data': 'X'}],
            'refs': [{'@data': 'EUR', '@key:external': 'eur', '@scheme': 'ISO'},
                     {'@ref:external': 'eur'}]}
    model = Codes.rune_deserialize(data)
    restored = pickle.loads(pickle.dumps(model))
    assert restored.model_dump(mode='json') == data
    assert restored.refs[0] is restored.refs[1]
    assert restored.get_object_by_key('eur', KeyType.EXTERNAL) is restored.refs[0]
    for field in ('values', 'refs'):
        values = getattr(restored, field)
        values.append('USD')
        assert isinstance(values[-1], StrWithMeta)
        assert values[-1]._get_rune_parent() is restored
        assert json.loads(restored.rune_serialize())[field] == [*data[field], {'@data': 'USD'}]
    assert model.model_dump(mode='json') == data

# EOF
