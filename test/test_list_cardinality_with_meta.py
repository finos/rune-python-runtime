'''Tests for (0..*) cardinality fields whose element types carry metadata.

The enum and basic type factories support direct list calls and initialize
metadata on each item. Generated enum and complex fields use a decoder per
item, leaving the list schema to Pydantic.
'''
from enum import Enum
from typing import Annotated

import pytest
from pydantic import Field

from rune.runtime.base_data_class import BaseDataClass
from rune.runtime.metadata import EnumWithMetaMixin, StrWithMeta, _EnumWrapper


class Color(EnumWithMetaMixin, Enum):
    '''test enum with metadata support'''
    RED = 'RED'
    BLUE = 'BLUE'
    GREEN = 'GREEN'


# ---------------------------------------------------------------------------
# EnumWithMetaMixin.deserialize
# ---------------------------------------------------------------------------

def test_enum_deserialize_list_does_not_raise():
    '''The public enum factory still accepts a list of values.'''
    result = Color.deserialize(['RED', 'BLUE'], allowed_meta=set())
    assert isinstance(result, list)
    assert len(result) == 2


def test_enum_deserialize_list_elements_wrapped():
    '''each element in the returned list must be an _EnumWrapper'''
    result = Color.deserialize(['RED', 'GREEN'], allowed_meta=set())
    assert all(isinstance(item, _EnumWrapper) for item in result)
    assert result[0] == Color.RED
    assert result[1] == Color.GREEN


def test_enum_deserialize_list_single_element():
    '''single-element list works correctly'''
    result = Color.deserialize(['BLUE'], allowed_meta=set())
    assert isinstance(result, list)
    assert len(result) == 1
    assert result[0] == Color.BLUE


def test_enum_deserialize_empty_list():
    '''empty list returns an empty list without error'''
    result = Color.deserialize([], allowed_meta=set())
    assert result == []


def test_enum_deserialize_scalar_still_works():
    '''scalar string input is unaffected by the fix'''
    result = Color.deserialize('RED', allowed_meta=set())
    assert isinstance(result, _EnumWrapper)
    assert result == Color.RED


def test_enum_deserialize_dict_still_works():
    '''dict input (with @data key) is unaffected by the fix'''
    result = Color.deserialize({'@data': 'BLUE'}, allowed_meta=set())
    assert isinstance(result, _EnumWrapper)
    assert result == Color.BLUE


# ---------------------------------------------------------------------------
# BasicTypeMetaDataMixin.deserialize
# ---------------------------------------------------------------------------

def test_strwithmeta_deserialize_list_does_not_raise():
    '''StrWithMeta.deserialize must not raise when obj is a list'''
    handler = lambda x: x  # identity handler; Pydantic provides this in practice
    result = StrWithMeta.deserialize(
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
    result = StrWithMeta.deserialize(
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
    result = StrWithMeta.deserialize(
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
    items: Annotated[list[SimpleItem | None] | None, SimpleItem.serializer(), SimpleItem.validator()] = None
    item: Annotated[SimpleItem | None, SimpleItem.serializer(), SimpleItem.validator()] = None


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

# EOF
