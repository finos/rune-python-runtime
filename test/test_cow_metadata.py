# Copyright (c) 2023-2026 CLOUDRISK Limited and FT Advisory LLC
# SPDX-License-Identifier: Apache-2.0

"""COW inputs and non-destructive extraction of nested Rune metadata."""

from collections.abc import Callable
from copy import deepcopy
from datetime import date
from enum import Enum
from typing import Annotated, Any
from unittest.mock import patch

import pytest
from pydantic import Field, PrivateAttr, ValidationError, validate_call

from rune.runtime.base_data_class import BaseDataClass
from rune.runtime.cow import rune_cow, rune_unwrap
from rune.runtime.func_proxy import replaceable, rune_finalize_return
from rune.runtime.metadata import (
    BaseReference,
    DateWithMeta,
    EnumWithMetaMixin,
    KeyType,
    Reference,
    StrWithMeta,
)
from rune.runtime.metadata_list import _MetadataList
from rune.runtime.object_builder import ObjectBuilder
from rune.runtime.utils import rune_add_to_list, rune_resolve_attr, rune_unwrap_proxy


class CodeList(BaseDataClass):
    codes: Annotated[list[StrWithMeta], StrWithMeta.serializer(),
                     StrWithMeta.validator(('@scheme',))] = Field(default_factory=list)


class KeyedCodes(CodeList):
    _ALLOWED_METADATA = PrivateAttr(default={'@key', '@key:external'})
    name: str = 'A'


class CodeBook(BaseDataClass):
    child: Annotated[KeyedCodes | None, KeyedCodes.validator(), KeyedCodes.serializer()] = None
    refs: Annotated[list[KeyedCodes | BaseReference], KeyedCodes.serializer(),
                    KeyedCodes.validator(('@key:external', '@ref:external'))] = Field(default_factory=list)
    _KEY_REF_CONSTRAINTS = PrivateAttr(default={'refs': {'@ref:external'}})


@pytest.mark.parametrize('detached', [False, True])
@pytest.mark.parametrize('replacement', ['external', 'original', 'none'])
def test_saved_child_does_not_follow_replaced_field(detached, replacement):
    source = CodeBook(child=KeyedCodes(codes=['A']))
    draft = rune_cow(source)
    if detached:
        draft.refs.append(KeyedCodes())
    child = draft.child
    saved = rune_resolve_attr(child, 'codes')
    other = {'external': KeyedCodes(codes=['B']), 'original': source.child, 'none': None}[replacement]
    draft.child = other
    saved.append('X')
    child.name = 'changed'
    assert list(saved) == ['A', 'X']
    assert source.child.codes == ['A'] and source.child.name == 'A'
    assert rune_finalize_return(draft).child is other
    if other is not None:
        expected = ['B'] if replacement == 'external' else ['A']
        assert other.codes == expected and other.name == 'A'
        draft.child.codes.append('new')
        assert list(draft.child.codes) == [*expected, 'new']
        assert other.codes == expected


def test_saved_list_does_not_follow_whole_field_replacement():
    source = CodeList(codes=['original'])
    draft = rune_cow(source)
    saved = draft.codes
    draft.codes = ['new']
    saved.append('old only')
    assert list(saved) == ['original', 'old only']
    assert rune_finalize_return(draft).codes == ['new']
    assert source.codes == ['original']


@pytest.mark.parametrize('detached', [False, True])
def test_saved_item_does_not_follow_index_replacement(detached):
    source = CodeBook(refs=[KeyedCodes(codes=['A'])])
    draft = rune_cow(source)
    if detached:
        draft.refs.append(KeyedCodes())
    saved = draft.refs[0].codes
    other = KeyedCodes(codes=['B'])
    draft.refs[0] = other
    saved.append('X')
    assert list(saved) == ['A', 'X']
    assert source.refs[0].codes == ['A']
    assert other.codes == ['B']
    assert rune_finalize_return(draft).refs[0] is other


@pytest.mark.parametrize('replace', [True, False])
def test_existing_detached_target_is_not_borrowed_again(replace):
    child = KeyedCodes()
    source = CodeBook(child=child, refs=[Reference(child, 'p1')])
    draft = rune_cow(source)
    if replace:
        draft.refs = [draft.child, Reference(draft.child)]
    else:
        draft.refs.append(draft.child)
    draft.refs[0].name = 'changed'
    result = rune_finalize_return(draft)
    assert result.refs[0] is result.refs[1] is result.child
    assert result.get_object_by_key('p1', KeyType.EXTERNAL) is result.child
    assert result.child.name == 'changed'
    assert source.refs[0] is child and child.name == 'A'


@pytest.mark.parametrize('mode', ['assign', 'append', 'extend', 'slice', 'iterator', 'index', 'transfer'])
@pytest.mark.parametrize('nested', [False, True], ids=['field', 'nested-list'])
def test_incoming_reference_only_detaches_on_first_write(mode, nested):
    """A reference to another graph must not grant write access to its child (#102)."""
    source = CodeBook(child=KeyedCodes(codes=['EUR']))
    ref = Reference(source.child, 'p1')
    draft = rune_cow(CodeBook())
    if mode == 'assign':
        draft.refs = [ref]
    elif mode == 'append':
        draft.refs.append(ref)
    elif mode == 'extend':
        draft.refs.extend([ref])
    elif mode == 'slice':
        draft.refs[:] = [ref]
    elif mode == 'iterator':
        draft.refs[:] = iter([ref])
    elif mode == 'index':
        draft.refs.append(KeyedCodes())
        draft.refs[0] = ref
    else:
        draft.refs = CodeBook(refs=[ref]).refs

    saved = draft.refs[0]
    assert rune_unwrap_proxy(saved) is source.child
    if nested:
        saved.codes[0] = 'USD'
    else:
        saved.name = 'B'
    assert source.child.name == 'A' and source.child.codes == ['EUR']
    assert source.child.get_rune_parent() is source
    assert source.get_object_by_key('p1', KeyType.EXTERNAL) is source.child

    result = rune_finalize_return(draft)
    target = result.refs[0]
    assert target is rune_unwrap_proxy(saved) and target is not source.child
    assert target.name == ('A' if nested else 'B')
    assert target.codes == (['USD'] if nested else ['EUR'])
    assert target.codes[0].get_rune_parent() is target
    assert target.get_rune_parent() is None
    assert target.get_object_by_key('p1', KeyType.EXTERNAL) is target
    with pytest.raises(KeyError):
        result.get_object_by_key('p1', KeyType.EXTERNAL)
    assert result.model_dump(mode='json')['refs'] == [{'@ref:external': 'p1'}]


def test_incoming_reference_aliases_share_a_single_detached_copy():
    target = KeyedCodes(codes=['EUR'])
    draft = rune_cow(CodeBook())
    draft.refs = [Reference(target, 'p1'), Reference(target)]
    saved = draft.refs[1]
    draft.refs[0].name = 'B'
    detached = rune_unwrap_proxy(saved)
    draft.refs.append(Reference(saved))
    draft.refs[2].codes.append('GBP')
    result = rune_finalize_return(draft)
    assert result.refs[0] is result.refs[1] is result.refs[2] is detached
    assert detached.name == 'B' and detached.codes == ['EUR', 'GBP']
    assert target.name == 'A' and target.codes == ['EUR']
    assert result.model_dump(mode='json')['refs'] == [{'@ref:external': 'p1'}] * 3


def test_incoming_reference_to_detached_descendant_stays_canonical():
    class Shelf(CodeBook):
        nested: Annotated[CodeBook, CodeBook.validator(), CodeBook.serializer()]

    source = Shelf(nested=CodeBook(child=KeyedCodes()))
    ref = Reference(source.nested.child, 'p1')
    draft = rune_cow(source)
    draft.refs = [ref]
    draft.refs[0].name = 'B'
    result = rune_finalize_return(draft)
    assert result.refs[0] is result.nested.child is result.get_object_by_key('p1', KeyType.EXTERNAL)
    assert result.nested.child.get_rune_parent() is result.nested
    assert result.nested.child.name == 'B' and source.nested.child.name == 'A'


@pytest.mark.parametrize('mode', ['assign', 'append', 'extend', 'slice', 'reassign', 'reuse'])
@pytest.mark.parametrize('index', [0, 1])
def test_incoming_target_detaches_once_for_all_occurrences(mode, index):
    source = CodeBook()
    child = KeyedCodes(codes=['A'])
    draft = rune_cow(source)
    incoming = [child, Reference(child, 'p1')]
    if mode in ('reassign', 'reuse'):
        draft.refs = incoming
    if mode in ('assign', 'reassign'):
        draft.refs = incoming
    elif mode == 'reuse':
        draft.refs = []
        draft.refs.extend(incoming)
    elif mode == 'append':
        for value in incoming:
            draft.refs.append(value)
    elif mode == 'extend':
        draft.refs.extend(incoming)
    else:
        draft.refs[:] = incoming
    saved = draft.refs
    sibling = saved[1 - index]
    assert rune_unwrap_proxy(saved[index]) is child
    draft.refs[index].name = 'B'
    assert sibling.name == 'B'
    sibling.codes.append('C')
    result = rune_finalize_return(draft)
    assert source.refs == []
    assert child.name == 'A' and child.codes == ['A']
    assert result.refs[0] is result.refs[1] is rune_unwrap_proxy(sibling)
    assert result.refs[0].name == 'B' and result.refs[0].codes == ['A', 'C']
    assert result.refs[0].get_rune_parent() is result
    assert result.get_object_by_key('p1', KeyType.EXTERNAL) is result.refs[0]
    assert result.resolve_ref_key('refs', 0) is None
    assert result.resolve_ref_key('refs', 1) == 'p1'
    assert result.model_dump(mode='json')['refs'][1] == {'@ref:external': 'p1'}


@pytest.mark.parametrize('access', ['retained', 'fresh', 'resolver', 'bulk'])
def test_cow_list_converts_only_incoming_items(access):
    source = CodeList()
    draft = rune_cow(source)
    saved = rune_resolve_attr(draft, 'codes')
    with (patch.object(StrWithMeta, '_init_meta', autospec=True,
                       side_effect=StrWithMeta._init_meta) as conversions,
          patch.object(_MetadataList, '__deepcopy__', autospec=True,
                       side_effect=_MetadataList.__deepcopy__) as copies,
          patch.object(CodeList, '_prepare_list', autospec=True,
                       side_effect=CodeList._prepare_list) as replacements):
        if access == 'bulk':
            rune_add_to_list(saved, ['X'] * 100)
        else:
            for _ in range(100):
                if access == 'retained':
                    saved.append('X')
                elif access == 'resolver':
                    rune_add_to_list(rune_resolve_attr(draft, 'codes'), 'X')
                else:
                    draft.codes.append('X')
        assert conversions.call_count == 100
        assert copies.call_count == 1
        replacements.assert_not_called()
    result = rune_finalize_return(draft)
    assert rune_unwrap_proxy(draft.codes) is result.codes
    assert rune_unwrap_proxy(saved) is result.codes
    assert result.codes == ['X'] * 100
    assert result.model_fields_set == {'codes'}
    assert all(isinstance(v, StrWithMeta) and v.get_rune_parent() is result for v in result.codes)
    assert source.codes == [] and source.model_fields_set == set()


def test_cow_list_changes_propagate_to_ancestors():
    class Parent(BaseDataClass):
        child: Annotated[CodeList, CodeList.validator(), CodeList.serializer()] = Field(
            default_factory=CodeList)

    source = Parent()
    draft = rune_cow(source)
    saved = draft.child.codes
    saved.append('one')
    draft.child.codes += ['two']
    saved.insert(0, 'zero')
    saved[1:] = ['ONE', 'TWO']
    result = rune_finalize_return(draft)
    assert result.child.codes == ['zero', 'ONE', 'TWO']
    assert all(v.get_rune_parent() is result.child for v in result.child.codes)
    assert result.child.get_rune_parent() is result
    assert result.model_fields_set == {'child'}
    assert result.child.model_fields_set == {'codes'}
    assert source.child.codes == [] and source.model_fields_set == set()

    other = CodeList()
    draft.child = other
    draft.child.codes.append('borrowed')
    assert other.codes == []
    assert rune_finalize_return(draft).child.codes == ['borrowed']


class Currency(EnumWithMetaMixin, Enum):
    """Enum with metadata nested inside a complex model."""

    USD = 'USD'


class Leaf(BaseDataClass):
    """Complex value containing basic-type and enum metadata."""

    value: int
    date: Annotated[DateWithMeta, DateWithMeta.validator(('@scheme',))]
    currency: Annotated[Currency, Currency.validator(('@scheme',))]


class Branch(BaseDataClass):
    """Intermediate complex value with metadata on its child."""

    leaf: Annotated[Leaf, Leaf.validator(('@key',))]


class DetailedValue(BaseDataClass):
    """Subtype that must survive proxy unwrapping."""

    value: int
    detail: str


class ModelRoot(BaseDataClass):
    """Root accepting a model instance with additional subtype fields."""

    item: Annotated[BaseDataClass, BaseDataClass.validator()]


class Root(BaseDataClass):
    """Root with a metadata-annotated complex field."""

    branch: Annotated[Branch, Branch.validator(('@key',))]


class ListedRoot(BaseDataClass):
    """Root with a metadata validator around the entire list."""

    branches: Annotated[list[Branch], Branch.validator(('@key',))]


ModelLoader = Callable[[type[BaseDataClass], dict[str, Any]], BaseDataClass]


@pytest.fixture(params=[
    pytest.param(lambda cls, data: cls(**data), id='constructor'),
    pytest.param(lambda cls, data: cls.model_validate(data), id='model_validate'),
    pytest.param(lambda cls, data: ObjectBuilder(cls, **data).to_model(),
                 id='object_builder'),
])
def load_model(request: pytest.FixtureRequest) -> ModelLoader:
    """Load values through the public APIs used by generated functions."""
    return request.param


def _branch_data() -> dict[str, Any]:
    return {
        '@key': 'branch-1',
        'leaf': {
            '@key': 'leaf-1',
            'value': 1,
            'date': {'@data': '2024-01-15', '@scheme': 'date-scheme'},
            'currency': {'@data': 'USD', '@scheme': 'currency-scheme'},
        },
    }


@pytest.mark.parametrize('wrapped', [False, True], ids=['dict', 'cow_dict'])
def test_nested_metadata_survives_repeated_validation(
    load_model: ModelLoader, wrapped: bool,
) -> None:
    """Every nested validator must preserve its input dictionary."""
    data = _branch_data()
    original = deepcopy(data)
    value = rune_cow(data) if wrapped else data

    for _ in range(2):
        result = load_model(Root, {'branch': value})
        assert result.branch.get_meta('key') == 'branch-1'
        assert result.branch.leaf.get_meta('key') == 'leaf-1'
        assert result.branch.leaf.date == date(2024, 1, 15)
        assert result.branch.leaf.date.get_meta('scheme') == 'date-scheme'
        assert result.branch.leaf.currency == Currency.USD
        assert result.branch.leaf.currency.get_meta('scheme') == 'currency-scheme'
        assert data == original
        assert rune_unwrap(value) == original


def test_cow_dictionary_uses_current_shadow(load_model: ModelLoader) -> None:
    """Use changes made through the proxy without consuming either payload."""
    data = _branch_data()
    original = deepcopy(data)
    proxy = rune_cow(data)
    proxy['leaf']['value'] = 2
    shadow = deepcopy(rune_unwrap(proxy))

    result = load_model(Root, {'branch': proxy})

    assert result.branch.leaf.value == 2
    assert data == original
    assert rune_unwrap(proxy) == shadow


@pytest.mark.parametrize('wrapped', [False, True], ids=['list', 'cow_list'])
def test_list_preserves_nested_metadata(
    load_model: ModelLoader, wrapped: bool,
) -> None:
    """List traversal must apply non-destructive extraction at every level."""
    data = [_branch_data()]
    original = deepcopy(data)
    value = rune_cow(data) if wrapped else data

    for _ in range(2):
        result = load_model(ListedRoot, {'branches': value})
        assert result.branches[0].leaf.value == 1
        assert result.branches[0].get_meta('key') == 'branch-1'
        assert result.branches[0].leaf.get_meta('key') == 'leaf-1'
        assert data == original
        assert rune_unwrap(value) == original


@pytest.mark.parametrize('changed', [False, True], ids=['original', 'shadow'])
def test_cow_model_retains_subtype_and_identity(
    load_model: ModelLoader, changed: bool,
) -> None:
    """Unwrap model proxies without copying or rebuilding their targets."""
    original = DetailedValue(value=1, detail='subtype value')
    proxy = rune_cow(original)
    if changed:
        proxy.value = 2
    current = rune_unwrap(proxy)

    result = load_model(ModelRoot, {'item': proxy})

    assert result.item is current
    assert isinstance(result.item, DetailedValue)
    assert result.item.detail == 'subtype value'
    assert result.item.value == (2 if changed else 1)
    assert original.value == 1


def test_cow_dictionary_does_not_require_deepcopy() -> None:
    """Metadata extraction must accept data that cannot be deep-copied."""
    class NoDeepCopyDict(dict):
        """Dictionary that rejects an unnecessary deep copy."""

        def __deepcopy__(self, memo: dict[int, Any]) -> Any:
            raise AssertionError('Deserialization must not deep-copy this input')

    data = NoDeepCopyDict(_branch_data())

    result = Root(branch=rune_cow(data))

    assert result.branch.leaf.value == 1
    assert data == _branch_data()


@pytest.mark.parametrize('wrapped', [False, True], ids=['dict', 'cow_dict'])
def test_validation_failure_preserves_metadata(
    load_model: ModelLoader, wrapped: bool,
) -> None:
    """Validation errors must also leave nested input metadata intact."""
    data = _branch_data()
    data['leaf']['value'] = 'invalid'
    original = deepcopy(data)
    value = rune_cow(data) if wrapped else data

    with pytest.raises(ValidationError):
        load_model(Root, {'branch': value})

    assert data == original
    assert rune_unwrap(value) == original


@pytest.mark.parametrize('field', ['date', 'currency'])
def test_missing_data_key_still_raises(field: str) -> None:
    """Missing @data must retain its existing error without consuming input."""
    data = _branch_data()
    data['leaf'][field].pop('@data')
    original = deepcopy(data)

    with pytest.raises(KeyError, match='@data'):
        Root(branch=data)

    assert data == original


def test_basic_type_and_enum_accept_cow_dictionaries() -> None:
    """Basic and enum dictionary proxies must use the same extraction rules."""
    date_data = {'@data': '2024-01-15', '@scheme': 'date-scheme'}
    currency_data = {'@data': 'USD', '@scheme': 'currency-scheme'}
    original_date = dict(date_data)
    original_currency = dict(currency_data)

    result = Leaf(value=1, date=rune_cow(date_data),
                  currency=rune_cow(currency_data))

    assert result.date == date(2024, 1, 15)
    assert result.date.get_meta('scheme') == 'date-scheme'
    assert result.currency == Currency.USD
    assert result.currency.get_meta('scheme') == 'currency-scheme'
    assert date_data == original_date
    assert currency_data == original_currency


@replaceable
@validate_call
def _construct_root(branch: Branch) -> Root:
    """Reproduce a generated Rune function constructing a complex result."""
    branch = rune_cow(branch)
    return Root(branch=branch)


def test_generated_constructor_accepts_cow_parameter() -> None:
    """A generated-style function must accept its COW-wrapped parameter."""
    branch = Branch.model_validate(_branch_data())

    result = _construct_root(branch)

    assert isinstance(result, Root)
    assert result.branch.leaf.value == 1
