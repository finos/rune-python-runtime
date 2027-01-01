# Copyright (c) 2023-2026 CLOUDRISK Limited and FT Advisory LLC
# SPDX-License-Identifier: Apache-2.0

"""Copy-on-write isolation for repeated inline models (#110)."""
import gc
import weakref
from typing import Annotated

import pytest
from pydantic import Field, PrivateAttr

from rune.runtime.base_data_class import BaseDataClass
from rune.runtime.cow import _rune_cow, _rune_unwrap
from rune.runtime.metadata import KeyType, Reference, _BaseReference


class Items(BaseDataClass):
    _ALLOWED_METADATA = PrivateAttr(default={'@key', '@key:external'})
    name: str = 'a'
    items: list[int] = Field(default_factory=list)


_KEYS = ('@key', '@key:external')
_TAGS = (*_KEYS, '@ref', '@ref:external')
_Inline = Annotated[Items | None, Items._serializer(), Items._validator(_KEYS)]


class Package(BaseDataClass):
    main: _Inline = None
    same: _Inline = None
    others: Annotated[list[Items], Items._serializer(), Items._validator(_KEYS)] = Field(default_factory=list)
    ref: Annotated[Items | _BaseReference | None, Items._serializer(), Items._validator(_TAGS)] = None
    links: Annotated[list[Items | _BaseReference], Items._serializer(),
                     Items._validator(_TAGS)] = Field(default_factory=list)
    _KEY_REF_CONSTRAINTS = PrivateAttr(default={'ref': set(_TAGS), 'links': set(_TAGS)})


class Pair(BaseDataClass):
    left: Annotated[Package, Package._validator()]
    right: Annotated[Package, Package._validator()]


class Deal(Package):
    _ALLOWED_METADATA = PrivateAttr(default={'@key', '@key:external'})


class Portfolio(BaseDataClass):
    deals: list[Deal] = Field(default_factory=list)
    ref: Annotated[Deal | _BaseReference | None, Deal._serializer(), Deal._validator(_TAGS)] = None
    links: Annotated[list[Deal | _BaseReference], Deal._serializer(),
                     Deal._validator(_TAGS)] = Field(default_factory=list)
    _KEY_REF_CONSTRAINTS = PrivateAttr(default={'ref': set(_TAGS), 'links': set(_TAGS)})


@pytest.mark.parametrize('append', [False, True], ids=['field', 'nested-list'])
def test_only_the_edited_occurrence_changes(append):
    shared = Items(items=[1])
    source = Package(main=shared, same=shared, others=[shared])
    draft = _rune_cow(source)
    saved = draft.same
    assert _rune_unwrap(draft) is source

    if append:
        draft.main.items.append(9)
    else:
        draft.main.name = 'new'

    result = _rune_unwrap(draft)
    assert (result.main.name, result.main.items) == (('a', [1, 9]) if append else ('new', [1]))
    assert _rune_unwrap(saved) is result.same
    assert len({id(result.main), id(result.same), id(result.others[0])}) == 3
    assert all(item._get_rune_parent() is result for item in (result.main, result.same, result.others[0]))
    assert source.main is source.same is source.others[0] is shared
    for item in (shared, result.same, result.others[0]):
        assert (item.name, item.items) == ('a', [1])


@pytest.mark.parametrize('side', ['left', 'right'])
@pytest.mark.parametrize('separate', [False, True], ids=['common-root', 'separate-drafts'])
def test_shared_child_across_parents(side, separate):
    shared = Items(items=[1])
    left, right = Package(), Package()
    left.main = shared
    right.main = shared
    if separate:
        first, second = _rune_cow(left), _rune_cow(right)
    else:
        draft = _rune_cow(Pair(left=left, right=right))
        first, second = draft.left, draft.right

    edited, untouched = (first, second) if side == 'left' else (second, first)
    edited.main.items.append(9)
    result = _rune_unwrap(edited)
    assert result.main.items == [1, 9]
    assert result.main._get_rune_parent() is result
    other = _rune_unwrap(untouched)
    assert other.main.items == shared.items == [1]
    if not separate:
        assert other.main._get_rune_parent() is other
    assert left.main is right.main is shared
    assert shared._get_rune_parent() is right


def test_repeated_subtree_isolates_its_nested_fields_and_parent_links():
    items = Items(items=[1])
    shared = Package(main=items, same=items)
    draft = _rune_cow(Pair(left=shared, right=shared))
    draft.right.main.items.append(9)
    result = _rune_unwrap(draft)
    assert result.right.main.items == [1, 9]
    assert result.left.main.items == result.left.same.items == result.right.same.items == items.items == [1]
    for package in (result.left, result.right):
        assert package._get_rune_parent() is result
        assert package.main._get_rune_parent() is package.same._get_rune_parent() is package


def test_repeated_inline_entries_keep_reference_list_bindings():
    target = Items(items=[1])
    shared = Items(items=[2])
    source = Package(main=target, links=[shared, Reference(target, 'k'), shared])
    draft = _rune_cow(source)
    draft.links[2].items.append(9)
    result = _rune_unwrap(draft)
    assert result.links[0].items == shared.items == [2]
    assert result.links[2].items == [2, 9]
    assert result.links[1] is result.main is result.get_object_by_key('k', KeyType.EXTERNAL)
    assert result.resolve_ref_key('links', 1) == 'k'
    assert result.resolve_ref_key('links', 2) is None


@pytest.mark.parametrize('prior_write', [False, True])
def test_edit_through_plain_list_keeps_the_detached_parent(prior_write):
    shared = Items(items=[1])
    source = Package(main=shared, others=[shared, shared])
    draft = _rune_cow(source)
    if prior_write:
        draft.same = Items()
    draft.others[1].items.append(9)
    result = _rune_unwrap(draft)
    assert result.main.items == result.others[0].items == shared.items == [1]
    assert result.others[1].items == [1, 9]
    assert all(item._get_rune_parent() is result for item in result.others)


def test_parents_given_the_same_list_get_independent_entries():
    source = Pair(left=Package(), right=Package())
    shared = [Items(items=[1])]
    source.left.others = shared
    source.right.others = shared
    draft = _rune_cow(source)
    draft.right.others[0].name = 'new'
    result = _rune_unwrap(draft)
    assert result.left.others[0].name == shared[0].name == 'a'
    assert result.right.others[0].name == 'new'
    assert result.left.others[0]._get_rune_parent() is result.left
    assert result.right.others[0]._get_rune_parent() is result.right


@pytest.mark.parametrize('mode', ['append', 'iterator'])
def test_incoming_model_still_detaches_on_edit(mode):
    draft = _rune_cow(Package())
    incoming = Items(items=[1])
    draft.main = incoming
    if mode == 'append':
        draft.others.append(incoming)
    else:
        draft.others[:] = iter([incoming])
    draft.main.name = 'changed'
    draft.others[0].items.append(9)
    result = _rune_unwrap(draft)
    assert result.main.name == 'changed' and result.main.items == [1]
    assert result.others[0].name == 'a' and result.others[0].items == [1, 9]
    assert result.others[0]._get_rune_parent() is result
    assert (incoming.name, incoming.items) == ('a', [1])


@pytest.mark.parametrize('prior_write', [False, True])
@pytest.mark.parametrize('append', [False, True], ids=['field', 'nested-list'])
def test_reference_follows_the_edited_target(append, prior_write):
    source = Package.rune_deserialize({
        'main': {'@key': 'k', 'items': [1]}, 'ref': {'@ref': 'k'},
    }, validate_model=False)
    draft = _rune_cow(source)
    if prior_write:
        draft.others = []
    if append:
        draft.main.items.append(9)
    else:
        draft.main.name = 'new'
    result = _rune_unwrap(draft)
    assert result.ref is result.main is result.get_object_by_key('k', KeyType.INTERNAL)
    assert (result.ref.name, result.ref.items) == (('a', [1, 9]) if append else ('new', [1]))
    assert (source.main.name, source.main.items) == ('a', [1])


@pytest.mark.parametrize('binding', ['key', 'ref', 'links'])
def test_shared_subtree_keeps_its_keys_and_reference_targets(binding):
    target = Items()
    ref = Reference(target, 'k')
    if binding == 'key':
        shared = Package(main=target)
    else:
        shared = Package(ref=ref) if binding == 'ref' else Package(links=[ref])
    draft = _rune_cow(Pair(left=shared, right=shared))
    draft.left.others = [Items()]
    result = _rune_unwrap(draft)
    assert result.left is result.right
    if binding == 'key':
        assert result.left.main is result.get_object_by_key('k', KeyType.EXTERNAL)


@pytest.mark.parametrize('field', ['scalar', 'append'])
def test_incoming_model_is_protected_across_list_item_lookups(field):
    incoming = Items()
    draft = _rune_cow(Portfolio(deals=[Deal()]))
    if field == 'scalar':
        draft.deals[0].main = incoming
        draft.deals[0].main.name = 'new'
    else:
        draft.deals[0].others.append(incoming)
        draft.deals[0].others[0].name = 'new'
    deal = _rune_unwrap(draft).deals[0]
    assert (deal.main if field == 'scalar' else deal.others[0]).name == 'new'
    assert incoming.name == 'a'


@pytest.mark.parametrize('mode', ['plain', 'inline', 'reference'])
def test_assignment_to_an_appended_item_survives_a_fresh_lookup(mode):
    incoming = Items()
    draft = _rune_cow(Portfolio())
    deals = draft.deals if mode == 'plain' else draft.links
    deals.append(Reference(Deal(), 'k') if mode == 'reference' else Deal())
    deals[0].main = incoming
    deals[0].main.name = 'new'
    assert _rune_unwrap(deals)[0].main.name == 'new'
    assert incoming.name == 'a'


def test_saved_item_and_negative_index_share_assignments():
    incoming = Items()
    draft = _rune_cow(Portfolio(deals=[Deal()]))
    saved = draft.deals[-1]
    draft.deals[0].main = incoming
    saved.main.name = 'new'
    assert _rune_unwrap(draft).deals[0].main.name == 'new'
    assert incoming.name == 'a'


@pytest.mark.parametrize('inline', [False, True], ids=['two-references', 'inline-and-reference'])
def test_saved_reference_aliases_share_assignment_state(inline):
    target = Deal()
    ref = Reference(target, 'k')
    source = Portfolio(links=[target if inline else ref, ref])
    draft = _rune_cow(source)
    first, second = draft.links[0], draft.links[1]
    incoming = Items()
    first.main = incoming
    second.main.name = 'new'
    result = _rune_unwrap(draft)
    assert result.links[0] is result.links[1]
    assert result.links[0].main.name == 'new'
    assert incoming.name == 'a' and target.main is None


def test_removing_one_reference_preserves_the_other_reference_assignments():
    ref = Reference(Deal(), 'k')
    draft = _rune_cow(Portfolio(links=[ref, ref]))
    incoming = Items()
    draft.links[0].main = incoming
    del draft.links[0]
    gc.collect()
    draft.links[0].main.name = 'new'
    assert _rune_unwrap(draft).links[0].main.name == 'new'
    assert incoming.name == 'a'


@pytest.mark.parametrize('index', [0, 1])
def test_reinserting_an_edited_item_creates_a_separate_inline_occurrence(index):
    draft = _rune_cow(Portfolio(deals=[Deal()]))
    draft.deals[0].main = Items()
    draft.deals.append(draft.deals[0])
    draft.deals[index].main.name = 'new'
    deals = _rune_unwrap(draft).deals
    assert (deals[index].main.name, deals[1 - index].main.name) == ('new', 'a')


@pytest.mark.parametrize('field', ['deals', 'links'])
def test_repeated_incoming_inline_items_detach_separately(field):
    incoming = Deal(main=Items())
    draft = _rune_cow(Portfolio())
    deals = getattr(draft, field)
    deals.extend([incoming, incoming])
    deals[1].main.name = 'new'
    first, second = _rune_unwrap(deals)
    assert first.main.name == incoming.main.name == 'a'
    assert second.main.name == 'new'
    assert second._get_rune_parent() is _rune_unwrap(draft)


def test_saved_borrowed_item_only_detaches_on_its_own_write():
    incoming = Items()
    draft = _rune_cow(Package())
    draft.others.append(incoming)
    saved = draft.others[0]
    draft.others.append(Items())
    assert _rune_unwrap(saved) is _rune_unwrap(draft).others[0] is incoming
    draft.others = []
    saved.name = 'new'
    assert incoming.name == 'a'
    assert _rune_unwrap(draft).others == []


@pytest.mark.parametrize('reference', [False, True], ids=['inline', 'reference'])
def test_removed_item_is_not_kept_alive_by_its_proxy(reference):
    draft = _rune_cow(Package())
    incoming = Items()
    original = weakref.ref(incoming)
    items = draft.links if reference else draft.others
    items.append(Reference(incoming, 'k') if reference else incoming)
    items[0].name = 'new'
    del items[0]
    del incoming
    gc.collect()
    assert original() is None
    assert _rune_unwrap(items) == []


def test_saved_item_survives_overlapping_slice_assignment():
    draft = _rune_cow(Package())
    draft.others.extend([Items(name='a'), Items(name='b')])
    saved = draft.others[1]
    draft.others[:1] = draft.others
    saved.name = 'new'
    assert [item.name for item in _rune_unwrap(draft).others] == ['a', 'b', 'new']


def test_reversing_a_single_model_keeps_the_original():
    source = Package(others=[Items()])
    draft = _rune_cow(source)
    draft.others.reverse()
    assert _rune_unwrap(draft) is source


@pytest.mark.parametrize('field', ['others', 'links'])
def test_edits_in_a_loop_follow_the_detached_list(field):
    source = Package(**{field: [Items(name='a'), Items(name='b')]})
    draft = _rune_cow(source)
    for item in getattr(draft, field):
        item.name = 'new'
    assert [item.name for item in getattr(_rune_unwrap(draft), field)] == ['new', 'new']
    assert [item.name for item in getattr(source, field)] == ['a', 'b']


@pytest.mark.parametrize('reference', [False, True], ids=['inline', 'reference'])
def test_shared_child_of_an_incoming_list_item(reference):
    shared = Items()
    incoming = Deal(main=shared, same=shared)
    draft = _rune_cow(Portfolio())
    draft.links.append(Reference(incoming, 'k') if reference else incoming)
    draft.links[0].main.name = 'new'
    result = _rune_unwrap(draft)
    deal = result.links[0]
    assert (deal.main.name, deal.same.name) == ('new', 'a')
    assert deal.main._get_rune_parent() is deal.same._get_rune_parent() is deal
    assert result.resolve_ref_key('links', 0) == ('k' if reference else None)
    assert incoming.main is incoming.same is shared and shared.name == 'a'


@pytest.mark.parametrize('field', ['ref', 'links'])
def test_unrelated_write_skips_inline_children_of_external_references(field):
    shared = Items()
    ref = Reference(Deal(main=shared, same=shared), 'k')
    source = Portfolio(ref=ref) if field == 'ref' else Portfolio(links=[ref])
    draft = _rune_cow(source)
    draft.links.append(Deal())
    result = _rune_unwrap(draft)
    target = result.ref if field == 'ref' else result.links[0]
    assert target.main is target.same
    assert target._get_rune_parent() is None
    assert result.resolve_ref_key(field, None if field == 'ref' else 0) == 'k'


def test_model_in_an_assigned_list_is_not_changed():
    incoming = Items()
    draft = _rune_cow(Package())
    draft.others = [incoming]
    draft.others[0].name = 'new'
    assert _rune_unwrap(draft).others[0].name == 'new'
    assert incoming.name == 'a'


def test_plain_slice_borrows_targets_from_reference_occurrences():
    incoming = Items()
    source = Package(links=[Reference(incoming, 'k')])
    draft = _rune_cow(Package())
    draft.others[:] = source.links
    draft.others[0].name = 'new'
    assert _rune_unwrap(draft).others[0].name == 'new'
    assert source.links[0] is incoming and incoming.name == 'a'


@pytest.mark.parametrize('operation', ['insert', 'replace', 'delete', 'reverse'])
def test_saved_appended_item_does_not_write_through_a_stale_index(operation):
    draft = _rune_cow(Package(others=[Items(name='first')]))
    incoming = Items()
    draft.others.append(incoming)
    saved = draft.others[1]
    if operation == 'insert':
        draft.others.insert(0, Items(name='other'))
        expected = ['other', 'first', 'new']
    elif operation == 'replace':
        draft.others[1] = Items(name='other')
        expected = ['first', 'other']
    elif operation == 'delete':
        del draft.others[1]
        expected = ['first']
    else:
        draft.others.reverse()
        expected = ['new', 'first']
    saved.name = 'new'
    assert [item.name for item in _rune_unwrap(draft).others] == expected
    assert saved.name == 'new' and incoming.name == 'a'


def test_saved_list_is_not_attached_after_replacement():
    draft = _rune_cow(Package(others=[Items()]))
    saved = draft.others
    draft.others = []
    saved.append(Items())
    saved[-1].name = 'new'
    result = _rune_unwrap(draft)
    assert result.others == []
    assert _rune_unwrap(saved)[-1]._get_rune_parent() is not result
