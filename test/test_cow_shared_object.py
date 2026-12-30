# Copyright (c) 2023-2026 CLOUDRISK Limited and FT Advisory LLC
# SPDX-License-Identifier: Apache-2.0

"""Copy-on-write isolation for repeated inline models (#110)."""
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
