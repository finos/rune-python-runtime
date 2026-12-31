# Copyright (c) 2023-2026 CLOUDRISK Limited and FT Advisory LLC
# SPDX-License-Identifier: Apache-2.0

"""Rune `distinct` compares values and their metadata, as in Java (#107)."""

import time
from datetime import date
from decimal import Decimal
from enum import Enum
from typing import Annotated

import pytest
from pydantic import Field

from rune.runtime.base_data_class import BaseDataClass
from rune.runtime.cow import _rune_cow
from rune.runtime.metadata import (
    DateWithMeta,
    IntWithMeta,
    KeyType,
    NumberWithMeta,
    Reference,
    StrWithMeta,
    _BaseReference,
    _EnumWithMetaMixin,
    _EnumWrapper,
)
from rune.runtime.object_builder import ObjectBuilder
from rune.runtime.reference_list import _ReferenceList
from rune.runtime.utils import _rune_distinct, _rune_get_only_element

A, B = 'http://example.com/a', 'http://example.com/b'


class Size(_EnumWithMetaMixin, Enum):
    SMALL = 'SMALL'
    LARGE = 'LARGE'


class Unit(BaseDataClass):
    currency: Annotated[StrWithMeta, StrWithMeta._serializer(),
                        StrWithMeta._validator(('@scheme', '@key:external'))] | None = None
    amount: Decimal | None = None
    tags: list[str] | None = None


class Price(BaseDataClass):
    _ALLOWED_METADATA = {'@key', '@key:external'}
    unit: Annotated[Unit, Unit._serializer(), Unit._validator()] | None = None


class SubPrice(Price):
    pass


class Book(BaseDataClass):
    prices: list[Annotated[Price, Price._serializer(), Price._validator()]] | None = None
    main: Annotated[Price | _BaseReference, Price._serializer(),
                    Price._validator(('@ref', '@ref:external'))] | None = None
    others: list[Annotated[Price | _BaseReference, Price._serializer(),
                           Price._validator(('@ref', '@ref:external'))]] | None = None
    _KEY_REF_CONSTRAINTS = {'main': {'@ref', '@ref:external'}, 'others': {'@ref', '@ref:external'}}


class Node(BaseDataClass):
    _ALLOWED_METADATA = {'@key', '@key:external'}
    name: str = Field(...)
    target: Annotated[BaseDataClass | _BaseReference, BaseDataClass._validator(('@ref:external',))] | None = None
    _KEY_REF_CONSTRAINTS = {'target': {'@ref:external'}}


def enum(value, **metadata):
    result = _EnumWrapper(value)
    result.set_meta(check_allowed=False, **metadata)
    return result


PAIRS = [
    (lambda **m: StrWithMeta('USD', **m)),
    (lambda **m: IntWithMeta(1, **m)),
    (lambda **m: NumberWithMeta('1.5', **m)),
    (lambda **m: DateWithMeta(date(2026, 1, 1), **m)),
    (lambda **m: enum(Size.SMALL, **m)),
    (lambda **m: Unit(currency=StrWithMeta('USD', **m))),
    (lambda **m: Price(unit=Unit(currency=StrWithMeta('USD', **m)))),
    (lambda **m: Book(prices=[Price(unit=Unit(currency=StrWithMeta('USD', **m)))])),
]


@pytest.mark.parametrize('make', PAIRS)
@pytest.mark.parametrize(('first', 'second', 'count'), [
    ({}, {}, 1),
    ({'scheme': A}, {'scheme': A}, 1),
    ({'scheme': A}, {'scheme': B}, 2),
    ({'scheme': A}, {}, 2),
    ({}, {'scheme': A}, 2),
    ({'key_external': 'k1'}, {'key_external': 'k2'}, 2),
    ({'scheme': None}, {}, 1),
])
def test_metadata_is_compared_at_every_level(make, first, second, count):
    items = [make(**first), make(**second)]
    assert items[0] == items[1], 'Rune `=` still ignores metadata'
    for values in (items, _rune_cow(items), [_rune_cow(item) for item in items]):
        assert len(_rune_distinct(values)) == count


def test_only_element_after_distinct():
    assert _rune_get_only_element(_rune_distinct([StrWithMeta('USD', scheme=A), StrWithMeta('USD', scheme=B)])) is None
    assert _rune_get_only_element(_rune_distinct([StrWithMeta('USD', scheme=A)] * 2)) == 'USD'


def test_external_keys_on_objects():
    prices = [Price(), Price()]
    assert len(_rune_distinct(prices)) == 1
    prices[0].set_external_key('p1')
    assert len(_rune_distinct(prices)) == 2


@pytest.mark.parametrize(('values', 'expected'), [
    (None, []),
    ([], []),
    ([None, None], []),
    ('a', ['a']),
    (('c', 'a', None, 'b', 'a'), ['c', 'a', 'b']),
    ([0, False, ''], [0, '']),
    ([Size.LARGE, Size.SMALL, Size.LARGE], [Size.LARGE, Size.SMALL]),
])
def test_plain_values_keep_the_first_item_in_order(values, expected):
    assert _rune_distinct(values) == expected
    assert _rune_distinct(_rune_cow(values)) == expected


def test_numbers_are_compared_by_value():
    result = _rune_distinct([Decimal('1.0'), Decimal(2), Decimal('1.00')])
    assert [str(item) for item in result] == ['1.0', '2']
    assert len(_rune_distinct([Unit(amount=Decimal('1.0')), Unit(amount=Decimal('1.00'))])) == 1


def test_objects():
    first, second = Unit(tags=['a', 'b']), Unit(tags=['b', 'a'])
    result = _rune_distinct([first, second, Unit(tags=['a', 'b'])])
    assert len(result) == 2
    assert result[0] is first
    assert result[1] is second
    assert len(_rune_distinct([Unit(tags=[]), Unit(tags=None), Unit()])) == 1
    assert len(_rune_distinct([Price(), SubPrice()])) == 2


def test_items_with_different_parents_are_equal():
    owners = [Book(prices=[Price()]), Book(prices=[Price()])]
    assert len(_rune_distinct([owner.prices[0] for owner in owners])) == 1


def test_cow_items_are_returned_as_proxies_with_their_current_value():
    source = [Unit(tags=['a']), Unit(tags=['b'])]
    draft = _rune_cow(source)
    draft[1].tags = ['a']
    result = _rune_distinct(draft)
    assert len(result) == 1
    result[0].tags = ['c']
    assert source[0].tags == ['a']


def test_drafts_are_compared_by_content():
    assert len(_rune_distinct([ObjectBuilder(Unit, amount=1), ObjectBuilder(Unit, amount=1),
                               ObjectBuilder(Unit, amount=2)])) == 2


def book_with_references(*keys):
    prices = [Price(), Price()]
    for price, key in zip(prices, ('p1', 'p2')):
        price.set_external_key(key)
    book = Book(prices=prices)
    book.others = [Reference(prices[('p1', 'p2').index(key)], key, KeyType.EXTERNAL) for key in keys]
    return book


def test_reference_list_keeps_its_occurrences():
    book = book_with_references('p1', 'p2', 'p1')
    for values in (book.others, _rune_cow(book.others)):
        result = _rune_distinct(values)
        assert isinstance(result, _ReferenceList)
        assert [result._reference_at(index)[0] for index in range(len(result))] == ['p1', 'p2']
    assert len(book.others) == 3


def test_a_reference_differs_from_the_same_inline_value():
    def referring():
        book = Book.rune_deserialize({'prices': [{'@key:external': 'p1'}], 'main': {'@ref:external': 'p1'}})
        assert book.main is book.prices[0]
        book.prices = None
        return book

    inline = Book.rune_deserialize({'main': {'@key:external': 'p1'}})
    assert len(_rune_distinct([referring(), referring()])) == 1
    assert len(_rune_distinct([referring(), inline])) == 2


def test_unresolved_references_are_compared_by_key():
    books = [Book.model_validate({'main': {'@ref:external': key}}) for key in ('x', 'x', 'y')]
    assert len(_rune_distinct(books)) == 2


def test_cyclic_references():
    def cyclic(name):
        node = Node.model_validate({'name': name, 'target': {'@ref:external': 'self'}})
        node.set_external_key('self')
        node.resolve_references()
        assert node.target is node
        return node

    assert len(_rune_distinct([cyclic('a'), cyclic('a'), cyclic('b')])) == 2


def test_time_grows_with_the_length_of_the_list():
    names = [StrWithMeta(str(i), scheme=A) for i in range(50000)]
    start = time.perf_counter()
    assert len(_rune_distinct(names + names)) == 50000
    assert time.perf_counter() - start < 5
