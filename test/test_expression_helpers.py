# Copyright (c) 2023-2026 CLOUDRISK Limited and FT Advisory LLC
# SPDX-License-Identifier: Apache-2.0

"""Rune expression behavior used by generated conditions and functions."""

from datetime import date
from decimal import Decimal
from types import SimpleNamespace

import pytest

from rune.runtime.cow import _rune_cow
from rune.runtime.utils import (
    _rune_all_elements,
    _rune_any_elements,
    _rune_check_cardinality,
    _rune_contains,
    _rune_count,
    _rune_disjoint,
    _rune_get_only_element,
    _rune_resolve_attr,
    _rune_resolve_attr_values,
    _rune_resolve_deep_attr,
)


@pytest.mark.parametrize(('left', 'right', 'contains', 'disjoint'), [
    (['A', 'B'], 'B', True, False),
    (['A', 'B'], ['B', 'C'], False, False),
    (['A', 'B'], ['B', 'A', 'B'], True, False),
    (['A', 'B'], ('C', 'D'), False, True),
    ('AB', 'A', False, True),
    (0, [0], True, False),
    ([], [], True, True),
    ([], 'A', False, True),
    (['A'], [], True, True),
])
def test_contains_and_disjoint(left, right, contains, disjoint):
    assert _rune_contains(left, right) is contains
    assert _rune_disjoint(left, right) is disjoint
    assert _rune_contains(_rune_cow(left), _rune_cow(right)) is contains
    assert _rune_disjoint(_rune_cow(left), _rune_cow(right)) is disjoint


@pytest.mark.parametrize(('value', 'count', 'only'), [
    (None, 0, None),
    ([], 0, None),
    (7, 1, None),
    ([0], 1, 0),
    ((7,), 1, 7),
    ([1, 2], 2, None),
])
def test_count_cardinality_and_singleton_extraction(value, count, only):
    for items in (value, _rune_cow(value)):
        assert _rune_count(items) == count
        assert _rune_check_cardinality(items, 1) is (count >= 1)
        assert _rune_check_cardinality(items, 0, 1) is (count <= 1)
        assert _rune_get_only_element(items) == only


@pytest.mark.parametrize(('name', 'stored'), [
    ('class', 'rune_attr_class'),
    ('match', 'rune_attr_match'),
    ('_private', 'rune_attr__private'),
    ('ordinary', 'ordinary'),
])
def test_resolvers_use_rune_field_names(name, stored):
    obj = SimpleNamespace(**{stored: 0})
    assert _rune_resolve_attr(obj, name) == 0
    assert _rune_resolve_attr_values([obj, None, {stored: 1}], name) == [0, 1]
    assert _rune_resolve_deep_attr(obj, name) == 0


@pytest.mark.parametrize('items', [None, [], [None, {}, {'value': None}]])
def test_absent_projection(items):
    assert _rune_resolve_attr_values(items, 'value') == []
    assert _rune_resolve_attr(items, 'value') is None


def test_projection_preserves_grouping_while_list_navigation_flattens():
    rows = [{'v': [0, None, 1]}, {'v': []}, {'v': None}, {'v': [2]}]
    assert _rune_resolve_attr_values(iter(rows), 'v') == [[0, None, 1], [], [2]]
    assert _rune_resolve_attr(rows, 'v') == [0, 1, 2]


def test_projection_reads_each_value_once_and_retains_falsey_values():
    reads = []

    class Row:
        def __init__(self, value):
            self.value = value

        def _rune_get_attr(self, name):
            reads.append((self.value, name))
            return self.value

    values = [None, False, 0, '', 'last']
    result = _rune_resolve_attr_values((Row(value) for value in values), 'value')
    assert reads == [(value, 'value') for value in values]
    assert result == [False, 0, '', 'last']
    assert result[0] is False


@pytest.mark.parametrize('choice', [None, SimpleNamespace(
    _CHOICE_ALIAS_MAP={'value': [('first', _rune_resolve_attr), ('second', _rune_resolve_attr)]},
    first=None, second=None,
)])
def test_deep_resolution_with_no_selected_option(choice):
    assert _rune_resolve_deep_attr(choice, 'value') is None


@pytest.mark.parametrize(('operator', 'expected'), [
    ('<>', True), ('<', False), ('<=', False), ('>', False), ('>=', False),
])
def test_null_comparison_in_generated_predicates(operator, expected):
    assert _rune_all_elements(None, operator, 1) is expected


ABSENT_OPERANDS = [(5, None), (None, 5), (None, None), (5, []), ([], 5), ([], []), (None, []), ([], None)]


@pytest.mark.parametrize('compare', [_rune_all_elements, _rune_any_elements])
@pytest.mark.parametrize('operator', ['>', '>=', '<', '<='])
@pytest.mark.parametrize(('left', 'right'), ABSENT_OPERANDS)
def test_ordering_with_an_absent_operand_is_false(compare, operator, left, right):
    assert compare(left, operator, right) is False
    assert compare(_rune_cow(left), operator, _rune_cow(right)) is False


@pytest.mark.parametrize('value', [Decimal('1.5'), 'a', date(2026, 1, 1)])
@pytest.mark.parametrize('operator', ['>', '>=', '<', '<='])
def test_ordering_with_none_is_false_for_other_comparable_types(operator, value):
    assert _rune_all_elements(value, operator, None) is False
    assert _rune_all_elements(None, operator, value) is False


@pytest.mark.parametrize(('left', 'operator', 'right', 'expected'), [
    ([1, 2], '<', [2, 3], True),
    ([1, 3], '<', [2, 3], False),
    ([1, None], '<', [2, 3], False),
    ([1, 2], '<', [2], False),
    ([], '=', [], True),
])
def test_all_elements_with_present_operands_and_empty_equality(left, operator, right, expected):
    assert _rune_all_elements(left, operator, right) is expected


@pytest.mark.parametrize(('left', 'right'), ABSENT_OPERANDS)
def test_disjoint_with_an_absent_operand_is_true(left, right):
    assert _rune_disjoint(left, right) is True
    assert _rune_disjoint(_rune_cow(left), _rune_cow(right)) is True


def test_disjoint_ignores_none_items_but_not_falsey_ones():
    assert _rune_disjoint([None, 1], [None, 2]) is True
    assert _rune_disjoint([None, 0], [None, 0]) is False
