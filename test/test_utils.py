"""Tests for runtime utility helpers."""
import inspect

import pytest

from rune.runtime.base_data_class import BaseDataClass
from rune.runtime.cow import _rune_cow, _rune_unwrap
from rune.runtime.func_proxy import (
    _replaceable,
    _rune_call_unchecked,
    _rune_call_unchecked_raw,
)
from rune.runtime.utils import (
    _rune_add_to_list,
    _rune_all_elements,
    _rune_any_elements,
    _rune_check_cardinality,
    _rune_check_one_of,
    _rune_flatten_list,
    _rune_get_only_element,
    _rune_resolve_attr,
    _rune_unwrap_proxy,
    rune_sorted,
)


class _UnwrapProxy:
    '''A generic hook provider with no dependency on the COW implementation.'''
    def __init__(self, value):
        self.value = value

    def _unwrap(self):
        return self.value


@pytest.mark.parametrize('value', [None, False, 0, '', [], {}])
def test_rune_unwrap_proxy_preserves_ordinary_value_identity(value):
    '''Ordinary and falsey values are returned without copying or conversion.'''
    assert _rune_unwrap_proxy(value) is value


def test_rune_unwrap_proxy_calls_generic_hook_once_without_traversing_values():
    '''Only the outer hook is called, even when its result contains more proxies.'''
    inner = _UnwrapProxy('inner')
    nested = [inner]

    assert _rune_unwrap_proxy(_UnwrapProxy(inner)) is inner
    assert _rune_unwrap_proxy(_UnwrapProxy(nested)) is nested
    assert nested[0] is inner


def test_rune_unwrap_proxy_ignores_noncallable_hook():
    '''An attribute named _unwrap is insufficient unless it is callable.'''
    class Value:
        _unwrap = 42

    value = Value()
    assert _rune_unwrap_proxy(value) is value


def test_rune_unwrap_proxy_propagates_hook_errors():
    '''A hook failure must not be hidden by returning the original value.'''
    class BrokenProxy:
        def _unwrap(self):
            raise RuntimeError('unwrap failed')

    with pytest.raises(RuntimeError, match='unwrap failed'):
        _rune_unwrap_proxy(BrokenProxy())


def test_generated_add_optional():
    def AddOptional(x):
        self = inspect.currentframe()
        out = _rune_cow([])
        _rune_add_to_list(out, _rune_resolve_attr(self, 'x'))
        return out

    assert _rune_unwrap(AddOptional('a')) == ['a']
    assert _rune_unwrap(AddOptional(None)) == []


@pytest.mark.parametrize('initial', [[], ['existing']])
@pytest.mark.parametrize('cow', [False, True])
def test_rune_add_to_list_skips_only_absent_scalars(initial, cow):
    source = initial.copy()
    values = _rune_cow(source) if cow else source
    _rune_add_to_list(values, None)
    assert _rune_unwrap_proxy(values) is source
    _rune_add_to_list(values, [])
    assert list(values) == initial
    for value in (0, False, ''):
        _rune_add_to_list(values, value)
        assert values[-1] is value
    _rune_add_to_list(values, ['a', None])
    values.append(None)
    assert list(values) == initial + [0, False, '', 'a', None, None]
    if cow:
        assert source == initial


@pytest.mark.parametrize('destination', [None, (), {}])
@pytest.mark.parametrize('value', [1, None])
def test_rune_add_to_list_rejects_invalid_destinations_with_type_error(destination, value):
    '''Generated add operations report an invalid destination as a type error.'''
    with pytest.raises(TypeError, match='_rune_add_to_list'):
        _rune_add_to_list(destination, value)


@pytest.mark.parametrize('make_values', [list, tuple, iter, _rune_cow])
@pytest.mark.parametrize('reverse', [False, True])
def test_rune_sorted_accepts_iterables_without_mutating_input(make_values, reverse):
    '''Plain iterables, including COW lists, produce independent sorted lists.'''
    source = [3, 1, 2]

    result = rune_sorted(make_values(source), reverse=reverse)

    assert type(result) is list
    assert result == sorted(source, reverse=reverse)
    assert source == [3, 1, 2]
    result.clear()
    assert source == [3, 1, 2]


def test_rune_sorted_preserves_equal_key_order():
    '''A custom key keeps the relative order of equal-key values.'''
    source = [('B', 0), ('A', 1), ('A', 2)]

    assert rune_sorted(source, key=lambda item: item[0]) == [
        ('A', 1), ('A', 2), ('B', 0),
    ]
    assert rune_sorted([]) == []


@pytest.mark.parametrize('make_values', [list, tuple, iter, _rune_cow])
@pytest.mark.parametrize('reverse', [False, True])
def test_rune_sorted_skip_none_accepts_iterables_and_preserves_falsey_values(make_values, reverse):
    '''Skip only None entries, without changing the original collection.'''
    source = [None, 3, None, False, 2, 0, None]
    expected = [3, 2, False, 0] if reverse else [False, 0, 2, 3]

    result = rune_sorted(make_values(source), reverse=reverse, skip_none=True)

    assert type(result) is list
    assert len(result) == len(expected)
    assert all(actual is wanted for actual, wanted in zip(result, expected))
    assert source == [None, 3, None, False, 2, 0, None]


def test_rune_sorted_skip_none_filters_before_evaluating_key():
    '''The key sees each remaining item once, including empty strings.'''
    seen = []

    def sort_key(value):
        assert value is not None
        seen.append(value)
        return value.lower()

    assert rune_sorted([None, 'B', '', None, 'a'], key=sort_key, skip_none=True) == ['', 'a', 'B']
    assert seen == ['B', '', 'a']


@pytest.mark.parametrize('values', [[], [None], [None, None]])
def test_rune_sorted_skip_none_returns_empty_list_when_no_values_remain(values):
    assert rune_sorted(values, skip_none=True) == []


@pytest.mark.parametrize('options', [{}, {'skip_none': False}])
def test_rune_sorted_preserves_none_unless_requested(options):
    '''The default retains None entries for a key that supports them.'''
    result = rune_sorted([2, None, 1], key=lambda value: (value is None, value), **options)

    assert result == [1, 2, None]


class _UncheckedChild(BaseDataClass):
    x: int


class _UncheckedParent(BaseDataClass):
    child: _UncheckedChild


class _OneOfHolder(BaseDataClass):
    items: list[int] | None = None
    label: str | None = None


def test_rune_call_unchecked_wraps_plain_callable_return():
    original = _UncheckedParent(child=_UncheckedChild(x=1))

    def _plain_builder():
        return original

    wrapped = _rune_call_unchecked(_plain_builder)
    wrapped.child.x = 9

    assert original.child.x == 1

    result = _rune_unwrap(wrapped)
    assert result.child.x == 9


def test_rune_call_unchecked_raw_returns_original_result():
    original = _UncheckedParent(child=_UncheckedChild(x=3))

    @_replaceable
    def _replaceable_builder():
        return original

    result = _rune_call_unchecked_raw(_replaceable_builder)
    result.child.x = 5

    assert result is original
    assert original.child.x == 5


def test_rune_call_unchecked_wraps_replaceable_callable_return():
    original = _UncheckedParent(child=_UncheckedChild(x=2))

    @_replaceable
    def _replaceable_builder():
        return original

    wrapped = _rune_call_unchecked(_replaceable_builder)
    wrapped.child.x = 7

    assert original.child.x == 2

    result = _rune_unwrap(wrapped)
    assert isinstance(result, _UncheckedParent)
    assert result.child.x == 7


def test_list_helpers_accept_cow_wrapped_lists():
    wrapped = _rune_cow([1, 2, 3])

    assert _rune_any_elements(wrapped, "=", 2) is True
    assert _rune_check_cardinality(wrapped, 3, 3) is True
    assert _rune_get_only_element(_rune_cow([9])) == 9


def test_rune_flatten_list_accepts_nested_cow_wrapped_lists():
    wrapped = _rune_cow([[1, 2], [3]])

    assert _rune_flatten_list(wrapped) == [1, 2, 3]


def test_rune_all_elements_treats_none_as_never_equal():
    assert _rune_all_elements(None, "=", None) is False
    assert _rune_all_elements(None, "=", 0) is False


def test_direct_not_equals_treats_none_as_not_equal():
    assert (not _rune_all_elements(None, "=", None)) is True
    assert (not _rune_all_elements(None, "=", 0)) is True


def test_direct_not_equals_uses_pairwise_list_semantics():
    assert (not _rune_all_elements([1, 2], "=", [1, 2])) is False
    assert (not _rune_all_elements([1, 2], "=", [2, 1])) is True
    assert (not _rune_all_elements([1], "=", [1, 2])) is True
    assert (not _rune_all_elements([], "=", [])) is False


def test_direct_not_equals_uses_pairwise_list_semantics_for_cow_lists():
    assert (not _rune_all_elements(_rune_cow([1, 2]), "=", _rune_cow([1, 2]))) is False
    assert (not _rune_all_elements(_rune_cow([1, 2]), "=", _rune_cow([2, 1]))) is True


def test_rune_any_elements_keeps_cartesian_not_equals_semantics():
    assert _rune_any_elements([1, 2], "<>", [1, 2]) is True
    assert _rune_any_elements([], "<>", []) is False


def test_rune_check_one_of_treats_empty_cow_list_as_absent_in_frame():
    items = _rune_cow([])
    label = "x"
    frame = inspect.currentframe()

    assert frame is not None
    assert frame.f_locals["items"] is items
    assert frame.f_locals["label"] == label
    assert _rune_check_one_of(frame, "items", "label") is True


def test_rune_check_one_of_treats_empty_cow_list_as_absent_on_model():
    holder = _OneOfHolder()
    holder.items = _rune_cow([])
    holder.label = "x"

    assert _rune_check_one_of(holder, "items", "label") is True
