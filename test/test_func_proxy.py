"""Tests for replaceable function proxy behavior."""

from types import ModuleType

import pytest
from pydantic import validate_call

from rune.runtime.base_data_class import BaseDataClass
from rune.runtime.func_proxy import (
    _create_module_attr_guardian,
    _replaceable,
    _rune_call_unchecked,
    _rune_call_unchecked_raw,
    scoped_replace,
)
from rune.runtime.object_builder import ObjectBuilder


class _ReturnModel(BaseDataClass):
    value: int


@_replaceable
def _build_valid():
    draft = ObjectBuilder(_ReturnModel)
    draft.value = 4
    return draft


@_replaceable
def _build_invalid():
    return ObjectBuilder(_ReturnModel)


def test_replaceable_function_materializes_valid_builder_return():
    result = _build_valid()

    assert isinstance(result, _ReturnModel)
    assert result.value == 4


def test_replaceable_function_falls_back_to_builder_on_validation_error():
    result = _build_invalid()

    assert isinstance(result, ObjectBuilder)


def test_scoped_replace_restores_each_target_even_on_exception():
    @_replaceable
    def compute(value):
        return value

    alias = compute
    with scoped_replace(compute, lambda value: value + 1):
        assert alias(2) == 3
        with pytest.raises(RuntimeError, match='abort'), scoped_replace(alias, lambda value: value * 2):
            assert compute(2) == 4
            raise RuntimeError('abort')
        assert alias(2) == 3
    assert compute(2) == 2


@pytest.mark.parametrize('replacement', [
    None, lambda other: other, lambda value, extra: value + extra,
])
def test_invalid_replacement_leaves_target_unchanged(replacement):
    @_replaceable
    def compute(value):
        return value

    with pytest.raises(ValueError), scoped_replace(compute, replacement):
        pytest.fail('Invalid replacement was installed')
    assert compute(2) == 2


def test_scoped_replace_rejects_undecorated_function():
    with pytest.raises(TypeError, match='not replaceable'), scoped_replace(lambda: 1, lambda: 2):
        pytest.fail('Undecorated function was replaced')


def test_unchecked_call_rejects_non_callable():
    with pytest.raises(TypeError, match='callable'):
        _rune_call_unchecked_raw(None)


def test_unchecked_call_bypasses_validation_on_current_target():
    @_replaceable
    @validate_call
    def compute(value: int):
        return value

    @validate_call
    def double(value: int):
        return value * 2

    assert compute('7') == 7
    assert _rune_call_unchecked_raw(compute, value='7') == '7'
    with scoped_replace(compute, double):
        assert compute('7') == 14
        assert _rune_call_unchecked(compute, '7') == '77'
    assert _rune_call_unchecked_raw(compute, '7') == '7'


def test_unchecked_calls_preserve_draft_until_finalization():
    original = ObjectBuilder(_ReturnModel, value=1)

    @_replaceable
    def build():
        return original

    assert _rune_call_unchecked_raw(build) is original
    draft = _rune_call_unchecked(build)
    draft.value = 2
    assert draft.to_model().value == 2
    assert build() == _ReturnModel(value=1)


def test_module_assignment_updates_imported_function_aliases():
    module = _create_module_attr_guardian(ModuleType)('test_module')
    module.compute = _replaceable(lambda value: value)
    alias = module.compute
    module.compute = lambda value: value + 1
    assert alias(2) == 3
    assert module.compute is alias
    module.label = 'old'
    module.label = 'new'
    assert module.label == 'new'

