"""Tests for runtime copy-on-write wrappers."""
from dataclasses import dataclass
from typing import Any

import pytest
from pydantic import ValidationError

from rune.runtime.base_data_class import BaseDataClass
from rune.runtime.conditions import _rune_condition
from rune.runtime.cow import _rune_cow, _rune_unwrap
from rune.runtime.func_proxy import _rune_finalize_return
from rune.runtime.object_builder import ObjectBuilder
from rune.runtime.utils import _rune_resolve_attr


class _Child(BaseDataClass):
    x: int


class _Parent(BaseDataClass):
    child: _Child
    ys: list[int]


class _Holder(BaseDataClass):
    node: Any


class _BuilderModel(BaseDataClass):
    child: _Child


class _BuilderValueModel(BaseDataClass):
    value: int


class _ConditionalChild(BaseDataClass):
    x: int

    @_rune_condition
    def positive(self):
        return self.x > 0


class _ConditionalParent(BaseDataClass):
    children: list[_ConditionalChild]


def test_rune_cow_model_and_list_are_isolated_on_write():
    original = _Parent(child=_Child(x=1), ys=[1, 2])
    wrapped = _rune_cow(original)

    wrapped.child.x = 9
    wrapped.ys.append(3)

    assert original.child.x == 1
    assert original.ys == [1, 2]

    result = _rune_unwrap(wrapped)
    assert isinstance(result, _Parent)
    assert result.child.x == 9
    assert result.ys == [1, 2, 3]


def test_rune_cow_nested_list_element_write_does_not_mutate_original():
    original = [_Child(x=1), _Child(x=2)]
    wrapped = _rune_cow(original)

    wrapped[0].x = 7

    assert original[0].x == 1
    result = _rune_unwrap(wrapped)
    assert result[0].x == 7
    assert result[1].x == 2


def test_rune_cow_list_slice_nested_write_does_not_mutate_original():
    original = [_Child(x=1), _Child(x=2)]
    wrapped = _rune_cow(original)

    sliced = wrapped[:1]
    sliced[0].x = 9

    assert original[0].x == 1
    result = _rune_unwrap(wrapped)
    assert [child.x for child in result] == [9, 2]


def test_rune_cow_list_slice_append_updates_parent_copy_only():
    original = [_Child(x=1), _Child(x=2)]
    wrapped = _rune_cow(original)

    sliced = wrapped[:1]
    sliced.append(_Child(x=3))

    assert [child.x for child in original] == [1, 2]
    result = _rune_unwrap(wrapped)
    assert [child.x for child in result] == [1, 3, 2]


def test_rune_cow_dict_value_write_does_not_mutate_original():
    original = {"node": _Child(x=3)}
    wrapped = _rune_cow(original)

    wrapped["node"].x = 5

    assert original["node"].x == 3
    result = _rune_unwrap(wrapped)
    assert result["node"].x == 5


def test_rune_cow_object_builder_is_isolated_on_write():
    original = ObjectBuilder(_BuilderModel)
    original.child.x = 1

    wrapped = _rune_cow(original)
    wrapped.child.x = 9

    assert original.child.x == 1

    result = _rune_unwrap(wrapped)
    assert isinstance(result, ObjectBuilder)
    assert result.child.x == 9

    model = wrapped.to_model()
    assert isinstance(model, _BuilderModel)
    assert model.child.x == 9


def test_rune_cow_object_builder_missing_path_write_does_not_mutate_original():
    original = ObjectBuilder()
    wrapped = _rune_cow(original)

    wrapped.a.b = 7

    assert original.to_dict() == {}

    result = _rune_unwrap(wrapped)
    assert isinstance(result, ObjectBuilder)
    assert result.to_dict() == {"a": {"b": 7}}


def test_rune_unwrap_without_write_returns_original_instance():
    original = _Parent(child=_Child(x=4), ys=[8])
    wrapped = _rune_cow(original)

    assert _rune_unwrap(wrapped) is original


def test_rune_unwrap_deep_unwraps_basedataclass_fields():
    original = _Parent(child=_Child(x=1), ys=[2])
    wrapped = _rune_cow(original)

    holder = _Holder(node=wrapped.child)
    holder.node.x = 9

    assert original.child.x == 1

    unwrapped_holder = _rune_unwrap(holder)
    assert isinstance(unwrapped_holder, _Holder)
    assert isinstance(unwrapped_holder.node, _Child)
    assert unwrapped_holder.node.x == 9


def test_rune_unwrap_deep_unwraps_object_builder_payload():
    original = _Parent(child=_Child(x=2), ys=[7])
    wrapped = _rune_cow(original)

    draft = ObjectBuilder(_BuilderModel)
    draft.child = wrapped.child
    draft.child.x = 11

    assert original.child.x == 2

    unwrapped_draft = _rune_unwrap(draft)
    assert isinstance(unwrapped_draft, ObjectBuilder)
    assert isinstance(unwrapped_draft.child, _Child)
    assert unwrapped_draft.child.x == 11

    model = unwrapped_draft.to_model()
    assert isinstance(model, _BuilderModel)
    assert model.child.x == 11


def test_rune_finalize_return_materializes_valid_object_builder():
    draft = ObjectBuilder(_BuilderValueModel)
    draft.value = 7

    result = _rune_finalize_return(draft)

    assert isinstance(result, _BuilderValueModel)
    assert result.value == 7


def test_rune_finalize_return_falls_back_to_builder_on_validation_error():
    draft = ObjectBuilder(_BuilderValueModel)

    result = _rune_finalize_return(draft)

    assert isinstance(result, ObjectBuilder)
    with pytest.raises(ValidationError):
        result.to_model()


def test_validate_conditions_recurses_into_cow_list_fields():
    parent = _ConditionalParent(children=[_ConditionalChild(x=1)])
    parent.children = _rune_cow([_ConditionalChild(x=-1)])

    errors = parent.validate_conditions(raise_exc=False)

    assert len(errors) == 1


@dataclass(frozen=True)
class _Row:
    x: int | tuple[int, ...] | None


@pytest.mark.parametrize(('source', 'expected'), [
    (_Child(x=0), 0),
    (ObjectBuilder(x=0), 0),
    ({'x': 0}, 0),
    ([_Row((1, 2)), _Row(None), _Row(0)], [1, 2, 0]),
    ({_Row((1, 2)), _Row(None)}, [1, 2]),
    ({_Row(0)}, [0]),
])
def test_cow_resolution_and_repr_read_without_detaching(source, expected):
    wrapped = _rune_cow(source)
    assert repr(source) in repr(wrapped)
    assert _rune_resolve_attr(wrapped, 'x') == expected
    assert _rune_resolve_attr(wrapped, 'missing') is None
    assert _rune_unwrap(wrapped) is source


def test_cow_builder_item_and_attribute_share_the_detached_state():
    original = ObjectBuilder(_BuilderValueModel, value=1)
    draft = _rune_cow(original)
    assert draft['value'] == 1
    draft['value'] = 2
    assert _rune_resolve_attr(draft, 'value') == 2
    assert draft.to_dict() == {'value': 2}
    assert draft.to_model().value == 2
    assert original['value'] == 1


def test_cow_builder_item_propagates_nested_edits():
    original = ObjectBuilder(child=_Child(x=1))
    draft = _rune_cow(original)
    draft['child'].x = 2
    assert draft.child.x == 2
    assert original.child.x == 1


def test_cow_builder_multiple_missing_levels_preserve_siblings():
    original = ObjectBuilder(label='original')
    draft = _rune_cow(original)
    draft.a.b.c = 1
    draft.a.b.d = 2
    assert draft.to_dict() == {'label': 'original', 'a': {'b': {'c': 1, 'd': 2}}}
    assert original.to_dict() == {'label': 'original'}


def test_cow_deleting_field_disconnects_saved_child_proxy():
    original = _BuilderModel(child=_Child(x=1))
    draft = _rune_cow(original)
    saved = draft.child
    del draft.child
    saved.x = 2
    assert saved.x == 2
    assert not hasattr(draft, 'child')
    draft.child = _Child(x=3)
    assert _rune_unwrap(draft).child.x == 3
    assert original.child.x == 1


@pytest.mark.xfail(
    strict=True,
    raises=pytest.RaisesExc(AttributeError, match="'Model' object has no attribute 'child'"),
    reason='_rune_unwrap reads deleted optional fields by name',
)
def test_cow_unwrap_after_deleting_optional_field():
    class Model(BaseDataClass):
        child: _Child | None = None

    original = Model(child=_Child(x=1))
    draft = _rune_cow(original)
    del draft.child
    assert not hasattr(draft, 'child')
    result = _rune_unwrap(draft)
    assert getattr(result, 'child', None) is None
    assert original.child.x == 1


@pytest.mark.parametrize(('index', 'expected'), [(1, [1, 3]), (slice(0, 2), [3])])
def test_cow_list_deletion_propagates_to_parent(index, expected):
    original = _Parent(child=_Child(x=1), ys=[1, 2, 3])
    draft = _rune_cow(original)
    del draft.ys[index]
    assert _rune_unwrap(draft).ys == expected
    assert original.ys == [1, 2, 3]


def test_cow_dict_deletion_and_iteration_use_current_values():
    original = {'x': 1, 'y': 2}
    draft = _rune_cow(original)
    del draft['x']
    assert len(draft) == 1
    assert list(draft) == ['y']
    assert _rune_resolve_attr(draft, 'x') is None
    assert _rune_unwrap(draft) == {'y': 2}
    assert original == {'x': 1, 'y': 2}


def test_cow_set_mutations_propagate_to_parent():
    original = _Holder(node={1, 2})
    draft = _rune_cow(original)
    draft.node.add(3)
    draft.node.discard(1)
    draft.node.discard(99)
    assert 3 in draft.node
    assert len(draft.node) == 2
    assert set(draft.node) == {2, 3}
    assert _rune_unwrap(draft).node == {2, 3}
    assert original.node == {1, 2}


def test_cow_empty_extend_does_not_detach_plain_list():
    original = [1, 2, 3]
    draft = _rune_cow(original)
    draft.extend([])
    assert _rune_unwrap(draft) is original
    draft.reverse()
    assert list(draft) == [3, 2, 1]
    assert original == [1, 2, 3]
