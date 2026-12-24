from copy import deepcopy
from typing import Any

import pytest

from rune.runtime.base_data_class import BaseDataClass
from rune.runtime.object_builder import ObjectBuilder


def test_basic_initialisation():
    p = ObjectBuilder()
    p.a = 9
    assert p.a == 9

    p = ObjectBuilder(a=8)
    assert p.a == 8

    p = ObjectBuilder(model_cls='Class')
    assert p.model_cls == 'Class'

    with pytest.raises(ValueError):
        p.to_model()

    p = ObjectBuilder(_attrib=7)
    assert p.rune_attr__attrib == 7

    p = ObjectBuilder()
    p.a.b.c1.d = 7
    p.a.b.c2 = 8
    assert p.a.b.c1.d == 7
    assert p.a.b.c2 == 8

    aux = p.to_dict()
    assert aux == {'a':{'b':{'c1':{'d':7},'c2':8}}}


def test_to_model():
    class SimpleModel(BaseDataClass):
        a: dict[str, Any]
        value: int

    p = ObjectBuilder(SimpleModel)
    p.value = 3
    p.a.b = 5

    obj = p.to_model()
    assert isinstance(obj, SimpleModel)
    assert obj.value == 3
    assert obj.a == {'b': 5}


def test_to_model_with_basedataclass_property():
    class Child(BaseDataClass):
        x: int

    class Parent(BaseDataClass):
        child: Child
        value: int

    p = ObjectBuilder(Parent)
    p.value = 11
    p.child.x = 7

    obj = p.to_model()
    assert isinstance(obj, Parent)
    assert obj.value == 11
    assert isinstance(obj.child, Child)
    assert obj.child.x == 7


def test_builder_item_lookup_does_not_create_missing_paths():
    draft = ObjectBuilder(**{'class': 'A'})
    assert draft['rune_attr_class'] == 'A'
    with pytest.raises(KeyError, match='missing'):
        draft['missing']
    assert draft.to_dict() == {'rune_attr_class': 'A'}


def test_to_dict_normalizes_nested_containers_without_mutating_drafts():
    child = ObjectBuilder(value=1)
    draft = ObjectBuilder(groups={'a': ([child], child)})
    data = draft.to_dict()
    assert data == {'groups': {'a': ([{'value': 1}], {'value': 1})}}
    child.value = 2
    assert draft.groups['a'][1] is child
    assert data['groups']['a'][0][0]['value'] == 1


def test_deepcopy_keeps_shared_paths_within_the_copy():
    child = ObjectBuilder(value=1)
    draft = ObjectBuilder(left=child, right=child)
    clone = deepcopy(draft)
    clone.left.value = 2
    assert clone.left is clone.right
    assert clone.right.value == 2
    assert draft.left is draft.right is child
    assert child.value == 1

# EOF
