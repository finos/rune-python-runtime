# Copyright (c) 2023-2026 CLOUDRISK Limited and FT Advisory LLC
# SPDX-License-Identifier: Apache-2.0


"""Characterize internal helpers with few or no runtime call sites."""

from types import SimpleNamespace

import pytest

from rune.runtime import object_registry
from rune.runtime.metadata import KeyType
from rune.runtime.utils import _Multiprop


def test_registry_rejects_duplicates_without_replacing_the_entry(monkeypatch):
    monkeypatch.setattr(object_registry, '_OBJECT_REGISTRY', {})
    with pytest.raises(KeyError):
        object_registry._get_object('a')
    entry = (object(), 'Party')
    object_registry._register_object(entry, 'a')
    with pytest.raises(ValueError, match='already exists'):
        object_registry._register_object((object(), 'Trade'), 'a')
    assert object_registry._get_object('a') is entry


def test_multiprop_flattens_nested_projections_in_order():
    first = SimpleNamespace(units=0)
    second = SimpleNamespace(units=2)
    items = _Multiprop([first, _Multiprop([second, first])])
    assert items.units == [0, 2, 0]


@pytest.mark.parametrize(('kind', 'key', 'ref'), [
    (KeyType.INTERNAL, 'key', 'ref'),
    (KeyType.EXTERNAL, 'key_external', 'ref_external'),
    (KeyType.SCOPED, 'key_scoped', 'ref_scoped'),
])
def test_internal_tag_names(kind, key, ref):
    assert kind._key_tag == key
    assert kind._ref_tag == ref
    assert KeyType._from_rune(kind.rune_key_tag) is kind
    assert KeyType._from_rune(kind.rune_ref_tag) is kind
