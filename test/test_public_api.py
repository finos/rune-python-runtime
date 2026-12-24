# Copyright (c) 2023-2026 CLOUDRISK Limited and FT Advisory LLC
# SPDX-License-Identifier: Apache-2.0

"""Application imports and behavior that should survive changes to generated code."""

from datetime import date, datetime, time
from decimal import Decimal
from importlib import import_module
from typing import ClassVar

import pytest
from pydantic import ValidationError

import rune.runtime
from rune.runtime.base_data_class import BaseDataClass
from rune.runtime.metadata import (
    DateTimeWithMeta,
    DateWithMeta,
    IntWithMeta,
    KeyType,
    NumberWithMeta,
    Reference,
    StrWithMeta,
    TimeWithMeta,
)
from rune.runtime.object_builder import ObjectBuilder

# Generated code imports its internal helpers explicitly, outside this public surface.
PUBLIC_API = {
    'base_data_class': ('BaseDataClass',),
    'conditions': ('ConditionViolationError',),
    'cow': (),
    'metadata': (
        'KeyType', 'Reference', 'DateWithMeta', 'TimeWithMeta', 'DateTimeWithMeta',
        'StrWithMeta', 'IntWithMeta', 'NumberWithMeta',
    ),
    'metadata_list': (),
    'object_builder': ('ObjectBuilder',),
    'object_registry': (),
    'reference_list': (),
    'func_proxy': ('scoped_replace',),
    'native_registry': ('rune_register_native', 'rune_deregister_native'),
    'utils': ('rune_sorted',),
    'extensions.cached_json_rune_object_deserializer': ('CachedJSONRuneObjectDeserializer',),
}


@pytest.mark.parametrize('module_name', PUBLIC_API)
def test_public_imports(module_name):
    module = import_module(f'rune.runtime.{module_name}')
    assert sorted(module.__all__) == sorted(PUBLIC_API[module_name])
    for name in PUBLIC_API[module_name]:
        assert callable(getattr(module, name)), f'{module.__name__}.{name}'
    # An old alias would still be importable by name even if omitted from __all__.
    defined = {
        name for name, value in vars(module).items()
        if not name.startswith('_') and callable(value) and getattr(value, '__module__', None) == module.__name__
    }
    assert defined == set(PUBLIC_API[module_name])


def test_package_version():
    assert isinstance(rune.runtime.__version__, str)
    assert rune.runtime.__version__


@pytest.mark.parametrize(('wrapper', 'value', 'expected'), [
    (StrWithMeta, 'EUR', 'EUR'),
    (IntWithMeta, 0, 0),
    (NumberWithMeta, '3.140', Decimal('3.140')),
    (DateWithMeta, '2026-01-02', date(2026, 1, 2)),
    (TimeWithMeta, '05:06:07', time(5, 6, 7)),
    (DateTimeWithMeta, '2026-01-02T05:06:07', datetime(2026, 1, 2, 5, 6, 7)),
])
def test_metadata_values_keep_native_behavior(wrapper, value, expected):
    wrapped = wrapper(value, scheme='first')
    assert isinstance(wrapped, type(expected))
    assert wrapped == expected
    assert wrapped.get_meta('scheme') == 'first'
    wrapped.set_meta(scheme='second')
    assert wrapped.get_meta('@scheme') == 'second'


class _Party(BaseDataClass):
    _ALLOWED_METADATA: ClassVar[set[str]] = {'@key', '@key:external', '@key:scoped'}
    name: str


@pytest.mark.parametrize(('kind', 'key_tag', 'ref_tag'), [
    (KeyType.INTERNAL, '@key', '@ref'),
    (KeyType.EXTERNAL, '@key:external', '@ref:external'),
    (KeyType.SCOPED, '@key:scoped', '@ref:scoped'),
])
def test_reference_inspection_and_key_lookup(kind, key_tag, ref_tag):
    party = _Party(name='Alice')
    if kind is KeyType.INTERNAL:
        key = party.get_or_create_key()
        assert party.get_or_create_key() == key
    else:
        key = 'alice'
        party.set_external_key(key, kind)

    assert kind.rune_key_tag == key_tag
    assert kind.rune_ref_tag == ref_tag
    assert party.get_meta(key_tag) == key
    assert party.get_object_by_key(key, kind) is party
    ref = Reference(key, key_type=kind, parent=party)
    assert ref.target is party
    assert ref.target_key == key
    assert ref.key_type is kind


def test_builder_model_and_validation_entry_points():
    draft = ObjectBuilder(_Party)
    draft['name'] = 'Alice'
    assert draft['name'] == draft.name
    assert draft.to_dict() == {'name': 'Alice'}

    party = draft.to_model()
    assert isinstance(party, _Party)
    assert _Party.model_validate_json(party.model_dump_json()) == party
    assert party.validate_model() == []
    party.name = 12
    assert party.validate_conditions() == []
    with pytest.raises(ValidationError):
        party.validate_attribs()
    errors = party.validate_model(raise_exc=False)
    assert len(errors) == 1
    assert errors[0].errors()[0]['loc'] == ('name',)
