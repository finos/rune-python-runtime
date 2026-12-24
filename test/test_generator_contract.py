# Copyright (c) 2023-2026 CLOUDRISK Limited and FT Advisory LLC
# SPDX-License-Identifier: Apache-2.0

"""Exercise the generated model fixture adapted to the new runtime names."""

import json
from importlib import import_module

import pytest
import runecontract
from pydantic import ValidationError
from runecontract.model.Asset import Asset
from runecontract.model.Bond import Bond
from runecontract.model.Cash import Cash
from runecontract.model.Dealer import Dealer
from runecontract.model.functions.Adjust import Adjust
from runecontract.model.functions.AdjustCash import AdjustCash
from runecontract.model.functions.BookTrade import BookTrade
from runecontract.model.functions.CashAmounts import CashAmounts
from runecontract.model.Party import Party
from runecontract.model.Payment import Payment
from runecontract.model.RoleEnum import RoleEnum
from runecontract.model.Shares import Shares
from runecontract.model.Trade import Trade

from rune.runtime.base_data_class import BaseDataClass
from rune.runtime.conditions import ConditionViolationError
from rune.runtime.func_proxy import scoped_replace
from rune.runtime.metadata import KeyType, Reference, StrWithMeta
from rune.runtime.native_registry import rune_deregister_native, rune_register_native
from rune.runtime.utils import _rune_resolve_deep_attr, rune_sorted

ADJUST = 'runecontract.model.functions.Adjust'


# The generator will need these explicit imports, including helpers for expressions
# beyond this small model. They are independent of the public module exports.
BUNDLE_IMPORTS = {
    'base_data_class': ('BaseDataClass',),
    'conditions': ('_rune_condition', '_rune_local_condition', '_rune_execute_local_conditions'),
    'cow': ('_rune_cow', '_rune_unwrap'),
    'func_proxy': ('_replaceable', '_create_module_attr_guardian', '_rune_call_unchecked'),
    'metadata': (
        'Reference', '_BaseReference', 'StrWithMeta', 'IntWithMeta', 'NumberWithMeta',
        'DateWithMeta', 'DateTimeWithMeta', 'TimeWithMeta',
    ),
    'native_registry': ('_rune_attempt_register_native_functions', '_rune_execute_native'),
    'object_builder': ('ObjectBuilder',),
    'utils': (
        '_if_cond_fn', '_rune_add_to_list', '_rune_all_elements', '_rune_any_elements',
        '_rune_attr_exists', '_rune_check_one_of', '_rune_contains', '_rune_disjoint',
        '_rune_filter', '_rune_get_only_element', '_rune_resolve_attr', '_rune_resolve_attr_values',
        '_rune_resolve_deep_attr', 'rune_sorted', '_rune_str', '_rune_zoned_date_time',
    ),
}


@pytest.mark.parametrize('module_name', BUNDLE_IMPORTS)
def test_generated_import_block(module_name):
    # Let the generated model stubs load their bundle before inspecting it.
    bundle = import_module('runecontract._bundle')
    module = import_module(f'rune.runtime.{module_name}')
    for name in BUNDLE_IMPORTS[module_name]:
        assert getattr(bundle, name) is getattr(module, name)
        if name.startswith('_'):
            assert not hasattr(module, name[1:])


@pytest.mark.parametrize('model', [Party, RoleEnum, StrWithMeta])
def test_generated_annotation_helpers_are_private(model):
    for name in ('serializer', 'validator'):
        assert callable(getattr(model, '_' + name))
        assert not hasattr(model, name)


def test_generated_model_version_uses_the_package_model_version(monkeypatch):
    assert runecontract.__version__ == '1.0.0'
    assert Trade.get_model_version() == '0.0.0'
    monkeypatch.setattr(runecontract, 'rune_model_version', '2.3.4', raising=False)
    assert Trade.get_model_version() == '2.3.4'
    trade = Trade(parties=[Party(name='A')], tags=['active'])
    assert json.loads(trade.rune_serialize())['@version'] == '2.3.4'


def test_generated_trade_round_trip():
    party = Party(name=StrWithMeta('Alice', scheme='names'), role=RoleEnum.BUYER)
    party.role.set_meta(scheme='roles')
    dealer = Dealer(name='Bob', desk='FX')
    trade = Trade(
        parties=[party, dealer],
        buyer=Reference(party, 'a'),
        agents=[Reference(dealer, 'b'), Reference(party)],
        tags=['active'],
    )
    payload = trade.rune_serialize()
    wire = json.loads(payload)
    assert wire['@model'] == 'runecontract'
    assert wire['@type'] == 'runecontract.model.Trade'
    assert wire['@version'] == '0.0.0'
    assert wire['parties'] == [
        {'@key:external': 'a', 'name': {'@data': 'Alice', '@scheme': 'names'},
         'role': {'@data': 'Buyer', '@scheme': 'roles'}},
        {'@type': 'runecontract.model.Dealer', '@key:external': 'b',
         'name': {'@data': 'Bob'}, 'desk': 'FX'},
    ]
    assert wire['buyer'] == {'@ref:external': 'a'}
    assert wire['agents'] == [{'@ref:external': 'b'}, {'@ref:external': 'a'}]

    for restored in (runecontract.rune_deserialize(payload), BaseDataClass.rune_deserialize(wire)):
        assert isinstance(restored, Trade)
        assert isinstance(restored.agents[0], Dealer)
        assert restored.agents[0] is restored.parties[1]
        assert restored.buyer is restored.agents[1] is restored.parties[0]
        assert restored.buyer is restored.get_object_by_key('a', KeyType.EXTERNAL)
        assert restored.resolve_ref_key('buyer') == 'a'
        assert restored.resolve_ref_key('agents', 0) == 'b'
        assert restored.buyer.name.get_meta('scheme') == 'names'
        assert restored.buyer.role.get_meta('scheme') == 'roles'
        assert restored.buyer.role.enum_instance is RoleEnum.BUYER
        assert json.loads(restored.rune_serialize()) == wire


@pytest.mark.parametrize('member', list(RoleEnum))
def test_generated_enum_metadata_does_not_change_value_identity(member):
    first = Party(name='A', role=member).role
    second = Party(name='B', role={'@data': member.value, '@scheme': 'other'}).role
    first.set_meta(scheme='roles')
    assert first.get_meta('scheme') == 'roles'
    assert second.get_meta('scheme') == 'other'
    assert first.enum_instance is member
    assert first.name == member.name
    assert first.value == member.value
    assert first == second == member
    assert {member: 'matched'}[first] == 'matched'
    assert str(first) == str(member)
    assert repr(first) == repr(member)


def test_deferred_inherited_field_after_rebuild():
    # Party.previousTrade and Trade.parties force the generator's cyclic bundle.
    Dealer.model_rebuild(force=True)
    dealer = Dealer(name='A', desk='FX', previousTrade={'parties': [{'name': 'B'}], 'tags': ['active']})
    restored = Dealer.rune_deserialize(dealer.rune_serialize())
    assert isinstance(restored.previousTrade, Trade)
    assert isinstance(restored.previousTrade.parties[0], Party)
    assert restored.previousTrade.parties[0].name == 'B'


def test_reference_occurrences_survive_sorted_assignment():
    a, b = Party(name='A'), Party(name='B')
    trade = Trade(parties=[a, b], agents=[Reference(b, 'b'), a, Reference(a, 'a')], tags=['active'])
    trade.agents = rune_sorted(trade.agents, key=lambda party: party.name)
    trade.resolve_references()
    assert trade.agents[0] is trade.agents[1] is a
    assert [trade.resolve_ref_key('agents', i) for i in range(3)] == [None, 'a', 'b']
    assert json.loads(trade.rune_serialize())['agents'] == [
        {'@key:external': 'a', 'name': {'@data': 'A'}}, {'@ref:external': 'a'}, {'@ref:external': 'b'},
    ]


@pytest.mark.parametrize(('leaf', 'path'), [
    ('Cash', {'Asset': {'Cash': {'units': 7}}}),
    ('Shares', {'Asset': {'Shares': {'units': 7}}}),
    ('Bond', {'Bond': {'units': 7}}),
])
def test_flat_choices_and_deep_access(leaf, path):
    trade = Trade(parties=[Party(name='A')], tags=['active'], payment=path)
    wire = json.loads(trade.rune_serialize())
    assert wire['payment'] == {'@type': f'runecontract.model.{leaf}', 'units': 7}
    restored = Trade.rune_deserialize(wire)
    assert isinstance(restored.payment, Payment)
    assert restored.payment == Payment(**path)
    assert _rune_resolve_deep_attr(restored.payment, 'units') == 7


def test_choice_condition_rejects_multiple_options():
    payment = Payment(Asset=Asset(Cash=Cash(units=1)), Bond=Bond(units=2))
    with pytest.raises(ConditionViolationError, match='Choice'):
        payment.validate_model()


@pytest.mark.parametrize(('tags', 'violations'), [
    (['active'], []),
    (['pending'], ['RequiredTag']),
    (['active', 'closed'], ['ForbiddenTags']),
    (['cancelled'], ['RequiredTag', 'ForbiddenTags']),
])
def test_generated_contains_and_disjoint_conditions(tags, violations):
    trade = Trade(parties=[Party(name='A')], tags=tags)
    errors = trade.validate_conditions(raise_exc=False)
    assert len(errors) == len(violations)
    assert all(isinstance(error, ConditionViolationError) for error in errors)
    for name in violations:
        assert any(name in str(error) for error in errors)


@pytest.mark.parametrize('field', ['parties', 'tags'])
def test_generated_minimum_cardinality(field):
    data = {'parties': [Party(name='A')], 'tags': ['active']}
    data[field] = []
    with pytest.raises(ValidationError) as exc:
        Trade(**data)
    assert exc.value.errors()[0]['loc'] == (field,)


def test_generated_multi_choice_narrowing():
    assets = [Asset(Cash=Cash(units=3)), Asset(Shares=Shares(units=2)), None, Asset(Cash=Cash(units=0))]
    assert CashAmounts(assets) == [3, 0]


@pytest.mark.parametrize('external', [False, True])
def test_generated_builder_add_and_as_key(external):
    party = Party(name='Alice')
    if external:
        party.set_external_key('alice')
    trade = BookTrade(party)
    assert isinstance(trade, Trade)
    assert trade.buyer is trade.parties[0] is party
    assert trade.tags == ['active']
    key = 'alice' if external else party.get_meta('key')
    assert key
    assert trade.resolve_ref_key('buyer') == key
    assert json.loads(trade.rune_serialize())['buyer'] == {'@ref:external' if external else '@ref': key}


def test_nested_native_call_replacement_and_copy_on_write():
    cash = Cash(units=10)
    rune_register_native(ADJUST, lambda amount: amount + 1)
    try:
        assert AdjustCash(cash).units == 11
        with scoped_replace(Adjust, lambda amount: amount * 2):
            assert AdjustCash(cash).units == 20
        assert AdjustCash(cash).units == 11
    finally:
        rune_deregister_native(ADJUST)
    assert cash.units == 10
    with pytest.raises(NotImplementedError, match='Adjust'):
        AdjustCash(cash)


@pytest.mark.parametrize(('units', 'condition'), [(0, 'Pre-condition'), (1, 'Post-condition')])
def test_generated_function_conditions(units, condition):
    cash = Cash(units=units)
    with scoped_replace(Adjust, lambda amount: -amount), pytest.raises(ConditionViolationError, match=condition):
        AdjustCash(cash)
    assert cash.units == units
