# Copyright (c) 2023-2026 CLOUDRISK Limited and FT Advisory LLC
# SPDX-License-Identifier: Apache-2.0

'''Metadata the model does not declare is warned about and discarded when read (issue #88).'''
import json
import logging
from decimal import Decimal
from enum import Enum
from typing import Annotated

import pytest
from pydantic import ConfigDict, ValidationError

from rune.runtime.base_data_class import BaseDataClass
from rune.runtime.metadata import EnumWithMetaMixin, StrWithMeta


class Party(BaseDataClass):
    '''Declares only a key.'''
    model_config = ConfigDict(defer_build=True)
    _ALLOWED_METADATA = {'@key', '@key:external'}
    name: str


class Leg(BaseDataClass):
    '''Declares no metadata.'''
    model_config = ConfigDict(defer_build=True)
    amount: Decimal


class Direction(EnumWithMetaMixin, Enum):
    '''An enum whose attribute declares a scheme.'''
    BUY = 'BUY'
    SELL = 'SELL'


class Trade(BaseDataClass):
    '''The attributes under test.'''
    model_config = ConfigDict(defer_build=True)
    id: str
    party: Annotated[Party,
                     Party.serializer(),
                     Party.validator(('@key', '@key:external'))]
    legs: Annotated[list[Leg], Leg.serializer(), Leg.validator()]
    currency: Annotated[StrWithMeta | None,
                        StrWithMeta.serializer(),
                        StrWithMeta.validator(('@scheme',))] = None
    direction: Annotated[Direction | None,
                         Direction.serializer(),
                         Direction.validator(('@scheme',))] = None


def _trade(**changes) -> str:
    data = {'id': 'A', 'party': {'name': 'P'}, 'legs': [{'amount': 1}]}
    return json.dumps(data | changes)


def _warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


@pytest.mark.parametrize('validate_model', [True, False])
def test_undeclared_metadata_on_an_object_is_discarded_with_a_warning(
        caplog, validate_model) -> None:
    '''Case 1: Party declares only a key, the document carries a scheme.'''
    with caplog.at_level(logging.WARNING):
        trade = Trade.rune_deserialize(
            _trade(party={'name': 'P', '@scheme': 's'}),
            validate_model=validate_model)

    assert trade.party.name == 'P'
    assert trade.party.get_meta('@scheme') is None
    assert _warnings(caplog) == [
        "party: metadata '@scheme' is not declared for Party and was discarded"]


def test_undeclared_metadata_on_a_list_item_names_the_index(caplog) -> None:
    '''Case 2: Leg declares no metadata.'''
    legs = [{'amount': 1}, {'amount': 2, '@scheme': 's'}]
    with caplog.at_level(logging.WARNING):
        trade = Trade.rune_deserialize(_trade(legs=legs), validate_model=False)

    assert [leg.amount for leg in trade.legs] == [1, 2]
    assert _warnings(caplog) == [
        "legs[1]: metadata '@scheme' is not declared for Leg and was discarded"]


def test_undeclared_metadata_does_not_hide_a_field_error(caplog) -> None:
    '''Case 4: the missing name is reported, and so is the undeclared scheme.'''
    with caplog.at_level(logging.WARNING):
        with pytest.raises(ValidationError) as error:
            Trade.rune_deserialize(_trade(party={'@scheme': 's'}),
                                   validate_model=False)

    assert [(e['loc'], e['type']) for e in error.value.errors()] == [
        (('party', 'name'), 'missing')]
    assert _warnings(caplog) == [
        "party: metadata '@scheme' is not declared for Party and was discarded"]


def test_declared_metadata_is_kept_without_a_warning(caplog) -> None:
    '''Declared tags are read as before and round-trip.'''
    with caplog.at_level(logging.WARNING):
        trade = Trade.rune_deserialize(
            _trade(party={'name': 'P', '@key': 'p1'}), validate_model=False)

    assert trade.party.get_meta('@key') == 'p1'
    assert not _warnings(caplog)
    written = json.loads(trade.rune_serialize(validate_model=False))
    assert written['party'] == {'@key': 'p1', 'name': 'P'}


def test_undeclared_metadata_on_a_basic_type_is_discarded(caplog) -> None:
    '''A basic type declaring a scheme drops the other tags.'''
    with caplog.at_level(logging.WARNING):
        trade = Trade.rune_deserialize(
            _trade(currency={'@data': 'EUR', '@scheme': 's', '@other': 'x'}),
            validate_model=False)

    assert trade.currency == 'EUR'
    assert trade.currency.get_meta('@scheme') == 's'
    assert trade.currency.get_meta('@other') is None
    assert _warnings(caplog) == [
        "currency: metadata '@other' is not declared for StrWithMeta and was discarded"]


def test_undeclared_metadata_on_an_enum_is_discarded(caplog) -> None:
    '''An enum declaring a scheme drops the other tags.'''
    with caplog.at_level(logging.WARNING):
        trade = Trade.rune_deserialize(
            _trade(direction={'@data': 'BUY', '@scheme': 's', '@other': 'x'}),
            validate_model=False)

    assert trade.direction.get_meta('@scheme') == 's'
    assert trade.direction.get_meta('@other') is None
    assert _warnings(caplog) == [
        "direction: metadata '@other' is not declared for _EnumWrapper and was discarded"]


def test_metadata_set_in_python_is_still_checked() -> None:
    '''Only reading discards: assigning an undeclared tag still fails.'''
    party = Party(name='P')

    with pytest.raises(ValueError, match='Not allowed metadata'):
        party.set_meta(scheme='s')
