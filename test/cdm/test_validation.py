'''Full attribute validation - pydantic and constraints'''
import json
from pathlib import Path
from typing import Annotated, ClassVar

import pytest
from pydantic import ValidationError

from rune.runtime.base_data_class import BaseDataClass
from rune.runtime.metadata import StrWithMeta, _BaseReference

try:
    # pylint: disable=unused-import
    # type: ignore
    from cdm.base.math.NonNegativeQuantity import NonNegativeQuantity
    from cdm.base.math.UnitType import UnitType
    NO_SER_TEST_MOD = False
except ImportError:
    NO_SER_TEST_MOD = True


@pytest.mark.skipif(NO_SER_TEST_MOD, reason='CDM package not found')
def test_bad_attrib_validation():
    '''Invalid attribute assigned'''
    unit = UnitType(currency='EUR')
    mq = NonNegativeQuantity(value=10, unit=unit)
    mq.frequency = 'Blah'
    with pytest.raises(ValidationError):
        mq.validate_model()


_SWAP = Path(__file__).resolve().parents[1] / 'local_data' / 'ird-ex01-vanilla-swap-versioned.json'


class _Party(BaseDataClass):
    name: Annotated[StrWithMeta, StrWithMeta._serializer(), StrWithMeta._validator(())] | None = None


class _Counterparty(BaseDataClass):
    _KEY_REF_CONSTRAINTS: ClassVar[dict[str, set[str]]] = {'partyReference': {'@ref:external'}}
    partyReference: Annotated[_Party | _BaseReference, _Party._serializer(), _Party._validator(('@ref:external',))]


class _Trade(BaseDataClass):
    counterparty: list[Annotated[_Counterparty, _Counterparty._validator()]]
    party: list[Annotated[_Party, _Party._validator(('@key:external',))]]


def _check_party_references(trade):
    assert len(trade.counterparty) == 2
    parties = {party.get_meta('@key:external'): party for party in trade.party}
    for counterparty in trade.counterparty:
        key = counterparty.resolve_ref_key('partyReference')
        assert counterparty.partyReference is parties[key]


def test_vanilla_swap_party_references_without_cdm():
    '''Exercise the actual swap's forward references without a generated CDM installation.'''
    trade = _Trade.rune_deserialize(json.loads(_SWAP.read_text(encoding='utf-8'))['trade'])
    _check_party_references(trade)
    assert [cp.partyReference.name for cp in trade.counterparty] == ['Party A', None]
    assert trade.validate_model() == []


def test_vanilla_swap_list_reference_validation():
    '''Validate the entire swap with a compatible installed CDM bundle.'''
    pytest.importorskip('finos')
    try:
        from finos.cdm.event.common.TradeState import TradeState
    except ImportError as exc:
        if exc.name == 'rune.runtime.cow' and "'rune_cow'" in str(exc):
            pytest.skip('Installed CDM was generated before the runtime helper rename')
        raise

    model = BaseDataClass.rune_deserialize(
        _SWAP.read_text(encoding='utf-8'),
        namespace_prefix='finos',
        check_rune_constraints=False,
    )

    assert isinstance(model, TradeState)
    _check_party_references(model.trade)
    assert model.validate_model(check_rune_constraints=False) == []

# EOF
