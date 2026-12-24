#
# Copyright (c) 2023-2026 CLOUDRISK Limited and FT Advisory LLC
# SPDX-License-Identifier: Apache-2.0
#
# pylint: disable=line-too-long, invalid-name, missing-function-docstring
# pylint: disable=bad-indentation, trailing-whitespace, superfluous-parens
# pylint: disable=wrong-import-position, unused-import, unused-wildcard-import
# pylint: disable=wildcard-import, wrong-import-order, missing-class-docstring
# pylint: disable=missing-module-docstring
from __future__ import annotations
import builtins as _builtins
import datetime
import datetime as _datetime
import decimal as _decimal
import functools
import inspect
import sys
from decimal import Decimal
from typing import Annotated, ClassVar, Optional

from pydantic import ConfigDict, Field, validate_call, InstanceOf

from rune.runtime.base_data_class import BaseDataClass
from rune.runtime.conditions import (
    _rune_condition,
    _rune_local_condition,
    _rune_execute_local_conditions,
)
from rune.runtime.cow import _rune_cow, _rune_unwrap
from rune.runtime.func_proxy import _replaceable, _create_module_attr_guardian, _rune_call_unchecked
from rune.runtime.metadata import (
    Reference,
    _BaseReference,
    StrWithMeta,
    IntWithMeta,
    NumberWithMeta,
    DateWithMeta,
    DateTimeWithMeta,
    TimeWithMeta,
)
from rune.runtime.native_registry import (
    _rune_attempt_register_native_functions,
    _rune_execute_native,
)
from rune.runtime.object_builder import ObjectBuilder
from rune.runtime.utils import (
    _if_cond_fn,
    _rune_add_to_list,
    _rune_all_elements,
    _rune_any_elements,
    _rune_attr_exists,
    _rune_check_one_of,
    _rune_contains,
    _rune_disjoint,
    _rune_filter,
    _rune_get_only_element,
    _rune_resolve_attr,
    _rune_resolve_attr_values,
    _rune_resolve_deep_attr,
    rune_sorted,
    _rune_str,
    _rune_zoned_date_time,
)


from runecontract.model.Party import Party
from runecontract.model.Trade import Trade



@_replaceable
@validate_call
def BookTrade(party: InstanceOf[Party]) -> Trade:
    """

    Parameters
    ----------
    party : runecontract.model.Party

    Returns
    -------
    result : runecontract.model.Trade

    """
    self = inspect.currentframe()

    party = _rune_cow(party)


    result = ObjectBuilder(Trade)
    result.parties = _rune_cow([])
    result.tags = _rune_cow([])
    _rune_add_to_list(result.parties, _rune_resolve_attr(self, "party"))
    result.buyer = Reference(_rune_resolve_attr(self, "party"))
    _rune_add_to_list(result.tags, "active")


    return result
