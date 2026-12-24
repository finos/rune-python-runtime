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

import runecontract.model.RoleEnum


class runecontract_model_Trade(BaseDataClass):
    model_config = ConfigDict(defer_build=True)
    _FQRTN: ClassVar[str] = 'runecontract.model.Trade'
    parties: None = Field(..., description='', min_length=1)
    buyer: None = Field(None, description='')
    agents: None = Field(None, description='')
    payment: None = Field(None, description='')
    tags: list[str | None] = Field(..., description='', min_length=1)

    _KEY_REF_CONSTRAINTS = {
        'buyer': {'@key', '@key:external', '@ref', '@ref:external'},
        'agents': {'@key', '@key:external', '@ref', '@ref:external'}
    }

    @_rune_condition
    def condition_0_RequiredTag(self):
        item = self
        return _rune_contains(_rune_resolve_attr(self, "tags"), "active")

    @_rune_condition
    def condition_1_ForbiddenTags(self):
        item = self
        return _rune_disjoint(_rune_resolve_attr(self, "tags"), ["closed", "cancelled"])


class runecontract_model_Party(BaseDataClass):
    model_config = ConfigDict(defer_build=True)
    _ALLOWED_METADATA = {'@key', '@key:external'}
    _FQRTN: ClassVar[str] = 'runecontract.model.Party'
    name: Annotated[StrWithMeta, StrWithMeta._serializer(), StrWithMeta._validator(('@scheme', ))] = Field(..., description='')
    previousTrade: None = Field(None, description='')
    role: Annotated[Optional[runecontract.model.RoleEnum.RoleEnum], runecontract.model.RoleEnum.RoleEnum._serializer(), runecontract.model.RoleEnum.RoleEnum._validator(('@scheme', ))] = Field(None, description='')


class runecontract_model_Dealer(runecontract_model_Party):
    model_config = ConfigDict(defer_build=True)
    _FQRTN: ClassVar[str] = 'runecontract.model.Dealer'
    desk: str = Field(..., description='')


# Standalone type imports (deferred to avoid circular import at bundle load time)
from runecontract.model.Payment import Payment


# Phase 2: Delayed Annotation Updates
runecontract_model_Trade.model_fields["parties"].annotation = list[runecontract_model_Party | None]
runecontract_model_Trade.__annotations__["parties"] = Annotated[list[runecontract_model_Party | None], runecontract_model_Party._serializer(), runecontract_model_Party._validator(('@key', '@key:external'))]
runecontract_model_Trade.model_fields["parties"].metadata += [runecontract_model_Party._serializer(), runecontract_model_Party._validator(('@key', '@key:external'))]
runecontract_model_Trade.model_fields["buyer"].annotation = Optional[runecontract_model_Party | _BaseReference]
runecontract_model_Trade.__annotations__["buyer"] = Annotated[Optional[runecontract_model_Party | _BaseReference], runecontract_model_Party._serializer(), runecontract_model_Party._validator(('@key', '@key:external', '@ref', '@ref:external'))]
runecontract_model_Trade.model_fields["buyer"].metadata += [runecontract_model_Party._serializer(), runecontract_model_Party._validator(('@key', '@key:external', '@ref', '@ref:external'))]
runecontract_model_Trade.model_fields["agents"].annotation = Optional[list[runecontract_model_Party | _BaseReference | None]]
runecontract_model_Trade.__annotations__["agents"] = Annotated[Optional[list[runecontract_model_Party | _BaseReference | None]], runecontract_model_Party._serializer(), runecontract_model_Party._validator(('@key', '@key:external', '@ref', '@ref:external'))]
runecontract_model_Trade.model_fields["agents"].metadata += [runecontract_model_Party._serializer(), runecontract_model_Party._validator(('@key', '@key:external', '@ref', '@ref:external'))]
runecontract_model_Trade.model_fields["payment"].annotation = Optional[Payment]
runecontract_model_Trade.__annotations__["payment"] = Annotated[Optional[Payment], Payment._serializer(), Payment._validator()]
runecontract_model_Trade.model_fields["payment"].metadata += [Payment._serializer(), Payment._validator()]
runecontract_model_Party.model_fields["previousTrade"].annotation = Optional[runecontract_model_Trade]
runecontract_model_Party.__annotations__["previousTrade"] = Annotated[Optional[runecontract_model_Trade], runecontract_model_Trade._serializer(), runecontract_model_Trade._validator()]
runecontract_model_Party.model_fields["previousTrade"].metadata += [runecontract_model_Trade._serializer(), runecontract_model_Trade._validator()]
runecontract_model_Dealer.model_fields["previousTrade"].annotation = Optional[runecontract_model_Trade]
runecontract_model_Dealer.__annotations__["previousTrade"] = Annotated[Optional[runecontract_model_Trade], runecontract_model_Trade._serializer(), runecontract_model_Trade._validator()]
runecontract_model_Dealer.model_fields["previousTrade"].metadata += [runecontract_model_Trade._serializer(), runecontract_model_Trade._validator()]


# Phase 3: Rebuild
runecontract_model_Trade.model_rebuild(force=True)
runecontract_model_Party.model_rebuild(force=True)
runecontract_model_Dealer.model_rebuild(force=True)


sys.modules[__name__].__class__ = _create_module_attr_guardian(sys.modules[__name__].__class__)


# EOF
