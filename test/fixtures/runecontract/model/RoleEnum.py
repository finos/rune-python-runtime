#
# Copyright (c) 2023-2026 CLOUDRISK Limited and FT Advisory LLC
# SPDX-License-Identifier: Apache-2.0
#
# pylint: disable=missing-module-docstring, invalid-name, line-too-long
from enum import Enum
import rune.runtime.metadata

__all__ = ['RoleEnum']

class RoleEnum(rune.runtime.metadata._EnumWithMetaMixin, Enum):
    BUYER = "Buyer"
    SELLER = "Seller"
