#
# Copyright (c) 2023-2026 CLOUDRISK Limited and FT Advisory LLC
# SPDX-License-Identifier: Apache-2.0
#
from .version import __version__
from rune.runtime.base_data_class import BaseDataClass
rune_namespace_prefix=None

def rune_deserialize(
    rune_data,
    validate_model=True,
    check_rune_constraints=True,
    strict=False,
    raise_validation_errors=True,
):
    return BaseDataClass.rune_deserialize(
        rune_data,
        validate_model=validate_model,
        check_rune_constraints=check_rune_constraints,
        strict=strict,
        raise_validation_errors=raise_validation_errors,
        namespace_prefix=rune_namespace_prefix,
    )
