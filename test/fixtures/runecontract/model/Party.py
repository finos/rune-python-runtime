#
# Copyright (c) 2023-2026 CLOUDRISK Limited and FT Advisory LLC
# SPDX-License-Identifier: Apache-2.0
#
# pylint: disable=unused-import
def __getattr__(name: str):
    if name == 'Party':
        import runecontract._bundle as _b
        _v = _b.runecontract_model_Party
        globals()['Party'] = _v
        return _v
    raise AttributeError(name)

# EOF
