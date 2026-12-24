# pylint: disable=missing-module-docstring, invalid-name, line-too-long
import sys

from rune.runtime.func_proxy import _create_module_attr_guardian
from test.functions.specs.cdm._bundle import cdm_base_math_Abs as Abs

__all__ = ['Abs']

sys.modules[__name__].__class__ = _create_module_attr_guardian(sys.modules[__name__].__class__)
