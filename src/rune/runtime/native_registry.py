"""module for managing functions with "native" implementation"""
import logging
from collections.abc import Callable
from importlib import import_module
from typing import Any

__all__ = ['rune_deregister_native', 'rune_register_native']

_logger = logging.getLogger(__name__)
_NATIVE_REGISTRY: dict[str, Callable] = {}


def _rune_execute_native(function_name: str, *args, **kwargs) -> Any:
    """Execute a registered native function by name."""
    if function := _NATIVE_REGISTRY.get(function_name):
        return function(*args, **kwargs)
    available = ", ".join(sorted(_NATIVE_REGISTRY))
    raise NotImplementedError(
        f"Function {function_name} doesn't have an implementation! "
        f"Available: {available or '<none>'}"
    )


def rune_register_native(function_name: str, function: Callable) -> None:
    """Register a native function implementation under the given name."""
    if not callable(function):
        raise TypeError(f"{function_name} must be callable, "
                        f"got {type(function).__name__}")
    _NATIVE_REGISTRY[function_name] = function


def rune_deregister_native(function_name: str) -> None:
    """Removes a native function implementation from the registry."""
    _NATIVE_REGISTRY.pop(function_name, None)


def _rune_attempt_register_native_functions(
    function_names: list[str],
    native_pacakge="rune.native",
    rune_namespace_prefix: str | None = 'finos',
    # the generator specifies only the module path and assumes that teh function
    # is named as the last module in the path
    rune_gen_name_conv=True,
) -> list[str]:
    """Attempt to import and register native implementations for named functions."""
    registered: list[str] = []
    if rune_namespace_prefix:
        native_pacakge = f'{rune_namespace_prefix}.{native_pacakge}'
    for function_name in function_names:
        parts = function_name.split('.')
        attr_name = parts[-1]
        if not rune_gen_name_conv:
            parts = parts[:-1]  # remove the function name from the path
        module_name = '.'.join([native_pacakge] + parts)
        try:
            module = import_module(module_name)
        except ModuleNotFoundError as exc:
            _logger.warning('Native function module import failed: %s', exc)
            continue

        native_impl = getattr(module, attr_name, None)
        if native_impl is None or not callable(native_impl):
            _logger.warning(
                'Ignored native function %s. It was either not found or it is '
                'not a callable', function_name)
            continue

        rune_register_native(function_name, native_impl)
        registered.append(function_name)

    return registered

# EOF
