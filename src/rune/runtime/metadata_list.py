# Copyright (c) 2023-2026 CLOUDRISK Limited and FT Advisory LLC
# SPDX-License-Identifier: Apache-2.0

'''Mutable storage for lists with a generated metadata validator.'''
from __future__ import annotations

import copy
import operator
from collections.abc import Iterable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from typing import TYPE_CHECKING, Any, Self, SupportsIndex

__all__: list[str] = []

if TYPE_CHECKING:
    from rune.runtime.base_data_class import BaseDataClass
    from rune.runtime.metadata import _MetadataRule


def _watch_new_keys(undo: ExitStack, owner: BaseDataClass, incoming: dict) -> None:
    '''Only new entries can be merged. A scoped key can stop below the root.'''
    from rune.runtime.metadata import _RUNE_OBJ_MAPS

    parent = owner
    seen = set()
    while parent is not None:
        if id(parent) in seen:
            raise ValueError('Cycle in Rune containment parents')
        seen.add(id(parent))
        maps = parent.__dict__.get(_RUNE_OBJ_MAPS)
        if maps is None:
            undo.callback(parent.__dict__.pop, _RUNE_OBJ_MAPS, None)  # type: ignore
        else:
            for kind, additions in incoming.items():
                if kind not in maps:
                    undo.callback(maps.pop, kind, None)
                else:
                    for key in additions:
                        if key not in maps[kind]:
                            undo.callback(maps[kind].pop, key, None)
        parent = parent._get_rune_parent()


class _MetadataList(list):
    '''Convert incoming items only. Copies retain the rule but have no owner.'''

    def __init__(self, values: Iterable[Any] | None = None, *, converter: _MetadataRule | None = None,
                 owner: BaseDataClass | None = None, field: str = '') -> None:
        super().__init__()
        self._converter = converter
        self._owner = owner
        self._field = field
        if values is not None:
            self.extend(values)

    def _inline(self, value: Any, previous: Any = None) -> Any:
        if self._converter is None:
            return value
        from rune.runtime.metadata import _BaseReference

        if isinstance(value, _BaseReference):
            # Match the field permission error used for a batch of references.
            raise ValueError(f'Reference not allowed for {self._field}')  # noqa: TRY004
        return self._converter._convert(value, previous)

    @staticmethod
    def _transfer(values: Iterable[Any]) -> Iterable[Any]:
        '''Read occurrence records before iteration through a COW source loses them.'''
        from rune.runtime.reference_list import _ReferenceList
        from rune.runtime.utils import _rune_unwrap_proxy

        current = _rune_unwrap_proxy(values)
        return current if isinstance(current, _ReferenceList) else values

    def _batch(self, values: Iterable[Any]) -> list:
        from rune.runtime.reference_list import _ReferenceList

        values = self._transfer(values)
        if isinstance(values, _ReferenceList) and values._has_references():
            raise ValueError(f'Reference not allowed for {self._field}')
        return [self._inline(value) for value in values]

    @contextmanager
    def _adopting(self, children: Sequence[Any], references: Sequence[Any] | None = None) -> Iterator[None]:
        '''Roll back parent and registry changes if any child or the write fails.'''
        owner = self._owner
        if owner is None or not children:
            yield
            return
        from rune.runtime.metadata import (
            _PARENT_PROP,
            _RUNE_OBJ_MAPS,
            _BaseMetaDataMixin,
        )

        with ExitStack() as undo:
            for index, child in enumerate(children):
                if references is not None and references[index] is not None:
                    continue
                if not isinstance(child, _BaseMetaDataMixin) or child._get_rune_parent() is not None:
                    continue
                state = child.__dict__
                undo.callback(state.pop, _PARENT_PROP, None)
                if (maps := state.get(_RUNE_OBJ_MAPS)) is not None:
                    # Parent wiring consumes the child's maps, including scoped keys.
                    undo.callback(state.__setitem__, _RUNE_OBJ_MAPS, maps.copy())
                    if maps:
                        _watch_new_keys(undo, owner, maps)
                child._set_rune_parent(owner)
            yield
            undo.pop_all()
        if owner.__dict__.get(self._field) is self:
            owner.__pydantic_fields_set__.add(self._field)

    def append(self, value: Any) -> None:
        value = self._inline(value)
        with self._adopting((value,)):
            list.append(self, value)

    def insert(self, index: SupportsIndex, value: Any) -> None:
        index = operator.index(index)
        value = self._inline(value)
        with self._adopting((value,)):
            list.insert(self, index, value)

    def extend(self, values: Iterable[Any]) -> None:
        self[len(self):] = values

    def __setitem__(self, index, value) -> None:
        if isinstance(index, slice):
            items = self._batch(value)
            with self._adopting(items):
                list.__setitem__(self, index, items)
        else:
            index = operator.index(index)
            value = self._inline(value, self[index])
            with self._adopting((value,)):
                list.__setitem__(self, index, value)

    def __getitem__(self, index):
        values = list.__getitem__(self, index)
        if not isinstance(index, slice):
            return values
        result = type(self)(converter=self._converter)
        list.extend(result, values)
        return result

    def copy(self) -> Self:
        return self[:]  # type: ignore

    def __copy__(self) -> Self:
        return self.copy()

    def __reduce_ex__(self, protocol):
        '''Restore raw items as state, after pickle has memoized the list.'''
        return type(self), (), (self.__dict__, list(self))

    def __setstate__(self, state):
        attributes, values = state
        self.__dict__.update(attributes)
        list.extend(self, values)

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        # A model deepcopy has already memoized the detached owner. Copying
        # just a list must not attach future appends to the original model.
        result = type(self)(converter=self._converter, owner=memo.get(id(self._owner)),
                            field=self._field)
        memo[id(self)] = result
        list.extend(result, (copy.deepcopy(value, memo) for value in self))
        return result

    def __iadd__(self, values: Iterable[Any]) -> Self:
        self.extend(values)
        return self

    def __add__(self, values: list) -> Self:
        if not isinstance(values, list):
            return NotImplemented
        result = self.copy()
        result.extend(values)
        return result

    def __radd__(self, values: list) -> Self:
        if not isinstance(values, list):
            return NotImplemented
        result = self.copy()
        result[:0] = values
        return result

    def __imul__(self, count: SupportsIndex) -> Self:
        list.__imul__(self, count)
        return self

    def __mul__(self, count: SupportsIndex) -> Self:
        result = self.copy()
        result *= count
        return result

    __rmul__ = __mul__
