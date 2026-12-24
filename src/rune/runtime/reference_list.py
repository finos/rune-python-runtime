# Copyright (c) 2023-2026 CLOUDRISK Limited and FT Advisory LLC
# SPDX-License-Identifier: Apache-2.0

'''List storage that keeps reference metadata with each occurrence.'''
import operator
from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING, Any, Self, SupportsIndex

from rune.runtime.metadata_list import _MetadataList

if TYPE_CHECKING:
    from rune.runtime.metadata import KeyType

__all__: list[str] = []


class _ReferenceList(_MetadataList):
    '''Expose targets as list items while retaining their reference key/type.

    Bare items inserted into the list are inline occurrences. Resolved references
    expose their targets immediately; unresolved tokens are bound by the model's
    normal reference-resolution lifecycle.
    '''

    def __init__(self, values: Iterable[Any] | None = None, **kwargs) -> None:
        self._references: list[tuple[str, KeyType] | None] = []
        super().__init__(values, **kwargs)

    def _entry(self, value: Any, reference=None, previous=None) -> tuple[Any, tuple[str, 'KeyType'] | None]:
        # Metadata imports this collection; defer the reverse import until use.
        from rune.runtime.metadata import (
            Reference,
            _BaseReference,
            _UnresolvedReference,
        )

        if isinstance(value, Reference):
            reference = (value.target_key, value.key_type)
            value = value.target
        if reference is not None:
            if self._owner is not None:
                self._owner._check_reference(self._field, value, reference[1], value, already_bound=True)
            return value, reference
        if isinstance(value, _BaseReference):
            if (self._owner is not None and isinstance(value, _UnresolvedReference)
                    and value._key_type.rune_ref_tag not in self._owner._reference_constraints(self._field)):
                raise ValueError(f'Ref of type {value._key_type} not allowed for {self._field}')
            return value, None
        return self._inline(value, previous), None

    def _reference_at(self, index: int) -> tuple[str, 'KeyType'] | None:
        '''Return the reference recorded for one occurrence, if any.'''
        return self._references[index]

    def _has_references(self) -> bool:
        '''Return whether any occurrence has a resolved reference key.'''
        return any(self._references)

    def _reference_items(self) -> Iterator[tuple[Any, tuple[str, 'KeyType']]]:
        '''Yield only targets with reference metadata.'''
        return ((value, reference) for value, reference in zip(self, self._references)
                if reference is not None)

    def _contained_values(self) -> Iterator[Any]:
        '''Yield inline entries without following reference edges.'''
        if not self._has_references():
            yield from self
        else:
            for value, reference in zip(self, self._references):
                if reference is None:
                    yield value

    def _bind(self, index: int, target: Any, key: str, key_type: 'KeyType') -> None:
        '''Replace a reference token with its target without losing its key.'''
        list.__setitem__(self, index, target)
        self._references[index] = (key, key_type)

    def _with_values(self, values: Iterable[Any]) -> Self:
        '''Keep occurrence metadata when validation replaces the item values.'''
        result = type(self)(converter=self._converter)
        list.extend(result, values)
        if len(result) != len(self):
            raise ValueError('Validation changed the length of a reference list')
        result._references = self._references.copy()
        return result

    def __getitem__(self, index):
        result = super().__getitem__(index)
        if isinstance(index, slice):
            result._references = self._references[index]  # type: ignore
        return result

    def __setitem__(self, index, value) -> None:
        if isinstance(index, slice):
            value = self._transfer(value)
            if isinstance(value, _ReferenceList):
                entries = [self._entry(item, ref) for item, ref in zip(value, value._references)]
            else:
                entries = [self._entry(item) for item in value]
            items = [item for item, _ in entries]
            references = [ref for _, ref in entries]
            with self._adopting(items, references):
                list.__setitem__(self, index, items)
                self._references[index] = references
        else:
            index = operator.index(index)
            previous = self[index] if self._reference_at(index) is None else None
            value, reference = self._entry(value, previous=previous)
            with self._adopting((value,), (reference,)):
                list.__setitem__(self, index, value)
                self._references[index] = reference

    def __delitem__(self, index) -> None:
        super().__delitem__(index)
        del self._references[index]

    def append(self, value: Any) -> None:
        '''Append an inline value or reference occurrence.'''
        value, reference = self._entry(value)
        with self._adopting((value,), (reference,)):
            list.append(self, value)
            self._references.append(reference)

    def insert(self, index: SupportsIndex, value: Any) -> None:
        '''Insert an inline value or reference occurrence.'''
        index = operator.index(index)
        value, reference = self._entry(value)
        with self._adopting((value,), (reference,)):
            list.insert(self, index, value)
            self._references.insert(index, reference)

    def pop(self, index: SupportsIndex = -1) -> Any:
        '''Remove and return a target as a bare value.'''
        index = operator.index(index)
        result = super().pop(index)
        self._references.pop(index)
        return result

    def remove(self, value: Any) -> None:
        '''Remove the first matching occurrence and its metadata.'''
        del self[self.index(value)]

    def clear(self) -> None:
        '''Remove every occurrence.'''
        super().clear()
        self._references.clear()

    def _remove_none(self) -> None:
        '''Remove None entries while preserving occurrence metadata.'''
        values = []
        references = []
        for value, reference in zip(self, self._references):
            if value is not None:
                values.append(value)
                references.append(reference)
        list.__setitem__(self, slice(None), values)
        self._references = references

    def reverse(self) -> None:
        '''Reverse values and their reference metadata together.'''
        super().reverse()
        self._references.reverse()

    def sort(self, *, key=None, reverse: bool = False) -> None:
        '''Sort occurrences without separating values from their metadata.'''
        entries = list(zip(self, self._references))
        entries.sort(key=lambda entry: key(entry[0]) if key is not None else entry[0],
                     reverse=reverse)
        list.__setitem__(self, slice(None), [value for value, _ in entries])
        self._references[:] = [ref for _, ref in entries]

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        result = super().__deepcopy__(memo)
        result._references = self._references.copy()
        return result

    def __imul__(self, count: SupportsIndex) -> Self:
        count = operator.index(count)
        super().__imul__(count)
        self._references *= count
        return self
