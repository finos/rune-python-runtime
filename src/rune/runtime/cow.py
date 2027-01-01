"""Copy-on-write wrappers for Rune function parameters."""
from __future__ import annotations

import copy
import operator
from collections.abc import Callable, MutableMapping, MutableSequence, MutableSet
from functools import cached_property
from typing import Any
from weakref import WeakValueDictionary

from rune.runtime.base_data_class import BaseDataClass
from rune.runtime.metadata import KeyType, Reference, _BaseMetaDataMixin
from rune.runtime.metadata_list import _MetadataList
from rune.runtime.object_builder import ObjectBuilder
from rune.runtime.reference_list import _ReferenceList
from rune.runtime.utils import _rune_mangle_name, _rune_resolve_attr

__all__: list[str] = []


def _clone_for_write(value: Any, memo: dict[int, Any] | None = None) -> Any:
    """Create a detached copy when a mutable value is first written."""
    if isinstance(value, BaseDataClass):
        result = value.model_copy(deep=True) if memo is None else copy.deepcopy(value, memo)
        _isolate_inline_children(result, set())
        return result
    return copy.deepcopy(value, memo)


def _has_keys_or_refs(value: Any) -> bool:
    """Splitting this subtree could duplicate a key or disconnect a reference."""
    if not isinstance(value, _BaseMetaDataMixin):
        return False
    if any(value.get_meta(kind._key_tag) for kind in KeyType):
        return True
    if not isinstance(value, BaseDataClass):
        return False
    if value._get_rune_refs_container():
        return True
    for name in type(value)._reference_fields():
        items = value.__dict__.get(name)
        if isinstance(items, _ReferenceList) and items._has_references():
            return True
    return any(_has_keys_or_refs(child) for child in value._contained_values())


def _isolate_inline_children(owner: BaseDataClass, seen: set[int]) -> None:
    """Undo sharing preserved by deepcopy between independent inline occurrences."""
    fields = type(owner)._containment_fields()
    if not fields:
        return

    def isolate(child: BaseDataClass) -> BaseDataClass:
        # One parent link can only describe one container. Within that
        # container, the same child can also occur in several fields or slots.
        parent = child._get_rune_parent()
        if (parent is not owner or id(child) in seen) and not _has_keys_or_refs(child):
            if parent is None:
                child._set_rune_parent(owner)
            else:
                # Reuse the detached owner instead of copying the ancestor chain.
                child = copy.deepcopy(child, {id(parent): owner})
        if id(child) not in seen:
            seen.add(id(child))
            _isolate_inline_children(child, seen)
        return child

    refs = owner._get_rune_refs_container()
    for name in fields:
        if name in refs:
            continue
        value = owner.__dict__.get(name)
        if isinstance(value, BaseDataClass):
            owner.__dict__[name] = isolate(value) # type: ignore
        elif isinstance(value, list):
            # Direct assignment can reuse the list itself across model fields.
            if type(value) is list:
                if id(value) in seen:
                    value = owner.__dict__[name] = value.copy() # type: ignore
                seen.add(id(value))
            for index, child in enumerate(value):
                if not isinstance(child, BaseDataClass):
                    continue
                if isinstance(value, _ReferenceList) and value._reference_at(index) is not None:
                    continue
                detached = isolate(child)
                if detached is not child:
                    # Keep list occurrence metadata and the model's fields-set intact.
                    list.__setitem__(value, index, detached)


def _rebind_references(owner: BaseDataClass | None, value: Any, borrowed: _BorrowedModels) -> Any:
    """Resolve only incoming occurrences against the detached graph."""
    if isinstance(value, Reference):
        target = borrowed._resolve(owner, value.target, value.target_key, value.key_type)
        if target is value.target:
            return value
        rebound = copy.copy(value)
        rebound.target = target
        return rebound
    if isinstance(value, _ReferenceList):
        targets = {}
        for item, reference in value._reference_items():
            target = borrowed._resolve(owner, item, *reference)
            if target is not item:
                targets[id(item)] = target
        # A transferred batch can also contain the same target inline.
        # Keep each occurrence's original flag, including the inline ones.
        if targets:
            return value._with_values(targets.get(id(item), item) for item in value)
        return value
    if isinstance(value, (list, tuple)) and any(isinstance(item, Reference) for item in value):
        return [_rebind_references(owner, item, borrowed) for item in value]
    return value


def _wrap_child(value: Any, on_write: Callable[[Any], Any] | None) -> Any:
    """Wrap mutable child values and pass through immutable values."""
    if isinstance(value, _COWBase):
        return value
    if isinstance(value, list):
        return _COWList(value, on_write=on_write)
    if isinstance(value, dict):
        return _COWDict(value, on_write=on_write)
    if isinstance(value, set):
        return _COWSet(value, on_write=on_write)
    if isinstance(value, ObjectBuilder):
        return _COWBuilder(value, on_write=on_write)
    if isinstance(value, BaseDataClass):
        return _COWObject(value, on_write=on_write)
    return value


class _BorrowedModels(WeakValueDictionary[int, BaseDataClass]):
    """Remember caller-owned models across replacements of a list."""

    @cached_property
    def _detached(self) -> WeakValueDictionary[int, BaseDataClass]:
        """Copies of external targets are absent from the draft's containment registry."""
        return WeakValueDictionary()

    def _resolve(self, owner: BaseDataClass | None, target: Any, key: str, kind: KeyType) -> Any:
        """Keep a local target canonical, or borrow the incoming target until a write."""
        if owner is not None:
            try:
                return owner.get_object_by_key(key, kind)
            except KeyError:
                pass
        if id(target) not in self._detached:
            self._remember(target, owner)
        return target

    def _remember(self, values, owner) -> None:
        if isinstance(values, _ReferenceList):
            values = values._contained_values()
        elif not isinstance(values, (list, tuple)):
            values = (values,)
        for item in values:
            if isinstance(item, BaseDataClass) and (owner is None or item._get_rune_parent() is not owner):
                self[id(item)] = item


class _COWBase:
    """Shared mechanics for COW wrappers."""

    _original: Any
    _shadow: Any | None
    _on_write: Callable[[Any], Any] | None

    def __init__(self, original: Any, on_write: Callable[[Any], Any] | None = None,
                 writable_target: Callable[[], Any] | None = None,
                 read_target: Callable[[], Any] | None = None):
        self._original = original
        self._shadow = None
        self._on_write = on_write
        self._writable_target = writable_target
        self._read_target = read_target

    @cached_property
    def _borrowed(self) -> _BorrowedModels:
        return _BorrowedModels()

    def _current(self) -> Any:
        if self._shadow is None and self._read_target is not None:
            return self._read_target()
        return self._shadow if self._shadow is not None else self._original

    def _ensure_shadow(self) -> Any:
        if self._shadow is None and self._writable_target is not None:
            self._shadow = self._writable_target()
        if self._shadow is None:
            self._shadow = _clone_for_write(self._original)
            if self._on_write is not None:
                self._on_write(self._shadow)
        return self._shadow

    def _mark_written(self) -> None:
        if self._on_write is not None:
            self._on_write(self._current())

    def _unlink(self) -> None:
        """Keep saved proxies usable without reading or writing a replacement field."""
        self._read_target = None
        self._writable_target = None
        self._on_write = None

    def _unwrap(self) -> Any:
        return self._current()

    def __bool__(self) -> bool:
        return bool(self._current())


class _COWObject(_COWBase):
    """Proxy for mutable model/object instances."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._children: dict[str, _COWBase] = {}
        self._assigned: set[str] = set()

    def __getattr__(self, name: str) -> Any:
        return self._wrap_attr(name, getattr(self._current(), name))

    def _wrap_attr(self, name: str, value: Any) -> Any:
        # The parent's first write copies the whole graph, including this
        # field. Mutate that copy directly, even on subsequent fresh lookups.
        def current():
            return getattr(self._current(), name)

        def writable():
            return getattr(self._ensure_shadow(), name)

        def written(_value):
            self._current().__pydantic_fields_set__.add(name)
            self._mark_written()

        # Original model lists already belong to the graph copied by the parent.
        # Copying them again would also copy their children's parent links.
        model_list = (type(value) is list and name not in self._assigned
                      and name in type(self._current())._containment_fields())
        if (isinstance(value, _MetadataList) or model_list
                or isinstance(value, BaseDataClass) and name not in self._current()._get_rune_refs_container()):
            # Reuse the detached target even if another field was written first.
            # Models assigned after detachment still need a copy on first write.
            child = self._children.get(name)
            if child is None or child._current() is not value:
                if isinstance(value, list):
                    child = _COWList(value, on_write=written, writable_target=writable, read_target=current,
                                     model_owner=self if model_list else None)
                    if isinstance(value, _ReferenceList):
                        child._borrowed = self._borrowed
                elif name not in self._assigned:
                    child = _COWObject(value, on_write=written, writable_target=writable, read_target=current)
                else:
                    child = _COWObject(value, on_write=lambda new_value: self._set_attr(name, new_value))
                self._children[name] = child
            return child
        return _wrap_child(value, lambda new_value: self._set_attr(name, new_value))

    def __setattr__(self, name: str, value: Any) -> None:
        if name.startswith("_"):
            object.__setattr__(self, name, value)
            return
        if isinstance(value, _COWList) and value._current() is getattr(self._current(), name, None):
            # The in-place += operation has already notified this parent.
            return
        # Resolve sibling proxies against the detached graph.
        self._ensure_shadow()
        self._set_attr(name, _rune_unwrap(value))
        self._assigned.add(name)
        if (previous := self._children.pop(name, None)) is not None:
            previous._unlink()

    def __delattr__(self, name: str) -> None:
        shadow = self._ensure_shadow()
        delattr(shadow, name)
        if (previous := self._children.pop(name, None)) is not None:
            previous._unlink()
        self._mark_written()

    def _set_attr(self, name: str, value: Any) -> Any:
        shadow = self._ensure_shadow()
        if name in type(shadow)._reference_fields():
            value = _rebind_references(shadow, value, self._borrowed)
            if isinstance(value, (list, tuple)):
                # Record caller ownership before the setter wires parents.
                self._borrowed._remember(value, shadow)
        setattr(shadow, name, value)
        self._mark_written()
        return getattr(shadow, name)

    def _rune_get_attr(self, attrib: str) -> Any:
        """Resolver hook used by _rune_resolve_attr."""
        return self._wrap_attr(attrib, getattr(self._current(), attrib, None))

    def __repr__(self) -> str:
        return f"COWObject({self._current()!r})"


class _COWBuilder(_COWBase):
    """Proxy for ObjectBuilder instances with copy-on-write semantics."""

    def __getattr__(self, name: str) -> Any:
        key = _rune_mangle_name(name)
        target = self._current()
        if key in target._data:  # pylint: disable=protected-access
            value = target._data[key]  # pylint: disable=protected-access
            return _wrap_child(
                value, lambda new_value, key=key: self._set_key(key, new_value)
            )
        return _COWBuilderPath(self, [key])

    def __setattr__(self, name: str, value: Any) -> None:
        if name.startswith("_"):
            object.__setattr__(self, name, value)
            return
        self._set_key(_rune_mangle_name(name), _rune_unwrap(value))

    def __getitem__(self, key):
        current = self._current()
        value = current[key]
        return _wrap_child(value, lambda new_value: self._set_item(key, new_value))

    def __setitem__(self, key, value) -> None:
        self._set_item(key, _rune_unwrap(value))

    def _set_item(self, key: str, value: Any) -> None:
        shadow = self._ensure_shadow()
        shadow[key] = value
        self._mark_written()

    def _set_key(self, key: str, value: Any) -> None:
        shadow = self._ensure_shadow()
        shadow._data[key] = value  # pylint: disable=protected-access
        self._mark_written()

    def _set_path_value(self, path: list[str], key: str, value: Any) -> None:
        shadow = self._ensure_shadow()
        node = shadow
        for segment in path:
            child = node._data.get(segment)  # pylint: disable=protected-access
            if not isinstance(child, ObjectBuilder):
                child = ObjectBuilder()
                node._data[segment] = child  # pylint: disable=protected-access
            node = child
        node._data[key] = value  # pylint: disable=protected-access
        self._mark_written()

    def _rune_get_attr(self, attrib: str) -> Any:
        target = self._current()
        value = target._data.get(attrib)  # pylint: disable=protected-access
        return _wrap_child(
            value, lambda new_value, key=attrib: self._set_key(key, new_value)
        )

    def to_dict(self) -> dict[str, Any]:
        return _rune_unwrap(self).to_dict()

    def to_model(self) -> BaseDataClass:
        return _rune_unwrap(self).to_model()

    def __repr__(self) -> str:
        return f"COWBuilder({self._current()!r})"


class _COWBuilderPath:
    """Autovivifying path helper for missing ObjectBuilder attributes."""

    __slots__ = ("_path", "_root")

    _root: _COWBuilder
    _path: list[str]

    def __init__(self, root: _COWBuilder, path: list[str]):
        object.__setattr__(self, "_root", root)
        object.__setattr__(self, "_path", path)

    def __getattr__(self, name: str):
        key = _rune_mangle_name(name)
        return _COWBuilderPath(self._root, self._path + [key])

    def __setattr__(self, name: str, value: Any) -> None:
        if name in self.__slots__:
            object.__setattr__(self, name, value)
            return
        key = _rune_mangle_name(name)
        self._root._set_path_value(self._path, key, _rune_unwrap(value))


class _COWList(_COWBase, MutableSequence):
    """List wrapper with copy-on-write behavior."""

    def __init__(self, *args, model_owner: _COWObject | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._model_owner = model_owner
        # Track inline reads only while the caller holds the proxy.
        # After detachment each slot retains its proxy's ownership state.
        self._pending: WeakValueDictionary[int, _COWObject] | None = None
        self._slots: list[_COWObject | None] | None = None

        # References share assignment state even if the first slot is removed.
        self._aliases: dict[int, _COWObject] = {}

    def _unlink(self) -> None:
        super()._unlink()
        self._model_owner = None

    def _ensure_shadow(self) -> Any:
        shadow = super()._ensure_shadow()
        # Bind retained item proxies before an insert, replacement or reorder
        # can give their old index to a different child.
        if self._pending:
            if self._slots is None:
                self._slots = [None] * len(shadow) # type: ignore
            for index, proxy in self._pending.items():
                item = shadow[index]
                proxy._shadow = item
                self._slots[index] = proxy # type: ignore
                if self._aliases.pop(id(proxy._original), None) is not None:
                    self._aliases[id(item)] = proxy
            self._pending = None
        return shadow

    def _detach_inline(self, index: int, proxy: _COWObject) -> BaseDataClass:
        """Copy just the edited occurrence of a caller-owned inline item."""
        slots = self._slots
        assert slots is not None
        # A saved item may have moved or been removed since the lookup.
        if index >= len(slots) or slots[index] is not proxy:
            try:
                index = slots.index(proxy)
            except ValueError:
                return _clone_for_write(proxy._original)
        shadow = self._ensure_shadow()
        if isinstance(shadow, _ReferenceList):
            return self._detach_item(shadow, proxy._original, [index])
        item = _clone_for_write(proxy._original)
        if self._model_owner is not None and not _has_keys_or_refs(item):
            item._set_rune_parent(self._model_owner._current())
        shadow[index] = item
        return item

    def _detach_item(self, shadow: _ReferenceList, target: BaseDataClass, positions: list[int]) -> BaseDataClass:
        """Replace one inline occurrence or all aliases without changing reference flags."""
        # A reference alone does not make its target a containment child.
        owner = shadow._owner if any(shadow._reference_at(pos) is None for pos in positions) else None
        parent = target._get_rune_parent()
        memo = {id(parent): owner} if parent is not None else {}
        detached = _clone_for_write(target, memo)
        if (proxy := self._aliases.pop(id(target), None)) is not None and positions:
            self._aliases[id(detached)] = proxy
        if owner is None:
            # The caller's parent and its key registry were excluded from the copy.
            detached._register_keys(detached._serialise_meta())
            self._borrowed._detached[id(detached)] = detached
        else:
            for kind in KeyType:
                if key := target.get_meta(kind._key_tag):
                    registry = owner._get_object_map(kind)
                    if registry.get(key, target) is target:
                        registry[key] = detached
        for pos in positions:
            list.__setitem__(shadow, pos, detached)
        return detached

    def __len__(self) -> int:
        return len(self._current())

    # Use MutableSequence's index-based iteration. A write between yields
    # can replace the entire list, so each lookup must read the current one.
    def __getitem__(self, index): # pyright: ignore[reportIncompatibleMethodOverride]
        current = self._current()
        if not isinstance(index, slice):
            index = operator.index(index)
        value = current[index]
        if (isinstance(index, slice) or not isinstance(value, BaseDataClass)
                or (self._model_owner is None and not isinstance(current, _ReferenceList))):
            return _wrap_child(value, lambda new_value: self._set_child(index, new_value))

        if index < 0:
            index += len(current)
        if self._slots is not None and (proxy := self._slots[index]) is not None:
            return proxy
        if (proxy := self._aliases.get(id(value))) is not None:
            return proxy

        def written(_):
            self._mark_written()

        references = isinstance(current, _ReferenceList)
        keyed = references and any(value.get_meta(kind._key_tag) for kind in KeyType)
        borrowed = (references or self._shadow is not None) and id(value) in self._borrowed
        if borrowed or self._shadow is not None:
            def writable():
                if not borrowed:
                    return value
                if keyed:
                    shadow = self._ensure_shadow()
                    positions = [pos for pos, item in enumerate(shadow) if item is value]
                    return self._detach_item(shadow, value, positions)
                return self._detach_inline(index, proxy) # pyright: ignore[reportArgumentType]

            if self._slots is None:
                self._slots = [None] * len(current) # pyright: ignore[reportAttributeAccessIssue]
            proxy = self._slots[index] = _COWObject(value, on_write=written, writable_target=writable) # pyright: ignore[reportOptionalSubscript]
        else:
            if self._pending is None:
                self._pending = WeakValueDictionary()
            if (proxy := self._pending.get(index)) is not None:
                return proxy
            proxy = _COWObject(value, on_write=written, writable_target=lambda: self._ensure_shadow()[index])
            self._pending[index] = proxy
        # A keyed target and its references already have one identity,
        # even when several aliases are saved before the first write.
        if keyed:
            self._aliases[id(value)] = proxy
        return proxy

    def __setitem__(self, index, value) -> None:
        self._set_item(index, value)

    def __delitem__(self, index) -> None:
        shadow = self._ensure_shadow()
        del shadow[index]
        if self._slots is not None:
            del self._slots[index]
        self._discard_removed_aliases(shadow)
        self._mark_written()

    def _discard_removed_aliases(self, shadow) -> None:
        """Retain assignment state only while at least one occurrence remains."""
        if self._aliases:
            for target_id in self._aliases.keys() - {id(item) for item in shadow}:
                del self._aliases[target_id]

    def reverse(self) -> None:
        if self._model_owner is None and not isinstance(self._current(), _ReferenceList):
            return super().reverse()
        if self._model_owner is not None and len(self) < 2:
            return
        self._ensure_shadow().reverse()
        if self._slots is not None:
            self._slots.reverse()
        self._mark_written()

    def insert(self, index: int, value: Any) -> None:
        shadow = self._ensure_shadow()
        shadow.insert(index, self._incoming(shadow, _rune_unwrap(value)))
        if self._slots is not None:
            self._slots.insert(index, None)
        self._mark_written()

    def _incoming(self, shadow, value):
        if isinstance(shadow, _ReferenceList):
            value = _rebind_references(shadow._owner, value, self._borrowed)
            self._borrowed._remember(value, shadow._owner)
        elif self._model_owner is not None:
            # Plain model lists can also receive caller-owned items after detachment.
            owner = self._model_owner._current()
            if (isinstance(value, BaseDataClass) and value._get_rune_parent() is owner
                    and not _has_keys_or_refs(value)):
                # A draft item inserted again must not follow writes to its original slot.
                return _clone_for_write(value, {id(owner): owner})
            self._borrowed._remember(list(value) if isinstance(value, _ReferenceList) else value, None)
        return value

    def extend(self, values) -> None:
        if not isinstance(self._current(), _MetadataList):
            return super().extend(values)
        if isinstance(values, MutableSequence) and not values:
            return
        shadow = self._ensure_shadow()
        if isinstance(values, _COWList):
            values = values._current()
        if isinstance(values, _ReferenceList):
            incoming = values
        else:
            incoming = [_rune_unwrap(value) for value in values]
        shadow.extend(self._incoming(shadow, incoming))
        if self._slots is not None:
            self._slots.extend([None] * (len(shadow) - len(self._slots)))
        self._mark_written()

    def _set_child(self, index, value: Any) -> None:
        '''Keep reference intent when a contained object's COW proxy changes.'''
        shadow = self._ensure_shadow()
        if not isinstance(index, slice) and shadow[index] is value:
            self._mark_written()
            return
        reference = (shadow._reference_at(index)
                     if isinstance(shadow, _ReferenceList) and not isinstance(index, slice)
                     else None)
        if reference is not None:
            shadow._bind(index, _rune_unwrap(value), *reference)  # type: ignore
        else:
            self._replace(shadow, index, _rune_unwrap(value))
        self._mark_written()

    def _replace(self, shadow, index, value):
        # For a self-slice, compute the replacement length before changing the list.
        slots = self._slots
        replacement = [None] * len(value) if slots is not None and isinstance(index, slice) else None
        shadow[index] = value
        if slots is not None:
            slots[index] = replacement # type: ignore
        self._discard_removed_aliases(shadow)

    def _set_item(self, index, value: Any) -> None:
        shadow = self._ensure_shadow()
        value = _rune_unwrap(value)
        if (isinstance(index, slice) and not isinstance(value, (list, tuple))
                and (isinstance(shadow, _ReferenceList) or self._model_owner is not None)):
            # Track each incoming model before the slice consumes an iterator.
            value = [_rune_unwrap(item) for item in value]
        self._replace(shadow, index, self._incoming(shadow, value))
        self._mark_written()

    def _rune_get_attr(self, attrib: str) -> Any:
        # Mirrors _rune_resolve_attr list flattening semantics.
        res = []
        for elem in self._current():
            elem_value = _rune_resolve_attr(elem, attrib)
            if elem_value is None:
                continue
            if isinstance(elem_value, (list, tuple)):
                res.extend(elem_value)
            else:
                res.append(elem_value)
        return res if res else None

    def __repr__(self) -> str:
        return f"COWList({self._current()!r})"


class _COWDict(_COWBase, MutableMapping):
    """Dict wrapper with copy-on-write behavior."""

    def __getitem__(self, key):
        current = self._current()
        value = current[key]
        return _wrap_child(value, lambda new_value: self._set_item(key, new_value))

    def __setitem__(self, key, value) -> None:
        self._set_item(key, _rune_unwrap(value))

    def __delitem__(self, key) -> None:
        shadow = self._ensure_shadow()
        del shadow[key]
        self._mark_written()

    def __iter__(self):
        return iter(self._current())

    def __len__(self) -> int:
        return len(self._current())

    def _set_item(self, key, value: Any) -> None:
        shadow = self._ensure_shadow()
        shadow[key] = value
        self._mark_written()

    def _rune_get_attr(self, attrib: str) -> Any:
        return self._current().get(attrib)

    def __repr__(self) -> str:
        return f"COWDict({self._current()!r})"


class _COWSet(_COWBase, MutableSet):
    """Set wrapper with copy-on-write behavior."""

    def __contains__(self, value: Any) -> bool:
        return value in self._current()

    def __iter__(self):
        return iter(self._current())

    def __len__(self) -> int:
        return len(self._current())

    def add(self, value: Any) -> None:
        shadow = self._ensure_shadow()
        shadow.add(_rune_unwrap(value))
        self._mark_written()

    def discard(self, value: Any) -> None:
        shadow = self._ensure_shadow()
        shadow.discard(value)
        self._mark_written()

    def _rune_get_attr(self, attrib: str) -> Any:
        res = []
        for elem in self._current():
            elem_value = _rune_resolve_attr(elem, attrib)
            if elem_value is None:
                continue
            if isinstance(elem_value, (list, tuple)):
                res.extend(elem_value)
            else:
                res.append(elem_value)
        return res if res else None

    def __repr__(self) -> str:
        return f"COWSet({self._current()!r})"


def _rune_cow(value: Any) -> Any:
    """Wrap mutable input values in a copy-on-write proxy."""
    return _wrap_child(value, None)


def _rune_unwrap(value: Any) -> Any:
    """Unwrap COW proxies and recursively unwrap nested values."""

    memo: dict[int, Any] = {}

    def _unwrap_inner(item: Any) -> tuple[Any, bool]:
        item_id = id(item)
        if item_id in memo:
            # A second occurrence may revisit an unchanged list in the same
            # target. Rebuilding only that occurrence would split its identity.
            return memo[item_id], memo[item_id] is not item

        if isinstance(item, _COWBase):
            unwrapped, _ = _unwrap_inner(item._unwrap())
            return unwrapped, True

        if isinstance(item, _ReferenceList):
            out = item.copy()  # type: ignore
            changed = False
            memo[item_id] = out
            for index, child in enumerate(item):
                value_unwrapped, value_changed = _unwrap_inner(child)
                list.__setitem__(out, index, value_unwrapped)  # type: ignore
                changed = changed or value_changed
            if changed:
                return out, True
            memo[item_id] = item
            return item, False

        if isinstance(item, list):
            out = []  # type: ignore
            changed = False
            memo[item_id] = out
            for child in item:
                value_unwrapped, value_changed = _unwrap_inner(child)
                out.append(value_unwrapped)  # type: ignore
                changed = changed or value_changed
            if changed:
                return out, True
            memo[item_id] = item
            return item, False

        if isinstance(item, tuple):
            out = []  # type: ignore
            changed = False
            for child in item:
                value_unwrapped, value_changed = _unwrap_inner(child)
                out.append(value_unwrapped)  # type: ignore
                changed = changed or value_changed
            if changed:
                return tuple(out), True
            return item, False

        if isinstance(item, set):
            out = set()  # type: ignore
            changed = False
            memo[item_id] = out
            for child in item:
                value_unwrapped, value_changed = _unwrap_inner(child)
                out.add(value_unwrapped)  # type: ignore
                changed = changed or value_changed
            if changed:
                return out, True
            memo[item_id] = item
            return item, False

        if isinstance(item, dict):
            out: dict[Any, Any] = {}
            changed = False
            memo[item_id] = out
            for key, child in item.items():
                key_unwrapped, key_changed = _unwrap_inner(key)
                value_unwrapped, value_changed = _unwrap_inner(child)
                out[key_unwrapped] = value_unwrapped
                changed = changed or key_changed or value_changed
            if changed:
                return out, True
            memo[item_id] = item
            return item, False

        if isinstance(item, ObjectBuilder):
            changed = False
            clone = ObjectBuilder(getattr(item, "_model_cls", None))
            memo[item_id] = clone
            for key, current in item._data.items():  # pylint: disable=protected-access
                unwrapped, field_changed = _unwrap_inner(current)
                clone._data[key] = unwrapped  # pylint: disable=protected-access
                changed = changed or field_changed
            if changed:
                return clone, True
            memo[item_id] = item
            return item, False

        if isinstance(item, BaseDataClass):
            field_values: dict[str, Any] = {}
            changed = False
            for name, field in type(item).__pydantic_fields__.items():
                if name not in item.__dict__ and not field.is_required():
                    # Optional field deleted with delattr: keep it absent.
                    # A deleted required field is still read and raises.
                    continue
                current = getattr(item, name)
                unwrapped, field_changed = _unwrap_inner(current)
                field_values[name] = unwrapped
                changed = changed or field_changed
            if not changed:
                return item, False

            clone = item.model_copy(deep=True)
            memo[item_id] = clone
            for name, unwrapped in field_values.items():
                setattr(clone, name, unwrapped)
            return clone, True

        return item, False

    unwrapped, _ = _unwrap_inner(value)
    return unwrapped

# EOF
