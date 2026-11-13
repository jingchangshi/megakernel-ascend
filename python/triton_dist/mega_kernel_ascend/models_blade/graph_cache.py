# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""LRU cache for prepared graph plans, following the source GraphCache policy."""
from __future__ import annotations

from collections import OrderedDict
from typing import Any, Optional

_PLAN_CACHE_CAPACITY = 64


class GraphCache:
    """Opaque-key LRU plan cache; get and replacement both promote to MRU."""

    def __init__(self, capacity: int = _PLAN_CACHE_CAPACITY) -> None:
        self.capacity = capacity
        self._items: 'OrderedDict[str, Any]' = OrderedDict()

    def get(self, key: str) -> Optional[Any]:
        if key not in self._items:
            return None
        self._items.move_to_end(key, last=False)
        return self._items[key]

    def put(self, key: str, payload: Any) -> None:
        if self.capacity == 0:
            return
        if key in self._items:
            self._items[key] = payload
            self._items.move_to_end(key, last=False)
            return
        if len(self._items) >= self.capacity:
            self._items.popitem(last=True)
        self._items[key] = payload
        self._items.move_to_end(key, last=False)

    def __contains__(self, key: str) -> bool:
        return key in self._items

    def __len__(self) -> int:
        return len(self._items)

    def clear(self) -> None:
        self._items.clear()
