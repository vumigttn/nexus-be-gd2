"""
In-memory TTL + LRU cache an toàn luồng (thread-safe) cho các API đọc/phân tích nặng.
Giúp giảm tải truy vấn PostgreSQL và tăng tốc phản hồi cho nhóm Endpoint Stocks / Analytics / Portfolio.
"""
from collections import OrderedDict
import copy
import json
import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple


class TTLCache:
    """Bộ nhớ đệm theo thời gian sống (TTL) kết hợp loại bỏ theo LRU khi vượt max_size."""

    def __init__(self, default_ttl: float = 60.0, max_size: int = 512):
        if default_ttl <= 0:
            raise ValueError("default_ttl phải lớn hơn 0.")
        if max_size <= 0:
            raise ValueError("max_size phải lớn hơn 0.")

        self.default_ttl = float(default_ttl)
        self.max_size = int(max_size)
        self._store: "OrderedDict[str, Tuple[float, Any]]" = OrderedDict()
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def get(self, key: str) -> Optional[Any]:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self._misses += 1
                return None

            expires_at, value = entry
            if now >= expires_at:
                del self._store[key]
                self._misses += 1
                return None

            self._store.move_to_end(key)
            self._hits += 1
            return copy.deepcopy(value)

    def set(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        effective_ttl = self.default_ttl if ttl is None else float(ttl)
        if effective_ttl <= 0:
            return

        expires_at = time.monotonic() + effective_ttl
        stored_value = copy.deepcopy(value)

        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = (expires_at, stored_value)

            while len(self._store) > self.max_size:
                self._store.popitem(last=False)
                self._evictions += 1

    def get_or_set(
        self,
        key: str,
        loader: Callable[[], Any],
        ttl: Optional[float] = None,
    ) -> Any:
        cached = self.get(key)
        if cached is not None:
            return cached
        value = loader()
        self.set(key, value, ttl=ttl)
        return value

    def invalidate(self, prefix: Optional[str] = None) -> int:
        """Xóa toàn bộ cache hoặc chỉ các key bắt đầu bằng prefix."""
        with self._lock:
            if not prefix:
                removed = len(self._store)
                self._store.clear()
                return removed

            keys_to_delete = [k for k in self._store if k.startswith(prefix)]
            for k in keys_to_delete:
                del self._store[k]
            return len(keys_to_delete)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self._hits = 0
            self._misses = 0
            self._evictions = 0

    def get_stats(self) -> Dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            expired = [k for k, (exp, _) in self._store.items() if now >= exp]
            for k in expired:
                del self._store[k]

            total_lookups = self._hits + self._misses
            hit_rate = round((self._hits / total_lookups) * 100.0, 2) if total_lookups > 0 else 0.0
            return {
                "size": len(self._store),
                "max_size": self.max_size,
                "default_ttl_seconds": self.default_ttl,
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "hit_rate_percent": hit_rate,
            }


def make_cache_key(namespace: str, **params: Any) -> str:
    """Tạo khóa cache ổn định từ tên namespace và các tham số truy vấn."""
    serialized = json.dumps(params, sort_keys=True, default=str, ensure_ascii=False)
    return f"{namespace}:{serialized}"


# Instance dùng chung cho toàn bộ FastAPI Backend
api_cache = TTLCache(default_ttl=60.0, max_size=512)
