import asyncio
import itertools
import os
import random
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager


DEFAULT_MAX_CONCURRENT = int(os.getenv("KEY_ROTATOR_MAX_CONCURRENT", "50"))


class KeyRotator:
    """Round-robin API key rotator with concurrency control."""

    def __init__(self, keys: list[str], max_concurrent: int = DEFAULT_MAX_CONCURRENT) -> None:
        if not keys:
            raise ValueError("At least one key must be provided")
        self._keys = keys.copy()
        random.shuffle(self._keys)
        self._cycle = itertools.cycle(self._keys)
        self._semaphore = asyncio.Semaphore(max_concurrent)

    @classmethod
    def from_env(cls, env_var: str, max_concurrent: int = DEFAULT_MAX_CONCURRENT) -> "KeyRotator":
        raw = os.getenv(env_var)
        if not raw:
            raise ValueError(f"{env_var} is not set")
        keys = [k.strip() for k in raw.split(";") if k.strip()]
        if not keys:
            raise ValueError(f"{env_var} is empty after parsing")
        return cls(keys, max_concurrent)

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[str]:
        """Acquire a semaphore slot and yield the next key. Holds the slot until the caller's async block exits."""
        async with self._semaphore:
            yield next(self._cycle)

    @property
    def key_count(self) -> int:
        return len(self._keys)


class AllKeysExhaustedError(RuntimeError):
    """Raised when every configured Tavily key has reached its usage limit."""


class StickyKeySession:
    """Keep one key for an agent until Tavily reports that it is exhausted."""

    def __init__(self, pool: "StickyFailoverKeyPool") -> None:
        self._pool = pool
        self._index: int | None = None

    async def current(self) -> tuple[str, str]:
        if self._index is None or self._pool.is_exhausted(self._index):
            self._index = await self._pool.initial_index()
        return self._pool.key_at(self._index), self._pool.label_at(self._index)

    async def failover_after_limit(self, failed_key: str) -> tuple[str, str]:
        # Two searches from one agent can fail concurrently. Retire the key
        # that actually failed, even if the other search switched first.
        self._index = await self._pool.next_index_after_limit(
            self._pool.index_of(failed_key)
        )
        return self._pool.key_at(self._index), self._pool.label_at(self._index)


class StickyFailoverKeyPool:
    """Share exhausted-key state across agents without rotating healthy keys."""

    def __init__(self, keys: list[str]) -> None:
        self._keys = list(dict.fromkeys(key.strip() for key in keys if key.strip()))
        if not self._keys:
            raise ValueError("At least one Tavily API key must be provided")
        self._exhausted: set[int] = set()
        self._preferred_index = 0
        self._lock = asyncio.Lock()

    @classmethod
    def from_env(
        cls, env_var: str, fallback_env_var: str | None = None
    ) -> "StickyFailoverKeyPool":
        raw = os.getenv(env_var)
        if not raw and fallback_env_var:
            raw = os.getenv(fallback_env_var)
        if not raw:
            fallback = f" or {fallback_env_var}" if fallback_env_var else ""
            raise ValueError(f"{env_var}{fallback} is not set")
        return cls(raw.split(";"))

    def session(self) -> StickyKeySession:
        return StickyKeySession(self)

    def is_exhausted(self, index: int) -> bool:
        return index in self._exhausted

    def key_at(self, index: int) -> str:
        return self._keys[index]

    def index_of(self, key: str) -> int:
        return self._keys.index(key)

    def label_at(self, index: int) -> str:
        return f"Tavily key {index + 1}/{len(self._keys)}"

    async def initial_index(self) -> int:
        async with self._lock:
            for offset in range(len(self._keys)):
                index = (self._preferred_index + offset) % len(self._keys)
                if index not in self._exhausted:
                    return index
        raise AllKeysExhaustedError("All configured Tavily API keys are exhausted")

    async def next_index_after_limit(self, exhausted_index: int) -> int:
        async with self._lock:
            self._exhausted.add(exhausted_index)
            for offset in range(1, len(self._keys) + 1):
                index = (exhausted_index + offset) % len(self._keys)
                if index not in self._exhausted:
                    self._preferred_index = index
                    return index
        raise AllKeysExhaustedError("All configured Tavily API keys are exhausted")

    @property
    def key_count(self) -> int:
        return len(self._keys)


_rotators: dict[str, KeyRotator] = {}
_sticky_pools: dict[str, StickyFailoverKeyPool] = {}


def get_rotator(env_var: str, max_concurrent: int = DEFAULT_MAX_CONCURRENT) -> KeyRotator:
    """Returns a shared KeyRotator per env var name, creating on first access."""
    if env_var not in _rotators:
        _rotators[env_var] = KeyRotator.from_env(env_var, max_concurrent)
    return _rotators[env_var]


def get_sticky_pool(
    env_var: str, fallback_env_var: str | None = None
) -> StickyFailoverKeyPool:
    """Return a process-wide pool so all agents share exhausted-key state."""
    cache_key = f"{env_var}|{fallback_env_var or ''}"
    if cache_key not in _sticky_pools:
        _sticky_pools[cache_key] = StickyFailoverKeyPool.from_env(
            env_var, fallback_env_var=fallback_env_var
        )
    return _sticky_pools[cache_key]
