import inspect
import threading
import typing
from collections import namedtuple
from collections.abc import Callable, Hashable
from contextlib import (
    AbstractAsyncContextManager,
    AbstractContextManager,
    contextmanager,
)

from cachebox._core import BaseCacheImpl, Cache

_PostProcess: typing.TypeAlias = Callable[[typing.Any], typing.Any]
_Callback: typing.TypeAlias = Callable[
    [int, typing.Any, typing.Any], typing.Any
]


_LockType = typing.TypeVar("_LockType")


class _LockState(typing.Generic[_LockType]):
    __slots__ = ("callers", "error", "lock")

    def __init__(self, lock: _LockType) -> None:
        self.lock = lock
        self.callers = 0
        self.error: Exception | None = None


@contextmanager
def _claim_lock(
    locks: Cache[Hashable, _LockState[_LockType]],
    guard: AbstractContextManager,
    key: Hashable,
    create_lock: Callable[[], _LockType],
) -> typing.Iterator[_LockState[_LockType]]:
    # Register the caller before it tries to acquire the per-key lock.
    with guard:
        state = locks.setdefault_with(key, lambda: _LockState(create_lock()))
        state.callers += 1

    try:
        yield state
    finally:
        with guard:
            state.callers -= 1
            if state.callers == 0:
                # A clear may have replaced this lock while a caller waited.
                if locks.get(key) is state:
                    locks.pop(key, None)
                state.error = None


CacheInfo = namedtuple(
    "CacheInfo",
    ("hits", "misses", "maxsize", "current_size", "length", "memory"),
)
EVENT_MISS = 1
EVENT_HIT = 2


def _create_cache_info(cache, hits, misses) -> CacheInfo:
    return CacheInfo(
        hits,
        misses,
        cache.maxsize,
        cache.current_size(),
        len(cache),
        cache.__sizeof__(),
    )


def _cached_wrapper_without_lock(
    func,
    cache: BaseCacheImpl | Callable,
    key_maker: Callable[[tuple, dict], Hashable],
    clear_reuse: bool,
    callback: Callable[[int, typing.Any, typing.Any], None] | None,
    postprocess: _PostProcess | None,
):
    cache_is_fn = callable(cache)

    # Per-instance caches receive `self` as args[0]; exclude it from the ke
    _make_key = (
        (lambda a, k: key_maker(*a[1:], **k))
        if cache_is_fn
        else (lambda a, k: key_maker(*a, **k))
    )

    hits = 0
    misses = 0

    def _wrapped(*args, **kwds):
        nonlocal hits, misses

        # Passing `cachebox__ignore=True` bypasses the cache and
        # calls the function directly.
        if kwds.pop("cachebox__ignore", False):
            return func(*args, **kwds)

        _cache: BaseCacheImpl = cache(args[0]) if cache_is_fn else cache  # type: ignore[arg-type,annotation-unchecked]
        key = _make_key(args, kwds)

        try:
            result = _cache[key]
            hits += 1
            if callback is not None:
                callback(EVENT_HIT, key, result)

            return postprocess(result) if postprocess is not None else result
        except KeyError:
            pass

        result = func(*args, **kwds)
        _cache.insert(key, result)
        misses += 1
        if callback is not None:
            callback(EVENT_MISS, key, result)

        return postprocess(result) if postprocess is not None else result

    if not cache_is_fn:
        _wrapped.cache = cache  # type: ignore[attr-defined]
        _wrapped.cache_info = lambda: _create_cache_info(cache, hits, misses)  # type: ignore

        def cache_clear() -> None:
            nonlocal hits, misses
            cache.clear(reuse=clear_reuse)  # type: ignore[union-attr]
            hits = 0
            misses = 0

        _wrapped.cache_clear = cache_clear  # type: ignore[attr-defined]

    _wrapped.callback = callback  # type: ignore[attr-defined]
    return _wrapped


async def _call_async_callback(callback, event, key, result):
    if callback is None:
        return

    ret = callback(event, key, result)
    if inspect.isawaitable(ret):
        await ret


def _async_cached_wrapper_without_lock(
    func,
    cache: BaseCacheImpl | Callable,
    key_maker: Callable[[tuple, dict], Hashable],
    clear_reuse: bool,
    callback: Callable[[int, typing.Any, typing.Any], None] | None,
    postprocess: _PostProcess | None,
):
    cache_is_fn = callable(cache)

    # Per-instance caches receive `self` as args[0]; exclude it from the ke
    _make_key = (
        (lambda a, k: key_maker(*a[1:], **k))
        if cache_is_fn
        else (lambda a, k: key_maker(*a, **k))
    )

    hits = 0
    misses = 0

    async def _wrapped(*args, **kwds):
        nonlocal hits, misses

        # Passing `cachebox__ignore=True` bypasses the cache and
        # calls the function directly.
        if kwds.pop("cachebox__ignore", False):
            return await func(*args, **kwds)

        _cache: BaseCacheImpl = cache(args[0]) if cache_is_fn else cache  # type: ignore[arg-type,annotation-unchecked]
        key = _make_key(args, kwds)

        try:
            result = _cache[key]
            hits += 1
            await _call_async_callback(callback, EVENT_HIT, key, result)

            return postprocess(result) if postprocess is not None else result
        except KeyError:
            pass

        result = await func(*args, **kwds)
        _cache.insert(key, result)
        misses += 1
        await _call_async_callback(callback, EVENT_MISS, key, result)

        return postprocess(result) if postprocess is not None else result

    if not cache_is_fn:
        _wrapped.cache = cache  # type: ignore[attr-defined]
        _wrapped.cache_info = lambda: _create_cache_info(cache, hits, misses)  # type: ignore

        def cache_clear() -> None:
            nonlocal hits, misses
            cache.clear(reuse=clear_reuse)  # type: ignore[union-attr]
            hits = 0
            misses = 0

        _wrapped.cache_clear = cache_clear  # type: ignore[attr-defined]

    _wrapped.callback = callback  # type: ignore[attr-defined]
    return _wrapped


def _cached_wrapper(
    func,
    cache: BaseCacheImpl | Callable,
    key_maker: Callable[[tuple, dict], Hashable],
    clear_reuse: bool,
    callback: Callable[[int, typing.Any, typing.Any], None] | None,
    postprocess: _PostProcess | None,
    lock_type: type[AbstractContextManager],
):
    cache_is_fn = callable(cache)

    # Per-instance caches receive `self` as args[0]; exclude it from the key
    _make_key = (
        (lambda a, k: key_maker(*a[1:], **k))
        if cache_is_fn
        else (lambda a, k: key_maker(*a, **k))
    )

    hits = 0
    misses = 0

    locks: Cache[Hashable, _LockState[AbstractContextManager]] = Cache(0)
    guard = threading.RLock()

    def _wrapped(*args, **kwds):
        nonlocal hits, misses

        # Passing `cachebox__ignore=True` bypasses the cache and
        # calls the function directly.
        if kwds.pop("cachebox__ignore", False):
            return func(*args, **kwds)

        _cache: BaseCacheImpl = cache(args[0]) if cache_is_fn else cache  # type: ignore[arg-type,annotation-unchecked]
        key = _make_key(args, kwds)

        # Most calls are expected to hit the cache; avoid acquiring a lock.
        # Implementations are thread-safe.
        try:
            result = _cache[key]
            hits += 1
            if callback is not None:
                callback(EVENT_HIT, key, result)

            return postprocess(result) if postprocess is not None else result
        except KeyError:
            pass

        with _claim_lock(locks, guard, key, lock_type) as state, state.lock:
            if state.error is not None:
                raise state.error

            try:
                result = _cache[key]
                hits += 1
                event = EVENT_HIT
            except KeyError:
                try:
                    result = func(*args, **kwds)
                except Exception as exc:
                    state.error = exc
                    raise
                else:
                    _cache[key] = result
                    misses += 1
                    event = EVENT_MISS

        if callback is not None:
            callback(event, key, result)

        return postprocess(result) if postprocess is not None else result

    if not cache_is_fn:
        _wrapped.cache = cache  # type: ignore[attr-defined]
        _wrapped.cache_info = lambda: _create_cache_info(cache, hits, misses)  # type: ignore

        def cache_clear() -> None:
            nonlocal hits, misses
            cache.clear(reuse=clear_reuse)  # type: ignore[union-attr]
            hits = misses = 0
            with guard:
                locks.clear()

        _wrapped.cache_clear = cache_clear  # type: ignore[attr-defined]

    _wrapped.callback = callback  # type: ignore[attr-defined]
    return _wrapped


def _async_cached_wrapper(
    func,
    cache: BaseCacheImpl | Callable,
    key_maker: typing.Callable[..., typing.Hashable],
    clear_reuse: bool,
    callback: _Callback | None,
    postprocess: _PostProcess | None,
    lock_type: type[AbstractAsyncContextManager],
):
    cache_is_fn = callable(cache)
    _make_key = (
        (lambda a, k: key_maker(*a[1:], **k))
        if cache_is_fn
        else (lambda a, k: key_maker(*a, **k))
    )

    hits = 0
    misses = 0

    locks: Cache[Hashable, _LockState[AbstractAsyncContextManager]] = Cache(0)
    guard = threading.RLock()

    async def _wrapped(*args, **kwds):
        nonlocal hits, misses

        # Passing `cachebox__ignore=True` bypasses the cache and
        # calls the function directly.
        if kwds.pop("cachebox__ignore", False):
            return await func(*args, **kwds)

        _cache: BaseCacheImpl = cache(args[0]) if cache_is_fn else cache  # type: ignore[arg-type,annotation-unchecked]
        key = _make_key(args, kwds)

        try:
            result = _cache[key]
            hits += 1
            await _call_async_callback(callback, EVENT_HIT, key, result)

            return postprocess(result) if postprocess is not None else result
        except KeyError:
            pass

        with _claim_lock(locks, guard, key, lock_type) as state:
            async with state.lock:
                if state.error is not None:
                    raise state.error

                try:
                    result = _cache[key]
                    hits += 1
                    event = EVENT_HIT
                except KeyError:
                    try:
                        result = await func(*args, **kwds)
                    except Exception as exc:
                        state.error = exc
                        raise
                    else:
                        _cache[key] = result
                        misses += 1
                        event = EVENT_MISS

        await _call_async_callback(callback, event, key, result)

        return postprocess(result) if postprocess is not None else result

    if not cache_is_fn:
        _wrapped.cache = cache  # type: ignore[attr-defined]
        _wrapped.cache_info = lambda: _create_cache_info(cache, hits, misses)  # type: ignore

        def cache_clear() -> None:
            nonlocal hits, misses
            cache.clear(reuse=clear_reuse)  # type: ignore[union-attr]
            hits = misses = 0
            with guard:
                locks.clear()

        _wrapped.cache_clear = cache_clear  # type: ignore[attr-defined]

    _wrapped.callback = callback  # type: ignore[attr-defined]
    return _wrapped
