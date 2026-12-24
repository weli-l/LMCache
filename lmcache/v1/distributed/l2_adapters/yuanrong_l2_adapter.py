# SPDX-License-Identifier: Apache-2.0
"""Yuanrong Datasystem L2 adapter for LMCache MP mode.

The adapter keeps KV cache objects in the host memory of a local
yuanrong-datasystem worker through :class:`YuanrongKVClient`.  Blocking SDK
calls run on separate bounded lookup, load and store thread pools, so a slow
operation does not head-of-line block another operation or the L2 controller
threads.  Bulk copies between L1 objects and SDK buffers run on separate load
and store copy pools with GIL-releasing ``ctypes.memmove``.
"""

# Future
from __future__ import annotations

# Standard
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from typing import TYPE_CHECKING
import ctypes
import threading
import time

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
    from lmcache.v1.distributed.internal_api import L1MemoryDesc
    from lmcache.v1.memory_management import MemoryObj

# Third Party
import numpy as np

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import MemoryResidency, MemorySegment, MemoryTags
from lmcache.v1.distributed.internal_api import L2StoreResult
from lmcache.v1.distributed.l2_adapters.base import (
    L2AdapterInterface,
    L2TaskId,
)
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdapterConfigBase,
    register_l2_adapter_type,
)
from lmcache.v1.distributed.l2_adapters.factory import (
    register_l2_adapter_factory,
)
from lmcache.v1.distributed.l2_adapters.yuanrong_client import (
    YuanrongKVClient,
    YuanrongKVClientInterface,
    YuanrongWriteBuffer,
    object_key_to_yuanrong_key,
)
from lmcache.v1.platform import create_event_notifier

logger = init_logger(__name__)

# The SDK runs a call in C++ while holding the GIL, so no other thread of the
# lmcache server process runs until the call returns. A task is split into
# calls of at most this many keys and this many payload bytes, and the worker
# thread releases the GIL between two calls.
_MAX_KEYS_PER_REQUEST = 1000
_MAX_BYTES_PER_REQUEST = 32 * 1024 * 1024

# Smallest piece of a parallel load copy. Smaller copies share one job so
# tiny objects do not create one future each.
_MIN_COPY_CHUNK_BYTES = 1024 * 1024


def _parse_worker_addr(worker_addr: object) -> tuple[str, int]:
    """Split a worker address into host and port.

    Args:
        worker_addr: Value of the ``worker_addr`` field.

    Returns:
        The host and the port. Both are unset, ``("", 0)``, for an empty
        address, which makes the SDK read ``DATASYSTEM_HOST`` and
        ``DATASYSTEM_PORT`` from the environment.

    Raises:
        ValueError: If the address is not a string in ``host:port`` form with
            a port between 1 and 65535.
    """
    if not isinstance(worker_addr, str):
        raise ValueError(
            "worker_addr must be a string in host:port form, got "
            f"{type(worker_addr).__name__}"
        )
    if not worker_addr:
        return "", 0
    host, separator, port = worker_addr.rpartition(":")
    if not host or not separator or not port.isdigit() or not 1 <= int(port) <= 65535:
        raise ValueError(
            "worker_addr must be in host:port form with a port between 1 and "
            f"65535, got {worker_addr!r}"
        )
    return host, int(port)


def _integer_field(d: dict, name: str, default: int, minimum: int) -> int:
    """Read an integer field of an adapter spec.

    Args:
        d: The adapter spec.
        name: The field name.
        default: Value returned when the field is absent.
        minimum: Smallest accepted value.

    Returns:
        The value of the field.

    Raises:
        ValueError: If the value is not an integer of at least ``minimum``.
    """
    value = d.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(
            f"{name} must be an integer of at least {minimum}, got {value!r}"
        )
    return value


def _non_negative_number_field(d: dict, name: str, default: float) -> float:
    """Read a non-negative number field of an adapter spec.

    Args:
        d: The adapter spec.
        name: The field name.
        default: Value returned when the field is absent.

    Returns:
        The value of the field.

    Raises:
        ValueError: If the value is not a non-negative number.
    """
    value = d.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value >= 0:
        raise ValueError(f"{name} must be a non-negative number, got {value!r}")
    return float(value)


def _split_batch(sizes: Sequence[int]) -> Iterator[tuple[int, int]]:
    """Split a batch into ranges that each fit into one SDK call.

    A range holds at most ``_MAX_KEYS_PER_REQUEST`` items whose sizes sum to
    at most ``_MAX_BYTES_PER_REQUEST``. An item that is larger than the byte
    budget forms a range of its own.

    Args:
        sizes: Size of each item. Pass zeros for a batch without a payload.

    Yields:
        ``(start, end)`` of each range.
    """
    start = 0
    payload = 0
    for index, size in enumerate(sizes):
        if index > start and (
            index - start == _MAX_KEYS_PER_REQUEST
            or payload + size > _MAX_BYTES_PER_REQUEST
        ):
            yield start, index
            start = index
            payload = 0
        payload += size
    if start < len(sizes):
        yield start, len(sizes)


def _plan_copy_jobs(
    copies: Sequence[tuple[int, int, int]], workers: int
) -> list[list[tuple[int, int, int]]]:
    """Split byte copies into balanced jobs for ``workers`` copy threads.

    Each copy is cut into pieces of about ``total_bytes / (2 * workers)``
    bytes, with a floor of ``_MIN_COPY_CHUNK_BYTES``, and the pieces are
    packed into jobs of at most that size.  Splitting a large object lets
    several threads copy it, while packing small objects avoids one future
    per object.

    Args:
        copies: ``(dst_ptr, src_ptr, nbytes)`` for each contiguous copy.
        workers: Number of copy worker threads.

    Returns:
        One list of ``(dst_ptr, src_ptr, nbytes)`` pieces per job. Empty
        when every copy has length 0.
    """
    total_bytes = sum(nbytes for _, _, nbytes in copies)
    if total_bytes == 0:
        return []
    chunk_bytes = max(
        _MIN_COPY_CHUNK_BYTES,
        (total_bytes + 2 * workers - 1) // (2 * workers),
    )
    jobs: list[list[tuple[int, int, int]]] = []
    current: list[tuple[int, int, int]] = []
    current_bytes = 0
    for dst_ptr, src_ptr, nbytes in copies:
        offset = 0
        while offset < nbytes:
            piece_bytes = min(chunk_bytes, nbytes - offset)
            if current and current_bytes + piece_bytes > chunk_bytes:
                jobs.append(current)
                current = []
                current_bytes = 0
            current.append((dst_ptr + offset, src_ptr + offset, piece_bytes))
            current_bytes += piece_bytes
            offset += piece_bytes
    if current:
        jobs.append(current)
    return jobs


def _copy_segments(segments: Sequence[tuple[int, int, int]]) -> None:
    """Copy byte ranges with ``ctypes.memmove``.

    Runs on a copy worker. ``ctypes.memmove`` releases the GIL, so copy
    jobs of one task or of several tasks run in parallel.

    Args:
        segments: ``(dst_ptr, src_ptr, nbytes)`` byte ranges to copy.
    """
    for dst_ptr, src_ptr, nbytes in segments:
        ctypes.memmove(dst_ptr, src_ptr, nbytes)


def _run_copy_job(
    segments: Sequence[tuple[int, int, int]],
    submitted_at: float,
) -> tuple[float, float]:
    """Copy one job and report its wait and memmove times.

    Args:
        segments: ``(dst_ptr, src_ptr, nbytes)`` byte ranges to copy.
        submitted_at: Value of ``time.perf_counter()`` when the job was
            submitted to its copy pool.

    Returns:
        ``(wait_seconds, memmove_seconds)``: time from submission until a
        copy worker starts the job, and time spent copying the job's
        segments.
    """
    started_at = time.perf_counter()
    _copy_segments(segments)
    finished_at = time.perf_counter()
    return started_at - submitted_at, finished_at - started_at


class _TaskTimer:
    """Measures one adapter task and its copy phases.

    The total runs from the ``submit_*_task`` call until the result is
    recorded.  It splits into the time the task waited in the executor queue
    (``queue``), the time of the SDK calls the task made (``data_system``),
    and the rest: key encoding, batch splitting, copies into and out of the
    SDK buffers and bookkeeping (``lmcache``).  ``copy`` is the part of
    ``lmcache`` spent copying: on a load, from the SDK buffers into the L1
    objects; on a store, from the L1 objects into the SDK write buffers.  It
    is the wall-clock time of each SDK batch's parallel copy phase.
    ``copy_wait`` is the summed waiting time of the copy jobs (including the
    store copy slot wait), and ``copy_memmove`` is their summed memmove
    time.  Jobs of one batch run in parallel, so these sums can exceed the
    wall-clock ``copy`` time.
    """

    def __init__(self, submitted_at: float) -> None:
        """Create the timer of a task submitted at ``submitted_at``.

        Args:
            submitted_at: Value of ``time.perf_counter()`` when the task was
                submitted.
        """
        self._submitted_at = submitted_at
        self._started_at = submitted_at
        self._data_system_seconds = 0.0
        self._copy_seconds = 0.0
        self._copy_wait_seconds = 0.0
        self._copy_memmove_seconds = 0.0

    def start(self) -> None:
        """Record the moment a worker thread starts the task."""
        self._started_at = time.perf_counter()

    def add_data_system(self, seconds: float) -> None:
        """Add the duration of one SDK call.

        Args:
            seconds: Elapsed time of the call.
        """
        self._data_system_seconds += seconds

    def add_copy(
        self,
        seconds: float,
        wait_seconds: float,
        memmove_seconds: float,
    ) -> None:
        """Add the timings of one batch's copy phase.

        Args:
            seconds: Elapsed wall-clock time of the copy phase.
            wait_seconds: Summed wait time of the batch's copy jobs.
            memmove_seconds: Summed memmove time of the batch's copy jobs.
        """
        self._copy_seconds += seconds
        self._copy_wait_seconds += wait_seconds
        self._copy_memmove_seconds += memmove_seconds

    def summary(self) -> tuple[float, float, float, float, float, float, float]:
        """Return the times elapsed up to this call, in milliseconds.

        Returns:
            ``(total_ms, queue_ms, data_system_ms, lmcache_ms, copy_ms,
            copy_wait_ms, copy_memmove_ms)``.
        """
        total_ms = (time.perf_counter() - self._submitted_at) * 1000.0
        queue_ms = (self._started_at - self._submitted_at) * 1000.0
        data_system_ms = self._data_system_seconds * 1000.0
        lmcache_ms = max(0.0, total_ms - queue_ms - data_system_ms)
        copy_ms = self._copy_seconds * 1000.0
        copy_wait_ms = self._copy_wait_seconds * 1000.0
        copy_memmove_ms = self._copy_memmove_seconds * 1000.0
        return (
            total_ms,
            queue_ms,
            data_system_ms,
            lmcache_ms,
            copy_ms,
            copy_wait_ms,
            copy_memmove_ms,
        )


class YuanrongL2AdapterConfig(L2AdapterConfigBase):
    """Configuration for the yuanrong-datasystem L2 adapter.

    Fields:
    - ``worker_addr``: ``host:port`` of the yuanrong worker on this node.
    - ``connect_timeout_ms``: connection timeout of the SDK client.
    - ``request_timeout_ms``: timeout of one SDK call.
    - ``num_workers``: default size of the lookup, load and store SDK call
      pools.
    - ``lookup_workers``: threads of the lookup SDK call pool; defaults to
      ``num_workers``.
    - ``load_workers``: threads of the load SDK call pool; defaults to
      ``num_workers``.
    - ``store_workers``: threads of the store SDK call pool; defaults to
      ``num_workers``.
    - ``copy_workers``: default size of the load and store copy pools.
    - ``load_copy_workers``: threads of the load copy pool; defaults to
      ``copy_workers``.
    - ``store_copy_workers``: threads of the store copy pool; defaults to
      ``copy_workers``.
    - ``store_copy_concurrency``: maximum number of store tasks copying
      concurrently.
    - ``max_capacity_gb``: capacity used by inherited L2 usage accounting.
    """

    def __init__(
        self,
        worker_addr: str = "",
        connect_timeout_ms: int = 9000,
        request_timeout_ms: int = 0,
        num_workers: int = 4,
        lookup_workers: int | None = None,
        load_workers: int | None = None,
        store_workers: int | None = None,
        copy_workers: int = 4,
        load_copy_workers: int | None = None,
        store_copy_workers: int | None = None,
        store_copy_concurrency: int = 1,
        max_capacity_gb: float = 0.0,
    ) -> None:
        self.worker_addr = worker_addr
        self.connect_timeout_ms = connect_timeout_ms
        self.request_timeout_ms = request_timeout_ms
        self.num_workers = num_workers
        self.lookup_workers = num_workers if lookup_workers is None else lookup_workers
        self.load_workers = num_workers if load_workers is None else load_workers
        self.store_workers = num_workers if store_workers is None else store_workers
        self.copy_workers = copy_workers
        self.load_copy_workers = (
            copy_workers if load_copy_workers is None else load_copy_workers
        )
        self.store_copy_workers = (
            copy_workers if store_copy_workers is None else store_copy_workers
        )
        self.store_copy_concurrency = store_copy_concurrency
        self.max_capacity_gb = max_capacity_gb

    @classmethod
    def from_dict(cls, d: dict) -> "YuanrongL2AdapterConfig":
        """Parse a config object from ``--l2-adapter`` JSON.

        Args:
            d: The adapter spec.

        Returns:
            The parsed configuration.

        Raises:
            ValueError: If a field has an invalid value.
        """
        worker_addr = d.get("worker_addr", "")
        _parse_worker_addr(worker_addr)
        num_workers = cls._validate_num_workers(d.get("num_workers", 4))
        copy_workers = _integer_field(d, "copy_workers", 4, 1)
        cfg = cls(
            worker_addr=worker_addr,
            connect_timeout_ms=_integer_field(d, "connect_timeout_ms", 9000, 1),
            request_timeout_ms=_integer_field(d, "request_timeout_ms", 0, 0),
            num_workers=num_workers,
            lookup_workers=_integer_field(d, "lookup_workers", num_workers, 1),
            load_workers=_integer_field(d, "load_workers", num_workers, 1),
            store_workers=_integer_field(d, "store_workers", num_workers, 1),
            copy_workers=copy_workers,
            load_copy_workers=_integer_field(d, "load_copy_workers", copy_workers, 1),
            store_copy_workers=_integer_field(d, "store_copy_workers", copy_workers, 1),
            store_copy_concurrency=_integer_field(d, "store_copy_concurrency", 1, 1),
            max_capacity_gb=_non_negative_number_field(d, "max_capacity_gb", 0.0),
        )
        cfg.eviction_config = cls._parse_eviction_config(d)
        return cfg

    @classmethod
    def help(cls) -> str:
        """Return CLI help text for this adapter type."""
        return (
            "Yuanrong Datasystem L2 adapter config fields:\n"
            "- worker_addr (str): host:port of the yuanrong worker on this node "
            "(default unset: the SDK reads DATASYSTEM_HOST and DATASYSTEM_PORT)\n"
            "- connect_timeout_ms (int): connection timeout of the SDK client "
            "(default 9000)\n"
            "- request_timeout_ms (int): timeout of one SDK call "
            "(default 0: use connect_timeout_ms)\n"
            "- num_workers (int): default threads of each SDK call pool "
            "(default 4)\n"
            "- lookup_workers (int): threads that run lookup SDK calls "
            "(default: num_workers)\n"
            "- load_workers (int): threads that run load SDK calls "
            "(default: num_workers)\n"
            "- store_workers (int): threads that run store SDK calls "
            "(default: num_workers)\n"
            "- copy_workers (int): default threads of each copy pool "
            "(default 4)\n"
            "- load_copy_workers (int): threads that copy loaded objects into "
            "L1 objects (default: copy_workers)\n"
            "- store_copy_workers (int): threads that copy stored objects into "
            "SDK write buffers (default: copy_workers)\n"
            "- store_copy_concurrency (int): maximum store tasks copying at "
            "once (default 1)\n"
            "- max_capacity_gb (float): capacity for get_usage (default 0 = disabled)\n"
            "- eviction (dict): optional, see L2AdapterConfigBase"
        )


class YuanrongL2Adapter(L2AdapterInterface):
    """L2 adapter backed by a yuanrong-datasystem worker.

    The lock of a lookup is a reference count in this instance. It keeps the
    key away from :meth:`delete` and does not pin the object in yuanrong, so a
    load can still miss a key that the lookup found.
    """

    def __init__(
        self,
        config: YuanrongL2AdapterConfig,
        kv_client: YuanrongKVClientInterface | None = None,
    ) -> None:
        """Create the adapter.

        Args:
            config: The adapter configuration.
            kv_client: Client of the yuanrong worker. A new
                :class:`YuanrongKVClient` is created when omitted.

        Raises:
            RuntimeError: If the SDK is not installed or the worker cannot be
                reached.
        """
        super().__init__(max_capacity_bytes=int(config.max_capacity_gb * (1024**3)))
        self._config = config
        host, port = _parse_worker_addr(config.worker_addr)
        if kv_client is None:
            kv_client = YuanrongKVClient(
                host=host,
                port=port,
                connect_timeout_ms=config.connect_timeout_ms,
                request_timeout_ms=config.request_timeout_ms,
            )
        self._kv_client = kv_client

        self._store_efd = create_event_notifier()
        self._lookup_efd = create_event_notifier()
        self._load_efd = create_event_notifier()

        self._next_task_id: L2TaskId = 0
        self._completed_store_tasks: dict[L2TaskId, L2StoreResult] = {}
        self._completed_lookup_tasks: dict[L2TaskId, Bitmap] = {}
        self._completed_load_tasks: dict[L2TaskId, Bitmap] = {}
        self._locked_keys: dict[ObjectKey, int] = {}
        self._key_sizes: dict[ObjectKey, int] = {}
        self._failed_task_count = 0
        self._lock = threading.Lock()
        self._closed = False
        self._lookup_executor = ThreadPoolExecutor(
            max_workers=config.lookup_workers,
            thread_name_prefix="yuanrong-l2-lookup",
        )
        self._load_executor = ThreadPoolExecutor(
            max_workers=config.load_workers,
            thread_name_prefix="yuanrong-l2-load",
        )
        self._store_executor = ThreadPoolExecutor(
            max_workers=config.store_workers,
            thread_name_prefix="yuanrong-l2-store",
        )
        self._load_copy_workers = config.load_copy_workers
        self._store_copy_workers = config.store_copy_workers
        self._load_copy_executor = ThreadPoolExecutor(
            max_workers=config.load_copy_workers,
            thread_name_prefix="yuanrong-l2-load-copy",
        )
        self._store_copy_executor = ThreadPoolExecutor(
            max_workers=config.store_copy_workers,
            thread_name_prefix="yuanrong-l2-store-copy",
        )
        self._store_copy_semaphore = threading.BoundedSemaphore(
            config.store_copy_concurrency
        )

        logger.info(
            "Initialized YuanrongL2Adapter "
            "(worker_addr=%s lookup_workers=%d load_workers=%d store_workers=%d)",
            config.worker_addr or "<from environment>",
            config.lookup_workers,
            config.load_workers,
            config.store_workers,
        )

    def get_store_event_fd(self) -> int:
        return self._store_efd.fileno()

    def get_lookup_and_lock_event_fd(self) -> int:
        return self._lookup_efd.fileno()

    def get_load_event_fd(self) -> int:
        return self._load_efd.fileno()

    def submit_store_task(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
    ) -> L2TaskId:
        with self._lock:
            task_id = self._next_task_id
            self._next_task_id += 1
            submitted_at = time.perf_counter()
            if not self._enqueue(
                self._store_executor,
                self._store,
                list(keys),
                list(objects),
                task_id,
                submitted_at,
            ):
                self._completed_store_tasks[task_id] = L2StoreResult(False, 0)
        return task_id

    def pop_completed_store_tasks(self) -> dict[L2TaskId, L2StoreResult]:
        with self._lock:
            completed = self._completed_store_tasks
            self._completed_store_tasks = {}
        return completed

    def submit_lookup_and_lock_task(
        self,
        keys: list[ObjectKey],
        group_layout_descs: dict[int, MemoryLayoutDesc],
    ) -> L2TaskId:
        with self._lock:
            task_id = self._next_task_id
            self._next_task_id += 1
            submitted_at = time.perf_counter()
            if not self._enqueue(
                self._lookup_executor,
                self._lookup,
                list(keys),
                task_id,
                submitted_at,
            ):
                self._completed_lookup_tasks[task_id] = Bitmap(len(keys))
        return task_id

    def query_lookup_and_lock_result(self, task_id: L2TaskId) -> Bitmap | None:
        with self._lock:
            return self._completed_lookup_tasks.pop(task_id, None)

    def submit_unlock(self, keys: list[ObjectKey]) -> None:
        with self._lock:
            for key in keys:
                count = self._locked_keys.get(key)
                if count is None:
                    continue
                if count == 1:
                    del self._locked_keys[key]
                else:
                    self._locked_keys[key] = count - 1

    def submit_load_task(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
    ) -> L2TaskId:
        with self._lock:
            task_id = self._next_task_id
            self._next_task_id += 1
            submitted_at = time.perf_counter()
            if not self._enqueue(
                self._load_executor,
                self._load,
                list(keys),
                list(objects),
                task_id,
                submitted_at,
            ):
                self._completed_load_tasks[task_id] = Bitmap(len(keys))
        return task_id

    def query_load_result(self, task_id: L2TaskId) -> Bitmap | None:
        with self._lock:
            return self._completed_load_tasks.pop(task_id, None)

    def get_memory_tags(self) -> MemoryTags:
        """Return the memory tags of this adapter: remote storage."""
        return MemoryTags(MemorySegment.STORAGE, MemoryResidency.REMOTE)

    def delete(self, keys: list[ObjectKey]) -> None:
        """Delete objects from the worker, except the keys that are locked.

        A key that the worker does not report as failed counts as deleted,
        also when yuanrong had already evicted it.

        Args:
            keys: The keys of the objects to delete.
        """
        with self._lock:
            if self._closed:
                return
            unlocked = [key for key in keys if key not in self._locked_keys]
        names = [object_key_to_yuanrong_key(key) for key in unlocked]

        deleted_keys: list[ObjectKey] = []
        deleted_sizes: list[int] = []
        for start, end in _split_batch([0] * len(unlocked)):
            try:
                failed = self._kv_client.delete(names[start:end])
            except RuntimeError:
                logger.exception(
                    "YuanrongL2Adapter failed to delete keys %d to %d of a batch",
                    start,
                    end,
                )
                continue
            rejected = set(failed)
            self._forget_stored(
                [
                    key
                    for key, name in zip(
                        unlocked[start:end], names[start:end], strict=True
                    )
                    if name not in rejected
                ],
                deleted_keys,
                deleted_sizes,
            )
        self._notify_keys_deleted(deleted_keys, deleted_sizes)

    def report_status(self) -> dict:
        usage = self.get_usage()
        with self._lock:
            return {
                "is_healthy": not self._closed,
                "type": "YuanrongL2Adapter",
                "worker_addr": self._config.worker_addr,
                "stored_object_count": len(self._key_sizes),
                "locked_key_count": len(self._locked_keys),
                "failed_task_count": self._failed_task_count,
                "current_size_bytes": usage.total_bytes_used,
                "max_capacity_bytes": usage.total_capacity_bytes,
            }

    def close(self) -> None:
        """Close the adapter after the running tasks have finished.

        Tasks that are still queued are dropped.
        """
        with self._lock:
            if self._closed:
                return
            self._closed = True
        # A running task signals its event fd, so the fds stay open until it ends.
        for executor in (
            self._lookup_executor,
            self._load_executor,
            self._store_executor,
        ):
            executor.shutdown(wait=True, cancel_futures=True)
        # Running load and store tasks have already waited for their copy
        # jobs, so no copy job can still touch an L1 buffer.
        self._load_copy_executor.shutdown(wait=True)
        self._store_copy_executor.shutdown(wait=True)
        self._store_efd.close()
        self._lookup_efd.close()
        self._load_efd.close()
        logger.info("YuanrongL2Adapter closed")

    def _enqueue(
        self,
        executor: ThreadPoolExecutor,
        work: Callable[..., None],
        *args: object,
    ) -> bool:
        """Queue ``work(*args)`` on an SDK call pool.

        The caller holds ``_lock``, so a task is either queued before
        :meth:`close` shuts the executor down or not at all.

        Args:
            executor: SDK call pool for the operation.
            work: The worker function.
            *args: Its arguments.

        Returns:
            ``False`` when the adapter is closed and the task was not queued.
        """
        if self._closed:
            return False
        executor.submit(work, *args)
        return True

    def _store(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
        task_id: L2TaskId,
        submitted_at: float,
    ) -> None:
        """Store the objects of one task, record its result and signal the
        store event fd.

        Args:
            keys: The keys to store.
            objects: The objects to store, one per key.
            task_id: The ID that receives the result.
            submitted_at: Value of ``time.perf_counter()`` when the task was
                submitted.
        """
        timer = _TaskTimer(submitted_at)
        timer.start()
        sizes = [memoryview(obj.byte_array).cast("B").nbytes for obj in objects]
        names = [object_key_to_yuanrong_key(key) for key in keys]
        transferred = 0
        success = True
        new_keys: list[ObjectKey] = []
        new_sizes: list[int] = []
        try:
            for start, end in _split_batch(sizes):
                call_bytes = sum(sizes[start:end])
                batch_sdk_seconds = 0.0
                try:
                    try:
                        call_start = time.perf_counter()
                        try:
                            write_buffers = self._kv_client.mcreate(
                                names[start:end], sizes[start:end]
                            )
                        finally:
                            batch_sdk_seconds += time.perf_counter() - call_start
                        copy_start = time.perf_counter()
                        copy_wait_seconds = 0.0
                        copy_memmove_seconds = 0.0
                        try:
                            (
                                copy_wait_seconds,
                                copy_memmove_seconds,
                            ) = self._copy_into_write_buffers(
                                objects[start:end], write_buffers
                            )
                        finally:
                            timer.add_copy(
                                time.perf_counter() - copy_start,
                                copy_wait_seconds,
                                copy_memmove_seconds,
                            )
                        call_start = time.perf_counter()
                        try:
                            self._kv_client.mset_buffers(write_buffers)
                        finally:
                            batch_sdk_seconds += time.perf_counter() - call_start
                    finally:
                        timer.add_data_system(batch_sdk_seconds)
                        logger.info(
                            "Yuanrong store_kvc took %.3f ms, bytes=%d",
                            batch_sdk_seconds * 1000.0,
                            call_bytes,
                        )
                except RuntimeError:
                    # Only this batch failed. Keys that earlier batches of
                    # the task stored stay stored.
                    logger.exception(
                        "YuanrongL2Adapter store task %d failed to write keys %d to %d",
                        task_id,
                        start,
                        end,
                    )
                    success = False
                    continue
                accepted = list(zip(keys[start:end], sizes[start:end], strict=True))
                transferred += call_bytes
                self._record_stored(accepted, new_keys, new_sizes)
        except Exception:
            logger.exception("YuanrongL2Adapter store task %d failed", task_id)
            success = False

        with self._lock:
            self._completed_store_tasks[task_id] = L2StoreResult(success, transferred)
            if not success:
                self._failed_task_count += 1
        self._notify_keys_stored(new_keys, new_sizes)
        (
            total_ms,
            queue_ms,
            data_system_ms,
            lmcache_ms,
            copy_ms,
            copy_wait_ms,
            copy_memmove_ms,
        ) = timer.summary()
        logger.info(
            "YuanrongL2Adapter store task %d took %.3f ms "
            "(queue %.3f ms, data_system %.3f ms, lmcache %.3f ms, "
            "copy %.3f ms, copy_wait %.3f ms, copy_memmove %.3f ms), "
            "keys=%d, bytes=%d",
            task_id,
            total_ms,
            queue_ms,
            data_system_ms,
            lmcache_ms,
            copy_ms,
            copy_wait_ms,
            copy_memmove_ms,
            len(keys),
            sum(sizes),
        )
        self._store_efd.notify()

    def _record_stored(
        self,
        accepted: list[tuple[ObjectKey, int]],
        new_keys: list[ObjectKey],
        new_sizes: list[int],
    ) -> None:
        """Record the size of each stored key that is not counted yet.

        Args:
            accepted: The keys a call stored, with their byte sizes.
            new_keys: Appended with the keys that were not counted before.
            new_sizes: Appended with the size of each appended key.
        """
        with self._lock:
            for key, size in accepted:
                if key in self._key_sizes:
                    continue
                self._key_sizes[key] = size
                new_keys.append(key)
                new_sizes.append(size)

    def _lookup(
        self,
        keys: list[ObjectKey],
        task_id: L2TaskId,
        submitted_at: float,
    ) -> None:
        """Look up and lock the keys of one task, record the result and
        signal the lookup event fd.

        Args:
            keys: The keys to look up.
            task_id: The ID that receives the result.
            submitted_at: Value of ``time.perf_counter()`` when the task was
                submitted.
        """
        timer = _TaskTimer(submitted_at)
        timer.start()
        bitmap = Bitmap(len(keys))
        accessed: list[ObjectKey] = []
        failed = False
        try:
            names = [object_key_to_yuanrong_key(key) for key in keys]
            for start, end in _split_batch([0] * len(keys)):
                try:
                    call_start = time.perf_counter()
                    try:
                        exists = self._kv_client.exist(names[start:end])
                    finally:
                        elapsed_seconds = time.perf_counter() - call_start
                        timer.add_data_system(elapsed_seconds)
                        logger.info(
                            "Yuanrong exists took %.3f ms, keys=%d",
                            elapsed_seconds * 1000.0,
                            end - start,
                        )
                except RuntimeError:
                    # The keys of this call stay unlocked and are misses.
                    logger.exception(
                        "YuanrongL2Adapter lookup task %d failed to look up "
                        "keys %d to %d",
                        task_id,
                        start,
                        end,
                    )
                    failed = True
                    continue
                accessed.extend(
                    self._lock_found(keys[start:end], exists, bitmap, start)
                )
        except Exception:
            logger.exception("YuanrongL2Adapter lookup task %d failed", task_id)
            failed = True

        with self._lock:
            self._completed_lookup_tasks[task_id] = bitmap
            if failed:
                self._failed_task_count += 1
        self._notify_keys_accessed(accessed)
        (
            total_ms,
            queue_ms,
            data_system_ms,
            lmcache_ms,
            _copy_ms,
            _copy_wait_ms,
            _copy_memmove_ms,
        ) = timer.summary()
        logger.info(
            "YuanrongL2Adapter lookup task %d took %.3f ms "
            "(queue %.3f ms, data_system %.3f ms, lmcache %.3f ms), keys=%d",
            task_id,
            total_ms,
            queue_ms,
            data_system_ms,
            lmcache_ms,
            len(keys),
        )
        self._lookup_efd.notify()

    def _lock_found(
        self,
        keys: list[ObjectKey],
        exists: Sequence[bool],
        bitmap: Bitmap,
        offset: int,
    ) -> list[ObjectKey]:
        """Count each found key as locked and set its bit.

        Args:
            keys: The keys of one lookup call.
            exists: Whether each key exists, in the order of ``keys``.
            bitmap: The bitmap of the task.
            offset: Index of ``keys[0]`` in the bitmap.

        Returns:
            The keys that were found.
        """
        found = [key for key, is_found in zip(keys, exists, strict=True) if is_found]
        with self._lock:
            for key in found:
                self._locked_keys[key] = self._locked_keys.get(key, 0) + 1
        for index, is_found in enumerate(exists):
            if is_found:
                bitmap.set(offset + index)
        return found

    def _load(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
        task_id: L2TaskId,
        submitted_at: float,
    ) -> None:
        """Load the objects of one task, record the result and signal the
        load event fd.

        An object is copied into its buffer only when both have the same
        byte size; any other key is reported as a miss, also a key that
        yuanrong evicted since the lookup.

        Args:
            keys: The keys to load.
            objects: The buffers to load into, one per key.
            task_id: The ID that receives the result.
            submitted_at: Value of ``time.perf_counter()`` when the task was
                submitted.
        """
        timer = _TaskTimer(submitted_at)
        timer.start()
        bitmap = Bitmap(len(keys))
        failed = False
        sizes: list[int] = []
        try:
            names = [object_key_to_yuanrong_key(key) for key in keys]
            destinations = [memoryview(obj.byte_array).cast("B") for obj in objects]
            sizes = [len(dst) for dst in destinations]
            for start, end in _split_batch(sizes):
                call_bytes = sum(sizes[start:end])
                try:
                    call_start = time.perf_counter()
                    try:
                        values = self._kv_client.get(names[start:end])
                    finally:
                        elapsed_seconds = time.perf_counter() - call_start
                        timer.add_data_system(elapsed_seconds)
                        logger.info(
                            "Yuanrong load_kvc took %.3f ms, bytes=%d",
                            elapsed_seconds * 1000.0,
                            call_bytes,
                        )
                except RuntimeError:
                    logger.exception(
                        "YuanrongL2Adapter load task %d failed to read keys %d to %d",
                        task_id,
                        start,
                        end,
                    )
                    failed = True
                    continue

                copies: list[tuple[int, int, int]] = []
                copied_indices: list[int] = []
                for index, value in enumerate(values, start=start):
                    if value is None:
                        continue
                    if value.nbytes != len(destinations[index]):
                        logger.warning(
                            "YuanrongL2Adapter load task %d: object %s has %d bytes, "
                            "the buffer has %d bytes; reporting a miss",
                            task_id,
                            names[index],
                            value.nbytes,
                            len(destinations[index]),
                        )
                        continue
                    # A read-only memoryview cannot be passed to
                    # ctypes.from_buffer; numpy only extracts the address of
                    # the SDK buffer for ctypes.memmove.
                    source = value.cast("B")
                    source_ptr = int(np.frombuffer(source, dtype=np.uint8).ctypes.data)
                    copies.append((objects[index].data_ptr, source_ptr, sizes[index]))
                    copied_indices.append(index)

                if copies:
                    copy_start = time.perf_counter()
                    copy_wait_seconds = 0.0
                    copy_memmove_seconds = 0.0
                    try:
                        (
                            copy_wait_seconds,
                            copy_memmove_seconds,
                        ) = self._run_copy_jobs(
                            copies,
                            self._load_copy_workers,
                            self._load_copy_executor,
                        )
                    finally:
                        timer.add_copy(
                            time.perf_counter() - copy_start,
                            copy_wait_seconds,
                            copy_memmove_seconds,
                        )
                    for index in copied_indices:
                        bitmap.set(index)
        except Exception:
            logger.exception("YuanrongL2Adapter load task %d failed", task_id)
            failed = True

        with self._lock:
            self._completed_load_tasks[task_id] = bitmap
            if failed:
                self._failed_task_count += 1
        (
            total_ms,
            queue_ms,
            data_system_ms,
            lmcache_ms,
            copy_ms,
            copy_wait_ms,
            copy_memmove_ms,
        ) = timer.summary()
        logger.info(
            "YuanrongL2Adapter load task %d took %.3f ms "
            "(queue %.3f ms, data_system %.3f ms, lmcache %.3f ms, "
            "copy %.3f ms, copy_wait %.3f ms, copy_memmove %.3f ms), "
            "keys=%d, bytes=%d",
            task_id,
            total_ms,
            queue_ms,
            data_system_ms,
            lmcache_ms,
            copy_ms,
            copy_wait_ms,
            copy_memmove_ms,
            len(keys),
            sum(sizes),
        )
        self._load_efd.notify()

    def _forget_stored(
        self,
        keys: list[ObjectKey],
        deleted_keys: list[ObjectKey],
        deleted_sizes: list[int],
    ) -> None:
        """Drop the recorded size of deleted keys.

        A key this instance never stored has the size 0.

        Args:
            keys: The keys a delete call removed.
            deleted_keys: Appended with ``keys``.
            deleted_sizes: Appended with the recorded size of each key.
        """
        with self._lock:
            for key in keys:
                deleted_keys.append(key)
                deleted_sizes.append(self._key_sizes.pop(key, 0))

    def _run_copy_jobs(
        self,
        copies: Sequence[tuple[int, int, int]],
        workers: int,
        executor: ThreadPoolExecutor,
        gate: threading.Semaphore | None = None,
    ) -> tuple[float, float]:
        """Run one batch of copy jobs and wait for all of them.

        Args:
            copies: ``(dst_ptr, src_ptr, nbytes)`` for each contiguous copy.
            workers: Number of copy workers of ``executor``.
            executor: Copy pool that runs the jobs.
            gate: Optional semaphore that limits concurrent batches. Wait
                time for the gate is included in the returned wait time.

        Returns:
            ``(wait_seconds, memmove_seconds)``: summed wait time and
            memmove time of the batch's copy jobs.
        """
        wait_seconds = 0.0
        acquired = False
        try:
            if gate is not None:
                gate_started = time.perf_counter()
                gate.acquire()
                acquired = True
                wait_seconds += time.perf_counter() - gate_started
            jobs = _plan_copy_jobs(copies, workers)
            if not jobs:
                return wait_seconds, 0.0
            futures = []
            for job in jobs:
                submitted_at = time.perf_counter()
                futures.append(executor.submit(_run_copy_job, job, submitted_at))
            # Wait for every job before raising so no copy still writes into
            # an L1 buffer or SDK buffer on failure.
            wait(futures)
            memmove_seconds = 0.0
            for future in futures:
                job_wait_seconds, job_memmove_seconds = future.result()
                wait_seconds += job_wait_seconds
                memmove_seconds += job_memmove_seconds
            return wait_seconds, memmove_seconds
        finally:
            if gate is not None and acquired:
                gate.release()

    def _copy_into_write_buffers(
        self,
        objects: Sequence[MemoryObj],
        write_buffers: Sequence[YuanrongWriteBuffer],
    ) -> tuple[float, float]:
        """Copy L1 objects into SDK write buffers on the store copy workers.

        Args:
            objects: The L1 objects to copy, one per buffer.
            write_buffers: Writable buffers from one ``mcreate`` call, in
                the order of ``objects``.

        Returns:
            ``(wait_seconds, memmove_seconds)``: summed wait time and
            memmove time of this batch's copy jobs.
        """
        copies = [
            (
                int(
                    np.frombuffer(
                        write_buffer.view.cast("B"), dtype=np.uint8
                    ).ctypes.data
                ),
                obj.data_ptr,
                write_buffer.view.nbytes,
            )
            for obj, write_buffer in zip(objects, write_buffers, strict=True)
        ]
        # Wait for every job before returning so the publish call sees every
        # buffer filled and no copy still writes into a buffer on failure.
        return self._run_copy_jobs(
            copies,
            self._store_copy_workers,
            self._store_copy_executor,
            self._store_copy_semaphore,
        )


register_l2_adapter_type("yuanrong", YuanrongL2AdapterConfig)


def _create_yuanrong_l2_adapter(
    config: L2AdapterConfigBase,
    l1_memory_desc: L1MemoryDesc | None = None,
) -> L2AdapterInterface:
    """Create a yuanrong L2 adapter from registry config."""
    return YuanrongL2Adapter(config)  # type: ignore[arg-type]


register_l2_adapter_factory("yuanrong", _create_yuanrong_l2_adapter)
