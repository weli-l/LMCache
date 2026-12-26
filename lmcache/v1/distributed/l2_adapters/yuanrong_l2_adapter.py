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
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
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
    YuanrongReadBuffer,
    YuanrongWriteBuffer,
    object_key_to_yuanrong_key,
)
from lmcache.v1.platform import create_event_notifier

logger = init_logger(__name__)

# The SDK runs a call in C++ while holding the GIL, so no other thread of the
# lmcache server process runs until the call returns. A task is split into
# calls of at most this many keys and ``max_bytes_per_request`` payload bytes,
# and the worker thread releases the GIL between two calls.
_MAX_KEYS_PER_REQUEST = 1000
_DEFAULT_MAX_BYTES_PER_REQUEST = 64 * 1024 * 1024

# Smallest piece of a parallel copy job. Smaller copies share one job so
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


def _split_batch(
    sizes: Sequence[int],
    max_bytes: int = _DEFAULT_MAX_BYTES_PER_REQUEST,
) -> Iterator[tuple[int, int]]:
    """Split a batch into ranges that each fit into one SDK call.

    A range holds at most ``_MAX_KEYS_PER_REQUEST`` items whose sizes sum to
    at most ``max_bytes``. An item that is larger than the byte budget forms
    a range of its own.

    Args:
        sizes: Size of each item. Pass zeros for a batch without a payload.
        max_bytes: Maximum summed payload bytes per SDK call.

    Yields:
        ``(start, end)`` of each range.
    """
    start = 0
    payload = 0
    for index, size in enumerate(sizes):
        if index > start and (
            index - start == _MAX_KEYS_PER_REQUEST or payload + size > max_bytes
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
    """Split byte copies into balanced single-wave jobs for ``workers`` copy threads.

    Total bytes are divided evenly into at most ``workers`` jobs, each sized
    to ``max(_MIN_COPY_CHUNK_BYTES, ceil(total_bytes / workers))`` bytes.
    Contiguous copies are sliced at job boundaries so every job carries the
    same byte budget (up to the final remainder), running in a single parallel
    wave without inter-wave queueing or GIL contention.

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
    job_bytes = max(
        _MIN_COPY_CHUNK_BYTES,
        (total_bytes + workers - 1) // workers,
    )
    jobs: list[list[tuple[int, int, int]]] = []
    current: list[tuple[int, int, int]] = []
    remaining = job_bytes
    for dst_ptr, src_ptr, nbytes in copies:
        offset = 0
        while offset < nbytes:
            take = min(remaining, nbytes - offset)
            current.append((dst_ptr + offset, src_ptr + offset, take))
            offset += take
            remaining -= take
            if remaining == 0:
                jobs.append(current)
                current = []
                remaining = job_bytes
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
) -> tuple[float, float, float]:
    """Copy one job and report its wait, memmove and completion times.

    Args:
        segments: ``(dst_ptr, src_ptr, nbytes)`` byte ranges to copy.
        submitted_at: Value of ``time.perf_counter()`` when the job was
            submitted to its copy pool.

    Returns:
        ``(wait_seconds, memmove_seconds, finished_at)``: time from
        submission until a copy worker starts the job, time spent copying
        the job's segments, and completion timestamp.
    """
    started_at = time.perf_counter()
    _copy_segments(segments)
    finished_at = time.perf_counter()
    return started_at - submitted_at, finished_at - started_at, finished_at


def _submit_copy_jobs(
    copies: Sequence[tuple[int, int, int]],
    workers: int,
    executor: ThreadPoolExecutor,
) -> tuple[list[Future[tuple[float, float, float]]], float]:
    """Plan and submit copy jobs to ``executor`` without waiting.

    Args:
        copies: ``(dst_ptr, src_ptr, nbytes)`` for each contiguous copy.
        workers: Number of copy workers of ``executor``.
        executor: Copy pool that runs the jobs.

    Returns:
        ``(futures, copy_start)`` where ``futures`` is empty when there are
        no non-empty copies.
    """
    jobs = _plan_copy_jobs(copies, workers)
    if not jobs:
        return [], 0.0
    copy_start = time.perf_counter()
    futures: list[Future[tuple[float, float, float]]] = []
    for job in jobs:
        submitted_at = time.perf_counter()
        futures.append(executor.submit(_run_copy_job, job, submitted_at))
    return futures, copy_start


def _collect_copy_jobs(
    futures: Sequence[Future[tuple[float, float, float]]],
    copy_start: float,
    extra_wait_seconds: float = 0.0,
) -> tuple[float, float, float]:
    """Wait for every copy job and return its wall, wait and memmove times.

    Always waits for every future before raising, so no copy job still reads
    or writes an L1 or SDK buffer on failure.

    Args:
        futures: Futures returned by :func:`_submit_copy_jobs`.
        copy_start: Timestamp recorded when the batch copy started.
        extra_wait_seconds: Optional gate wait time to include in wait.

    Returns:
        ``(wall_seconds, wait_seconds, memmove_seconds)``.
    """
    if not futures:
        return 0.0, extra_wait_seconds, 0.0
    wait(futures)
    wait_seconds = extra_wait_seconds
    memmove_seconds = 0.0
    max_finished_at = copy_start
    for future in futures:
        job_wait_seconds, job_memmove_seconds, finished_at = future.result()
        wait_seconds += job_wait_seconds
        memmove_seconds += job_memmove_seconds
        if finished_at > max_finished_at:
            max_finished_at = finished_at
    return max(0.0, max_finished_at - copy_start), wait_seconds, memmove_seconds


@dataclass
class _PendingLoadCopy:
    """In-flight load copy batch kept alive until its jobs finish."""

    futures: list[Future[tuple[float, float, float]]]
    copy_start: float
    copied_indices: list[int]
    buffers: list[YuanrongReadBuffer | None]


@dataclass
class _PendingStoreCopy:
    """In-flight store copy batch waiting to be published."""

    start: int
    end: int
    call_bytes: int
    write_buffers: list[YuanrongWriteBuffer]
    futures: list[Future[tuple[float, float, float]]]
    copy_start: float
    mcreate_seconds: float
    gate_wait_seconds: float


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
    - ``max_bytes_per_request``: maximum payload bytes per SDK batch call.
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
        max_bytes_per_request: int = _DEFAULT_MAX_BYTES_PER_REQUEST,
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
        self.max_bytes_per_request = max_bytes_per_request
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
            max_bytes_per_request=_integer_field(
                d, "max_bytes_per_request", _DEFAULT_MAX_BYTES_PER_REQUEST, 1
            ),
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
            "- max_bytes_per_request (int): maximum payload bytes per SDK "
            f"batch call (default {_DEFAULT_MAX_BYTES_PER_REQUEST})\n"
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
        self._max_bytes_per_request = config.max_bytes_per_request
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
            "(worker_addr=%s lookup_workers=%d load_workers=%d store_workers=%d "
            "load_copy_workers=%d store_copy_workers=%d store_copy_concurrency=%d "
            "max_bytes_per_request=%d)",
            config.worker_addr or "<from environment>",
            config.lookup_workers,
            config.load_workers,
            config.store_workers,
            config.load_copy_workers,
            config.store_copy_workers,
            config.store_copy_concurrency,
            config.max_bytes_per_request,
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

        Acquires a store copy slot before allocating SDK write buffers so
        waiting tasks do not pin worker shared memory or contend for the GIL
        with ``mcreate``. Multi-batch tasks overlap the next batch's
        ``mcreate`` and the previous batch's ``mset_buffers`` with parallel
        GIL-releasing copies.

        Args:
            keys: The keys to store.
            objects: The objects to store, one per key.
            task_id: The ID that receives the result.
            submitted_at: Value of ``time.perf_counter()`` when the task was
                submitted.
        """
        timer = _TaskTimer(submitted_at)
        timer.start()
        sizes = [obj.get_size() for obj in objects]
        names = [object_key_to_yuanrong_key(key) for key in keys]
        batches = list(_split_batch(sizes, self._max_bytes_per_request))
        transferred = 0
        success = True
        new_keys: list[ObjectKey] = []
        new_sizes: list[int] = []
        pending: _PendingStoreCopy | None = None
        acquired = False
        try:
            if batches:
                gate_started = time.perf_counter()
                self._store_copy_semaphore.acquire()
                acquired = True
                gate_wait_seconds = time.perf_counter() - gate_started
            else:
                gate_wait_seconds = 0.0

            for start, end in batches:
                call_bytes = sum(sizes[start:end])
                call_start = time.perf_counter()
                try:
                    write_buffers = self._kv_client.mcreate(
                        names[start:end], sizes[start:end]
                    )
                    mcreate_seconds = time.perf_counter() - call_start
                except RuntimeError:
                    mcreate_seconds = time.perf_counter() - call_start
                    timer.add_data_system(mcreate_seconds)
                    logger.info(
                        "Yuanrong store_kvc took %.3f ms, bytes=%d",
                        mcreate_seconds * 1000.0,
                        call_bytes,
                    )
                    logger.exception(
                        "YuanrongL2Adapter store task %d failed to write keys %d to %d",
                        task_id,
                        start,
                        end,
                    )
                    success = False
                    continue

                batch_gate_wait = gate_wait_seconds
                gate_wait_seconds = 0.0

                if pending is not None:
                    prev = pending
                    pending = None
                    copy_wall, copy_wait, copy_memmove = _collect_copy_jobs(
                        prev.futures,
                        prev.copy_start,
                        prev.gate_wait_seconds,
                    )
                    timer.add_copy(copy_wall, copy_wait, copy_memmove)
                    # Start the next batch's copy before publishing the previous
                    # batch so mset_buffers overlaps with GIL-free memmove.
                    pending = self._submit_store_copy(
                        start,
                        end,
                        call_bytes,
                        objects[start:end],
                        write_buffers,
                        mcreate_seconds,
                        batch_gate_wait,
                    )
                    batch_ok = self._publish_store_batch(
                        prev,
                        keys,
                        sizes,
                        task_id,
                        timer,
                        new_keys,
                        new_sizes,
                    )
                    if batch_ok:
                        transferred += prev.call_bytes
                    else:
                        success = False
                else:
                    pending = self._submit_store_copy(
                        start,
                        end,
                        call_bytes,
                        objects[start:end],
                        write_buffers,
                        mcreate_seconds,
                        batch_gate_wait,
                    )

            if pending is not None:
                last = pending
                pending = None
                copy_wall, copy_wait, copy_memmove = _collect_copy_jobs(
                    last.futures,
                    last.copy_start,
                    last.gate_wait_seconds,
                )
                timer.add_copy(copy_wall, copy_wait, copy_memmove)
                batch_ok = self._publish_store_batch(
                    last,
                    keys,
                    sizes,
                    task_id,
                    timer,
                    new_keys,
                    new_sizes,
                )
                if batch_ok:
                    transferred += last.call_bytes
                else:
                    success = False
        except Exception:
            logger.exception("YuanrongL2Adapter store task %d failed", task_id)
            success = False
        finally:
            if pending is not None:
                if pending.futures:
                    wait(pending.futures)
                pending.write_buffers.clear()
                pending = None
            if acquired:
                self._store_copy_semaphore.release()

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
        yuanrong evicted since the lookup. Multi-batch tasks overlap the next
        batch's ``get`` call with the previous batch's parallel copies and
        drop each batch's SDK read buffers as soon as its copies finish.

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
        pending: _PendingLoadCopy | None = None
        try:
            names = [object_key_to_yuanrong_key(key) for key in keys]
            sizes = [obj.get_size() for obj in objects]
            for start, end in _split_batch(sizes, self._max_bytes_per_request):
                call_bytes = sum(sizes[start:end])
                try:
                    call_start = time.perf_counter()
                    try:
                        read_buffers = self._kv_client.get(names[start:end])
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
                for index, read_buffer in enumerate(read_buffers, start=start):
                    if read_buffer is None:
                        continue
                    value = read_buffer.view
                    if value.nbytes != sizes[index]:
                        logger.warning(
                            "YuanrongL2Adapter load task %d: object %s has %d bytes, "
                            "the buffer has %d bytes; reporting a miss",
                            task_id,
                            names[index],
                            value.nbytes,
                            sizes[index],
                        )
                        continue
                    # A read-only memoryview cannot be passed to
                    # ctypes.from_buffer; numpy only extracts the address of
                    # the SDK buffer for ctypes.memmove.
                    source = value.cast("B")
                    source_ptr = int(np.frombuffer(source, dtype=np.uint8).ctypes.data)
                    copies.append((objects[index].data_ptr, source_ptr, sizes[index]))
                    copied_indices.append(index)

                if pending is not None:
                    prev = pending
                    pending = None
                    self._finish_load_copy(prev, bitmap, timer)

                if copies:
                    futures, copy_start = _submit_copy_jobs(
                        copies,
                        self._load_copy_workers,
                        self._load_copy_executor,
                    )
                    pending = _PendingLoadCopy(
                        futures=futures,
                        copy_start=copy_start,
                        copied_indices=copied_indices,
                        buffers=read_buffers,
                    )
                else:
                    read_buffers.clear()

            if pending is not None:
                last = pending
                pending = None
                self._finish_load_copy(last, bitmap, timer)
        except Exception:
            logger.exception("YuanrongL2Adapter load task %d failed", task_id)
            failed = True
        finally:
            if pending is not None:
                if pending.futures:
                    wait(pending.futures)
                pending.buffers.clear()
                pending = None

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

    def _finish_load_copy(
        self,
        pending: _PendingLoadCopy,
        bitmap: Bitmap,
        timer: _TaskTimer,
    ) -> None:
        """Wait for one load batch's copy jobs, mark its bitmap bits and drop
        its SDK read buffers."""
        try:
            copy_wall, copy_wait, copy_memmove = _collect_copy_jobs(
                pending.futures,
                pending.copy_start,
            )
            timer.add_copy(copy_wall, copy_wait, copy_memmove)
            for index in pending.copied_indices:
                bitmap.set(index)
        finally:
            pending.buffers.clear()

    def _submit_store_copy(
        self,
        start: int,
        end: int,
        call_bytes: int,
        objects: Sequence[MemoryObj],
        write_buffers: list[YuanrongWriteBuffer],
        mcreate_seconds: float,
        gate_wait_seconds: float,
    ) -> _PendingStoreCopy:
        """Submit copy jobs from L1 objects into SDK write buffers."""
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
        futures, copy_start = _submit_copy_jobs(
            copies,
            self._store_copy_workers,
            self._store_copy_executor,
        )
        return _PendingStoreCopy(
            start=start,
            end=end,
            call_bytes=call_bytes,
            write_buffers=write_buffers,
            futures=futures,
            copy_start=copy_start,
            mcreate_seconds=mcreate_seconds,
            gate_wait_seconds=gate_wait_seconds,
        )

    def _publish_store_batch(
        self,
        pending: _PendingStoreCopy,
        keys: list[ObjectKey],
        sizes: list[int],
        task_id: L2TaskId,
        timer: _TaskTimer,
        new_keys: list[ObjectKey],
        new_sizes: list[int],
    ) -> bool:
        """Publish one filled store batch, drop its write buffers and account
        its keys on success."""
        call_start = time.perf_counter()
        batch_sdk_seconds = pending.mcreate_seconds
        try:
            try:
                self._kv_client.mset_buffers(pending.write_buffers)
            finally:
                batch_sdk_seconds += time.perf_counter() - call_start
                timer.add_data_system(batch_sdk_seconds)
                logger.info(
                    "Yuanrong store_kvc took %.3f ms, bytes=%d",
                    batch_sdk_seconds * 1000.0,
                    pending.call_bytes,
                )
        except RuntimeError:
            logger.exception(
                "YuanrongL2Adapter store task %d failed to write keys %d to %d",
                task_id,
                pending.start,
                pending.end,
            )
            return False
        finally:
            pending.write_buffers.clear()

        accepted = list(
            zip(
                keys[pending.start : pending.end],
                sizes[pending.start : pending.end],
                strict=True,
            )
        )
        self._record_stored(accepted, new_keys, new_sizes)
        return True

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


register_l2_adapter_type("yuanrong", YuanrongL2AdapterConfig)


def _create_yuanrong_l2_adapter(
    config: L2AdapterConfigBase,
    l1_memory_desc: L1MemoryDesc | None = None,
) -> L2AdapterInterface:
    """Create a yuanrong L2 adapter from registry config."""
    return YuanrongL2Adapter(config)  # type: ignore[arg-type]


register_l2_adapter_factory("yuanrong", _create_yuanrong_l2_adapter)
