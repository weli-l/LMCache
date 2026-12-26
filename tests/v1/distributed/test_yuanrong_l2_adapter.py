# SPDX-License-Identifier: Apache-2.0
"""Unit and integration tests for the yuanrong-datasystem MP L2 adapter.

The unit tests drive ``YuanrongL2Adapter`` through ``L2AdapterInterface``
against an in-memory fake of the yuanrong ``KVClient`` calls, so neither
``openyuanrong-datasystem`` nor a worker is needed.  The tests of
``YuanrongKVClient`` splice a fake ``yr.datasystem`` module into
``sys.modules`` for a single test.  The integration test at the end runs
only when ``LMCACHE_YUANRONG_WORKER_ADDR`` names a reachable worker.
"""

# Standard
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import cast
import argparse
import enum
import json
import logging
import os
import re
import select
import sys
import threading
import time
import types

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.internal_api import L2AdapterListener, L2StoreResult
from lmcache.v1.distributed.l2_adapters import (
    L2AdapterInterface,
    create_l2_adapter,
    yuanrong_l2_adapter,
)
from lmcache.v1.distributed.l2_adapters.config import (
    add_l2_adapters_args,
    parse_args_to_l2_adapters_config,
)
from lmcache.v1.distributed.l2_adapters.yuanrong_client import (
    YuanrongKVClient,
    YuanrongKVClientInterface,
    YuanrongReadBuffer,
    YuanrongWriteBuffer,
    object_key_to_yuanrong_key,
)
from lmcache.v1.distributed.l2_adapters.yuanrong_l2_adapter import (
    YuanrongL2Adapter,
    YuanrongL2AdapterConfig,
)
from lmcache.v1.memory_management import (
    MemoryFormat,
    MemoryObj,
    MemoryObjMetadata,
    TensorMemoryObj,
)
from lmcache.v1.platform import consume_fd

_EMPTY_LAYOUT = MemoryLayoutDesc(shapes=[], dtypes=[])
_TEST_WORKER_ADDR = "10.0.0.1:31501"
_MIB = 1024 * 1024

# Bounds of one SDK call, as documented in
# docs/design/v1/distributed/l2_adapters/yuanrong.md.  They limit how long
# an SDK call stalls the rest of the lmcache server process.
_MAX_KEYS_PER_CALL = 1000
_MAX_BYTES_PER_CALL = 64 * _MIB


class _FakeWriteHandle:
    """Writable memory that backs one fake ``mcreate`` buffer."""

    def __init__(self, key: str, size: int) -> None:
        self.key = key
        self.data = bytearray(size)


class _FakeKVClient:
    """In-memory stand-in for ``YuanrongKVClient`` in adapter unit tests.

    It reproduces the SDK behaviour the adapter relies on: ``mcreate``
    returns writable buffers whose bytes are stored when ``mset_buffers``
    publishes them, and a rejected key makes that call raise without naming
    the key.  A delete reports only the keys that failed.
    """

    def __init__(self) -> None:
        self.values: dict[str, bytes] = {}
        #: (key count, payload bytes) of every published store batch.
        self.store_calls: list[tuple[int, int]] = []
        self.exist_sizes: list[int] = []
        self.get_sizes: list[int] = []
        self.delete_sizes: list[int] = []
        self.store_failed_keys: set[str] = set()
        self.mcreate_error: Exception | None = None
        self.mset_buffers_error: Exception | None = None
        self.exist_error: Exception | None = None
        self.get_error: Exception | None = None
        self.delete_failed_keys: set[str] = set()
        self.delete_error: Exception | None = None
        self._lock = threading.Lock()

    def mset(self, keys: Sequence[str], vals: Sequence[memoryview]) -> list[str]:
        with self._lock:
            failed: list[str] = []
            for key, val in zip(keys, vals, strict=True):
                if key in self.store_failed_keys:
                    failed.append(key)
                    continue
                self.values[key] = bytes(val.cast("B"))
            return failed

    def mcreate(
        self, keys: Sequence[str], sizes: Sequence[int]
    ) -> list[YuanrongWriteBuffer]:
        if self.mcreate_error is not None:
            raise self.mcreate_error
        with self._lock:
            return [
                YuanrongWriteBuffer(handle=handle, view=memoryview(handle.data))
                for handle in (
                    _FakeWriteHandle(key, size)
                    for key, size in zip(keys, sizes, strict=True)
                )
            ]

    def mset_buffers(self, buffers: Sequence[YuanrongWriteBuffer]) -> None:
        if self.mset_buffers_error is not None:
            raise self.mset_buffers_error
        with self._lock:
            self.store_calls.append(
                (len(buffers), sum(buffer.view.nbytes for buffer in buffers))
            )
            failed = False
            for buffer in buffers:
                handle = buffer.handle
                assert isinstance(handle, _FakeWriteHandle)
                if handle.key in self.store_failed_keys:
                    failed = True
                    continue
                self.values[handle.key] = bytes(buffer.view.cast("B"))
            if failed:
                raise RuntimeError(
                    "code: [K_RUNTIME_ERROR], msg: [Some objects set failed in worker]"
                )

    def exist(self, keys: Sequence[str]) -> list[bool]:
        if self.exist_error is not None:
            raise self.exist_error
        with self._lock:
            self.exist_sizes.append(len(keys))
            return [key in self.values for key in keys]

    def get(self, keys: Sequence[str]) -> list[YuanrongReadBuffer | None]:
        if self.get_error is not None:
            raise self.get_error
        with self._lock:
            self.get_sizes.append(len(keys))
            return [
                None
                if key not in self.values
                else YuanrongReadBuffer(handle=key, view=memoryview(self.values[key]))
                for key in keys
            ]

    def delete(self, keys: Sequence[str]) -> list[str]:
        if self.delete_error is not None:
            raise self.delete_error
        with self._lock:
            self.delete_sizes.append(len(keys))
            failed = [key for key in keys if key in self.delete_failed_keys]
            for key in keys:
                if key not in self.delete_failed_keys:
                    del self.values[key]
        return failed


class _FakeWriteMode(enum.IntEnum):
    """Members of ``yr.datasystem.WriteMode`` used by the adapter."""

    NONE_L2_CACHE = 0
    WRITE_THROUGH_L2_CACHE = 1
    WRITE_BACK_L2_CACHE = 2
    NONE_L2_CACHE_EVICT = 3
    WRITE_BACK_L2_CACHE_EVICT = 4


class _FakeExistenceOpt(enum.IntEnum):
    """Members of ``yr.datasystem.kv_client.ExistenceOpt``."""

    NONE = 0
    NX = 1


@dataclass(frozen=True)
class _FakeSDKBuffer:
    """Stand-in for the buffer object the SDK returns from a read."""

    data: bytes

    def immutable_data(
        self, with_latch: bool = False, timeout_sec: int = 60
    ) -> memoryview:
        return memoryview(self.data)


@dataclass(frozen=True)
class _FakeSDKMSetCall:
    keys: list[str]
    item_sizes: list[int]
    byte_sizes: list[int]
    write_mode: _FakeWriteMode
    ttl_second: int
    existence_opt: _FakeExistenceOpt


@dataclass(frozen=True)
class _FakeSDKMcreateCall:
    keys: list[str]
    sizes: list[int]
    write_mode: _FakeWriteMode
    ttl_second: int


class _FakeSDKWriteBuffer:
    """Stand-in for a buffer returned by ``KVClient.mcreate``."""

    def __init__(self, key: str, size: int) -> None:
        self.key = key
        self._data = bytearray(size)

    def MutableData(self) -> memoryview:  # noqa: N802
        return memoryview(self._data)


class _FakeSDKKVClient:
    """Stand-in for ``yr.datasystem.KVClient``.

    ``YuanrongKVClient`` builds it instead of the real SDK client, so a
    test can check which SDK calls the wrapper makes.
    """

    def __init__(
        self,
        host: str = "",
        port: int = 0,
        connect_timeout_ms: int = 9000,
        req_timeout_ms: int = 0,
    ) -> None:
        self.host = host
        self.port = port
        self.connect_timeout_ms = connect_timeout_ms
        self.req_timeout_ms = req_timeout_ms
        self.initialized = False
        self.values: dict[str, bytes] = {}
        self.mset_calls: list[_FakeSDKMSetCall] = []
        self.mcreate_calls: list[_FakeSDKMcreateCall] = []
        self.mset_buffer_calls: list[list[str]] = []
        self.deleted_batches: list[list[str]] = []
        # Code of the status a read reports when none of its keys exists.
        # Older SDKs name it K_NOT_FOUND; SDKs since 0.10 print the
        # human-readable "Key not found".
        self.not_found_status = "K_NOT_FOUND"
        # When set, every call fails the way the SDK reports a status error.
        self.error: str | None = None

    def _raise_if_failed(self) -> None:
        if self.error is not None:
            raise RuntimeError(self.error)

    def init(self) -> None:
        self._raise_if_failed()
        self.initialized = True

    def mset(
        self,
        keys: Sequence[str],
        vals: Sequence[memoryview],
        write_mode: _FakeWriteMode,
        ttl_second: int,
        existence_opt: _FakeExistenceOpt,
    ) -> list[str]:
        self.mset_calls.append(
            _FakeSDKMSetCall(
                keys=list(keys),
                item_sizes=[val.itemsize for val in vals],
                byte_sizes=[val.nbytes for val in vals],
                write_mode=write_mode,
                ttl_second=ttl_second,
                existence_opt=existence_opt,
            )
        )
        self._raise_if_failed()
        for key, val in zip(keys, vals, strict=True):
            self.values[key] = bytes(val)[: len(val)]
        return []

    def mcreate(
        self,
        keys: Sequence[str],
        sizes: Sequence[int],
        write_mode: _FakeWriteMode,
        ttl_second: int,
    ) -> list[_FakeSDKWriteBuffer]:
        self.mcreate_calls.append(
            _FakeSDKMcreateCall(
                keys=list(keys),
                sizes=list(sizes),
                write_mode=write_mode,
                ttl_second=ttl_second,
            )
        )
        self._raise_if_failed()
        return [
            _FakeSDKWriteBuffer(key, size)
            for key, size in zip(keys, sizes, strict=True)
        ]

    def mset_buffer(self, buffers: Sequence[_FakeSDKWriteBuffer]) -> None:
        self._raise_if_failed()
        self.mset_buffer_calls.append([buffer.key for buffer in buffers])
        for buffer in buffers:
            self.values[buffer.key] = bytes(buffer.MutableData())

    def exist(self, keys: Sequence[str]) -> list[bool]:
        self._raise_if_failed()
        return [key in self.values for key in keys]

    def get_read_only_buffers(self, keys: Sequence[str]) -> list[_FakeSDKBuffer | None]:
        # No timeout parameter: the wrapper has to pass the keys alone, the
        # one form of the call that every SDK version accepts.
        self._raise_if_failed()
        buffers = [
            None if key not in self.values else _FakeSDKBuffer(self.values[key])
            for key in keys
        ]
        if all(buffer is None for buffer in buffers):
            # Like the SDK: a read in which no key exists raises.
            raise RuntimeError(
                f"code: [{self.not_found_status}], "
                "msg: [Cannot get objects from worker]"
            )
        return buffers

    def delete(self, keys: Sequence[str]) -> list[str]:
        self._raise_if_failed()
        self.deleted_batches.append(list(keys))
        for key in keys:
            # Like the worker: deleting a key that does not exist succeeds.
            self.values.pop(key, None)
        return []


class _FakeSDK:
    """Fake ``yr`` package together with the clients built from it."""

    def __init__(self) -> None:
        self.clients: list[_FakeSDKKVClient] = []
        # When set, clients built from now on fail every call.
        self.fail_with: str | None = None

    def build_client(self, **kwargs: int | str) -> _FakeSDKKVClient:
        client = _FakeSDKKVClient(**kwargs)  # type: ignore[arg-type]
        client.error = self.fail_with
        self.clients.append(client)
        return client


@pytest.fixture
def fake_client() -> _FakeKVClient:
    return _FakeKVClient()


@pytest.fixture
def adapter(fake_client: _FakeKVClient) -> Iterator[YuanrongL2Adapter]:
    cfg = YuanrongL2AdapterConfig.from_dict(
        {"type": "yuanrong", "worker_addr": _TEST_WORKER_ADDR, "num_workers": 2}
    )
    adapter = YuanrongL2Adapter(cfg, kv_client=fake_client)
    yield adapter
    adapter.close()


@pytest.fixture
def fake_sdk(monkeypatch: pytest.MonkeyPatch) -> Iterator[_FakeSDK]:
    """Splice a fake ``yr`` package into ``sys.modules`` for one test."""
    sdk = _FakeSDK()
    modules = {
        name: types.ModuleType(name)
        for name in (
            "yr",
            "yr.datasystem",
            "yr.datasystem.object_client",
            "yr.datasystem.kv_client",
        )
    }
    modules["yr.datasystem.object_client"].WriteMode = _FakeWriteMode  # type: ignore[attr-defined]
    modules["yr.datasystem.kv_client"].ExistenceOpt = _FakeExistenceOpt  # type: ignore[attr-defined]
    modules["yr.datasystem.kv_client"].KVClient = sdk.build_client  # type: ignore[attr-defined]
    modules["yr.datasystem"].WriteMode = _FakeWriteMode  # type: ignore[attr-defined]
    modules["yr.datasystem"].KVClient = sdk.build_client  # type: ignore[attr-defined]
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    yield sdk


def create_object_key(chunk_id: int, model_name: str = "test/model") -> ObjectKey:
    return ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(chunk_id),
        model_name=model_name,
        kv_rank=0,
    )


def float_values(obj: MemoryObj) -> torch.Tensor:
    """Return the values of an object made by ``create_memory_obj``."""
    tensor = obj.tensor
    assert tensor is not None
    return tensor


def create_memory_obj(size: int = 16, fill_value: float = 1.0) -> MemoryObj:
    raw_data = torch.empty(size, dtype=torch.float32)
    raw_data.fill_(fill_value)
    metadata = MemoryObjMetadata(
        shape=torch.Size([size]),
        dtype=torch.float32,
        address=0,
        phy_size=size * 4,
        fmt=MemoryFormat.KV_2LTD,
        ref_count=1,
    )
    return TensorMemoryObj(raw_data, metadata, parent_allocator=None)


def wait_for_event_fd(event_fd: int, timeout: float = 5.0) -> bool:
    poll = select.poll()
    poll.register(event_fd, select.POLLIN)
    events = poll.poll(timeout * 1000)
    if events:
        try:
            consume_fd(event_fd)
        except BlockingIOError:
            pass
        return True
    return False


def store(
    adapter: L2AdapterInterface,
    keys: list[ObjectKey],
    objects: list[MemoryObj],
    timeout: float = 5.0,
):
    """Store *keys* and return the completed store result."""
    tid = adapter.submit_store_task(keys, objects)
    assert wait_for_event_fd(adapter.get_store_event_fd(), timeout)
    return adapter.pop_completed_store_tasks()[tid]


def lookup(
    adapter: L2AdapterInterface,
    keys: list[ObjectKey],
    timeout: float = 5.0,
):
    tid = adapter.submit_lookup_and_lock_task(keys, {0: _EMPTY_LAYOUT})
    assert wait_for_event_fd(adapter.get_lookup_and_lock_event_fd(), timeout)
    return adapter.query_lookup_and_lock_result(tid)


def load(
    adapter: L2AdapterInterface,
    keys: list[ObjectKey],
    objects: list[MemoryObj],
    timeout: float = 5.0,
):
    tid = adapter.submit_load_task(keys, objects)
    assert wait_for_event_fd(adapter.get_load_event_fd(), timeout)
    return adapter.query_load_result(tid)


class _StepClock:
    """Fake ``perf_counter`` that advances by a fixed step on every call."""

    def __init__(self, start: float = 10.0, step: float = 0.001) -> None:
        self.current = start
        self.step = step

    def __call__(self) -> float:
        value = self.current
        self.current += self.step
        return value


class _LogCapture(logging.Handler):
    """Collect the formatted messages the adapter logger emits."""

    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


@pytest.fixture
def step_clock(monkeypatch: pytest.MonkeyPatch) -> _StepClock:
    """Replace ``time`` in the adapter module with a deterministic clock."""
    clock = _StepClock()
    monkeypatch.setattr(
        yuanrong_l2_adapter, "time", types.SimpleNamespace(perf_counter=clock)
    )
    return clock


@pytest.fixture
def adapter_logs() -> Iterator[list[str]]:
    """Capture the messages the adapter logger emits."""
    handler = _LogCapture()
    log = logging.getLogger(yuanrong_l2_adapter.logger.name)
    log.addHandler(handler)
    try:
        yield handler.messages
    finally:
        log.removeHandler(handler)


class _RecordingListener(L2AdapterListener):
    def __init__(self) -> None:
        self.stored: list[list[ObjectKey]] = []
        self.stored_sizes: list[list[int]] = []
        self.accessed: list[list[ObjectKey]] = []
        self.deleted: list[list[ObjectKey]] = []

    def on_l2_keys_stored(self, keys, sizes) -> None:
        self.stored.append(list(keys))
        self.stored_sizes.append(list(sizes))

    def on_l2_keys_accessed(self, keys) -> None:
        self.accessed.append(list(keys))

    def on_l2_keys_deleted(self, keys) -> None:
        self.deleted.append(list(keys))


class TestYuanrongKey:
    def test_layout(self) -> None:
        key = ObjectKey(chunk_hash=b"\x00\x01\x02\x03", model_name="llama", kv_rank=255)
        assert object_key_to_yuanrong_key(key) == "llama@000000ff@0@00010203"

    def test_object_group_id_is_embedded(self) -> None:
        key = ObjectKey(
            chunk_hash=b"\x00\x01\x02\x03",
            model_name="llama",
            kv_rank=255,
            object_group_id=5,
        )
        assert object_key_to_yuanrong_key(key) == "llama@000000ff@5@00010203"

    def test_cache_salt_is_appended(self) -> None:
        key = ObjectKey(
            chunk_hash=b"\x00\x01\x02\x03",
            model_name="llama",
            kv_rank=0,
            cache_salt="user-42",
        )
        assert object_key_to_yuanrong_key(key) == "llama@00000000@0@00010203@user-42"

    def test_model_name_is_percent_encoded(self) -> None:
        key = create_object_key(1, model_name="/models/qwen")
        assert object_key_to_yuanrong_key(key).startswith("%2Fmodels%2Fqwen@")

    def test_key_stays_in_the_yuanrong_alphabet(self) -> None:
        # A '~' survives URL quoting, and yuanrong rejects every character
        # outside [a-zA-Z0-9.\-_!@#%^*()+=:;].
        key = ObjectKey(
            chunk_hash=b"\x00\x01\x02\x03",
            model_name="/models/qwen~7B",
            kv_rank=0,
            cache_salt="tenant a",
        )
        name = object_key_to_yuanrong_key(key)
        assert re.fullmatch(r"[a-zA-Z0-9.\-_!@#%^*()+=:;]+", name)

    def test_encoding_distinguishes_model_names(self) -> None:
        plain = ObjectKey(chunk_hash=b"\x01", model_name="org/a/b", kv_rank=0)
        escaped = ObjectKey(chunk_hash=b"\x01", model_name="org/a%2Fb", kv_rank=0)
        assert object_key_to_yuanrong_key(plain) != object_key_to_yuanrong_key(escaped)

    def test_encoding_with_tags_matches_canonical_layout(self) -> None:
        tagged = ObjectKey(
            chunk_hash=b"\x00\x01\x02\x03",
            model_name="/models/qwen",
            kv_rank=2,
            object_group_id=1,
            cache_salt="tenant a",
            tags={"env": "prod"},
        )
        tagged_no_salt = ObjectKey(
            chunk_hash=b"\x00\x01\x02\x03",
            model_name="/models/qwen",
            kv_rank=2,
            object_group_id=1,
            tags={"env": "prod"},
        )
        name = object_key_to_yuanrong_key(tagged)
        name_no_salt = object_key_to_yuanrong_key(tagged_no_salt)
        assert name.startswith("%2Fmodels%2Fqwen@00000002@1@00010203@tenant%20a@x1-")
        assert name_no_salt.startswith("%2Fmodels%2Fqwen@00000002@1@00010203@@x1-")
        assert re.fullmatch(r"[a-zA-Z0-9.\-_!@#%^*()+=:;]+", name)
        assert re.fullmatch(r"[a-zA-Z0-9.\-_!@#%^*()+=:;]+", name_no_salt)


class TestCopyJobPlanning:
    def test_plan_copy_jobs_balances_into_single_wave(self) -> None:
        # 5 objects of 6 MiB each (30 MiB total) across 4 copy workers must
        # split into 4 equal 7.5 MiB jobs (1 wave), not 10 unbalanced jobs.
        six_mib = 6 * _MIB
        copies = [(1000 + i * six_mib, 2000 + i * six_mib, six_mib) for i in range(5)]
        jobs = yuanrong_l2_adapter._plan_copy_jobs(copies, workers=4)

        assert len(jobs) == 4
        assert [sum(nbytes for _, _, nbytes in job) for job in jobs] == [
            int(7.5 * _MIB)
        ] * 4
        # Every byte of every input copy is covered in exact order.
        covered = sum(nbytes for job in jobs for _, _, nbytes in job)
        assert covered == 5 * six_mib

    def test_plan_copy_jobs_never_exceeds_worker_count(self) -> None:
        copies = [(i * 10 * _MIB, i * 10 * _MIB, 3 * _MIB) for i in range(7)]
        for workers in (1, 2, 4, 8, 16):
            jobs = yuanrong_l2_adapter._plan_copy_jobs(copies, workers=workers)
            assert 1 <= len(jobs) <= workers
            assert sum(nbytes for job in jobs for _, _, nbytes in job) == 21 * _MIB


class TestEventFdInterface:
    def test_three_distinct_fds(self, adapter: YuanrongL2Adapter) -> None:
        fds = {
            adapter.get_store_event_fd(),
            adapter.get_lookup_and_lock_event_fd(),
            adapter.get_load_event_fd(),
        }
        assert len(fds) == 3
        assert all(fd >= 0 for fd in fds)


class TestStoreLookupLoad:
    def test_roundtrip_single_key(self, adapter: YuanrongL2Adapter) -> None:
        key = create_object_key(1)
        obj = create_memory_obj(fill_value=3.14)

        result = store(adapter, [key], [obj])
        assert result.is_successful()
        assert result.bytes_transferred() == 64

        bm = lookup(adapter, [key])
        assert bm is not None and bm.test(0) is True

        dst = create_memory_obj(fill_value=0.0)
        bm = load(adapter, [key], [dst])
        assert bm is not None and bm.test(0) is True
        assert torch.allclose(float_values(dst), torch.full((16,), 3.14))

    def test_partial_hits(self, adapter: YuanrongL2Adapter) -> None:
        stored = [create_object_key(0), create_object_key(2)]
        store(adapter, stored, [create_memory_obj(), create_memory_obj()])

        keys = [create_object_key(i) for i in range(4)]
        bm = lookup(adapter, keys)
        assert bm is not None
        assert [bm.test(i) for i in range(4)] == [True, False, True, False]

    def test_load_reports_a_missing_key_as_a_miss(
        self, adapter: YuanrongL2Adapter
    ) -> None:
        present = create_object_key(1)
        store(adapter, [present], [create_memory_obj(fill_value=2.0)])

        missing = [create_object_key(2), create_object_key(3)]
        objects = [create_memory_obj(fill_value=float(i)) for i in range(3)]
        bm = load(adapter, [present, *missing], objects)
        assert bm is not None
        assert [bm.test(i) for i in range(3)] == [True, False, False]
        assert torch.allclose(float_values(objects[0]), torch.full((16,), 2.0))
        assert torch.allclose(float_values(objects[1]), torch.full((16,), 1.0))

    def test_load_in_which_no_key_exists_reports_only_misses(
        self, adapter: YuanrongL2Adapter
    ) -> None:
        # For example after yuanrong evicted the objects the lookup found.
        dst = create_memory_obj(fill_value=7.0)
        bm = load(adapter, [create_object_key(9)], [dst])
        assert bm is not None and bm.test(0) is False
        assert torch.all(float_values(dst) == 7.0)
        assert adapter.report_status()["failed_task_count"] == 0

    def test_load_error_leaves_the_bits_clear(
        self, adapter: YuanrongL2Adapter, fake_client: _FakeKVClient
    ) -> None:
        key = create_object_key(1)
        store(adapter, [key], [create_memory_obj(fill_value=2.0)])
        fake_client.get_error = RuntimeError("worker unreachable")

        dst = create_memory_obj(fill_value=0.0)
        bm = load(adapter, [key], [dst])
        assert bm is not None and bm.test(0) is False
        assert torch.all(float_values(dst) == 0.0)
        assert adapter.report_status()["failed_task_count"] == 1

    def test_load_with_another_size_is_a_miss(self, adapter: YuanrongL2Adapter) -> None:
        key = create_object_key(7)
        # Another instance stored this key with another layout.
        store(adapter, [key], [create_memory_obj(size=32)])
        dst = create_memory_obj(size=16, fill_value=5.0)

        bm = load(adapter, [key], [dst])
        assert bm is not None and bm.test(0) is False
        assert torch.all(float_values(dst) == 5.0)

    def test_each_result_is_returned_once(self, adapter: YuanrongL2Adapter) -> None:
        keys = [create_object_key(1)]
        store(adapter, keys, [create_memory_obj()])

        tid = adapter.submit_lookup_and_lock_task(keys, {0: _EMPTY_LAYOUT})
        assert wait_for_event_fd(adapter.get_lookup_and_lock_event_fd())
        assert adapter.query_lookup_and_lock_result(tid) is not None
        assert adapter.query_lookup_and_lock_result(tid) is None

        tid = adapter.submit_load_task(keys, [create_memory_obj()])
        assert wait_for_event_fd(adapter.get_load_event_fd())
        assert adapter.query_load_result(tid) is not None
        assert adapter.query_load_result(tid) is None

    def test_lookup_error_is_an_empty_bitmap(
        self, adapter: YuanrongL2Adapter, fake_client: _FakeKVClient
    ) -> None:
        fake_client.exist_error = RuntimeError("worker unreachable")

        bm = lookup(adapter, [create_object_key(1), create_object_key(2)])
        assert bm is not None
        assert not any(bm.test(i) for i in range(2))
        assert adapter.report_status()["failed_task_count"] == 1

    def test_store_fails_when_the_worker_rejects_a_key(
        self, adapter: YuanrongL2Adapter, fake_client: _FakeKVClient
    ) -> None:
        keys = [create_object_key(0), create_object_key(1)]
        fake_client.store_failed_keys = {object_key_to_yuanrong_key(keys[1])}

        result = store(adapter, keys, [create_memory_obj(), create_memory_obj()])
        assert not result.is_successful()
        # The SDK reports no per-key result, so the batch is not accounted.
        assert adapter.get_usage().total_bytes_used == 0
        assert adapter.report_status()["failed_task_count"] == 1

    def test_a_failed_batch_keeps_earlier_batches_accounted(
        self, adapter: YuanrongL2Adapter, fake_client: _FakeKVClient
    ) -> None:
        keys = [create_object_key(i) for i in range(_MAX_KEYS_PER_CALL + 1)]
        fake_client.store_failed_keys = {object_key_to_yuanrong_key(keys[-1])}

        result = store(
            adapter,
            keys,
            [create_memory_obj() for _ in keys],
            timeout=30.0,
        )
        assert not result.is_successful()
        assert adapter.get_usage().total_bytes_used == _MAX_KEYS_PER_CALL * 64
        assert adapter.report_status()["stored_object_count"] == _MAX_KEYS_PER_CALL

    @pytest.mark.parametrize("error_attribute", ["mcreate_error", "mset_buffers_error"])
    def test_store_fails_when_the_call_raises(
        self,
        adapter: YuanrongL2Adapter,
        fake_client: _FakeKVClient,
        error_attribute: str,
    ) -> None:
        setattr(fake_client, error_attribute, RuntimeError("worker unreachable"))

        result = store(adapter, [create_object_key(0)], [create_memory_obj()])
        assert not result.is_successful()
        assert adapter.get_usage().total_bytes_used == 0
        assert adapter.report_status()["failed_task_count"] == 1

    def test_storing_a_key_again_does_not_count_it_twice(
        self, adapter: YuanrongL2Adapter
    ) -> None:
        key = create_object_key(1)
        store(adapter, [key], [create_memory_obj()])
        store(adapter, [key], [create_memory_obj()])

        assert adapter.get_usage().total_bytes_used == 64
        assert adapter.report_status()["stored_object_count"] == 1

    def test_large_key_sets_are_split_across_calls(
        self, adapter: YuanrongL2Adapter, fake_client: _FakeKVClient
    ) -> None:
        keys = [create_object_key(i) for i in range(2 * _MAX_KEYS_PER_CALL + 500)]
        store(adapter, keys, [create_memory_obj() for _ in keys])

        bm = lookup(adapter, keys)
        assert bm is not None and all(bm.test(i) for i in range(len(keys)))

        bm = load(adapter, keys, [create_memory_obj() for _ in keys])
        assert bm is not None and all(bm.test(i) for i in range(len(keys)))

        adapter.submit_unlock(keys)
        adapter.delete(keys)

        assert max(fake_client.exist_sizes) <= _MAX_KEYS_PER_CALL
        assert max(fake_client.get_sizes) <= _MAX_KEYS_PER_CALL
        assert max(fake_client.delete_sizes) <= _MAX_KEYS_PER_CALL
        assert fake_client.values == {}

    def test_large_payloads_are_split_across_calls(
        self, adapter: YuanrongL2Adapter, fake_client: _FakeKVClient
    ) -> None:
        keys = [create_object_key(i) for i in range(20)]
        objects = [create_memory_obj(size=_MIB) for _ in keys]

        result = store(adapter, keys, objects, timeout=30.0)
        assert result.is_successful()
        payloads = [payload for _, payload in fake_client.store_calls]
        assert len(payloads) > 1
        assert max(payloads) <= _MAX_BYTES_PER_CALL
        assert len(fake_client.values) == 20

    def test_store_copies_each_large_object_across_chunks(
        self, adapter: YuanrongL2Adapter, fake_client: _FakeKVClient
    ) -> None:
        keys = [create_object_key(i) for i in range(2)]
        values = [1.5, -2.5]
        objects = [
            create_memory_obj(size=4 * _MIB, fill_value=value) for value in values
        ]

        result = store(adapter, keys, objects, timeout=30.0)

        assert result.is_successful()
        for key, value in zip(keys, values, strict=True):
            stored = fake_client.values[object_key_to_yuanrong_key(key)]
            expected = torch.full((4 * _MIB,), value, dtype=torch.float32)
            assert stored == expected.numpy().tobytes()

    def test_load_of_large_objects_copies_all_bytes(
        self, adapter: YuanrongL2Adapter
    ) -> None:
        keys = [create_object_key(i) for i in range(3)]
        values = [float(i + 1) for i in range(3)]
        store(
            adapter,
            keys,
            [create_memory_obj(size=_MIB, fill_value=v) for v in values],
            timeout=30.0,
        )
        targets = [create_memory_obj(size=_MIB, fill_value=0.0) for _ in keys]

        bm = load(adapter, keys, targets, timeout=30.0)

        assert bm is not None and all(bm.test(i) for i in range(len(keys)))
        for obj, value in zip(targets, values, strict=True):
            assert torch.allclose(float_values(obj), torch.full((_MIB,), value))

    def test_an_object_larger_than_the_budget_is_stored_alone(
        self, fake_client: _FakeKVClient
    ) -> None:
        budget = 4 * _MIB
        cfg = YuanrongL2AdapterConfig.from_dict(
            {
                "type": "yuanrong",
                "worker_addr": _TEST_WORKER_ADDR,
                "num_workers": 2,
                "max_bytes_per_request": budget,
            }
        )
        adapter = YuanrongL2Adapter(cfg, kv_client=fake_client)
        try:
            key = create_object_key(0)
            # A memory object of this module holds float32 values, so an object
            # of twice the byte budget has this many elements.
            oversized = 2 * budget // 4
            store(adapter, [key], [create_memory_obj(size=oversized)])

            assert fake_client.store_calls == [(1, 2 * budget)]
            bm = load(adapter, [key], [create_memory_obj(size=oversized)])
            assert bm is not None and bm.test(0) is True
        finally:
            adapter.close()

    def test_load_pipelines_next_batch_get_with_previous_batch_copy(
        self,
        fake_client: _FakeKVClient,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        cfg = YuanrongL2AdapterConfig.from_dict(
            {
                "type": "yuanrong",
                "worker_addr": _TEST_WORKER_ADDR,
                "num_workers": 2,
                "load_copy_workers": 2,
                "max_bytes_per_request": 64,
            }
        )
        adapter = YuanrongL2Adapter(cfg, kv_client=fake_client)
        original_get = fake_client.get
        original_copy_segments = yuanrong_l2_adapter._copy_segments
        first_copy_started = threading.Event()
        second_get_started = threading.Event()
        get_calls = 0

        def tracking_get(keys: Sequence[str]) -> list[YuanrongReadBuffer | None]:
            nonlocal get_calls
            get_calls += 1
            if get_calls == 2:
                second_get_started.set()
            return original_get(keys)

        def blocking_first_copy(segments: Sequence[tuple[int, int, int]]) -> None:
            if not first_copy_started.is_set():
                first_copy_started.set()
                # If pipelining is active, batch 2's get() starts while batch 1
                # is still inside its copy job.
                assert second_get_started.wait(2.0)
            original_copy_segments(segments)

        try:
            keys = [create_object_key(0), create_object_key(1)]
            store(
                adapter,
                keys,
                [create_memory_obj(fill_value=1.5), create_memory_obj(fill_value=2.5)],
            )
            monkeypatch.setattr(fake_client, "get", tracking_get)
            monkeypatch.setattr(
                yuanrong_l2_adapter, "_copy_segments", blocking_first_copy
            )

            targets = [
                create_memory_obj(fill_value=0.0),
                create_memory_obj(fill_value=0.0),
            ]
            bm = load(adapter, keys, targets, timeout=5.0)
            assert bm is not None and bm.test(0) and bm.test(1)
            assert second_get_started.is_set()
            assert torch.allclose(float_values(targets[0]), torch.full((16,), 1.5))
            assert torch.allclose(float_values(targets[1]), torch.full((16,), 2.5))
        finally:
            second_get_started.set()
            adapter.close()

    def test_store_pipelines_next_batch_mcreate_and_holds_gate_before_mcreate(
        self,
        fake_client: _FakeKVClient,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        cfg = YuanrongL2AdapterConfig.from_dict(
            {
                "type": "yuanrong",
                "worker_addr": _TEST_WORKER_ADDR,
                "num_workers": 2,
                "store_copy_workers": 2,
                "store_copy_concurrency": 1,
                "max_bytes_per_request": 64,
            }
        )
        adapter = YuanrongL2Adapter(cfg, kv_client=fake_client)
        original_mcreate = fake_client.mcreate
        original_copy_segments = yuanrong_l2_adapter._copy_segments
        first_copy_started = threading.Event()
        second_mcreate_started = threading.Event()
        release_first_copy = threading.Event()
        mcreate_keys_seen: list[list[str]] = []

        def tracking_mcreate(
            keys: Sequence[str], sizes: Sequence[int]
        ) -> list[YuanrongWriteBuffer]:
            mcreate_keys_seen.append(list(keys))
            if len(mcreate_keys_seen) == 2:
                second_mcreate_started.set()
            return original_mcreate(keys, sizes)

        def controlled_copy(segments: Sequence[tuple[int, int, int]]) -> None:
            if not first_copy_started.is_set():
                first_copy_started.set()
                assert second_mcreate_started.wait(2.0)
                assert release_first_copy.wait(2.0)
            original_copy_segments(segments)

        try:
            monkeypatch.setattr(fake_client, "mcreate", tracking_mcreate)
            monkeypatch.setattr(yuanrong_l2_adapter, "_copy_segments", controlled_copy)

            task1_keys = [create_object_key(0), create_object_key(1)]
            task2_keys = [create_object_key(2)]
            tid1 = adapter.submit_store_task(
                task1_keys,
                [create_memory_obj(fill_value=1.0), create_memory_obj(fill_value=2.0)],
            )
            # Batch 2 of task 1 calls mcreate while batch 1 is copying.
            assert second_mcreate_started.wait(2.0)

            # Task 2 must wait on the store copy semaphore BEFORE calling mcreate.
            tid2 = adapter.submit_store_task(
                task2_keys, [create_memory_obj(fill_value=3.0)]
            )
            time.sleep(0.05)
            assert len(mcreate_keys_seen) == 2

            release_first_copy.set()
            completed: dict[int, L2StoreResult] = {}
            deadline = time.monotonic() + 5.0
            while {tid1, tid2} - completed.keys():
                assert time.monotonic() < deadline
                completed.update(adapter.pop_completed_store_tasks())
                time.sleep(0.01)
            assert completed[tid1].is_successful()
            assert completed[tid2].is_successful()
            assert len(mcreate_keys_seen) == 3
            assert len(fake_client.values) == 3
        finally:
            second_mcreate_started.set()
            release_first_copy.set()
            adapter.close()


class TestLatencyStats:
    def test_each_sdk_call_and_task_is_logged(
        self,
        adapter: YuanrongL2Adapter,
        step_clock: _StepClock,
        adapter_logs: list[str],
    ) -> None:
        key = create_object_key(1)
        store(adapter, [key], [create_memory_obj()])
        lookup(adapter, [key])
        load(adapter, [key], [create_memory_obj(fill_value=0.0)])

        assert "Yuanrong store_kvc took 2.000 ms, bytes=64" in adapter_logs
        assert (
            "YuanrongL2Adapter store task 0 took 12.000 ms "
            "(queue 1.000 ms, data_system 2.000 ms, lmcache 9.000 ms, "
            "copy 3.000 ms, copy_wait 2.000 ms, copy_memmove 1.000 ms), "
            "keys=1, bytes=64"
        ) in adapter_logs
        assert "Yuanrong exists took 1.000 ms, keys=1" in adapter_logs
        assert (
            "YuanrongL2Adapter lookup task 1 took 4.000 ms "
            "(queue 1.000 ms, data_system 1.000 ms, lmcache 2.000 ms), keys=1"
        ) in adapter_logs
        assert "Yuanrong load_kvc took 1.000 ms, bytes=64" in adapter_logs
        assert (
            "YuanrongL2Adapter load task 2 took 8.000 ms "
            "(queue 1.000 ms, data_system 1.000 ms, lmcache 6.000 ms, "
            "copy 3.000 ms, copy_wait 1.000 ms, copy_memmove 1.000 ms), "
            "keys=1, bytes=64"
        ) in adapter_logs

    def test_copy_wait_and_memmove_are_split(
        self,
        adapter: YuanrongL2Adapter,
        adapter_logs: list[str],
    ) -> None:
        keys = [create_object_key(1)]
        store(adapter, keys, [create_memory_obj()])
        load(adapter, keys, [create_memory_obj(fill_value=0.0)])

        pattern = re.compile(
            r"copy (?P<copy>\d+\.\d+) ms, "
            r"copy_wait (?P<wait>\d+\.\d+) ms, "
            r"copy_memmove (?P<move>\d+\.\d+) ms"
        )
        lines = [
            line
            for line in adapter_logs
            if line.startswith(
                ("YuanrongL2Adapter store task", "YuanrongL2Adapter load task")
            )
        ]
        assert len(lines) == 2
        for line in lines:
            match = pattern.search(line)
            assert match is not None
            assert float(match.group("copy")) >= 0.0
            assert float(match.group("wait")) >= 0.0
            assert float(match.group("move")) >= 0.0

    def test_a_batch_copy_is_logged_as_one_phase(
        self,
        adapter: YuanrongL2Adapter,
        step_clock: _StepClock,
        adapter_logs: list[str],
    ) -> None:
        keys = [create_object_key(1), create_object_key(2)]
        store(adapter, keys, [create_memory_obj() for _ in keys])
        load(adapter, keys, [create_memory_obj(fill_value=0.0) for _ in keys])

        assert (
            "YuanrongL2Adapter load task 1 took 8.000 ms "
            "(queue 1.000 ms, data_system 1.000 ms, lmcache 6.000 ms, "
            "copy 3.000 ms, copy_wait 1.000 ms, copy_memmove 1.000 ms), "
            "keys=2, bytes=128"
        ) in adapter_logs

    def test_lookup_sdk_call_does_not_block_store_or_load(
        self,
        fake_client: _FakeKVClient,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        cfg = YuanrongL2AdapterConfig.from_dict(
            {
                "type": "yuanrong",
                "worker_addr": _TEST_WORKER_ADDR,
                "num_workers": 1,
            }
        )
        adapter = YuanrongL2Adapter(
            cfg, kv_client=cast(YuanrongKVClientInterface, fake_client)
        )
        release_lookup = threading.Event()
        try:
            stored_key = create_object_key(1)
            store(adapter, [stored_key], [create_memory_obj(fill_value=2.0)])

            original_exist = fake_client.exist
            lookup_started = threading.Event()

            def blocking_exist(keys: Sequence[str]) -> list[bool]:
                lookup_started.set()
                assert release_lookup.wait(5.0)
                return original_exist(keys)

            monkeypatch.setattr(fake_client, "exist", blocking_exist)
            lookup_task = adapter.submit_lookup_and_lock_task(
                [stored_key], {0: _EMPTY_LAYOUT}
            )
            assert lookup_started.wait(5.0)

            new_key = create_object_key(2)
            assert store(adapter, [new_key], [create_memory_obj()]).is_successful()
            loaded = create_memory_obj(fill_value=0.0)
            bm = load(adapter, [stored_key], [loaded], timeout=5.0)
            assert bm is not None and bm.test(0) is True
            assert torch.allclose(float_values(loaded), torch.full((16,), 2.0))

            release_lookup.set()
            assert wait_for_event_fd(adapter.get_lookup_and_lock_event_fd(), 5.0)
            lookup_result = adapter.query_lookup_and_lock_result(lookup_task)
            assert lookup_result is not None and lookup_result.test(0) is True
        finally:
            release_lookup.set()
            adapter.close()

    def test_store_sdk_call_does_not_block_load(
        self,
        fake_client: _FakeKVClient,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        cfg = YuanrongL2AdapterConfig.from_dict(
            {
                "type": "yuanrong",
                "worker_addr": _TEST_WORKER_ADDR,
                "num_workers": 1,
            }
        )
        adapter = YuanrongL2Adapter(
            cfg, kv_client=cast(YuanrongKVClientInterface, fake_client)
        )
        release_store = threading.Event()
        try:
            stored_key = create_object_key(1)
            store(adapter, [stored_key], [create_memory_obj(fill_value=3.0)])

            original_mcreate = fake_client.mcreate
            store_started = threading.Event()

            def blocking_mcreate(
                keys: Sequence[str], sizes: Sequence[int]
            ) -> list[YuanrongWriteBuffer]:
                store_started.set()
                assert release_store.wait(5.0)
                return original_mcreate(keys, sizes)

            monkeypatch.setattr(fake_client, "mcreate", blocking_mcreate)
            store_task = adapter.submit_store_task(
                [create_object_key(2)], [create_memory_obj()]
            )
            assert store_started.wait(5.0)

            loaded = create_memory_obj(fill_value=0.0)
            bm = load(adapter, [stored_key], [loaded], timeout=5.0)
            assert bm is not None and bm.test(0) is True
            assert torch.allclose(float_values(loaded), torch.full((16,), 3.0))

            release_store.set()
            assert wait_for_event_fd(adapter.get_store_event_fd(), 5.0)
            assert adapter.pop_completed_store_tasks()[store_task].is_successful()
        finally:
            release_store.set()
            adapter.close()

    def test_store_copy_is_serialized_and_load_copy_is_isolated(
        self,
        fake_client: _FakeKVClient,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        cfg = YuanrongL2AdapterConfig.from_dict(
            {
                "type": "yuanrong",
                "worker_addr": _TEST_WORKER_ADDR,
                "num_workers": 4,
                "load_copy_workers": 1,
                "store_copy_workers": 1,
                "store_copy_concurrency": 1,
            }
        )
        adapter = YuanrongL2Adapter(
            cfg, kv_client=cast(YuanrongKVClientInterface, fake_client)
        )
        original_copy_segments = yuanrong_l2_adapter._copy_segments
        store_started = threading.Event()
        release_store = threading.Event()
        load_done = threading.Event()
        active_store_copies = 0
        max_active_store_copies = 0
        store_copy_calls = 0
        state_lock = threading.Lock()

        def controlled_copy(segments: Sequence[tuple[int, int, int]]) -> None:
            nonlocal active_store_copies, max_active_store_copies, store_copy_calls
            name = threading.current_thread().name
            if "store-copy" in name:
                with state_lock:
                    store_copy_calls += 1
                    active_store_copies += 1
                    max_active_store_copies = max(
                        max_active_store_copies, active_store_copies
                    )
                try:
                    store_started.set()
                    release_store.wait(5.0)
                    original_copy_segments(segments)
                finally:
                    with state_lock:
                        active_store_copies -= 1
            elif "load-copy" in name:
                try:
                    original_copy_segments(segments)
                finally:
                    load_done.set()
            else:
                original_copy_segments(segments)

        try:
            loaded_key = create_object_key(10)
            store(adapter, [loaded_key], [create_memory_obj(fill_value=1.0)])
            monkeypatch.setattr(yuanrong_l2_adapter, "_copy_segments", controlled_copy)

            store_keys_1 = [create_object_key(1)]
            store_keys_2 = [create_object_key(2)]
            task_1 = adapter.submit_store_task(store_keys_1, [create_memory_obj()])
            assert store_started.wait(5.0)
            task_2 = adapter.submit_store_task(store_keys_2, [create_memory_obj()])
            time.sleep(0.1)
            assert task_1 not in adapter.pop_completed_store_tasks()
            assert task_2 not in adapter.pop_completed_store_tasks()
            with state_lock:
                assert store_copy_calls == 1

            dst = create_memory_obj(fill_value=0.0)
            bm = load(adapter, [loaded_key], [dst], timeout=5.0)
            assert bm is not None and bm.test(0) is True
            assert load_done.is_set()

            release_store.set()
            completed: dict[int, L2StoreResult] = {}
            deadline = time.monotonic() + 5.0
            while {task_1, task_2} - completed.keys():
                assert time.monotonic() < deadline
                completed.update(adapter.pop_completed_store_tasks())
                time.sleep(0.01)
            assert completed[task_1].is_successful()
            assert completed[task_2].is_successful()
            with state_lock:
                assert max_active_store_copies == 1
                assert store_copy_calls == 2
        finally:
            release_store.set()
            adapter.close()

    def test_a_task_split_across_calls_logs_each_call(
        self,
        adapter: YuanrongL2Adapter,
        step_clock: _StepClock,
        adapter_logs: list[str],
    ) -> None:
        keys = [create_object_key(i) for i in range(_MAX_KEYS_PER_CALL + 1)]
        objects = [create_memory_obj() for _ in keys]

        store(adapter, keys, objects, timeout=30.0)

        call_logs = [
            message
            for message in adapter_logs
            if message.startswith("Yuanrong store_kvc")
        ]
        assert call_logs == [
            "Yuanrong store_kvc took 2.000 ms, bytes=64000",
            "Yuanrong store_kvc took 2.000 ms, bytes=64",
        ]
        assert any(
            line.startswith("YuanrongL2Adapter store task 0 took ")
            and "data_system 4.000 ms" in line
            and f"keys={_MAX_KEYS_PER_CALL + 1}, bytes=64064" in line
            for line in adapter_logs
        )

    @pytest.mark.parametrize(
        ("operation", "error_attribute", "expected_call_log"),
        [
            ("store", "mcreate_error", "Yuanrong store_kvc took 1.000 ms, bytes=64"),
            ("lookup", "exist_error", "Yuanrong exists took 1.000 ms, keys=1"),
            ("load", "get_error", "Yuanrong load_kvc took 1.000 ms, bytes=64"),
        ],
    )
    def test_a_call_that_raises_is_still_logged(
        self,
        adapter: YuanrongL2Adapter,
        fake_client: _FakeKVClient,
        step_clock: _StepClock,
        adapter_logs: list[str],
        operation: str,
        error_attribute: str,
        expected_call_log: str,
    ) -> None:
        key = create_object_key(1)
        setattr(fake_client, error_attribute, RuntimeError("worker unreachable"))

        if operation == "store":
            result = store(adapter, [key], [create_memory_obj()])
            assert not result.is_successful()
        elif operation == "lookup":
            bm = lookup(adapter, [key])
            assert bm is not None and bm.test(0) is False
        else:
            bm = load(adapter, [key], [create_memory_obj()])
            assert bm is not None and bm.test(0) is False

        assert expected_call_log in adapter_logs
        assert any(
            message.startswith(f"YuanrongL2Adapter {operation} task 0 took ")
            and "data_system 1.000 ms" in message
            for message in adapter_logs
        )


class TestEviction:
    def test_delete_removes_the_object_and_frees_its_bytes(
        self, adapter: YuanrongL2Adapter, fake_client: _FakeKVClient
    ) -> None:
        key = create_object_key(1)
        store(adapter, [key], [create_memory_obj()])
        assert adapter.get_usage().total_bytes_used == 64

        adapter.delete([key])
        assert fake_client.values == {}
        assert adapter.get_usage().total_bytes_used == 0
        bm = lookup(adapter, [key])
        assert bm is not None and bm.test(0) is False

    def test_a_locked_key_is_deleted_after_the_last_unlock(
        self, adapter: YuanrongL2Adapter, fake_client: _FakeKVClient
    ) -> None:
        key = create_object_key(1)
        store(adapter, [key], [create_memory_obj()])
        lookup(adapter, [key])
        lookup(adapter, [key])

        adapter.submit_unlock([key])
        adapter.delete([key])
        assert fake_client.values

        adapter.submit_unlock([key])
        adapter.delete([key])
        assert fake_client.values == {}

    def test_unlocking_a_key_that_is_not_locked_does_not_block_a_later_delete(
        self, adapter: YuanrongL2Adapter, fake_client: _FakeKVClient
    ) -> None:
        key = create_object_key(1)
        store(adapter, [key], [create_memory_obj()])

        adapter.submit_unlock([key])
        lookup(adapter, [key])
        adapter.submit_unlock([key])
        adapter.delete([key])
        assert fake_client.values == {}

    def test_delete_reports_only_the_keys_it_removed(
        self,
        adapter: YuanrongL2Adapter,
        fake_client: _FakeKVClient,
    ) -> None:
        keys = [create_object_key(0), create_object_key(1)]
        store(adapter, keys, [create_memory_obj(), create_memory_obj()])
        listener = _RecordingListener()
        adapter.register_listener(listener)
        fake_client.delete_failed_keys = {object_key_to_yuanrong_key(keys[1])}

        adapter.delete(keys)
        assert listener.deleted == [[keys[0]]]
        assert adapter.get_usage().total_bytes_used == 64

    def test_a_failed_delete_keeps_the_accounting(
        self, adapter: YuanrongL2Adapter, fake_client: _FakeKVClient
    ) -> None:
        key = create_object_key(1)
        store(adapter, [key], [create_memory_obj()])
        fake_client.delete_error = RuntimeError("worker unreachable")

        adapter.delete([key])
        assert adapter.get_usage().total_bytes_used == 64


class TestGetUsage:
    def test_usage_is_disabled_without_a_capacity(self) -> None:
        cfg = YuanrongL2AdapterConfig.from_dict({"type": "yuanrong"})
        adapter = YuanrongL2Adapter(cfg, kv_client=_FakeKVClient())
        try:
            usage = adapter.get_usage()
            assert usage.usage_fraction == -1.0
            assert usage.total_capacity_bytes == 0
        finally:
            adapter.close()

    def test_usage_relates_stored_bytes_to_the_configured_capacity(
        self, adapter: YuanrongL2Adapter
    ) -> None:
        cfg = YuanrongL2AdapterConfig.from_dict(
            {"type": "yuanrong", "max_capacity_gb": 0.001}
        )
        adapter = YuanrongL2Adapter(cfg, kv_client=_FakeKVClient())
        try:
            store(adapter, [create_object_key(1)], [create_memory_obj()])

            usage = adapter.get_usage()
            capacity = int(0.001 * 1024**3)
            assert usage.total_bytes_used == 64
            assert usage.total_capacity_bytes == capacity
            assert usage.usage_fraction == pytest.approx(64 / capacity)
        finally:
            adapter.close()


class TestListener:
    def test_stored_accessed_and_deleted_are_reported(
        self, adapter: YuanrongL2Adapter
    ) -> None:
        listener = _RecordingListener()
        adapter.register_listener(listener)
        hit = create_object_key(1)
        miss = create_object_key(2)

        store(adapter, [hit], [create_memory_obj()])
        # The store path calls the listener before it signals the event fd.
        assert listener.stored == [[hit]]
        assert listener.stored_sizes == [[64]]

        lookup(adapter, [hit, miss])
        # Every task path calls the listeners before it signals its event fd.
        assert listener.accessed == [[hit]]

        load(adapter, [hit], [create_memory_obj()])
        assert listener.accessed == [[hit]]

        adapter.submit_unlock([hit])
        adapter.delete([hit])
        assert listener.deleted == [[hit]]


class TestStatusAndClose:
    def test_report_status(self, adapter: YuanrongL2Adapter) -> None:
        key = create_object_key(1)
        store(adapter, [key], [create_memory_obj()])
        lookup(adapter, [key])

        status = adapter.report_status()
        assert status["is_healthy"] is True
        assert status["type"] == "YuanrongL2Adapter"
        assert status["worker_addr"] == _TEST_WORKER_ADDR
        assert status["stored_object_count"] == 1
        assert status["locked_key_count"] == 1
        assert status["failed_task_count"] == 0
        assert status["current_size_bytes"] == 64
        assert status["max_capacity_bytes"] == 0

    def test_submits_after_close_complete_at_once(self) -> None:
        cfg = YuanrongL2AdapterConfig.from_dict({"type": "yuanrong"})
        adapter = YuanrongL2Adapter(cfg, kv_client=_FakeKVClient())
        adapter.close()
        keys = [create_object_key(1)]
        objects = [create_memory_obj()]

        tid = adapter.submit_store_task(keys, objects)
        assert adapter.pop_completed_store_tasks()[tid].is_successful() is False

        tid = adapter.submit_lookup_and_lock_task(keys, {0: _EMPTY_LAYOUT})
        bm = adapter.query_lookup_and_lock_result(tid)
        assert bm is not None and bm.test(0) is False

        tid = adapter.submit_load_task(keys, objects)
        bm = adapter.query_load_result(tid)
        assert bm is not None and bm.test(0) is False

    def test_close_marks_the_adapter_unhealthy_once(self) -> None:
        cfg = YuanrongL2AdapterConfig.from_dict({"type": "yuanrong"})
        adapter = YuanrongL2Adapter(cfg, kv_client=_FakeKVClient())

        adapter.close()
        adapter.close()

        assert adapter.report_status()["is_healthy"] is False


class TestConfig:
    def test_from_dict_defaults(self) -> None:
        cfg = YuanrongL2AdapterConfig.from_dict({"type": "yuanrong"})
        assert cfg.worker_addr == ""
        assert cfg.connect_timeout_ms == 9000
        assert cfg.request_timeout_ms == 0
        assert cfg.num_workers == 4
        assert cfg.lookup_workers == 4
        assert cfg.load_workers == 4
        assert cfg.store_workers == 4
        assert cfg.copy_workers == 4
        assert cfg.load_copy_workers == 4
        assert cfg.store_copy_workers == 4
        assert cfg.store_copy_concurrency == 1
        assert cfg.max_bytes_per_request == _MAX_BYTES_PER_CALL
        assert cfg.max_capacity_gb == 0.0

    def test_from_dict_parses_all_fields(self) -> None:
        cfg = YuanrongL2AdapterConfig.from_dict(
            {
                "type": "yuanrong",
                "worker_addr": _TEST_WORKER_ADDR,
                "connect_timeout_ms": 5000,
                "request_timeout_ms": 1000,
                "num_workers": 8,
                "lookup_workers": 5,
                "load_workers": 6,
                "store_workers": 7,
                "copy_workers": 6,
                "load_copy_workers": 3,
                "store_copy_workers": 2,
                "store_copy_concurrency": 2,
                "max_bytes_per_request": 16 * _MIB,
                "max_capacity_gb": 2.5,
            }
        )
        assert cfg.worker_addr == _TEST_WORKER_ADDR
        assert cfg.connect_timeout_ms == 5000
        assert cfg.request_timeout_ms == 1000
        assert cfg.num_workers == 8
        assert cfg.lookup_workers == 5
        assert cfg.load_workers == 6
        assert cfg.store_workers == 7
        assert cfg.copy_workers == 6
        assert cfg.load_copy_workers == 3
        assert cfg.store_copy_workers == 2
        assert cfg.store_copy_concurrency == 2
        assert cfg.max_bytes_per_request == 16 * _MIB
        assert cfg.max_capacity_gb == 2.5

    def test_from_dict_uses_num_workers_for_three_sdk_pools(self) -> None:
        cfg = YuanrongL2AdapterConfig.from_dict({"type": "yuanrong", "num_workers": 5})
        assert cfg.lookup_workers == 5
        assert cfg.load_workers == 5
        assert cfg.store_workers == 5

    def test_from_dict_uses_copy_workers_for_both_pools(self) -> None:
        cfg = YuanrongL2AdapterConfig.from_dict({"type": "yuanrong", "copy_workers": 6})
        assert cfg.copy_workers == 6
        assert cfg.load_copy_workers == 6
        assert cfg.store_copy_workers == 6
        assert cfg.store_copy_concurrency == 1

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("worker_addr", 31501),
            ("worker_addr", "10.0.0.1"),
            ("worker_addr", "10.0.0.1:0"),
            ("worker_addr", "10.0.0.1:70000"),
            ("worker_addr", "10.0.0.1:http"),
            ("connect_timeout_ms", 0),
            ("connect_timeout_ms", "9000"),
            ("connect_timeout_ms", True),
            ("request_timeout_ms", -1),
            ("request_timeout_ms", 1.5),
            ("num_workers", 0),
            ("num_workers", 2.0),
            ("lookup_workers", 0),
            ("lookup_workers", 2.0),
            ("load_workers", 0),
            ("load_workers", 2.0),
            ("store_workers", 0),
            ("store_workers", 2.0),
            ("copy_workers", 0),
            ("copy_workers", 2.0),
            ("load_copy_workers", 0),
            ("load_copy_workers", 2.0),
            ("store_copy_workers", 0),
            ("store_copy_workers", 2.0),
            ("store_copy_concurrency", 0),
            ("store_copy_concurrency", 2.0),
            ("max_bytes_per_request", 0),
            ("max_bytes_per_request", 2.0),
            ("max_capacity_gb", -1),
            ("max_capacity_gb", "1"),
        ],
    )
    def test_from_dict_rejects_invalid_values(self, field: str, value: object) -> None:
        with pytest.raises(ValueError, match=field):
            YuanrongL2AdapterConfig.from_dict({"type": "yuanrong", field: value})

    def test_help_names_every_field(self) -> None:
        for field in (
            "worker_addr",
            "connect_timeout_ms",
            "request_timeout_ms",
            "num_workers",
            "lookup_workers",
            "load_workers",
            "store_workers",
            "copy_workers",
            "load_copy_workers",
            "store_copy_workers",
            "store_copy_concurrency",
            "max_bytes_per_request",
            "max_capacity_gb",
        ):
            assert field in YuanrongL2AdapterConfig.help()


class TestFactoryRegistration:
    def test_cli_spec_builds_the_config(self) -> None:
        parser = argparse.ArgumentParser()
        add_l2_adapters_args(parser)
        args = parser.parse_args(
            [
                "--l2-adapter",
                json.dumps(
                    {
                        "type": "yuanrong",
                        "worker_addr": _TEST_WORKER_ADDR,
                        "request_timeout_ms": 1000,
                        "shared": True,
                    }
                ),
            ]
        )

        config = parse_args_to_l2_adapters_config(args)
        assert len(config.adapters) == 1
        cfg = config.adapters[0]
        assert isinstance(cfg, YuanrongL2AdapterConfig)
        assert cfg.worker_addr == _TEST_WORKER_ADDR
        assert cfg.request_timeout_ms == 1000
        assert cfg.shared is True

    def test_create_l2_adapter_connects_to_the_configured_worker(
        self, fake_sdk: _FakeSDK
    ) -> None:
        cfg = YuanrongL2AdapterConfig.from_dict(
            {
                "type": "yuanrong",
                "worker_addr": _TEST_WORKER_ADDR,
                "connect_timeout_ms": 5000,
                "request_timeout_ms": 1000,
            }
        )
        adapter = create_l2_adapter(cfg)
        try:
            assert isinstance(adapter, YuanrongL2Adapter)
            sdk = fake_sdk.clients[0]
            assert (sdk.host, sdk.port) == ("10.0.0.1", 31501)
            assert sdk.connect_timeout_ms == 5000
            assert sdk.req_timeout_ms == 1000
            assert sdk.initialized is True
        finally:
            adapter.close()

    def test_create_l2_adapter_leaves_the_address_to_the_sdk_when_unset(
        self, fake_sdk: _FakeSDK
    ) -> None:
        adapter = create_l2_adapter(
            YuanrongL2AdapterConfig.from_dict({"type": "yuanrong"})
        )
        try:
            sdk = fake_sdk.clients[0]
            # The SDK then reads DATASYSTEM_HOST and DATASYSTEM_PORT.
            assert (sdk.host, sdk.port) == ("", 0)
        finally:
            adapter.close()

    def test_create_l2_adapter_without_the_sdk_names_the_package(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "yr", None)
        cfg = YuanrongL2AdapterConfig.from_dict(
            {"type": "yuanrong", "worker_addr": _TEST_WORKER_ADDR}
        )

        with pytest.raises(RuntimeError, match="openyuanrong-datasystem"):
            create_l2_adapter(cfg)


class TestYuanrongKVClient:
    def test_mset_writes_evictable_objects_that_overwrite(
        self, fake_sdk: _FakeSDK
    ) -> None:
        client = YuanrongKVClient("10.0.0.1", 31501)
        sdk = fake_sdk.clients[0]
        value = memoryview(b"kv-bytes")

        assert client.mset(["k0", "k1"], [value, value]) == []

        call = sdk.mset_calls[0]
        assert call.keys == ["k0", "k1"]
        assert call.byte_sizes == [8, 8]
        assert call.write_mode is _FakeWriteMode.NONE_L2_CACHE_EVICT
        assert call.ttl_second == 0
        assert call.existence_opt is _FakeExistenceOpt.NONE
        assert sdk.values == {"k0": b"kv-bytes", "k1": b"kv-bytes"}

    def test_mcreate_and_mset_buffers_write_evictable_objects(
        self, fake_sdk: _FakeSDK
    ) -> None:
        client = YuanrongKVClient("10.0.0.1", 31501)
        sdk = fake_sdk.clients[0]

        buffers = client.mcreate(["k0", "k1"], [8, 3])
        assert [buffer.view.nbytes for buffer in buffers] == [8, 3]
        buffers[0].view[:] = b"kv-bytes"
        buffers[1].view[:] = b"new"
        client.mset_buffers(buffers)

        call = sdk.mcreate_calls[0]
        assert call.keys == ["k0", "k1"]
        assert call.sizes == [8, 3]
        assert call.write_mode is _FakeWriteMode.NONE_L2_CACHE_EVICT
        assert call.ttl_second == 0
        assert sdk.mset_buffer_calls == [["k0", "k1"]]
        assert sdk.values == {"k0": b"kv-bytes", "k1": b"new"}

        # Storing a key again overwrites the object in place.
        buffers = client.mcreate(["k0"], [3])
        buffers[0].view[:] = b"old"
        client.mset_buffers(buffers)
        assert sdk.values["k0"] == b"old"

    def test_exist_and_delete_report_each_key(self, fake_sdk: _FakeSDK) -> None:
        client = YuanrongKVClient("10.0.0.1", 31501)
        client.mset(["k0"], [memoryview(b"kv-bytes")])

        assert client.exist(["k0", "missing"]) == [True, False]
        assert client.delete(["k0", "missing"]) == []
        assert client.exist(["k0"]) == [False]

    def test_get_returns_the_data_of_each_existing_key(
        self, fake_sdk: _FakeSDK
    ) -> None:
        client = YuanrongKVClient("10.0.0.1", 31501)
        client.mset(["k0"], [memoryview(b"kv-bytes")])

        values = client.get(["k0", "missing"])

        assert isinstance(values[0], YuanrongReadBuffer)
        assert isinstance(values[0].handle, _FakeSDKBuffer)
        assert values[0].view == b"kv-bytes"
        assert values[1] is None

    @pytest.mark.parametrize("not_found_status", ["K_NOT_FOUND", "Key not found"])
    def test_a_read_in_which_no_key_exists_returns_missing_entries(
        self, fake_sdk: _FakeSDK, not_found_status: str
    ) -> None:
        client = YuanrongKVClient("10.0.0.1", 31501)
        fake_sdk.clients[0].not_found_status = not_found_status
        client.mset(["k0"], [memoryview(b"kv-bytes")])

        # The SDK raises for such a read, with a status text that depends on
        # its version.
        assert client.get(["missing1", "missing2"]) == [None, None]
        # The key that exists is read again after the empty result.
        loaded = client.get(["k0"])[0]
        assert isinstance(loaded, YuanrongReadBuffer)
        assert loaded.view == b"kv-bytes"

    @pytest.mark.parametrize(
        "operation", ["mset", "mcreate", "mset_buffers", "exist", "get", "delete"]
    )
    def test_an_sdk_error_is_raised_as_runtime_error(
        self, fake_sdk: _FakeSDK, operation: str
    ) -> None:
        client = YuanrongKVClient("10.0.0.1", 31501)
        value = memoryview(b"kv-bytes")
        buffers = client.mcreate(["k0"], [8])
        fake_sdk.clients[0].error = "code: [K_RUNTIME_ERROR], msg: [worker unavailable]"
        operations = {
            "mset": lambda: client.mset(["k0"], [value]),
            "mcreate": lambda: client.mcreate(["k0"], [8]),
            "mset_buffers": lambda: client.mset_buffers(buffers),
            "exist": lambda: client.exist(["k0"]),
            "get": lambda: client.get(["k0"]),
            "delete": lambda: client.delete(["k0"]),
        }

        with pytest.raises(RuntimeError, match="worker unavailable"):
            operations[operation]()

    def test_a_failed_connection_is_raised_as_runtime_error(
        self, fake_sdk: _FakeSDK
    ) -> None:
        fake_sdk.fail_with = "code: [K_RUNTIME_ERROR], msg: [worker unavailable]"

        with pytest.raises(RuntimeError, match="worker unavailable"):
            YuanrongKVClient("10.0.0.1", 31501)


_WORKER_ADDR = os.environ.get("LMCACHE_YUANRONG_WORKER_ADDR")


@pytest.mark.skipif(
    _WORKER_ADDR is None,
    reason="set LMCACHE_YUANRONG_WORKER_ADDR=host:port to run against a live worker",
)
class TestIntegration:
    """Runs against a real worker and removes the keys it writes."""

    def test_roundtrip_through_a_live_worker(self) -> None:
        parser = argparse.ArgumentParser()
        add_l2_adapters_args(parser)
        args = parser.parse_args(
            [
                "--l2-adapter",
                json.dumps(
                    {
                        "type": "yuanrong",
                        "worker_addr": _WORKER_ADDR,
                        "num_workers": 2,
                        "request_timeout_ms": 30000,
                    }
                ),
            ]
        )
        cfg = parse_args_to_l2_adapters_config(args).adapters[0]
        adapter = create_l2_adapter(cfg)
        model_name = f"yuanrong-adapter-test/{os.getpid()}"
        keys = [create_object_key(i, model_name) for i in range(3)]
        size = 4096
        try:
            objects = [create_memory_obj(size, fill_value=float(i)) for i in range(3)]
            result = store(adapter, keys, objects, timeout=60.0)
            assert result.is_successful()
            assert result.bytes_transferred() == 3 * size * 4

            bm = lookup(adapter, keys, timeout=60.0)
            assert bm is not None and all(bm.test(i) for i in range(3))

            loaded = [create_memory_obj(size) for _ in keys]
            bm = load(adapter, keys, loaded, timeout=60.0)
            assert bm is not None and all(bm.test(i) for i in range(3))
            for i, obj in enumerate(loaded):
                assert torch.all(float_values(obj) == float(i))

            adapter.submit_unlock(keys)
            adapter.delete(keys)
            bm = lookup(adapter, keys, timeout=60.0)
            assert bm is not None and not any(bm.test(i) for i in range(3))

            # The SDK raises for a read in which no key exists; the adapter
            # must report it as misses.
            evicted = [create_memory_obj(size) for _ in keys]
            bm = load(adapter, keys, evicted, timeout=60.0)
            assert bm is not None and not any(bm.test(i) for i in range(3))
            assert adapter.report_status()["failed_task_count"] == 0
        finally:
            adapter.delete(keys)
            adapter.close()
