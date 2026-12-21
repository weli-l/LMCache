# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for NPU stream-ordered completion recording."""

# Standard
from collections.abc import Callable, Iterator
import sys
import types

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.platform.devices.npu import device_ops as npu_device_ops_module
from lmcache.v1.platform.devices.npu.device_ops import NpuDeviceOps


def _install_fake_c_ops(monkeypatch: pytest.MonkeyPatch, **symbols: object) -> None:
    fake_c_ops = types.ModuleType("lmcache_ascend.c_ops")
    for name, value in symbols.items():
        setattr(fake_c_ops, name, value)
    fake_pkg = types.ModuleType("lmcache_ascend")
    # The fake stands in for both the compiled module and the curated
    # binding surface ensure_native imports.
    fake_pkg.c_ops = fake_c_ops  # type: ignore[attr-defined]
    fake_pkg.ops = fake_c_ops  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "lmcache_ascend", fake_pkg)
    monkeypatch.setitem(sys.modules, "lmcache_ascend.c_ops", fake_c_ops)
    monkeypatch.setitem(sys.modules, "lmcache_ascend.ops", fake_c_ops)


class _FakeEvent:
    def __init__(self) -> None:
        self.complete = False
        self.recorded_streams: list[object] = []

    def record(self, stream: object) -> None:
        self.recorded_streams.append(stream)

    def query(self) -> bool:
        return self.complete


class _FakeStream:
    def __init__(self, ptr: int) -> None:
        self.npu_stream = ptr
        self.device = "npu:0"


def _install_fake_npu_events(
    monkeypatch: pytest.MonkeyPatch,
) -> list[_FakeEvent]:
    created: list[_FakeEvent] = []

    class _Event(_FakeEvent):
        def __init__(self) -> None:
            super().__init__()
            created.append(self)

    class _DeviceContext:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *exc: object) -> None:
            return None

    fake_npu = types.SimpleNamespace(
        Event=_Event,
        device=lambda _device: _DeviceContext(),
    )
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    return created


@pytest.fixture(autouse=True)
def _clear_recorder_buffers() -> Iterator[None]:
    ops = NpuDeviceOps()
    ops.drain_recorded_completions()
    ops.drain_recorded_events()
    yield
    ops.drain_recorded_completions()
    ops.drain_recorded_events()


@pytest.fixture
def register_stream() -> Iterator[Callable[[int], _FakeStream]]:
    streams: list[_FakeStream] = []

    def _register(ptr: int) -> _FakeStream:
        stream = _FakeStream(ptr)
        npu_device_ops_module.register_npu_stream(stream)
        streams.append(stream)
        return stream

    yield _register
    for stream in streams:
        npu_device_ops_module.unregister_npu_stream(stream.npu_stream)


def test_record_completion_waits_for_stream_event(
    monkeypatch: pytest.MonkeyPatch,
    register_stream,
) -> None:
    created = _install_fake_npu_events(monkeypatch)
    stream = register_stream(0xABCD)
    sync_calls: list[int] = []
    monkeypatch.setattr(
        npu_device_ops_module,
        "_synchronize_npu_stream_pointer",
        sync_calls.append,
    )
    ops = NpuDeviceOps()

    ops.record_completion_on_stream(0xABCD, "finish_write", b"payload")

    assert sync_calls == []
    assert len(created) == 1
    assert created[0].recorded_streams == [stream]
    assert ops.drain_recorded_completions() == []
    created[0].complete = True
    assert ops.drain_recorded_completions() == [("finish_write", b"payload")]


def test_record_event_waits_for_stream_event(
    monkeypatch: pytest.MonkeyPatch,
    register_stream,
) -> None:
    created = _install_fake_npu_events(monkeypatch)
    stream = register_stream(0xBEEF)
    sync_calls: list[int] = []
    monkeypatch.setattr(
        npu_device_ops_module,
        "_synchronize_npu_stream_pointer",
        sync_calls.append,
    )
    ops = NpuDeviceOps()

    ops.record_event_on_stream(
        0xBEEF, "mp.store.start", "session", {"device": "npu"}, {"engine_id": 1}
    )

    assert sync_calls == []
    assert len(created) == 1
    assert created[0].recorded_streams == [stream]
    assert ops.drain_recorded_events() == []
    created[0].complete = True
    events = ops.drain_recorded_events()
    assert len(events) == 1
    event_type, session_id, _timestamp, string_metadata, int_metadata = events[0]
    assert event_type == "mp.store.start"
    assert session_id == "session"
    assert string_metadata == {"device": "npu"}
    assert int_metadata == {"engine_id": 1}


def test_ready_events_drain_in_fifo_order(
    monkeypatch: pytest.MonkeyPatch,
    register_stream,
) -> None:
    created = _install_fake_npu_events(monkeypatch)
    register_stream(0x1111)
    ops = NpuDeviceOps()
    ops.record_completion_on_stream(0x1111, "first", b"one")
    ops.record_completion_on_stream(0x1111, "second", b"two")

    created[1].complete = True
    assert ops.drain_recorded_completions() == []
    created[0].complete = True
    assert ops.drain_recorded_completions() == [("first", b"one"), ("second", b"two")]


def test_one_stream_does_not_block_another_stream(
    monkeypatch: pytest.MonkeyPatch,
    register_stream,
) -> None:
    created = _install_fake_npu_events(monkeypatch)
    register_stream(0x2222)
    register_stream(0x3333)
    ops = NpuDeviceOps()
    ops.record_completion_on_stream(0x2222, "slow", b"a")
    ops.record_completion_on_stream(0x3333, "fast", b"b")

    created[1].complete = True
    assert ops.drain_recorded_completions() == [("fast", b"b")]
    created[0].complete = True
    assert ops.drain_recorded_completions() == [("slow", b"a")]


def test_unregistered_stream_falls_back_to_synchronization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sync_calls: list[int] = []
    monkeypatch.setattr(
        npu_device_ops_module,
        "_synchronize_npu_stream_pointer",
        sync_calls.append,
    )
    ops = NpuDeviceOps()

    ops.record_completion_on_stream(0x4444, "finish_write", b"payload")

    assert sync_calls == [0x4444]
    assert ops.drain_recorded_completions() == [("finish_write", b"payload")]


def test_missing_event_api_falls_back_to_synchronization(
    monkeypatch: pytest.MonkeyPatch,
    register_stream,
) -> None:
    monkeypatch.delattr(torch, "npu", raising=False)
    register_stream(0x5555)
    sync_calls: list[int] = []
    monkeypatch.setattr(
        npu_device_ops_module,
        "_synchronize_npu_stream_pointer",
        sync_calls.append,
    )
    ops = NpuDeviceOps()

    ops.record_completion_on_stream(0x5555, "finish_write", b"payload")

    assert sync_calls == [0x5555]
    assert ops.drain_recorded_completions() == [("finish_write", b"payload")]


def test_event_record_failure_is_raised(
    monkeypatch: pytest.MonkeyPatch,
    register_stream,
) -> None:
    class _FailingEvent(_FakeEvent):
        def record(self, stream: object) -> None:
            raise RuntimeError("event record failed")

    class _DeviceContext:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *exc: object) -> None:
            return None

    fake_npu = types.SimpleNamespace(
        Event=_FailingEvent,
        device=lambda _device: _DeviceContext(),
    )
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    register_stream(0x6666)
    ops = NpuDeviceOps()

    with pytest.raises(RuntimeError, match="event record failed"):
        ops.record_completion_on_stream(0x6666, "finish_write", b"payload")
    assert ops.drain_recorded_completions() == []


def test_sync_helper_raises_on_acl_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FailingRt:
        @staticmethod
        def synchronize_stream(ptr: int) -> int:
            return 507899

    fake_acl = types.ModuleType("acl")
    fake_acl.rt = _FailingRt  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "acl", fake_acl)
    with pytest.raises(RuntimeError, match="507899"):
        npu_device_ops_module._synchronize_npu_stream_pointer(7)


def test_genuine_native_recorder_binding_is_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A real native recorder must survive the re-export cleanup."""

    def _native_recorder(stream_ptr: int, kind: str, payload: bytes) -> None:
        pass

    def _native_event_recorder(*args: object) -> None:
        pass

    _install_fake_c_ops(
        monkeypatch,
        record_completion_on_stream=_native_recorder,
        record_event_on_stream=_native_event_recorder,
    )

    ops = NpuDeviceOps()
    ops.ensure_native()
    assert ops.__dict__["record_completion_on_stream"] is _native_recorder
    assert ops.__dict__["record_event_on_stream"] is _native_event_recorder


def test_ensure_native_keeps_plugin_page_buffer_shape_desc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NPU kernels take c_ops.PageBufferShapeDesc by value; keep that class."""

    class _CppDesc:
        pass

    _install_fake_c_ops(monkeypatch, PageBufferShapeDesc=_CppDesc)
    ops = NpuDeviceOps()
    ops.ensure_native()
    assert ops.PageBufferShapeDesc is _CppDesc


def test_ensure_native_raises_without_plugin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing lmcache_ascend.ops must fail fast, not soft-fall back.

    The torch baseline reconstructs pointer-mode staging buffers as CPU
    tensors, which would silently transfer in the wrong address space on
    NPU
    """
    monkeypatch.setitem(sys.modules, "lmcache_ascend", None)
    monkeypatch.setitem(sys.modules, "lmcache_ascend.ops", None)
    ops = NpuDeviceOps()
    with pytest.raises(ImportError, match="LMCache-Ascend"):
        ops.ensure_native()
