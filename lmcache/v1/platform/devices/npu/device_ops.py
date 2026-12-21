# SPDX-License-Identifier: Apache-2.0
"""Ascend NPU ops backend: bulk-bind the plugin's ``lmcache_ascend.ops``.

:class:`NpuDeviceOps` calls :meth:`bind_native` in :meth:`ensure_native`
to layer the external Ascend plugin's compiled extension on top of the
torch baseline. All NPU-specific kernels live in the ``lmcache_ascend``
plugin, which curates an ops-only binding surface (``lmcache_ascend.ops``,
mirroring ``lmcache.cuda_ops``); this package only wires detection and
backend selection. If the plugin is missing, :meth:`ensure_native` raises
:class:`ImportError`: the torch baseline would reconstruct pointer-mode
staging buffers as CPU tensors and silently transfer in the wrong
address space.
"""

# Future
from __future__ import annotations

# Standard
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
from typing import ClassVar, Protocol
import ctypes
import math
import threading
import weakref

# Third Party
import torch

# First Party
from lmcache.v1.platform import torch_ops
from lmcache.v1.platform.base.device_ops import DeviceOps
import lmcache.lmcache_native as lmcache_native


class _StreamEvent(Protocol):
    """Minimal event contract needed by the completion and event recorders."""

    def query(self) -> bool:
        """Return whether the recorded stream work has completed."""


_stream_registry_lock = threading.Lock()
_stream_registry: weakref.WeakValueDictionary[int, object] = (
    weakref.WeakValueDictionary()
)


def register_npu_stream(stream: object) -> None:
    """Register an NPU stream so recorders can resolve its raw pointer.

    ``record_completion_on_stream`` and ``record_event_on_stream`` receive a
    raw ``aclrtStream`` pointer. Registering the owning torch stream lets the
    recorder create a ``torch.npu.Event`` and record it on that stream without
    blocking the calling thread.

    Args:
        stream: Torch NPU stream exposing its raw pointer as ``npu_stream``.

    Raises:
        RuntimeError: If the stream does not expose a raw pointer.
    """
    pointer = getattr(stream, "npu_stream", None)
    if pointer is None:
        raise RuntimeError("NPU stream does not expose a stream pointer")
    with _stream_registry_lock:
        _stream_registry[int(pointer)] = stream


def unregister_npu_stream(stream_ptr: int) -> None:
    """Remove a stream previously registered with :func:`register_npu_stream`.

    Args:
        stream_ptr: Raw ``aclrtStream`` pointer used as the registry key.
    """
    with _stream_registry_lock:
        _stream_registry.pop(stream_ptr, None)


def _lookup_npu_stream(stream_ptr: int) -> object | None:
    """Return the registered torch stream for ``stream_ptr``, if any."""
    with _stream_registry_lock:
        return _stream_registry.get(stream_ptr)


def _record_npu_stream_event(stream: object) -> _StreamEvent | None:
    """Create and record a ``torch.npu.Event`` on ``stream``.

    Args:
        stream: Torch NPU stream to record the event on.

    Returns:
        The recorded event, or ``None`` when the torch_npu event API is
        unavailable and the caller must fall back to synchronizing the stream.
    """
    torch_npu = getattr(torch, "npu", None)
    if torch_npu is None:
        return None
    event_cls = getattr(torch_npu, "Event", None)
    if event_cls is None:
        return None
    device = getattr(stream, "device", None)
    context = torch_npu.device(device) if device is not None else nullcontext()
    with context:
        event = event_cls()
        event.record(stream)
    return event


def _is_npu_stream_event_complete(event: _StreamEvent, device: object | None) -> bool:
    """Return whether a recorded NPU event has completed.

    Args:
        event: Event returned by :func:`_record_npu_stream_event`.
        device: Device that owns the event, or ``None`` when the stream did not
            expose one.
    """
    torch_npu = getattr(torch, "npu", None)
    if torch_npu is None:
        raise RuntimeError("torch_npu is unavailable; cannot query stream event")
    context = torch_npu.device(device) if device is not None else nullcontext()
    with context:
        return bool(event.query())


def _synchronize_npu_stream_pointer(stream_ptr: int) -> None:
    """Synchronize a raw NPU stream pointer through the CANN runtime.

    Args:
        stream_ptr: Raw ``aclrtStream`` handle.

    Raises:
        TypeError: If ``stream_ptr`` is not an int.
        RuntimeError: If the acl runtime module is unavailable or reports
            an error.
    """
    if not isinstance(stream_ptr, int):
        raise TypeError("NPU stream pointer must be an int")
    try:
        # Third Party
        from acl import rt as aclrt
    except ImportError as exc:
        raise RuntimeError(
            f"Unable to synchronize NPU stream pointer {stream_ptr}: "
            "the acl runtime module is unavailable"
        ) from exc
    try:
        ret = aclrt.synchronize_stream(stream_ptr)
    except Exception as exc:
        raise RuntimeError(
            f"aclrtSynchronizeStream raised for stream {stream_ptr}"
        ) from exc
    # Some CANN binding versions return a NumPy scalar rather than a plain
    # int; coerce so a non-zero error code is never mistaken for success.
    if ret is not None and int(ret) != 0:
        raise RuntimeError(
            f"aclrtSynchronizeStream failed with error {ret} for stream {stream_ptr}"
        )


@dataclass
class _PendingCompletion:
    event: _StreamEvent
    device: object | None
    kind: str
    payload: bytes


@dataclass
class _PendingEvent:
    event: _StreamEvent
    device: object | None
    event_type_name: str
    session_id: str
    str_metadata: dict[str, str]
    int_metadata: dict[str, int]


_PendingRecord = _PendingCompletion | _PendingEvent


class NpuDeviceOps(DeviceOps):
    device_type: ClassVar[str] = "npu"

    def __init__(self) -> None:
        super().__init__()
        self._pending_lock = threading.Lock()
        self._pending_by_stream: dict[int, deque[_PendingRecord]] = {}

    def ensure_native(self) -> None:
        if self._native_bound:
            return
        self._native_bound = True  # set early to prevent repeated attempts
        try:
            # Third Party
            import lmcache_ascend.ops as native
        except ImportError as exc:
            raise ImportError(
                "NPU requires the LMCache-Ascend native ops (lmcache_ascend.ops): "
                "Install LMCache-Ascend and retry."
            ) from exc
        self.bind_native(native)

    def record_completion_on_stream(
        self,
        stream_ptr: int,
        kind: str,
        payload: bytes,
    ) -> None:
        """Publish a completion once prior NPU stream work finishes.

        For a registered torch stream, records a ``torch.npu.Event`` and
        queues the completion for :meth:`drain_recorded_completions`, so the
        caller never waits for the stream. Falls back to synchronizing the
        stream when the stream is unregistered or the torch_npu event API is
        unavailable.

        Args:
            stream_ptr: Raw NPU stream pointer from the generic recorder path.
            kind: Completion handler key.
            payload: Encoded completion payload.

        Raises:
            TypeError: If ``stream_ptr`` is not an int.
            RuntimeError: If recording the NPU event fails, or if stream
                synchronization fails on the fallback path.
        """
        if not isinstance(stream_ptr, int):
            raise TypeError("NPU stream pointer must be an int")
        with self._pending_lock:
            stream = _lookup_npu_stream(stream_ptr)
            if stream is not None:
                event = _record_npu_stream_event(stream)
                if event is not None:
                    pending = self._pending_by_stream.setdefault(stream_ptr, deque())
                    pending.append(
                        _PendingCompletion(
                            event=event,
                            device=getattr(stream, "device", None),
                            kind=kind,
                            payload=payload,
                        )
                    )
                    return
        _synchronize_npu_stream_pointer(stream_ptr)
        super().record_completion_on_stream(0, kind, payload)

    def record_event_on_stream(
        self,
        stream_ptr: int,
        event_type_name: str,
        session_id: str,
        str_metadata: dict[str, str],
        int_metadata: dict[str, int],
    ) -> None:
        """Record an event once prior NPU stream work finishes.

        For a registered torch stream, records a ``torch.npu.Event`` and
        queues the event for :meth:`drain_recorded_events`, so the caller
        never waits for the stream. Falls back to synchronizing the stream
        when the stream is unregistered or the torch_npu event API is
        unavailable.

        Args:
            stream_ptr: Raw NPU stream pointer from the generic recorder path.
            event_type_name: Serialized event type.
            session_id: Session associated with the event.
            str_metadata: String-valued event metadata.
            int_metadata: Integer-valued event metadata.

        Raises:
            TypeError: If ``stream_ptr`` is not an int.
            RuntimeError: If recording the NPU event fails, or if stream
                synchronization fails on the fallback path.
        """
        if not isinstance(stream_ptr, int):
            raise TypeError("NPU stream pointer must be an int")
        with self._pending_lock:
            stream = _lookup_npu_stream(stream_ptr)
            if stream is not None:
                event = _record_npu_stream_event(stream)
                if event is not None:
                    pending = self._pending_by_stream.setdefault(stream_ptr, deque())
                    pending.append(
                        _PendingEvent(
                            event=event,
                            device=getattr(stream, "device", None),
                            event_type_name=event_type_name,
                            session_id=session_id,
                            str_metadata=dict(str_metadata),
                            int_metadata=dict(int_metadata),
                        )
                    )
                    return
        _synchronize_npu_stream_pointer(stream_ptr)
        super().record_event_on_stream(
            0,
            event_type_name,
            session_id,
            str_metadata,
            int_metadata,
        )

    def drain_recorded_completions(self) -> list[tuple[str, bytes]]:
        """Return completions whose recorded NPU stream events have finished.

        Returns:
            List of ``(kind, payload)`` pairs in per-stream completion order.
        """
        self._promote_ready_records()
        return super().drain_recorded_completions()

    def drain_recorded_events(
        self,
    ) -> list[tuple[str, str, float, dict[str, str], dict[str, int]]]:
        """Return events whose recorded NPU stream events have finished.

        Returns:
            List of event tuples in per-stream completion order.
        """
        self._promote_ready_records()
        return super().drain_recorded_events()

    def tensor_from_ptr(
        self,
        ptr: int,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """Create a non-owning NPU tensor from a raw device pointer.

        A copy fallback is intentionally not provided: writes through a
        copied tensor would not update the original paged buffer.

        Args:
            ptr: Non-zero pointer in the current process.
            shape: Logical dense tensor shape.
            dtype: Element dtype of the pointed-to storage.
            device: NPU device that owns the pointer.

        Returns:
            A tensor aliasing ``ptr``; the caller owns the allocation
            lifetime.

        Raises:
            RuntimeError: If TorchNPU cannot construct the non-owning view.
        """
        numel = math.prod(shape)
        try:
            storage = torch._C._construct_storage_from_data_pointer(
                ptr, device, numel * dtype.itemsize
            )
            tensor = torch.empty(0, dtype=dtype, device=storage.device)
            # Runtime accepts the 3-arg form (contiguous stride); the stubs
            # only declare the 4-arg overload.
            tensor.set_(storage, 0, shape)  # type: ignore[call-overload]
            return tensor
        except (RuntimeError, TypeError, ValueError) as exc:
            raise RuntimeError(
                "TorchNPU failed to construct a non-owning tensor from a device pointer"
            ) from exc

    def lmcache_memcpy_async(
        self,
        dest: int | torch.Tensor,
        src: int | torch.Tensor,
        nbytes: int,
        direction: lmcache_native.TransferDirection,
        host_buffer_offset: int,
        host_buffer_alignments: int,
    ) -> None:
        """Copy ``nbytes`` between an NPU device pointer and host memory.

        Tensor operands delegate to the torch baseline (``copy_``-based).
        Pointer mode must not: the baseline drives ``cudaMemcpy`` through
        libcudart, which cannot address NPU memory and crashes the process.
        Instead build zero-copy views over both pointers and issue one
        stream-ordered ``copy_`` on the current stream. The CUDA-specific
        ``host_buffer_offset`` / ``host_buffer_alignments`` chunking
        parameters are ignored: a single ``copy_`` needs no boundary
        splitting.

        Args:
            dest: Destination address or tensor. Host for D2H, device for
                H2D.
            src: Source address or tensor. Device for D2H, host for H2D.
            nbytes: Number of bytes to copy.
            direction: H2D or D2H; selects which side is host memory.
            host_buffer_offset: Unused in pointer mode (CUDA chunking
                parameter).
            host_buffer_alignments: Unused in pointer mode (CUDA chunking
                parameter).

        Raises:
            ValueError: If ``nbytes`` is not positive or the direction is
                unsupported.
        """
        if isinstance(dest, torch.Tensor) or isinstance(src, torch.Tensor):
            torch_ops.lmcache_memcpy_async(
                dest,
                src,
                nbytes,
                direction,
                host_buffer_offset,
                host_buffer_alignments,
            )
            return
        if nbytes <= 0:
            raise ValueError(f"nbytes must be positive, got {nbytes}")
        is_d2h = int(direction) == int(lmcache_native.TransferDirection.D2H)
        is_h2d = int(direction) == int(lmcache_native.TransferDirection.H2D)
        if not (is_d2h or is_h2d):
            raise ValueError(f"Unsupported transfer direction: {direction!r}")
        host_ptr, dev_ptr = (dest, src) if is_d2h else (src, dest)
        # torch_npu patches ``torch.npu`` in at runtime; the hasattr guard
        # both fails loudly without it and narrows the attribute for mypy.
        if not hasattr(torch, "npu"):
            raise RuntimeError("torch.npu is unavailable on this build")
        device = torch.device(f"npu:{torch.npu.current_device()}")
        dev_view = self.tensor_from_ptr(dev_ptr, (nbytes,), torch.uint8, device)
        host_view = torch.frombuffer(
            (ctypes.c_uint8 * nbytes).from_address(host_ptr), dtype=torch.uint8
        )
        if is_d2h:
            host_view.copy_(dev_view, non_blocking=True)
        else:
            dev_view.copy_(host_view, non_blocking=True)

    def _promote_ready_records(self) -> None:
        """Move records with completed stream events to the fallback buffers."""
        ready_completions: list[tuple[str, bytes]] = []
        ready_events: list[tuple[str, str, dict[str, str], dict[str, int]]] = []
        with self._pending_lock:
            for stream_ptr in list(self._pending_by_stream):
                pending = self._pending_by_stream[stream_ptr]
                while pending:
                    record = pending[0]
                    if not _is_npu_stream_event_complete(record.event, record.device):
                        break
                    pending.popleft()
                    if isinstance(record, _PendingCompletion):
                        ready_completions.append((record.kind, record.payload))
                    else:
                        ready_events.append(
                            (
                                record.event_type_name,
                                record.session_id,
                                record.str_metadata,
                                record.int_metadata,
                            )
                        )
                if not pending:
                    del self._pending_by_stream[stream_ptr]
        for kind, payload in ready_completions:
            super().record_completion_on_stream(0, kind, payload)
        for (
            event_type_name,
            session_id,
            str_metadata,
            int_metadata,
        ) in ready_events:
            super().record_event_on_stream(
                0,
                event_type_name,
                session_id,
                str_metadata,
                int_metadata,
            )
