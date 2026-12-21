# Ascend NPU Device Backend

`lmcache/v1/platform/devices/npu/` wires Ascend NPU (`torch.npu` from
`torch_npu`) into the platform device registry. All NPU-specific kernels live
in the external `lmcache-ascend` plugin; this package only wires detection and
backend selection.

| Module | Responsibility |
|---|---|
| `__init__.py` | `NpuDeviceSpec` registry entry |
| `ipc_wrapper.py` | `NpuIPCWrapper`: plane-aggregating KV IPC wrapper over torch_npu storage IPC (`_share_npu_` / `_new_shared_npu`); one wrapper per layer, registered form preserved across the wire |
| `event_ipc.py` | `NpuEventIPCBackend`: CUDA-style event ABI adapter with a runtime constructor check and device-pinned export |
| `cache_context.py` | `NpuCacheContext`: device pointer tables, `_TempNpuBuffer` staging, transfer stream |
| `device_ops.py` | `NpuDeviceOps`: binds the plugin's `lmcache_ascend.ops`; async event-polled completion/event recording; torch `copy_`-based memcpy |
| `pin_memory.py` | Host-memory pinning via CANN `acl` / `libascendcl` |

`NpuCacheContext` registers its transfer stream with `NpuDeviceOps` through
`register_npu_stream`. Completion and event recorder calls create a
`torch.npu.Event` recorded on that stream and queue the payload; the existing
dispatcher/EventBus drain loops promote ready records once `event.query()`
reports completion, preserving per-stream FIFO order without synchronizing the
NPU stream on the server handler thread. Streams that were not registered, or
hosts where the torch_npu event API is unavailable, keep the synchronous
`aclrtSynchronizeStream` fallback.

`NpuEventIPCBackend.check_event_support(device)` checks the Python event ABI,
then attempts `Event(interprocess=True)` with the target device current.
torch_npu can expose the IPC API while its constructor rejects the installed
runtime. Construction failures retain the native exception as their cause and
include the target device. The temporary event is released without recording
or exporting it; the check does not test cross-process import or synchronization.
Callers validate during initialization or KV-cache registration and reuse the
backend for transfers. The check does not substitute ordinary events or cache
success across devices.
