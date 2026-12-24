# Yuanrong Datasystem L2 Adapter Design

This document describes the built-in `yuanrong` L2 adapter for LMCache
multiprocess mode. The adapter stores KV cache objects in a
[yuanrong-datasystem](https://pypi.org/project/openyuanrong-datasystem/)
worker (the openEuler *openYuanrong DataSystem*) through the host-memory
`KVClient` of its Python SDK (`yr.datasystem`).

Source: `lmcache/v1/distributed/l2_adapters/yuanrong_l2_adapter.py` and
`lmcache/v1/distributed/l2_adapters/yuanrong_client.py`.

## Goals

- Let several LMCache instances share one in-memory KV pool. The main
  use case is a prefill/decode-disaggregated deployment in which the
  prefill nodes and the decode nodes run on different accelerators: the
  prefill instance stores a chunk, and the decode instance loads it
  instead of recomputing the prefix.
- Stay within the standard `L2AdapterInterface` contract (submit, event
  fd, query result) so neither controller needs changes.
- Need no change to yuanrong-datasystem: only the published Python SDK
  is used.

## Non-goals

- Replacing the KV transfer channel between prefill and decode. The
  adapter only shares cached prefixes through the pool.
- Device-memory objects. The adapter's L1 is host memory (DRAM), so it
  uses the host `KVClient`, not `HeteroClient`.
- LMCache-managed capacity for the pool. yuanrong evicts on its own;
  see [Accounting and eviction](#accounting-and-eviction).

## Module layout

| Module | Content |
|---|---|
| `yuanrong_client.py` | `object_key_to_yuanrong_key`, `YuanrongWriteBuffer`, the `YuanrongKVClientInterface` protocol, and `YuanrongKVClient`, which imports `yr` and calls the SDK. |
| `yuanrong_l2_adapter.py` | `YuanrongL2AdapterConfig`, `YuanrongL2Adapter`, and the registry entries. |

The adapter modules are imported when `lmcache server` lists its adapter
types, on every installation. `yuanrong_client.py` therefore imports the
SDK only inside `YuanrongKVClient.__init__` and turns a missing SDK into
a `RuntimeError` that names the package to install. `yuanrong_l2_adapter.py`
imports cleanly without the SDK.

## Dependencies

- `openyuanrong-datasystem` (Python module `yr`), installed in the
  environment of the `lmcache server` process on every node that uses
  the adapter.
- A running yuanrong worker on each node, started with `dscli start -w`.

## Operation mapping

| `L2AdapterInterface` method | yuanrong SDK call | Notes |
|---|---|---|
| `submit_store_task` | `mcreate(keys, sizes, NONE_L2_CACHE_EVICT, 0)`, then `mset_buffer(buffers)` | the L1 objects are copied into the writable `MutableData()` buffers in parallel chunks across `store_copy_workers` threads before the publish call; at most `store_copy_concurrency` store tasks copy at once; no intermediate copy |
| `submit_lookup_and_lock_task` | `exist(keys)` | the lock is a local reference count |
| `submit_load_task` | `get_read_only_buffers(keys)`, then `immutable_data()` on each buffer | copied into the L1 object after a size check, in parallel chunks across `load_copy_workers` threads |
| `submit_unlock` | none | decrements the local reference count |
| `delete` | `delete(keys)` | skips locally locked keys |

`WriteMode.NONE_L2_CACHE_EVICT` keeps objects in worker memory and makes
them evictable when the worker runs out of memory. `mcreate` creates
buffers with `ExistenceOpt.NONE`, so publishing them overwrites an
existing object, because LMCache stores a key again after the chunk was
evicted from L1 and recomputed.

Two properties of the SDK binding shape the adapter:

- `mcreate` returns buffers whose `MutableData()` memory the caller fills
  before `mset_buffer` publishes them. The adapter copies the L1 objects
  into those buffers with the copy workers, so the bulk copy runs outside
  the GIL-held SDK calls instead of inside the SDK's own `mset` copy.
  `mcreate` and `mset_buffer` hold the GIL for their own duration.
- A memoryview returned by `immutable_data()` keeps the worker buffer
  that backs it alive. The adapter copies each value while the memoryview
  is still referenced and drops it afterwards.

## Key layout

Keys are built with `key_codec.format_storage_key` and then restricted to
the yuanrong key alphabet:

```
{model}@{rank}@{group}@{hash}{suffix}
```

| Field | Value |
|---|---|
| `model` | model name; a local path such as `/models/qwen` becomes `%2Fmodels%2Fqwen` |
| `rank` | `kv_rank` as 8 hex digits |
| `group` | `object_group_id` in hex |
| `hash` | chunk hash in hex |
| `suffix` | `@<cache_salt>` and `@<tags token>` when present |

Example: model `Qwen/Qwen3-32B`, `kv_rank` 0, chunk hash `ab12...` gives
`Qwen%2FQwen3-32B@00000000@0@ab12...`.

yuanrong accepts at most 1024 bytes per key and only the characters
`[a-zA-Z0-9.\-_!@#%^*()+=:;]`. `object_key_to_yuanrong_key` percent-encodes
every other character of the name as UTF-8, including a literal `%`. The
encoding therefore never maps two object keys to one yuanrong key, and it
also covers characters of a cache salt.

Two instances address the same object only when they produce the same
key: same model name string, same TP world size (part of `kv_rank`),
same chunk size, same block size and same KV dtype. The chunk hash is
`blake3` by default and is therefore the same on every node. A server
that falls back to the builtin `hash`, for example with
`--hash-algorithm builtin`, logs a warning; all nodes then need the same
`PYTHONHASHSEED`.

## Threading model

```
StoreController thread                yuanrong-l2 worker thread
  submit_store_task(keys, objs)
    task id under _lock
    executor.submit(_store)  --->      mcreate(...)        one batch
                                       copy objects into buffers (copy pool)
    (polls the store event fd)         mset_buffer(...)    publish the batch
                                       account the batch keys
                                       result under _lock
                                   notify listeners
                                   store_efd.notify()  --->
    pop_completed_store_tasks()
```

- Three `ThreadPoolExecutor`s run the blocking SDK calls: lookup calls on
  `lookup_workers` threads, load calls on `load_workers` threads and store
  calls on `store_workers` threads (each defaults to `num_workers`), so
  the controller threads never wait for the worker and a slow operation
  does not head-of-line block another operation's SDK calls.
- Two copy `ThreadPoolExecutor`s copy between L1 objects and SDK buffers:
  loads run on a pool of `load_copy_workers` threads and stores on a pool
  of `store_copy_workers` threads (each defaults to `copy_workers`). Each
  SDK batch is split into balanced `ctypes.memmove` jobs; because
  `memmove` releases the GIL, chunks of one object and jobs of different
  tasks in the same pool copy in parallel. A semaphore limits the number
  of store tasks that copy at once to `store_copy_concurrency` (default
  1), so background stores do not take CPU from foreground load copies;
  load copies proceed independently of that limit.
- `_lock` protects the task-id counter, the three result maps, the
  lock reference counts, the key-size table and the closed flag. SDK
  calls and listener callbacks never run under `_lock`.
- A task records its result, and listeners are notified, before the task
  signals its event fd. A controller that observes a completed task
  therefore sees accounting that already includes it.
- A task is queued under `_lock` together with its task id, so it is
  either queued before `close` shuts the executor down or not at all.
  After `close`, a submitted task id completes at once as a failed store
  task or a bitmap without set bits.
- `delete` runs on its caller's thread (the eviction controller or an
  HTTP handler), as the Valkey adapter does.

### GIL stalls

The yuanrong SDK executes its blocking calls in C++ without releasing
the GIL. While a call runs, no other Python thread in the `lmcache
server` process makes progress: RPC handlers and the controllers wait.
The SDK calls of all worker threads run one at a time for the same
reason, so more worker threads do not remove a stall.

Each task is therefore split into calls that carry at most
`_MAX_KEYS_PER_REQUEST` (1000) keys and `_MAX_BYTES_PER_REQUEST` (32 MiB)
of payload. Between two calls the worker thread releases the GIL, so the
rest of the server process runs. A KV chunk can be tens of megabytes, so
the byte bound is what keeps a usual stall in the range of a memory copy.
A single object above the bound is sent alone.

The split also lets the worker threads interleave: the calls of a small
lookup task run between two calls of a large store task, so the lookup
waits for at most one call instead of the whole store.

Load copies do not hold the GIL. After each SDK read batch, the adapter
splits the batch's valid values into byte ranges of about
`total_bytes / (2 * load_copy_workers)` (at least 1 MiB), packs them into
jobs and waits for the load copy workers to finish that batch before the
next SDK call. This keeps only one SDK batch's buffers alive per load task
and bounds the copy phase to a single parallel step.

Store copies use the separate store copy pool. For each store batch the
adapter calls `mcreate` for writable buffers, copies the L1 objects into
their `MutableData()` views with parallel `memmove` jobs on the store copy
workers, and then calls `mset_buffer` to publish the batch. The store copy
semaphore lets at most `store_copy_concurrency` store tasks run that copy
phase at once: a store task waits for a slot before submitting its jobs and
holds the slot until the batch copy finishes. Only the create and publish
metadata calls hold the GIL; the bulk payload copy that the SDK's `mset`
would do while holding the GIL runs on the store copy workers instead.

A call that waits for the worker is bounded by `request_timeout_ms`
(9000 ms by default). Lower it when the server must stay responsive
while a worker is unreachable.

## Latency logging

Every SDK call and every adapter task logs its duration at INFO, so a slow
transfer can be attributed to the yuanrong worker or to the adapter.

| Log line | Emitted |
|---|---|
| `Yuanrong exists took %.3f ms, keys=%d` | once per `exist` call of a lookup task |
| `Yuanrong load_kvc took %.3f ms, bytes=%d` | once per `get` call of a load task |
| `Yuanrong store_kvc took %.3f ms, bytes=%d` | once per store batch of a store task; the time is the sum of the `mcreate` and `mset_buffer` calls of that batch |
| `YuanrongL2Adapter <op> task %d took %.3f ms (queue %.3f ms, data_system %.3f ms, lmcache %.3f ms[, copy %.3f ms, copy_wait %.3f ms, copy_memmove %.3f ms]), keys=%d[, bytes=%d]` | once per task; `copy`, `copy_wait` and `copy_memmove` are logged for load and store tasks |

The call lines match the lines that the AscendStoreConnector backends of
vLLM-Ascend log, so the logs of both stacks can be summarized by the same
tool.  `bytes` of a call line is the payload size of the keys in that
call, also when the call fails; a call line is logged in a `finally`, so a
failed call logs its duration too.

The task line splits the task time into three parts that add up to the
total:

- `queue`: from the `submit_*_task` call until a worker thread starts the
  task.  It grows when the worker threads are busy, for example because
  another thread holds the GIL in an SDK call.
- `data_system`: the sum of the SDK call times of the task.
- `lmcache`: the rest of the task: key encoding, batch splitting, copies
  between the L1 objects and the SDK buffers, lock bookkeeping and
  listener notifications.  A load or store task line also carries `copy`:
  the wall-clock time of the parallel copy phase that moves each SDK
  batch with `ctypes.memmove` (on a load from the SDK read buffers into
  the L1 objects; on a store from the L1 objects into the SDK write
  buffers).  It is a subset of `lmcache`; the rest of `lmcache` is key
  encoding, batch splitting, lock bookkeeping and listener notifications.
  `copy_wait` is the sum of the wait times of the batch's copy jobs,
  including a store task's wait for a store copy slot; `copy_memmove` is
  the sum of their `memmove` times.  Jobs of one batch run in parallel, so
  `copy_wait + copy_memmove` can exceed the wall-clock `copy` time.
  `copy_wait` near `copy` points to copy queueing or the store copy limit,
  while `copy_memmove` near `copy` points to actual copy work.

`python -m lmcache.tools.yuanrong_latency_stats <log files or ->` parses
both kinds of lines and prints per-operation count, average, percentiles
and throughput; `--json` prints the same summary as JSON.  The tool also
parses the Mooncake and Memcache backend lines of vLLM-Ascend logs.

The tool reads the finer-grained multiprocess timings too, so one log
shows whether a request waits in the engine, in the engine/server RPC, or
in the server transfer:

| Log line | Emitted |
|---|---|
| `LMCacheMP lookup took %.3f ms (hit_tokens=%d, lookup_rpc %.3f ms, status_rpc %.3f ms in %d calls), request_id=%s` | once per finalized scheduler lookup (resolved, timed out or closed) |
| `LMCacheMP %s RPC took %.3f ms, request_id=%s` | once per engine store or retrieve RPC round trip (`store` / `retrieve`) |
| `LMCacheMP retrieve finished in %.3f ms, request_id=%s` | once per retrieve, from submit until the worker observes completion |
| `Retrieved %d tokens in %.3f seconds (l1_read %.3f ms, h2d %.3f ms, other %.3f ms), bytes=%d` | once per server retrieve; `l1_read` is the storage read, `h2d` the H2D enqueue time, `other` the remainder |
| `Stored %d of %d requested tokens in %.3f seconds (l1_reserve %.3f ms, d2h %.3f ms, other %.3f ms), bytes=%d` | once per server store; `l1_reserve` is the L1 write reservation, `d2h` the D2H enqueue time, `other` the remainder |
| `LMCacheServer H2D transfer took %.3f ms (bytes=%d, tokens=%d), request_id=%s` | once per successful server retrieve; summed device-stream time of its H2D transfer calls |
| `LMCacheServer D2H transfer took %.3f ms (bytes=%d, tokens=%d), request_id=%s` | once per successful server store; summed device-stream time of its D2H transfer calls |
| `Prefetch request completed (L1+L2): %d/%d retained keys (%d L1, %d L2) in %.1f ms (external_request_id=%s, prefetch_request_id=%d)` | once per server prefetch |
| `Prefetch request %d stages took %.3f ms (wait %.3f ms, lookup %.3f ms, plan %.3f ms, load %.3f ms, finish %.3f ms), keys=%d, l1_hit=%d, l2_hit=%d` | once per server prefetch; splits the prefetch into admission wait, lookup, planning/reservation, L2 load wait and completion |

The server retrieve `h2d` and store `d2h` times are the times to enqueue
the asynchronous device copies; actual device completion shows up in the
engine-side retrieve wait or in the `LMCacheServer H2D/D2H transfer` lines.
The prefetch stage line breaks one prefetch into `wait` (from submit until
admission), `lookup` (L1 locking and L2 lookup), `plan` (planning, L1
reservation and load-task submission), `load` (waiting for the L2 load
tasks and L1 admission) and `finish` (publication and logging); the
retained-key counts in the completed line split into L1 and L2 hits.  The `LMCacheServer H2D/D2H transfer` lines measure the
device-stream time instead: a pair of `torch_dev.Event(enable_timing=True)`
events is recorded on the worker stream around every
`transfer_object_group` and `transfer_unfull_chunk` call, and the pairs are
summed on a stream-ordered callback after the copies complete.  This
excludes L1 reads, producer-event waits and Python gaps between transfer
calls; on CUDA it adds no stream synchronization to the request path.
The timing events are only created when INFO logging is enabled.  The
call-time lines are INFO and add only timestamp reads around existing
calls.  The tool prints them as the lookup, engine RPC / retrieve wait,
server retrieve, server store, server H2D, server D2H, server prefetch and
server prefetch stage tables (JSON keys `lookup`, `connector`,
`server_retrieve`, `server_store`, `server_h2d`, `server_d2h`,
`server_prefetch`, `server_prefetch_stages`).

## Error model

The SDK reports a failed call as `RuntimeError`. Each task handles its
calls one by one, so a failed call does not discard what the other calls
of the task achieved:

| Operation | Outcome of a failed call |
|---|---|
| Store | The task fails. Keys that earlier batches of the task stored stay stored and accounted. The keys of the failed batch are not counted, also those the worker may have published before the failure. |
| Lookup | The bits of the keys in that call stay clear and the keys are not locked. |
| Load | The bits of the keys in that call stay clear. |
| Delete | The keys in that call stay counted. The error is logged; `delete` does not raise. |

A store batch also fails when the worker rejects a key: `mset_buffer`
then raises `RuntimeError` for the whole batch and its error names no
key.

An exception that is not an SDK error ends the task at the point where
it occurred. The worker function logs it and records a failed store task
or a bitmap whose remaining bits are clear, so every submitted task id
completes and no controller waits forever.

A load can miss a key that the lookup found, because yuanrong may evict
the object in between. The SDK reports a read in which *no* key of the
call exists as a `K_NOT_FOUND` error instead of returning missing
entries. `YuanrongKVClient.get` turns that error into missing entries,
so such a read is a miss and neither a failed task nor an error log. Any
other error of a read keeps the code the worker reported and fails the
task. The local lock only blocks this adapter's own `delete`; it does
not pin the object in yuanrong. The PrefetchController already treats a
cleared load bit as a miss.

## Size validation on load

The size of the returned value must equal the byte size of the L1
object. A mismatch clears the bit and logs the key; the object's content
is left untouched. The check prevents writing past the end of an L1
object when two instances with different layouts share a pool.

## Accounting and eviction

- After each successful store call the adapter records the size of each
  key it has not seen before in `_key_sizes` and passes only those keys
  to `_notify_keys_stored`. Storing an existing key again therefore does
  not count its bytes twice.
- `delete` reports the keys that the worker did not list as failed, with
  their recorded size. Keys evicted by yuanrong itself, or deleted by
  another instance, stay counted until this instance passes them to
  `delete`. A lookup that does not find a key leaves the count unchanged:
  the answer may be older than a store of the same key that finished in
  the meantime.
- `get_usage()` consequently reflects what *this instance* wrote, not
  how full the shared pool is. Leave `max_capacity_gb` at `0` for a
  shared pool and let yuanrong evict; an LMCache-side watermark computed
  from local bookkeeping would be wrong.
- Locked keys are skipped by `delete` and remain candidates for the
  next eviction cycle. Unlocking a key that is not locked does nothing.

## Configuration

```bash
--l2-adapter '{"type": "yuanrong", "worker_addr": "10.0.0.1:31501", "shared": true}'
```

| Field | Default | Meaning |
|---|---|---|
| `worker_addr` | unset | `host:port` of the yuanrong worker on this node. When unset, the SDK reads `DATASYSTEM_HOST` and `DATASYSTEM_PORT` from the environment. |
| `connect_timeout_ms` | `9000` | Connection timeout passed to `KVClient`. Also the request timeout when `request_timeout_ms` is `0`. |
| `request_timeout_ms` | `0` | Timeout of one SDK call. `0` makes the SDK use `connect_timeout_ms`. |
| `num_workers` | `4` | Default thread count of the lookup, load and store SDK call pools. |
| `lookup_workers` | `num_workers` | Threads that run lookup SDK calls. |
| `load_workers` | `num_workers` | Threads that run load SDK calls. |
| `store_workers` | `num_workers` | Threads that run store SDK calls. |
| `copy_workers` | `4` | Default thread count of both copy pools. |
| `load_copy_workers` | `copy_workers` | Threads that copy loaded objects into L1 objects. |
| `store_copy_workers` | `copy_workers` | Threads that copy stored objects into SDK write buffers. |
| `store_copy_concurrency` | `1` | Maximum number of store tasks that copy at once. |
| `max_capacity_gb` | `0` | Capacity for `get_usage()`; `0` disables usage-based eviction. |
| `shared` | `false` | Set `true` when several instances use the same pool, so the coordinator reports the pool as shared. |
| `eviction` | unset | Common L2 eviction block; see `overall.md`. |

## Status

`report_status()` adds `worker_addr`, `stored_object_count`,
`locked_key_count`, `failed_task_count`, `current_size_bytes` and
`max_capacity_bytes` to the mandatory `is_healthy` flag.
`failed_task_count` counts store, lookup and load tasks in which an SDK
call failed and never resets, so a non-zero value after a benchmark run
means the pool rejected or could not serve some operations.

## Testing

`tests/v1/distributed/test_yuanrong_l2_adapter.py` drives the adapter
through `L2AdapterInterface` with an in-memory fake of
`YuanrongKVClientInterface`. The fake reproduces the SDK properties the
adapter relies on: `mcreate` returns writable buffers whose bytes are
stored when `mset_buffers` publishes them, a rejected key makes that call
raise without naming the key, and a delete reports only failed keys. The
tests of `YuanrongKVClient` splice a fake `yr` package into `sys.modules`
for the duration of one test; its client raises for a read in which no key
exists, like the real one. The integration test in the same file goes
through `create_l2_adapter` to the real SDK, covers a read in which no key
exists, and runs only when `LMCACHE_YUANRONG_WORKER_ADDR` names a reachable
worker.
