Yuanrong Datasystem
===================

An L2 adapter that stores KV cache objects in a
`yuanrong-datasystem <https://pypi.org/project/openyuanrong-datasystem/>`_
worker through the host-memory ``KVClient`` of its Python SDK
(``yr.datasystem``).  Blocking SDK calls run on a bounded thread pool, so
the L2 controller threads never wait on the yuanrong worker.

Use it when several LMCache instances should share one in-memory KV pool,
for example prefill and decode nodes that run on different accelerators:
the prefill instance stores a chunk and the decode instance loads it
instead of recomputing the prefix.

**Prerequisites:**

- Install the SDK in the Python environment of the ``lmcache server``
  process on every node that uses the adapter: ``pip install
  openyuanrong-datasystem``.  The SDK must provide ``KVClient.mcreate``
  and ``KVClient.mset_buffer``, which the store path uses.
- Run one yuanrong worker on every node and one coordinator (or an etcd
  service) that all workers can reach.  ``worker_addr`` must equal the
  ``--worker_address`` of the local worker.

.. code-block:: bash

    # Once, on the coordinator node
    dscli start -c --coordinator_address "${COORDINATOR_IP}:31511"

    # On every worker node
    dscli start -w \
      --worker_address "${WORKER_IP}:31501" \
      --coordinator_address "${COORDINATOR_IP}:31511" \
      --shared_memory_size_mb 40960

- Instances that share objects must produce the same keys: use the same
  model name string, tensor-parallel size, ``--chunk-size``, block size
  and KV dtype on all of them.  Their ``--hash-algorithm`` must also be
  the same; the default ``blake3`` gives the same chunk hashes on every
  node.  ``PYTHONHASHSEED`` matters only when a server falls back to the
  builtin hash, for example with ``--hash-algorithm builtin``.  The
  server logs a warning about ``PYTHONHASHSEED`` in that case, and all
  nodes then need the same value.

**Required fields:**

None.  With no type-specific field the adapter connects to the worker
named by the ``DATASYSTEM_HOST`` and ``DATASYSTEM_PORT`` environment
variables.

**Optional fields:**

- ``worker_addr`` (string): ``host:port`` of the yuanrong worker on this
  node, for example ``"10.0.0.1:31501"``.
- ``connect_timeout_ms`` (int, default ``9000``): Connection timeout of
  the SDK client.  It is also the request timeout when
  ``request_timeout_ms`` is ``0``.
- ``request_timeout_ms`` (int, default ``0``): Timeout of one SDK call.
  ``0`` makes the SDK use ``connect_timeout_ms``.
- ``num_workers`` (int, default ``4``): Number of worker threads that run
  SDK calls.
- ``copy_workers`` (int, default ``4``): Default number of threads of the
  load and store copy pools.  Each SDK batch is split into parallel
  chunks, so raising this can shorten the copy phase on servers with
  spare CPU and memory bandwidth.
- ``load_copy_workers`` (int, default ``copy_workers``): Number of threads
  that copy loaded data from yuanrong buffers into L1 objects.
- ``store_copy_workers`` (int, default ``copy_workers``): Number of threads
  that copy stored data from L1 objects into yuanrong write buffers.
- ``store_copy_concurrency`` (int, default ``1``): Maximum number of store
  tasks that copy into yuanrong write buffers at once.  Other store tasks
  wait for a slot, while load copies are not restricted by this limit.
- ``max_capacity_gb`` (float, default ``0.0``): Aggregate capacity used by
  ``get_usage()``.  A value of ``0`` disables usage-based eviction.
- ``shared`` (bool, default ``false``): Set ``true`` when several
  instances use the same pool.
- ``eviction`` (dict): Optional eviction policy, see
  ``L2AdapterConfigBase``.

**Configuration example:**

.. code-block:: bash

    lmcache server --port 6555 --http-port 8090 \
      --l1-size-gb 100 --eviction-policy LRU --chunk-size 256 \
      --l2-adapter '{"type": "yuanrong", "worker_addr": "10.0.0.1:31501", "shared": true}'

The same ``--l2-adapter`` object goes into ``lmcache.mp.autostart.server_args``
when vLLM starts the LMCache server itself.

**Behavior:**

- Objects are written with yuanrong's evictable in-memory mode, so the
  worker evicts them when its memory is full.  LMCache is not told about
  such evictions: ``get_usage()`` only counts what this instance wrote.
  Leave ``max_capacity_gb`` at ``0`` for a shared pool and let yuanrong
  manage its capacity.
- A load reports a key as a miss when yuanrong no longer has it, for
  example because the worker evicted it after the lookup. An object whose
  byte size differs from the L1 buffer is not copied; the adapter logs the
  size mismatch and reports a miss.
- Loaded buffers are copied into L1 in parallel chunks by
  ``load_copy_workers`` threads using GIL-releasing ``ctypes.memmove``
  calls.  Only one SDK read batch (at most 32 MiB, or one larger object) is
  held per load task at a time.
- A store batch first creates writable yuanrong buffers with ``mcreate``,
  copies the L1 objects into them in parallel with the
  ``store_copy_workers`` threads, and then publishes the batch with
  ``mset_buffer``.  At most ``store_copy_concurrency`` store tasks copy at
  once.  Only the create and publish calls run inside the yuanrong SDK.
- ``GET /status`` lists the adapter under ``storage_manager.l2_adapters``
  with its ``worker_addr``, ``stored_object_count`` and
  ``failed_task_count``. The last counter never resets; a value that grows
  during a run means the yuanrong worker rejected or could not serve
  operations.

**Latency logs:**

Every yuanrong SDK call and every adapter task logs its duration at
``INFO``, for example ``Yuanrong store_kvc took 12.345 ms,
bytes=67108864`` and ``YuanrongL2Adapter store task 3 took 13.000 ms
(queue 0.100 ms, data_system 12.000 ms, lmcache 0.900 ms, copy 0.500 ms,
copy_wait 0.100 ms, copy_memmove 0.400 ms), keys=1, bytes=67108864``.
``queue`` is the wait for a worker thread, ``data_system`` the sum of the
SDK calls of the task, and ``lmcache`` the rest of the task; the three add
up to the total.  The ``store_kvc`` line is emitted once per store batch
and reports the sum of its ``mcreate`` and ``mset_buffer`` calls.  A load
or store task line also has a ``copy`` field, the wall-clock time of each
SDK batch's parallel copy phase (from the SDK buffers into the L1 objects
on a load, from the L1 objects into the SDK write buffers on a store),
plus ``copy_wait`` (sum of the copy jobs' wait times, including a store
task's wait for a store copy slot) and ``copy_memmove`` (sum of their
``memmove`` times).  Because the jobs of one batch run in parallel,
``copy_wait + copy_memmove`` can exceed the wall-clock ``copy`` time.
Summarize the lines with:

.. code-block:: bash

    python -m lmcache.tools.yuanrong_latency_stats /path/to/server.log

The tool prints per-operation count, average, percentiles and throughput
for the SDK calls and for the adapter tasks (``--json`` for JSON).  It
also reads the ``<Backend> exists/load_kvc/store_kvc took ...`` lines of
the AscendStoreConnector backends of vLLM-Ascend, so the SDK call
latencies of both stacks can be compared directly.

Multiprocess engine and server latency lines are parsed as well:

- Engine lookup: ``LMCacheMP lookup took N ms (hit_tokens=..., lookup_rpc
  N ms, status_rpc N ms in K calls), request_id=...`` once per finalized
  lookup.
- Engine RPC round trips: ``LMCacheMP store RPC took N ms, request_id=...``
  and ``LMCacheMP retrieve RPC took N ms, request_id=...``.
- Engine retrieve wait: ``LMCacheMP retrieve finished in N ms,
  request_id=...`` from submit until the worker observes completion.
- Server retrieve: ``Retrieved N tokens in X seconds (l1_read N ms,
  h2d N ms, other N ms), bytes=...``.  ``h2d`` is the time to enqueue the
  asynchronous device copies; device completion is visible in the engine
  retrieve wait.
- Server store: ``Stored N of M requested tokens in X seconds (l1_reserve
  N ms, d2h N ms, other N ms), bytes=...``.  ``l1_reserve`` is the L1
  write reservation, ``d2h`` the time to enqueue the asynchronous D2H
  copies and ``other`` the remainder.
- Server H2D/D2H device transfer: ``LMCacheServer H2D transfer took N ms
  (bytes=..., tokens=...), request_id=...`` and ``LMCacheServer D2H
  transfer took N ms (bytes=..., tokens=...), request_id=...``.  These
  sum stream timing-event pairs recorded around each ``transfer_object_group``
  and ``transfer_unfull_chunk`` call of the operation, so they measure
  device-stream copy time without L1 reads, producer waits or Python gaps.
- Server prefetch: ``Prefetch request completed (L1+L2): ... in N ms`` and
  ``Prefetch request N stages took ... (wait ..., lookup ..., plan ...,
  load ..., finish ...), keys=..., l1_hit=..., l2_hit=...``.  The stage
  line splits one prefetch into admission wait, lookup, planning/reserve,
  L2 load wait and completion.

The tool prints these as separate lookup, engine RPC / retrieve wait,
server retrieve, server store, server H2D, server D2H, server prefetch and
server prefetch stage tables (JSON keys ``lookup``, ``connector``,
``server_retrieve``, ``server_store``, ``server_h2d``, ``server_d2h``,
``server_prefetch`` and ``server_prefetch_stages``).

.. note::

   The yuanrong SDK runs each call in C++ while holding the GIL, so no
   other Python thread in the ``lmcache server`` process runs until the
   call returns. The adapter keeps each call small (at most 1000 keys and
   32 MiB of payload), so a call to a healthy worker is as short as a
   metadata operation; the bulk payload copies of loads and stores run on
   the load and store copy workers, outside the GIL-held SDK calls. A call to an
   unreachable worker blocks for up to ``request_timeout_ms``. If the
   server logs show long stalls while a worker is down, lower
   ``request_timeout_ms`` (for example to ``1000``).
