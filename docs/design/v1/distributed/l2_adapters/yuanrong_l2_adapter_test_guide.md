# yuanrong L2 adapter 手动测试手册

适用代码：LMCache 分支 `feat/yuanrong-l2-adapter`（基于 v0.5.9）。

## 测试范围

一共 7 个场景，建议按顺序做，前一个通过再做下一个。

| 场景 | 验证什么 | 需要几台机器 | 需要 yuanrong SDK |
|---|---|---|---|
| 1 | 单元测试：adapter 自身逻辑（用假的 SDK 替身） | 1 | 否 |
| 2 | 集成测试：adapter + 真实 SDK + 本机 worker | 1 | 是 |
| 3 | 基准工具：单节点写入、查找、读回并校验数据 | 1 | 是 |
| 4 | 跨节点共享：A 节点写入，B 节点查找并读回 | 2 | 是 |
| 5 | `lmcache server` 能加载 adapter | 1 | 是 |
| 6 | 端到端：两个 vLLM 实例通过 yuanrong 共享 KV（可选） | 2 | 是 |
| 7 | 时延打点：区分 LMCache 时延与 data-system 时延 | 1 | 是 |

场景 4 是这次功能的核心：它通过，就说明"A 节点存、B 节点取"这条通路是好的。

## 约定

- A 节点：prefill 节点（NPU）。B 节点：decode 节点（GPU）。
- 把命令里的 `<A_IP>`、`<B_IP>` 换成实际 IP。
- 写着"本机"的命令，在哪台机器上执行就连哪台机器的 worker。
- 每条命令执行完后可以用 `echo $?` 看退出码，文中"退出码 0"就是指它。

## 期望结果的来源

编写本文档时，手头的环境没有 yuanrong SDK，也没有 worker，所以各场景的期望结果来源不同：

- 场景 1 的结果是在没有 SDK 的环境里实际运行得到的。
- 场景 3、4、5、7 的命令和输出格式，是用一个假的 SDK 替身实际运行得到的。adapter、基准工具、`lmcache server` 都是真实代码，只有最底下调用 yuanrong 的那一层是替身。
- 涉及 yuanrong 真实行为的部分（场景 2、场景 4 的跨节点读取、场景 6）没有在真实环境执行过，期望结果是按代码和 yuanrong 源码推出来的，需要在真实环境确认。

---

## 0. 环境准备

### 0.1 安装 LMCache（每台要测试的机器）

```bash
cd LMCache
git checkout feat/yuanrong-l2-adapter
pip install -r requirements/build.txt
pip install -v --no-build-isolation -e .

# 生成 gRPC 代码，场景 5、6 启动 lmcache server 时需要
pip install -r requirements/proto.txt
python lmcache/v1/transport/grpc/_proto_gen/_generate.py
```

确认 adapter 已经注册：

```bash
python -c "from lmcache.v1.distributed.l2_adapters.config import get_registered_l2_adapter_types; print('yuanrong' in get_registered_l2_adapter_types())"
```

期望输出：`True`

NPU 节点做场景 6 还需要安装 LMCache-Ascend，步骤见仓库文档 `docs/source/platform/devices/npu/lmcache_driven.rst`。

### 0.2 安装 yuanrong SDK（每台要测试的机器）

```bash
pip install openyuanrong-datasystem
python -c "from yr.datasystem import KVClient, WriteMode; print('SDK OK')"
python -c "from yr.datasystem import KVClient; print(hasattr(KVClient, 'mcreate'), hasattr(KVClient, 'mset_buffer'))"
```

期望输出：`SDK OK` 和 `True True`。store 路径用 `mcreate` 和 `mset_buffer`，SDK 版本太旧时第二行会输出 `False`。

注意：SDK 要装在运行 `pytest`、`lmcache bench`、`lmcache server` 的那个 Python 环境里。

### 0.3 启动 yuanrong 集群

按你们现有的方式启动即可，只要满足两点：

- 每台机器上有一个 worker，监听在本机 `31501` 端口。
- 所有 worker 连的是同一个集群（同一个 coordinator 或同一个 etcd）。

如果还没有部署过，可以参考下面的命令（来自 yuanrong 仓库的 `docs/source_zh_cn/deployment/dscli.md`）：

```bash
# 整个集群启动一个 coordinator，这里放在 A 节点
dscli start -c --coordinator_address "<A_IP>:31511"

# 每台机器启动一个 worker
dscli start -w --worker_address "<本机IP>:31501" \
  --coordinator_address "<A_IP>:31511" --shared_memory_size_mb 40960
```

期望输出：

```text
[INFO] [  OK  ] Start coordinator service @ ...:31511 success, PID: ...
[INFO] [  OK  ] Start worker service @ ...:31501 success, PID: ...
```

`--shared_memory_size_mb 40960` 是把 worker 的共享内存从默认的 1 GB 调大，测试时用默认值也够。

如果你们的 `dscli` 支持查询集群，可以用下面的命令确认两个 worker 都在：

```bash
dscli query cluster --coordinator_address "<A_IP>:31511"
```

期望输出：JSON 里 `"status"` 是 `"OK"`，A、B 两个节点都在列表里，`"health"` 是 `"HEALTHY"`。

---

## 场景 1：单元测试（不需要 SDK）

**验证内容**：adapter 的写入、查找、读取、删除、加锁、出错处理、时延打点等逻辑，以及时延日志汇总工具。

**操作**（任意一台机器）：

```bash
cd LMCache
pytest -q -rs tests/v1/distributed/test_yuanrong_l2_adapter.py \
  tests/tools/test_yuanrong_latency_stats.py
```

**期望结果**：

- 最后一行是 `101 passed, 1 skipped`。
- 被跳过的那个测试带有说明：`set LMCACHE_YUANRONG_WORKER_ADDR=host:port to run against a live worker`。这是集成测试，场景 2 会跑到它。
- 输出里有几条 `ERROR ... YuanrongL2Adapter ... failed` 日志。这是测试故意制造的失败场景，属于正常现象。

---

## 场景 2：集成测试（真实 SDK + 本机 worker）

**验证内容**：adapter 通过真实 SDK 连上本机 worker，完成"写入 → 查找 → 读回并比对内容 → 删除 → 再查找应为未命中"的完整流程。

**操作**（任意一台有 worker 的机器）：

```bash
cd LMCache
LMCACHE_YUANRONG_WORKER_ADDR=<本机IP>:31501 \
  pytest -q -rs tests/v1/distributed/test_yuanrong_l2_adapter.py \
  tests/tools/test_yuanrong_latency_stats.py
```

**期望结果**：

- 最后一行是 `102 passed`，没有 failed。场景 1 里跳过的那个测试在这里通过。
- 如果集成测试失败，看报错里的 `code: [...]`，对照"常见问题"排查。

---

## 场景 3：单节点写入、查找、读回

**验证内容**：用基准工具 `lmcache bench l2` 往本机 worker 写入 8 个对象（每个 4 MiB），再查找、读回，并逐字节比对读回的数据。

**操作**（任意一台有 worker 的机器）：

```bash
lmcache bench l2 \
  --l2-adapter '{"type":"yuanrong","worker_addr":"<本机IP>:31501"}' \
  --num-keys 8 --data-size-kb 4096 --rounds 3 --warmup-rounds 1 \
  --lookup-max-hit-rate 1.0 --no-skip-verify
```

**期望结果**（只列出关键行，耗时数字会有所不同）：

```text
[Init] Adapter created successfully (YuanrongL2Adapter).
  [Store] Round 4: 164.45 ms, success_keys=8/8
  [Lookup] Round 4: 35.80 ms, found=8/8
  [Load] Round 4: 37.53 ms, loaded=8/8
[Verify] All 8 keys data verified OK.
[Cleanup] Done.
```

- 第 1 到第 4 轮都是 `8/8`。
- 退出码是 0。

说明：这条命令会往 worker 里写入 32 MiB 数据，结束后不会删除。这些数据的 key 只属于基准工具，不会和真实模型的缓存混淆。

---

## 场景 4：跨节点共享（核心场景）

**验证内容**：A 节点的 LMCache 只连接 A 的 worker，B 节点的 LMCache 只连接 B 的 worker。A 写入的数据，B 能找到并读回来，数据由 yuanrong 自己在节点之间传输。

**原理**：基准工具用相同的参数生成相同的 key，所以下面两条命令除了 `worker_addr` 以外，参数必须完全一致。

**第 1 步：在 A 节点写入**

```bash
lmcache bench l2 \
  --l2-adapter '{"type":"yuanrong","worker_addr":"<A_IP>:31501"}' \
  --num-keys 8 --data-size-kb 4096 --rounds 1 --warmup-rounds 0 --only store
```

期望输出：

```text
  [Store] Round 1: 11.69 ms, success_keys=8/8
```

**第 2 步：在 B 节点查找**

```bash
lmcache bench l2 \
  --l2-adapter '{"type":"yuanrong","worker_addr":"<B_IP>:31501"}' \
  --num-keys 8 --data-size-kb 4096 --rounds 1 --warmup-rounds 0 \
  --only lookup --lookup-max-hit-rate 1.0
```

期望输出：

```text
  [Lookup] Round 1: 6.30 ms, found=8/8
Expected hit keys:                                             8
Actual hit rate:                                            1.00
```

`--lookup-max-hit-rate 1.0` 的意思是"查找的 key 全部来自可能存在的范围"。不加这个参数时，基准工具默认查找的是肯定不存在的 key，结果会是 `found=0/8`。

**第 3 步：在 B 节点读回**

```bash
lmcache bench l2 \
  --l2-adapter '{"type":"yuanrong","worker_addr":"<B_IP>:31501"}' \
  --num-keys 8 --data-size-kb 4096 --rounds 1 --warmup-rounds 0 --only load
```

期望输出：

```text
  [Load] Round 1: 8.58 ms, loaded=8/8
```

三条命令的退出码都是 0。

**第 4 步（建议）：反向再测一次**

把第 1 步放在 B 节点执行、第 2 和第 3 步放在 A 节点执行（`worker_addr` 相应调换），期望结果相同。

**第 5 步（可选）：反例检查**

A 节点只写入过 8 个对象，让 B 节点查找 16 个 key：

```bash
lmcache bench l2 \
  --l2-adapter '{"type":"yuanrong","worker_addr":"<B_IP>:31501"}' \
  --num-keys 16 --data-size-kb 4096 --rounds 1 --warmup-rounds 0 \
  --only lookup --lookup-max-hit-rate 1.0
```

期望输出：

```text
  [Lookup] Round 1: 8.66 ms, found=8/16
Actual hit rate:                                            0.50
```

这一步用来确认查找结果是真实反映数据是否存在的，不是永远返回全部命中。

---

## 场景 5：`lmcache server` 加载 adapter

**验证内容**：以独立进程方式运行的 `lmcache server` 能创建 yuanrong adapter，并通过 HTTP 接口报告它是健康的。

**操作**（任意一台有 worker 的机器）：

```bash
lmcache server --l1-size-gb 10 --eviction-policy LRU \
  --l2-adapter '{"type":"yuanrong","worker_addr":"<本机IP>:31501","shared":true}'
```

**期望结果**：

1. 服务器的日志里有下面几行：

   ```text
   LMCache INFO: Initialized YuanrongL2Adapter (worker_addr=<本机IP>:31501 workers=4)
   LMCache INFO: LMCache grpc cache server is running on localhost:5555
   INFO:     Uvicorn running on http://127.0.0.1:8080
   ```

2. 另开一个终端，检查健康状态：

   ```bash
   curl -s http://localhost:8080/healthcheck
   ```

   期望输出：`{"status":"healthy"}`

3. 查看详细状态：

   ```bash
   curl -s http://localhost:8080/status
   ```

   期望输出：在 `storage_manager` 下的 `l2_adapters` 列表里有这个 adapter：

   ```json
   "l2_adapters": [
     {
       "is_healthy": true,
       "type": "YuanrongL2Adapter",
       "worker_addr": "<本机IP>:31501",
       "stored_object_count": 0,
       "locked_key_count": 0,
       "failed_task_count": 0,
       ...
     }
   ]
   ```

4. 或者用命令行工具查看：

   ```bash
   lmcache describe kvcache
   ```

   期望输出里有这一节：

   ```text
   ------------- L2: YuanrongL2Adapter --------------
   Type:                            YuanrongL2Adapter
   Health:                                         OK
   Stored objects:                                  0
   Used:                             0 B / 0 B (0.0%)
   ==================================================
   ```

   `Used` 一行在没有配置 `max_capacity_gb` 时没有意义，不用管它。`Stored objects` 在刚启动时是 0，场景 6 里它才会增长。

看完以后按 `Ctrl+C` 停掉服务器。

---

## 场景 6：端到端（可选）

**验证内容**：两个 vLLM 实例各自连接本机的 `lmcache server`。在 A 节点请求一个长 prompt 后，B 节点收到相同的 prompt 时直接复用 A 节点算出来的 KV，不再重新计算这段前缀。

**前提条件**：

- 两个节点都能单独跑通"vLLM + LMCache 多进程模式"。GPU 节点参考 `docs/source/mp/deployment.rst`，NPU 节点参考 `docs/source/platform/devices/npu/lmcache_driven.rst`。
- 两边生成的缓存 key 必须一致，否则 B 节点找不到 A 节点存的数据。需要做到：
  - 两边 vLLM 的 `--model` 参数字符串完全相同。这个字符串会进入 key，所以即使模型文件放在不同目录，也要通过相对路径或软链接让两边的写法一致。
  - 两边的张量并行大小（`--tensor-parallel-size`）相同。
  - 两边 vLLM 的块大小（`--block-size`）相同，都不设置或设置成一样的值。
  - 两边 KV 缓存的数据类型相同。
  - 两边 `lmcache server` 的 `--chunk-size` 相同，都不设置即可。

**第 1 步：在两个节点上分别启动 `lmcache server`**

用场景 5 的命令，把 `worker_addr` 换成各自的 IP，`--l1-size-gb` 按显存调大一些。

**第 2 步：在两个节点上分别启动 vLLM**

GPU 节点 B：

```bash
vllm serve <模型路径> --no-enable-prefix-caching \
  --kv-transfer-config '{"kv_connector":"LMCacheMPConnector","kv_role":"kv_both"}'
```

NPU 节点 A：用你们现有的 vLLM-Ascend 启动命令，加上同样的 `--no-enable-prefix-caching` 和 `--kv-transfer-config`，`--model` 与 B 节点一致。

**第 3 步：确认两边的 LMCache 配置一致**

在两边 vLLM 的日志里找到下面这一行，`cache_model_name`、前面的两个数字必须完全相同：

```text
Resolved LMCache MP geometry: group_tokens_per_block=..., scheduler_block_size=..., cache_model_name=..., revision=...
```

**第 4 步：在 A 节点发送一个长请求**

prompt 的长度至少要有几百个 token（比如两千字以上的文章），`temperature` 设为 0。

期望结果：

- A 节点的 `lmcache server` 日志里出现 `Stored ... tokens`。
- 在 A 节点执行 `lmcache describe kvcache`，`L2: YuanrongL2Adapter` 一节里的 `Stored objects` 大于 0。

**第 5 步：在 B 节点发送完全相同的请求**

B 节点的 `lmcache server` 是刚启动的，本地缓存是空的，所以如果能命中，只可能来自 yuanrong。

期望结果：

- B 节点的 `lmcache server` 日志里出现 `Retrieved ... tokens`。
- 在 B 节点执行 `lmcache describe kvcache`，输出里的 `L2 hits (tokens)` 大于 0。
- B 节点的 vLLM 日志里 `External prefix cache hit rate` 大于 0。
- B 节点返回的回答与 A 节点的回答基本一致。

最后一条最重要。NPU 和 GPU 上的 KV 数据布局是否一致，只有这一步能验证。如果命中了但回答明显不对，说明两种卡上的 KV 布局不同，不能直接共享，需要另外讨论。

---

## 场景 7：时延打点（区分 LMCache 时延与 data-system 时延）

**验证内容**：adapter 在 `lmcache server` 日志里为每次 yuanrong SDK 调用和每个 adapter 任务记录了耗时；engine 侧和 server 侧也记录了 lookup、RPC 往返、retrieve 拆分以及 H2D/D2H 设备拷贝的耗时。用汇总工具读日志，看时间花在 engine、engine 与 server 之间的 RPC、server 的 L1 读/H2D/D2H，还是 yuanrong（data-system）。

**操作**：

1. 按场景 5 或场景 6 启动 `lmcache server` 和 vLLM，把 `lmcache server` 的输出保存到文件，例如 `lmcache server ... > /tmp/server.log 2>&1`，把 vLLM 的输出保存到文件，例如 `... > /tmp/vllm.log 2>&1`。
2. 发几条会命中 L2 的请求，让日志里有 lookup、load、store 记录。
3. 汇总日志：

```bash
cd LMCache
python -m lmcache.tools.yuanrong_latency_stats /tmp/server.log /tmp/vllm.log
```

工具也能读打了 `vllm-ascend-v0.30.0rc2-kvc-latency-stats.patch` 的 vLLM-Ascend 日志，两边用同一个命令对比。

**期望结果**：

- `lmcache server` 日志里出现 adapter 侧打点行（日志级别是 INFO，默认就会输出），例如：

```text
Yuanrong exists took 0.412 ms, keys=8
Yuanrong load_kvc took 12.345 ms, bytes=67108864
Yuanrong store_kvc took 13.000 ms, bytes=67108864
YuanrongL2Adapter store task 3 took 14.100 ms (queue 0.100 ms, data_system 13.000 ms, lmcache 1.000 ms, copy 0.500 ms, copy_wait 0.100 ms, copy_memmove 0.400 ms), keys=1, bytes=67108864
YuanrongL2Adapter load task 4 took 15.200 ms (queue 0.200 ms, data_system 12.000 ms, lmcache 3.000 ms, copy 2.000 ms, copy_wait 0.200 ms, copy_memmove 1.800 ms), keys=1, bytes=67108864
Retrieved 512 tokens in 0.125 seconds (l1_read 25.000 ms, h2d 75.000 ms, other 25.000 ms), bytes=2000000
Stored 256 of 256 requested tokens in 0.100 seconds (l1_reserve 10.000 ms, d2h 60.000 ms, other 30.000 ms), bytes=1000000
LMCacheServer H2D transfer took 80.000 ms (bytes=2000000, tokens=512), request_id=...
LMCacheServer D2H transfer took 60.000 ms (bytes=2000000, tokens=512), request_id=...
Prefetch request completed (L1+L2): 4/5 retained keys (1 L1, 3 L2) in 12.5 ms (external_request_id=..., prefetch_request_id=...)
Prefetch request 7 stages took 12.500 ms (wait 1.000 ms, lookup 2.000 ms, plan 1.500 ms, load 7.000 ms, finish 1.000 ms), keys=4, l1_hit=1, l2_hit=3
```

- vLLM 日志里出现 engine 侧打点行，例如：

```text
LMCacheMP lookup took 500.250 ms (hit_tokens=128, lookup_rpc 10.000 ms, status_rpc 20.500 ms in 3 calls), request_id=...
LMCacheMP store RPC took 6.000 ms, request_id=...
LMCacheMP retrieve RPC took 12.345 ms, request_id=...
LMCacheMP retrieve finished in 40.000 ms, request_id=...
```

- 工具输出多张表（`--json` 时对应键名见括号）：
  - SDK 调用时延（`sdk`）：`Yuanrong/exists`、`Yuanrong/load_kvc`、`Yuanrong/store_kvc`，也会列出 Mooncake、Memcache 后端的行；
  - adapter 任务时延（`tasks`）：带 `avg_queue_ms`、`avg_data_system_ms`、`avg_lmcache_ms`、`avg_copy_ms`、`avg_copy_wait_ms`、`avg_copy_memmove_ms` 列（`copy`、`copy_wait`、`copy_memmove` 只有 load/store 任务有，其他任务按 0 统计）；
  - engine lookup（`lookup`）：带 `avg_hit_tokens`、`avg_lookup_rpc_ms`、`avg_status_rpc_ms`、`avg_status_calls`；
  - engine RPC 与 retrieve 等待（`connector`）：`LMCacheMP/store_rpc`、`LMCacheMP/retrieve_rpc`、`LMCacheMP/retrieve`；
  - server retrieve（`server_retrieve`）：带 `avg_l1_read_ms`、`avg_h2d_ms`、`avg_other_ms`、`avg_tokens`；
  - server store（`server_store`）：带 `avg_l1_reserve_ms`、`avg_d2h_ms`、`avg_other_ms`、`avg_tokens`、`avg_requested_tokens`；
  - server H2D 设备拷贝（`server_h2d`）：带 `avg_ms`、`avg_tokens`、`throughput_mb_s`；
  - server D2H 设备拷贝（`server_d2h`）：带 `avg_ms`、`avg_tokens`、`throughput_mb_s`；
  - server prefetch（`server_prefetch`）：带 `avg_keys`、`avg_requested_keys`、`avg_l1_keys`、`avg_l2_keys`；
  - server prefetch 分段（`server_prefetch_stages`）：带 `avg_wait_ms`、`avg_lookup_ms`、`avg_plan_ms`、`avg_load_ms`、`avg_finish_ms`、`avg_keys`、`avg_l1_hit`、`avg_l2_hit`。
- 字段含义：
  - `Yuanrong <操作> took ... ms`：单次 yuanrong SDK 调用耗时，即 data-system 时延。`store_kvc` 每个 store 批次输出一行，耗时是该批次 `mcreate` 与 `mset_buffer` 两次调用的耗时之和；跨节点读取时 `load_kvc` 包含从持有数据的节点取回数据的时间。调用报错时这行也会输出。
  - 任务行的总耗时从提交任务算起，拆成三部分：
    - `queue`：提交后等线程池里的线程开始执行的时间；
    - `data_system`：任务里所有 SDK 调用的耗时之和；
    - `lmcache`：adapter 自己的开销（key 编码、分批、在 L1 对象和 SDK 缓冲区之间拷贝、加锁记账、通知等），等于总耗时减去前两项。
    - load 和 store 任务额外有 `copy`：`lmcache` 里每个 SDK 批次用并行 `ctypes.memmove` 拷贝的实际墙钟耗时（load 是从 SDK 只读缓冲区拷贝到 L1 对象，store 是从 L1 对象拷贝到 SDK 的可写缓冲区），是 `lmcache` 的子集。
    - `copy_wait`：该任务所有拷贝子任务的等待时间之和，包括 store 任务等待 `store_copy_concurrency` 拷贝槽的时间。
    - `copy_memmove`：该任务所有拷贝子任务实际执行 `memmove` 的时间之和。同一批次的子任务并行执行，所以 `copy_wait + copy_memmove` 可以大于墙钟 `copy`。`copy_wait` 接近 `copy` 说明主要在排队（线程池忙或 store 并发受限），`copy_memmove` 接近 `copy` 说明主要是内存拷贝本身。
    - load 和 store 使用独立的拷贝线程池：`load_copy_workers`、`store_copy_workers` 分别配置线程数，未配置时都沿用 `copy_workers`（默认 4）；`store_copy_concurrency`（默认 1）限制同时拷贝的 store 任务数，load 拷贝不受该限制。
  - `LMCacheMP lookup took ...`：一次调度器 lookup 从提交到最终结果（全部 server 返回、超时或 close）的耗时；`lookup_rpc` 是所有 LOOKUP 往返之和，`status_rpc` 是所有 QUERY_PREFETCH_STATUS 往返之和，`in N calls` 是状态查询次数。
  - `LMCacheMP store/retrieve RPC took ...`：engine 侧看到的 store / retrieve RPC 往返时间。
  - `LMCacheMP retrieve finished in ...`：一次 retrieve 从提交到 worker 在 `get_finished` / `get_finished_with_lazy_offload` 里观察到完成的总等待时间。
  - server retrieve 行：`l1_read` 是读存储的时间，`h2d` 是把异步 H2D 拷贝提交下去的时间，`other` 是总耗时减去前两项；真正设备完成的等待体现在 engine 侧的 `LMCacheMP retrieve finished`。
  - server store 行：`l1_reserve` 是 L1 write reservation 的时间，`d2h` 是把异步 D2H 拷贝提交下去的时间，`other` 是总耗时减去前两项；实际设备拷贝时间看 `LMCacheServer D2H transfer`。
  - `Prefetch request N stages took ...`：一次 server prefetch 按生命周期拆分：`wait` 从提交到被准入调度，`lookup` 查 L1/L2，`plan` 规划、预留 L1 并提交 load 任务，`load` 等 L2 load 任务并写入 L1，`finish` 收尾发布；`l1_hit`/`l2_hit` 是保留 key 中来自 L1/L2 的数量。
  - `LMCacheServer H2D/D2H transfer took ...`：server 在设备 stream 上围绕每个 `transfer_object_group` / `transfer_unfull_chunk` 调用记录一对计时 event，等 stream 执行完后在回调里把同一操作的各对 event 耗时相加，得到纯设备 stream 上的 H2D/D2H 拷贝时间；不含 L1 读、producer event 等待和 Python 调用间隙。只在 INFO 日志开启时记录计时 event。
- 判断方法：
  - `data_system` 占比大：时延在 yuanrong worker 或跨节点取数，需要查 worker 和网络；
  - `lmcache` 占比大：时延在 adapter 内部，先看 load/store 任务的 `copy`：`copy` 接近 `lmcache` 时主要是 L1 与 SDK 缓冲区之间的内存拷贝，否则看 key 编码、分批、锁和通知；再看 `copy_wait` 和 `copy_memmove`：`copy_wait` 大说明拷贝任务在排队（store 并发受限或线程池竞争），`copy_memmove` 大说明是实际内存拷贝耗时；
  - `queue` 占比大：线程池线程不够用，或者某个 SDK 调用持有 GIL 时其他线程在等；
  - engine 侧 `retrieve finished` 远大于 `retrieve RPC`：时间在 server 处理或设备等待上，再对照 server retrieve 行的 `l1_read`、`h2d` 和 `other`；
  - prefetch 分段里 `lookup` 大：看 adapter lookup 任务的 `data_system`/`queue` 和 `Yuanrong exists`；`load` 大：看 adapter load 任务的 `data_system`/`copy` 和 `Yuanrong load_kvc`；`wait` 大：prefetch 并发准入排队；`plan`/`finish` 大：L1 预留或收尾逻辑；
  - store 侧 `d2h` 提交耗时长或 `LMCacheServer D2H transfer` 大：分别对应 D2H 提交阻塞和设备 D2H 拷贝慢；写入 L2 的耗时另看 store 任务的 `data_system`、`copy` 和 `Yuanrong store_kvc`；
  - server retrieve 行 `h2d`（CPU 提交耗时）小但 `LMCacheServer H2D transfer` 大：时间花在实际设备 H2D 拷贝完成上；
  - `LMCacheServer D2H transfer` 大：store 侧设备 D2H 拷贝慢，会拖慢后续 store/finish 回调；
  - `lookup took` 大而 `lookup_rpc`/`status_rpc` 小：时间花在等调度器调度检查或请求到达，不在 RPC 本身。
- 如果没有看到这些日志行，检查 `LMCACHE_LOG_LEVEL` 是否被设成了 WARNING 或更高。

---

## 常见问题

| 现象 | 原因 | 处理办法 |
|---|---|---|
| 基准工具输出 `[Init] Failed to create adapter: The yuanrong L2 adapter requires the yuanrong-datasystem SDK. ...`，退出码 1 | 当前 Python 环境没有安装 yuanrong SDK | 按 0.2 安装 |
| 基准工具输出 `Error parsing L2 adapter config: ... worker_addr must be in host:port form ...`，退出码 2 | `worker_addr` 写错了，比如少了端口 | 改成 `IP:端口` 的形式 |
| `lmcache server` 启动时输出 `RuntimeError: The yuanrong L2 adapter requires the yuanrong-datasystem SDK` 然后退出 | 同第一行，运行服务器的环境里没有 SDK | 按 0.2 安装 |
| `lmcache server` 启动时输出 `RuntimeError: code: [...]` 然后退出 | 连不上 `worker_addr` 指定的 worker | 确认本机 worker 已经启动，地址和端口与 `--worker_address` 一致 |
| 基准工具写入时出现 `success_keys=0/8`，或者输出里有 `ERROR ... task ... failed` | worker 拒绝或无法处理写入 | 查看 worker 的日志；确认 worker 的共享内存够用 |
| 场景 2 里仍然显示 `1 skipped` | 环境变量没有生效 | 确认命令里带了 `LMCACHE_YUANRONG_WORKER_ADDR=<本机IP>:31501` |
| 场景 4 中 B 节点查找的结果是 `found=0/8` | 两个 worker 不在同一个集群，或者 A 节点没有写入成功 | 确认两个 worker 连的是同一个 coordinator 或 etcd；重做第 1 步并确认 `success_keys=8/8` |
| 场景 4 中 B 节点查找是 `found=8/8`，但读回是 `loaded=0/8` | B 节点的 worker 能查到元数据，但取不到 A 节点的数据 | 检查两个节点之间 yuanrong 使用的端口是否互通 |
| `/status` 里 `failed_task_count` 持续增长 | yuanrong 拒绝或无法处理部分操作 | 查看 `lmcache server` 日志里的 ERROR 行 |
| 服务器日志里出现 `Using builtin hash without PYTHONHASHSEED set` | 服务器没有使用默认的 blake3 哈希，改用了 Python 内置哈希 | 两台机器启动 `lmcache server` 前执行相同的 `export PYTHONHASHSEED=0`。正常情况下不会出现这条日志 |
| 场景 6 中 B 节点没有命中 | 两边的缓存 key 不一致 | 对照第 3 步的日志逐项检查"前提条件" |

## 结果记录

| 场景 | 通过标准 | 实际结果 |
|---|---|---|
| 1 | `101 passed, 1 skipped` | |
| 2 | `102 passed` | |
| 3 | 写入、查找、读回都是 `8/8`，数据校验通过 | |
| 4 | B 节点查找 `found=8/8`，读回 `loaded=8/8` | |
| 5 | `/status` 里 `is_healthy` 为 `true` | |
| 6（可选） | B 节点 `L2 hits (tokens)` 大于 0，回答与 A 节点一致 | |
| 7 | 工具输出多张表，能看到 SDK 调用、adapter 任务、engine/server 及 H2D/D2H 各段耗时 | |
