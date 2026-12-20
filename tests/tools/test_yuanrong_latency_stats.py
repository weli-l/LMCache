# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the yuanrong latency log summarizer.

The summarizer reads the timing lines of the yuanrong L2 adapter and of the
vLLM-Ascend AscendStoreConnector backends, so the same tool compares the
data-system calls and the adapter tasks of both stacks.
"""

# Standard
import json

# First Party
from lmcache.tools.yuanrong_latency_stats import (
    main,
    parse_lines,
    summarize,
    summarize_parts,
    summarize_tasks,
)

_TASK_LOAD_RECORD = {
    "elapsed_ms": 5.0,
    "queue_ms": 0.5,
    "data_system_ms": 4.0,
    "lmcache_ms": 0.5,
    "copy_ms": 0.25,
    "keys": 3,
    "bytes": 192,
}


def test_parse_exists_timing_for_all_backends():
    records = parse_lines(
        [
            "Yuanrong exists took 1.250 ms, keys=2",
            "MooncakeBackend exists took 2.500 ms, keys=3",
            "Memcache exists took 3.750 ms, keys=4",
        ]
    )

    assert records == {
        "Yuanrong/exists": [{"elapsed_ms": 1.25}],
        "Mooncake/exists": [{"elapsed_ms": 2.5}],
        "Memcache/exists": [{"elapsed_ms": 3.75}],
    }


def test_exists_summary_has_latency_without_transfer_throughput():
    summary = summarize([{"elapsed_ms": 1.0}, {"elapsed_ms": 3.0}])

    assert summary["count"] == 2
    assert summary["avg_ms"] == 2.0
    assert summary["total_mb"] == 0.0
    assert summary["throughput_mb_s"] == 0.0


def test_parse_transfer_and_task_logs_and_ignore_unrelated_lines():
    records = parse_lines(
        [
            "INFO Yuanrong load_kvc took 2.000 ms, bytes=1000000",
            "MooncakeBackend store_kvc took 4.000 ms, bytes=2000000",
            "Memcache load_kvc took 1.000 ms, bytes=0",
            "YuanrongL2Adapter load task 7 took 5.000 ms "
            "(queue 0.500 ms, data_system 4.000 ms, lmcache 0.500 ms, "
            "copy 0.250 ms), keys=3, bytes=192",
            "unrelated message",
        ]
    )
    assert records == {
        "Yuanrong/load_kvc": [{"elapsed_ms": 2.0, "bytes": 1000000}],
        "Mooncake/store_kvc": [{"elapsed_ms": 4.0, "bytes": 2000000}],
        "Memcache/load_kvc": [{"elapsed_ms": 1.0, "bytes": 0}],
        "YuanrongL2Adapter/load": [_TASK_LOAD_RECORD],
    }


def test_parse_adapter_task_lines():
    records = parse_lines(
        [
            "YuanrongL2Adapter lookup task 3 took 2.500 ms "
            "(queue 0.250 ms, data_system 2.000 ms, lmcache 0.250 ms), keys=8",
            "YuanrongL2Adapter store task 4 took 6.000 ms "
            "(queue 1.000 ms, data_system 4.000 ms, lmcache 1.000 ms, "
            "copy 0.500 ms), keys=2, bytes=128",
        ]
    )

    assert records == {
        "YuanrongL2Adapter/lookup": [
            {
                "elapsed_ms": 2.5,
                "queue_ms": 0.25,
                "data_system_ms": 2.0,
                "lmcache_ms": 0.25,
                "keys": 8,
            }
        ],
        "YuanrongL2Adapter/store": [
            {
                "elapsed_ms": 6.0,
                "queue_ms": 1.0,
                "data_system_ms": 4.0,
                "lmcache_ms": 1.0,
                "copy_ms": 0.5,
                "keys": 2,
                "bytes": 128,
            }
        ],
    }


def test_summary_percentiles_and_throughput():
    summary = summarize(
        [
            {"elapsed_ms": 1.0, "bytes": 1000000},
            {"elapsed_ms": 3.0, "bytes": 2000000},
        ]
    )
    assert summary == {
        "count": 2,
        "avg_ms": 2.0,
        "p50_ms": 1.0,
        "p90_ms": 3.0,
        "p95_ms": 3.0,
        "p99_ms": 3.0,
        "max_ms": 3.0,
        "total_mb": 3.0,
        "throughput_mb_s": 750.0,
    }


def test_task_summary_averages_queue_data_system_and_lmcache():
    records = [
        {
            "elapsed_ms": 5.0,
            "queue_ms": 0.5,
            "data_system_ms": 4.0,
            "lmcache_ms": 0.5,
            "copy_ms": 0.25,
            "keys": 3,
            "bytes": 2000000,
        },
        {
            "elapsed_ms": 7.0,
            "queue_ms": 1.5,
            "data_system_ms": 4.0,
            "lmcache_ms": 1.5,
            "copy_ms": 0.75,
            "keys": 1,
            "bytes": 1000000,
        },
    ]

    assert summarize_tasks(records) == {
        "count": 2,
        "avg_ms": 6.0,
        "p50_ms": 5.0,
        "p90_ms": 7.0,
        "p95_ms": 7.0,
        "p99_ms": 7.0,
        "max_ms": 7.0,
        "total_mb": 3.0,
        "throughput_mb_s": 250.0,
        "avg_queue_ms": 1.0,
        "avg_data_system_ms": 4.0,
        "avg_lmcache_ms": 1.0,
        "avg_copy_ms": 0.5,
        "avg_copy_wait_ms": 0.0,
        "avg_copy_memmove_ms": 0.0,
    }


def test_parse_and_summarize_copy_wait_and_memmove():
    records = parse_lines(
        [
            "YuanrongL2Adapter load task 5 took 9.000 ms "
            "(queue 0.500 ms, data_system 2.000 ms, lmcache 6.500 ms, "
            "copy 4.000 ms, copy_wait 1.000 ms, copy_memmove 3.000 ms), "
            "keys=2, bytes=128",
            "YuanrongL2Adapter store task 6 took 8.000 ms "
            "(queue 0.500 ms, data_system 2.000 ms, lmcache 5.500 ms, "
            "copy 3.000 ms, copy_wait 2.000 ms, copy_memmove 1.000 ms), "
            "keys=1, bytes=64",
        ]
    )

    assert records["YuanrongL2Adapter/load"][0]["copy_ms"] == 4.0
    assert records["YuanrongL2Adapter/load"][0]["copy_wait_ms"] == 1.0
    assert records["YuanrongL2Adapter/load"][0]["copy_memmove_ms"] == 3.0
    assert records["YuanrongL2Adapter/store"][0]["copy_ms"] == 3.0
    assert records["YuanrongL2Adapter/store"][0]["copy_wait_ms"] == 2.0
    assert records["YuanrongL2Adapter/store"][0]["copy_memmove_ms"] == 1.0

    summary = summarize_tasks(records["YuanrongL2Adapter/load"])
    assert summary["avg_copy_ms"] == 4.0
    assert summary["avg_copy_wait_ms"] == 1.0
    assert summary["avg_copy_memmove_ms"] == 3.0


def test_empty_and_zero_duration_summary():
    assert all(value == 0 for value in summarize([]).values())
    assert all(value == 0 for value in summarize_tasks([]).values())
    summary = summarize([{"elapsed_ms": 0.0, "bytes": 1000000}])
    assert summary["count"] == 1
    assert summary["total_mb"] == 1.0
    assert summary["throughput_mb_s"] == 0.0


def test_main_prints_sdk_and_task_tables(tmp_path, capsys):
    log = tmp_path / "lmcache-server.log"
    log.write_text(
        "Yuanrong exists took 1.000 ms, keys=4\n"
        "YuanrongL2Adapter lookup task 0 took 2.000 ms "
        "(queue 0.500 ms, data_system 1.000 ms, lmcache 0.500 ms), keys=4\n"
    )

    assert main([str(log)]) == 0
    out = capsys.readouterr().out
    assert "Yuanrong SDK call timings:" in out
    assert "Yuanrong adapter task timings" in out
    assert "Yuanrong/exists" in out
    assert "YuanrongL2Adapter/lookup" in out


def test_main_json_output_and_missing_records(tmp_path, capsys):
    log = tmp_path / "log"
    log.write_text(
        "Yuanrong store_kvc took 2.000 ms, bytes=64\n"
        "YuanrongL2Adapter store task 0 took 3.000 ms "
        "(queue 0.500 ms, data_system 2.000 ms, lmcache 0.500 ms), "
        "keys=1, bytes=64\n"
    )

    assert main(["--json", str(log)]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["sdk"]["Yuanrong/store_kvc"]["count"] == 1
    assert output["tasks"]["YuanrongL2Adapter/store"]["avg_data_system_ms"] == 2.0

    empty = tmp_path / "empty.log"
    empty.write_text("no timings here\n")
    assert main([str(empty)]) == 1
    assert "No KVC timing records found." in capsys.readouterr().err


_MP_TIMING_LINES = [
    "INFO lmcache.integration.vllm.mp_lookup_state: LMCacheMP lookup took "
    "500.250 ms (hit_tokens=128, lookup_rpc 10.000 ms, "
    "status_rpc 20.500 ms in 3 calls), request_id=r1",
    "LMCacheMP retrieve RPC took 12.345 ms, request_id=r1",
    "LMCacheMP store RPC took 6.000 ms, request_id=r2",
    "LMCacheMP retrieve finished in 40.000 ms, request_id=r1",
    "Retrieved 512 tokens in 0.125 seconds (l1_read 25.000 ms, "
    "h2d 75.000 ms, other 25.000 ms), bytes=2000000",
    "Prefetch request completed (L1+L2): 4/5 retained keys (1 L1, 3 L2) "
    "in 12.5 ms (external_request_id=r1, prefetch_request_id=7)",
    "Stored 256 of 256 requested tokens in 0.100 seconds "
    "(l1_reserve 10.000 ms, d2h 60.000 ms, other 30.000 ms), bytes=1000000",
    "Prefetch request 7 stages took 12.500 ms (wait 1.000 ms, "
    "lookup 2.000 ms, plan 1.500 ms, load 7.000 ms, finish 1.000 ms), "
    "keys=4, l1_hit=1, l2_hit=3",
    "LMCacheServer H2D transfer took 50.000 ms (bytes=2000000, tokens=512), "
    "request_id=r1",
    "LMCacheServer D2H transfer took 60.000 ms (bytes=1000000, tokens=256), "
    "request_id=r2",
]


def test_parse_mp_connector_and_server_transfer_lines():
    records = parse_lines(_MP_TIMING_LINES)

    assert records == {
        "LMCacheMP/lookup": [
            {
                "elapsed_ms": 500.25,
                "hit_tokens": 128,
                "lookup_rpc_ms": 10.0,
                "status_rpc_ms": 20.5,
                "status_calls": 3,
            }
        ],
        "LMCacheMP/retrieve_rpc": [{"elapsed_ms": 12.345}],
        "LMCacheMP/store_rpc": [{"elapsed_ms": 6.0}],
        "LMCacheMP/retrieve": [{"elapsed_ms": 40.0}],
        "LMCacheServer/retrieve": [
            {
                "elapsed_ms": 125.0,
                "l1_read_ms": 25.0,
                "h2d_ms": 75.0,
                "other_ms": 25.0,
                "tokens": 512,
                "bytes": 2000000,
            }
        ],
        "LMCacheServer/prefetch": [
            {
                "elapsed_ms": 12.5,
                "keys": 4,
                "requested_keys": 5,
                "l1_keys": 1,
                "l2_keys": 3,
            }
        ],
        "LMCacheServer/prefetch_stages": [
            {
                "elapsed_ms": 12.5,
                "wait_ms": 1.0,
                "lookup_ms": 2.0,
                "plan_ms": 1.5,
                "load_ms": 7.0,
                "finish_ms": 1.0,
                "keys": 4,
                "l1_hit": 1,
                "l2_hit": 3,
            }
        ],
        "LMCacheServer/store": [
            {
                "elapsed_ms": 100.0,
                "l1_reserve_ms": 10.0,
                "d2h_ms": 60.0,
                "other_ms": 30.0,
                "tokens": 256,
                "requested_tokens": 256,
                "bytes": 1000000,
            }
        ],
        "LMCacheServer/h2d": [{"elapsed_ms": 50.0, "bytes": 2000000, "tokens": 512}],
        "LMCacheServer/d2h": [{"elapsed_ms": 60.0, "bytes": 1000000, "tokens": 256}],
    }


def test_summarize_parts_averages_breakdown_fields():
    records = [
        {
            "elapsed_ms": 10.0,
            "l1_read_ms": 2.0,
            "h2d_ms": 6.0,
            "other_ms": 2.0,
            "tokens": 512,
            "bytes": 1000000,
        },
        {
            "elapsed_ms": 30.0,
            "l1_read_ms": 6.0,
            "h2d_ms": 18.0,
            "other_ms": 6.0,
            "tokens": 256,
            "bytes": 3000000,
        },
    ]

    summary = summarize_parts(records, ("l1_read_ms", "h2d_ms", "other_ms", "tokens"))

    assert summary["avg_ms"] == 20.0
    assert summary["avg_l1_read_ms"] == 4.0
    assert summary["avg_h2d_ms"] == 12.0
    assert summary["avg_other_ms"] == 4.0
    assert summary["avg_tokens"] == 384.0
    assert summary["total_mb"] == 4.0
    assert summary["throughput_mb_s"] == 100.0


def test_main_prints_connector_and_server_transfer_tables(tmp_path, capsys):
    log = tmp_path / "all.log"
    log.write_text("\n".join(_MP_TIMING_LINES) + "\n")

    assert main([str(log)]) == 0
    out = capsys.readouterr().out
    assert "LMCache MP lookup timings" in out
    assert "LMCache MP engine RPC and retrieve wait timings" in out
    assert "LMCache server retrieve timings" in out
    assert "LMCache server store timings" in out
    assert "LMCache server prefetch timings" in out
    assert "LMCache server prefetch stage timings" in out
    assert "LMCacheMP/lookup" in out
    assert "LMCacheMP/retrieve_rpc" in out
    assert "LMCacheMP/store_rpc" in out
    assert "LMCacheMP/retrieve " in out
    assert "LMCacheServer/retrieve" in out
    assert "LMCacheServer/store" in out
    assert "LMCacheServer/prefetch" in out
    assert "LMCacheServer/prefetch_stages" in out
    assert "LMCache server H2D transfer timings" in out
    assert "LMCache server D2H transfer timings" in out
    assert "LMCacheServer/h2d" in out
    assert "LMCacheServer/d2h" in out


def test_main_json_includes_connector_and_server_sections(tmp_path, capsys):
    log = tmp_path / "all.log"
    log.write_text("\n".join(_MP_TIMING_LINES) + "\n")

    assert main(["--json", str(log)]) == 0
    output = json.loads(capsys.readouterr().out)
    lookup = output["lookup"]["LMCacheMP/lookup"]
    assert lookup["avg_lookup_rpc_ms"] == 10.0
    assert lookup["avg_status_rpc_ms"] == 20.5
    assert lookup["avg_status_calls"] == 3.0
    assert lookup["avg_hit_tokens"] == 128.0
    connector = output["connector"]
    assert connector["LMCacheMP/retrieve_rpc"]["avg_ms"] == 12.345
    assert connector["LMCacheMP/store_rpc"]["avg_ms"] == 6.0
    assert connector["LMCacheMP/retrieve"]["avg_ms"] == 40.0
    assert "overall" in connector
    retrieve = output["server_retrieve"]["LMCacheServer/retrieve"]
    assert retrieve["avg_l1_read_ms"] == 25.0
    assert retrieve["avg_h2d_ms"] == 75.0
    assert retrieve["avg_other_ms"] == 25.0
    assert retrieve["avg_tokens"] == 512.0
    store = output["server_store"]["LMCacheServer/store"]
    assert store["avg_l1_reserve_ms"] == 10.0
    assert store["avg_d2h_ms"] == 60.0
    assert store["avg_other_ms"] == 30.0
    assert store["avg_tokens"] == 256.0
    prefetch = output["server_prefetch"]["LMCacheServer/prefetch"]
    assert prefetch["avg_keys"] == 4.0
    assert prefetch["avg_l2_keys"] == 3.0
    stages = output["server_prefetch_stages"]["LMCacheServer/prefetch_stages"]
    assert stages["avg_wait_ms"] == 1.0
    assert stages["avg_lookup_ms"] == 2.0
    assert stages["avg_plan_ms"] == 1.5
    assert stages["avg_load_ms"] == 7.0
    assert stages["avg_finish_ms"] == 1.0
    assert stages["avg_l1_hit"] == 1.0
    assert stages["avg_l2_hit"] == 3.0
    h2d = output["server_h2d"]["LMCacheServer/h2d"]
    assert h2d["avg_ms"] == 50.0
    assert h2d["avg_tokens"] == 512.0
    assert h2d["throughput_mb_s"] == 40.0
    d2h = output["server_d2h"]["LMCacheServer/d2h"]
    assert d2h["avg_ms"] == 60.0
    assert d2h["avg_tokens"] == 256.0
