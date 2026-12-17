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
    summarize_tasks,
)

_TASK_LOAD_RECORD = {
    "elapsed_ms": 5.0,
    "queue_ms": 0.5,
    "data_system_ms": 4.0,
    "lmcache_ms": 0.5,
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
            "(queue 0.500 ms, data_system 4.000 ms, lmcache 0.500 ms), "
            "keys=3, bytes=192",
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
            "(queue 1.000 ms, data_system 4.000 ms, lmcache 1.000 ms), "
            "keys=2, bytes=128",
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
            "keys": 3,
            "bytes": 2000000,
        },
        {
            "elapsed_ms": 7.0,
            "queue_ms": 1.5,
            "data_system_ms": 4.0,
            "lmcache_ms": 1.5,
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
    }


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
