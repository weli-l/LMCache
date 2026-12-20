# SPDX-License-Identifier: Apache-2.0
"""Summarize yuanrong KV transfer timing lines from service logs.

The yuanrong L2 adapter logs the time of each yuanrong SDK call and of each
adapter task, split into queue, data-system and LMCache time, with copy wait
and memmove times for load and store tasks.  The
AscendStoreConnector backends of vLLM-Ascend log the same ``<Backend> <op>
took ...`` lines, so the same tool reads the logs of both stacks and its SDK
call groups can be compared directly.  The tool also reads the multiprocess
engine lookup, RPC and retrieve-wait lines plus the LMCache server retrieve,
store, H2D/D2H transfer, prefetch and prefetch stage lines, which split a
request into engine, RPC and server time.

Usage::

    python -m lmcache.tools.yuanrong_latency_stats /path/to/server.log
    tail -f /path/to/server.log | python -m lmcache.tools.yuanrong_latency_stats -
"""

# Standard
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
import argparse
import glob
import json
import math
import re
import sys

SDK_TIMING_PATTERN = re.compile(
    r"(?P<backend>Yuanrong(?:Backend)?|Mooncake(?:Backend)?|Memcache(?:Backend)?)\s+"
    r"(?P<op>load_kvc|store_kvc|exists)\s+took\s+"
    r"(?P<elapsed_ms>\d+(?:\.\d+)?)\s+ms"
    r"(?:,\s+bytes=(?P<bytes>\d+))?"
)

TASK_TIMING_PATTERN = re.compile(
    r"YuanrongL2Adapter\s+(?P<op>lookup|load|store)\s+task\s+\d+\s+took\s+"
    r"(?P<elapsed_ms>\d+(?:\.\d+)?)\s+ms\s+"
    r"\(queue\s+(?P<queue_ms>\d+(?:\.\d+)?)\s+ms,\s+"
    r"data_system\s+(?P<data_system_ms>\d+(?:\.\d+)?)\s+ms,\s+"
    r"lmcache\s+(?P<lmcache_ms>\d+(?:\.\d+)?)\s+ms"
    r"(?:,\s+copy\s+(?P<copy_ms>\d+(?:\.\d+)?)\s+ms)?"
    r"(?:,\s+copy_wait\s+(?P<copy_wait_ms>\d+(?:\.\d+)?)\s+ms)?"
    r"(?:,\s+copy_memmove\s+(?P<copy_memmove_ms>\d+(?:\.\d+)?)\s+ms)?\)"
    r",\s+"
    r"keys=(?P<keys>\d+)"
    r"(?:,\s+bytes=(?P<bytes>\d+))?"
)

LOOKUP_TIMING_PATTERN = re.compile(
    r"LMCacheMP\s+lookup\s+took\s+(?P<elapsed_ms>\d+(?:\.\d+)?)\s+ms\s+"
    r"\(hit_tokens=(?P<hit_tokens>\d+),\s+"
    r"lookup_rpc\s+(?P<lookup_rpc_ms>\d+(?:\.\d+)?)\s+ms,\s+"
    r"status_rpc\s+(?P<status_rpc_ms>\d+(?:\.\d+)?)\s+ms\s+in\s+"
    r"(?P<status_calls>\d+)\s+calls\)"
)

CONNECTOR_RPC_TIMING_PATTERN = re.compile(
    r"LMCacheMP\s+(?P<op>retrieve|store)\s+RPC\s+took\s+"
    r"(?P<elapsed_ms>\d+(?:\.\d+)?)\s+ms"
)

RETRIEVE_FINISHED_PATTERN = re.compile(
    r"LMCacheMP\s+retrieve\s+finished\s+in\s+"
    r"(?P<elapsed_ms>\d+(?:\.\d+)?)\s+ms"
)

RETRIEVE_TIMING_PATTERN = re.compile(
    r"Retrieved\s+(?P<tokens>\d+)\s+tokens\s+in\s+"
    r"(?P<elapsed_s>\d+(?:\.\d+)?)\s+seconds\s+"
    r"\(l1_read\s+(?P<l1_read_ms>\d+(?:\.\d+)?)\s+ms,\s+"
    r"h2d\s+(?P<h2d_ms>\d+(?:\.\d+)?)\s+ms,\s+"
    r"other\s+(?P<other_ms>\d+(?:\.\d+)?)\s+ms\),\s+"
    r"bytes=(?P<bytes>\d+)"
)

PREFETCH_TIMING_PATTERN = re.compile(
    r"Prefetch request completed \(L1\+L2\):\s+"
    r"(?P<keys>\d+)/(?P<requested_keys>\d+)\s+retained keys\s+"
    r"\((?P<l1_keys>\d+)\s+L1,\s+(?P<l2_keys>\d+)\s+L2\)\s+in\s+"
    r"(?P<elapsed_ms>\d+(?:\.\d+)?)\s+ms"
)

PREFETCH_STAGE_TIMING_PATTERN = re.compile(
    r"Prefetch request\s+\d+\s+stages\s+took\s+"
    r"(?P<elapsed_ms>\d+(?:\.\d+)?)\s+ms\s+"
    r"\(wait\s+(?P<wait_ms>\d+(?:\.\d+)?)\s+ms,\s+"
    r"lookup\s+(?P<lookup_ms>\d+(?:\.\d+)?)\s+ms,\s+"
    r"plan\s+(?P<plan_ms>\d+(?:\.\d+)?)\s+ms,\s+"
    r"load\s+(?P<load_ms>\d+(?:\.\d+)?)\s+ms,\s+"
    r"finish\s+(?P<finish_ms>\d+(?:\.\d+)?)\s+ms\),\s+"
    r"keys=(?P<keys>\d+),\s+l1_hit=(?P<l1_hit>\d+),\s+"
    r"l2_hit=(?P<l2_hit>\d+)"
)

STORE_TIMING_PATTERN = re.compile(
    r"Stored\s+(?P<tokens>\d+)\s+of\s+(?P<requested_tokens>\d+)\s+"
    r"requested tokens\s+in\s+(?P<elapsed_s>\d+(?:\.\d+)?)\s+seconds\s+"
    r"\(l1_reserve\s+(?P<l1_reserve_ms>\d+(?:\.\d+)?)\s+ms,\s+"
    r"d2h\s+(?P<d2h_ms>\d+(?:\.\d+)?)\s+ms,\s+"
    r"other\s+(?P<other_ms>\d+(?:\.\d+)?)\s+ms\),\s+"
    r"bytes=(?P<bytes>\d+)"
)

TRANSFER_TIMING_PATTERN = re.compile(
    r"LMCacheServer\s+(?P<direction>H2D|D2H)\s+transfer\s+took\s+"
    r"(?P<elapsed_ms>\d+(?:\.\d+)?)\s+ms\s+"
    r"\(bytes=(?P<bytes>\d+),\s+tokens=(?P<tokens>\d+)\),\s+"
    r"request_id=\S+"
)

BYTES_PER_MB = 1000 * 1000
TASK_GROUP_PREFIX = "YuanrongL2Adapter/"
LOOKUP_GROUP = "LMCacheMP/lookup"
CONNECTOR_GROUPS = (
    "LMCacheMP/retrieve_rpc",
    "LMCacheMP/store_rpc",
    "LMCacheMP/retrieve",
)
SERVER_RETRIEVE_GROUP = "LMCacheServer/retrieve"
SERVER_STORE_GROUP = "LMCacheServer/store"
SERVER_PREFETCH_GROUP = "LMCacheServer/prefetch"
SERVER_PREFETCH_STAGES_GROUP = "LMCacheServer/prefetch_stages"
SERVER_H2D_GROUP = "LMCacheServer/h2d"
SERVER_D2H_GROUP = "LMCacheServer/d2h"
SERVER_TRANSFER_GROUPS = {
    "H2D": SERVER_H2D_GROUP,
    "D2H": SERVER_D2H_GROUP,
}
_SDK_COLUMNS = (
    "count",
    "avg_ms",
    "p50_ms",
    "p90_ms",
    "p95_ms",
    "p99_ms",
    "max_ms",
    "total_mb",
    "throughput_mb_s",
)
_TASK_COLUMNS = (
    "count",
    "avg_ms",
    "p50_ms",
    "p90_ms",
    "p95_ms",
    "p99_ms",
    "max_ms",
    "avg_queue_ms",
    "avg_data_system_ms",
    "avg_lmcache_ms",
    "avg_copy_ms",
    "avg_copy_wait_ms",
    "avg_copy_memmove_ms",
    "total_mb",
    "throughput_mb_s",
)
_LOOKUP_COLUMNS = (
    "count",
    "avg_ms",
    "p50_ms",
    "p90_ms",
    "p95_ms",
    "p99_ms",
    "max_ms",
    "avg_hit_tokens",
    "avg_lookup_rpc_ms",
    "avg_status_rpc_ms",
    "avg_status_calls",
)
_RETRIEVE_COLUMNS = (
    "count",
    "avg_ms",
    "p50_ms",
    "p90_ms",
    "p95_ms",
    "p99_ms",
    "max_ms",
    "avg_l1_read_ms",
    "avg_h2d_ms",
    "avg_other_ms",
    "avg_tokens",
    "total_mb",
    "throughput_mb_s",
)
_PREFETCH_COLUMNS = (
    "count",
    "avg_ms",
    "p50_ms",
    "p90_ms",
    "p95_ms",
    "p99_ms",
    "max_ms",
    "avg_keys",
    "avg_requested_keys",
    "avg_l1_keys",
    "avg_l2_keys",
)
_PREFETCH_STAGE_COLUMNS = (
    "count",
    "avg_ms",
    "p50_ms",
    "p90_ms",
    "p95_ms",
    "p99_ms",
    "max_ms",
    "avg_wait_ms",
    "avg_lookup_ms",
    "avg_plan_ms",
    "avg_load_ms",
    "avg_finish_ms",
    "avg_keys",
    "avg_l1_hit",
    "avg_l2_hit",
)
_STORE_COLUMNS = (
    "count",
    "avg_ms",
    "p50_ms",
    "p90_ms",
    "p95_ms",
    "p99_ms",
    "max_ms",
    "avg_l1_reserve_ms",
    "avg_d2h_ms",
    "avg_other_ms",
    "avg_tokens",
    "avg_requested_tokens",
    "total_mb",
    "throughput_mb_s",
)
_TRANSFER_COLUMNS = (
    "count",
    "avg_ms",
    "p50_ms",
    "p90_ms",
    "p95_ms",
    "p99_ms",
    "max_ms",
    "avg_tokens",
    "total_mb",
    "throughput_mb_s",
)


def normalize_backend_name(name: str) -> str:
    """Drop the ``Backend`` suffix that the vLLM-Ascend backends log."""
    return name.removesuffix("Backend")


def group_key(name: str, op: str) -> str:
    """Return the summary key of one timed operation."""
    return f"{name}/{op}"


def iter_input_paths(patterns: list[str], recursive: bool) -> Iterable[Path]:
    """Yield the existing files named by paths, directories or globs."""
    for pattern in patterns:
        path = Path(pattern)
        if path.exists():
            if path.is_dir():
                glob_pattern = "**/*" if recursive else "*"
                yield from (p for p in path.glob(glob_pattern) if p.is_file())
            else:
                yield path
            continue

        matched_paths = [Path(p) for p in glob.glob(pattern) if Path(p).is_file()]
        if not matched_paths:
            raise FileNotFoundError(f"No files matched: {pattern}")
        yield from matched_paths


def parse_lines(lines: Iterable[str]) -> dict[str, list[dict[str, int | float]]]:
    """Parse the timing lines of an iterable of log lines.

    Args:
        lines: Log lines, with or without the log prefix.

    Returns:
        Records keyed by ``<name>/<op>``: SDK calls as ``Yuanrong/exists``,
        ``Yuanrong/load_kvc`` and ``Yuanrong/store_kvc`` (also for the
        Mooncake and Memcache backends), adapter tasks as
        ``YuanrongL2Adapter/lookup``, ``/load`` and ``/store``, engine
        timings as ``LMCacheMP/lookup``, ``/retrieve_rpc``, ``/store_rpc``
        and ``/retrieve``, and server timings as ``LMCacheServer/retrieve``,
        ``/store``, ``/h2d``, ``/d2h``, ``/prefetch`` and
        ``/prefetch_stages``.
    """
    records: dict[str, list[dict[str, int | float]]] = defaultdict(list)
    for line in lines:
        lookup_match = LOOKUP_TIMING_PATTERN.search(line)
        if lookup_match is not None:
            records[LOOKUP_GROUP].append(
                {
                    "elapsed_ms": float(lookup_match.group("elapsed_ms")),
                    "hit_tokens": int(lookup_match.group("hit_tokens")),
                    "lookup_rpc_ms": float(lookup_match.group("lookup_rpc_ms")),
                    "status_rpc_ms": float(lookup_match.group("status_rpc_ms")),
                    "status_calls": int(lookup_match.group("status_calls")),
                }
            )
            continue

        connector_match = CONNECTOR_RPC_TIMING_PATTERN.search(line)
        if connector_match is not None:
            records[
                group_key("LMCacheMP", f"{connector_match.group('op')}_rpc")
            ].append({"elapsed_ms": float(connector_match.group("elapsed_ms"))})
            continue

        retrieve_finished_match = RETRIEVE_FINISHED_PATTERN.search(line)
        if retrieve_finished_match is not None:
            records[group_key("LMCacheMP", "retrieve")].append(
                {"elapsed_ms": float(retrieve_finished_match.group("elapsed_ms"))}
            )
            continue

        retrieve_match = RETRIEVE_TIMING_PATTERN.search(line)
        if retrieve_match is not None:
            records[SERVER_RETRIEVE_GROUP].append(
                {
                    "elapsed_ms": float(retrieve_match.group("elapsed_s")) * 1000,
                    "l1_read_ms": float(retrieve_match.group("l1_read_ms")),
                    "h2d_ms": float(retrieve_match.group("h2d_ms")),
                    "other_ms": float(retrieve_match.group("other_ms")),
                    "tokens": int(retrieve_match.group("tokens")),
                    "bytes": int(retrieve_match.group("bytes")),
                }
            )
            continue

        store_match = STORE_TIMING_PATTERN.search(line)
        if store_match is not None:
            records[SERVER_STORE_GROUP].append(
                {
                    "elapsed_ms": float(store_match.group("elapsed_s")) * 1000,
                    "l1_reserve_ms": float(store_match.group("l1_reserve_ms")),
                    "d2h_ms": float(store_match.group("d2h_ms")),
                    "other_ms": float(store_match.group("other_ms")),
                    "tokens": int(store_match.group("tokens")),
                    "requested_tokens": int(store_match.group("requested_tokens")),
                    "bytes": int(store_match.group("bytes")),
                }
            )
            continue

        prefetch_match = PREFETCH_TIMING_PATTERN.search(line)
        if prefetch_match is not None:
            records[SERVER_PREFETCH_GROUP].append(
                {
                    "elapsed_ms": float(prefetch_match.group("elapsed_ms")),
                    "keys": int(prefetch_match.group("keys")),
                    "requested_keys": int(prefetch_match.group("requested_keys")),
                    "l1_keys": int(prefetch_match.group("l1_keys")),
                    "l2_keys": int(prefetch_match.group("l2_keys")),
                }
            )
            continue

        prefetch_stage_match = PREFETCH_STAGE_TIMING_PATTERN.search(line)
        if prefetch_stage_match is not None:
            records[SERVER_PREFETCH_STAGES_GROUP].append(
                {
                    "elapsed_ms": float(prefetch_stage_match.group("elapsed_ms")),
                    "wait_ms": float(prefetch_stage_match.group("wait_ms")),
                    "lookup_ms": float(prefetch_stage_match.group("lookup_ms")),
                    "plan_ms": float(prefetch_stage_match.group("plan_ms")),
                    "load_ms": float(prefetch_stage_match.group("load_ms")),
                    "finish_ms": float(prefetch_stage_match.group("finish_ms")),
                    "keys": int(prefetch_stage_match.group("keys")),
                    "l1_hit": int(prefetch_stage_match.group("l1_hit")),
                    "l2_hit": int(prefetch_stage_match.group("l2_hit")),
                }
            )
            continue

        transfer_match = TRANSFER_TIMING_PATTERN.search(line)
        if transfer_match is not None:
            records[SERVER_TRANSFER_GROUPS[transfer_match.group("direction")]].append(
                {
                    "elapsed_ms": float(transfer_match.group("elapsed_ms")),
                    "bytes": int(transfer_match.group("bytes")),
                    "tokens": int(transfer_match.group("tokens")),
                }
            )
            continue

        task_match = TASK_TIMING_PATTERN.search(line)
        if task_match is not None:
            record: dict[str, int | float] = {
                "elapsed_ms": float(task_match.group("elapsed_ms")),
                "queue_ms": float(task_match.group("queue_ms")),
                "data_system_ms": float(task_match.group("data_system_ms")),
                "lmcache_ms": float(task_match.group("lmcache_ms")),
                "keys": int(task_match.group("keys")),
            }
            if task_match.group("copy_ms") is not None:
                record["copy_ms"] = float(task_match.group("copy_ms"))
            if task_match.group("copy_wait_ms") is not None:
                record["copy_wait_ms"] = float(task_match.group("copy_wait_ms"))
            if task_match.group("copy_memmove_ms") is not None:
                record["copy_memmove_ms"] = float(task_match.group("copy_memmove_ms"))
            if task_match.group("bytes") is not None:
                record["bytes"] = int(task_match.group("bytes"))
            records[group_key("YuanrongL2Adapter", task_match.group("op"))].append(
                record
            )
            continue

        sdk_match = SDK_TIMING_PATTERN.search(line)
        if sdk_match is None:
            continue
        backend = normalize_backend_name(sdk_match.group("backend"))
        key = group_key(backend, sdk_match.group("op"))
        sdk_record: dict[str, int | float] = {
            "elapsed_ms": float(sdk_match.group("elapsed_ms"))
        }
        if sdk_match.group("bytes") is not None:
            sdk_record["bytes"] = int(sdk_match.group("bytes"))
        records[key].append(sdk_record)
    return dict(records)


def percentile(values: list[float], percent: float) -> float:
    """Return the nearest-rank percentile of ``values``."""
    if not values:
        return 0.0
    sorted_values = sorted(values)
    rank = math.ceil(percent / 100 * len(sorted_values))
    index = min(max(rank - 1, 0), len(sorted_values) - 1)
    return sorted_values[index]


def summarize(records: list[dict[str, int | float]]) -> dict[str, int | float]:
    """Summary statistics of a group of timing records."""
    elapsed_values = [float(record["elapsed_ms"]) for record in records]
    total_elapsed = sum(elapsed_values)
    total_bytes = sum(int(record.get("bytes", 0)) for record in records)
    count = len(elapsed_values)
    throughput_mb_s = 0.0
    if total_elapsed > 0:
        throughput_mb_s = total_bytes / BYTES_PER_MB / (total_elapsed / 1000)
    return {
        "count": count,
        "avg_ms": total_elapsed / count if count else 0.0,
        "p50_ms": percentile(elapsed_values, 50),
        "p90_ms": percentile(elapsed_values, 90),
        "p95_ms": percentile(elapsed_values, 95),
        "p99_ms": percentile(elapsed_values, 99),
        "max_ms": max(elapsed_values) if elapsed_values else 0.0,
        "total_mb": total_bytes / BYTES_PER_MB,
        "throughput_mb_s": throughput_mb_s,
    }


def summarize_parts(
    records: list[dict[str, int | float]],
    fields: Sequence[str],
) -> dict[str, int | float]:
    """Summarize records, adding the average of each listed field."""
    summary = summarize(records)
    count = len(records)
    for name in fields:
        total = sum(float(record.get(name, 0.0)) for record in records)
        summary[f"avg_{name}"] = total / count if count else 0.0
    return summary


def summarize_tasks(
    records: list[dict[str, int | float]],
) -> dict[str, int | float]:
    """Summarize adapter task records, adding the average of each time part."""
    return summarize_parts(
        records,
        (
            "queue_ms",
            "data_system_ms",
            "lmcache_ms",
            "copy_ms",
            "copy_wait_ms",
            "copy_memmove_ms",
        ),
    )


def merge_records(
    records_by_group: dict[str, list[dict[str, int | float]]],
) -> list[dict[str, int | float]]:
    """Concatenate the records of several groups."""
    merged: list[dict[str, int | float]] = []
    for records in records_by_group.values():
        merged.extend(records)
    return merged


def format_table(
    summaries: dict[str, dict[str, int | float]],
    label: str,
    columns: Sequence[str],
) -> str:
    """Format the summaries as a plain-text table with a leading label column."""
    headers = [label, *columns]
    rows = []
    for group, summary in summaries.items():
        cells = [group]
        for column in columns:
            value = summary[column]
            cells.append(str(value) if column == "count" else f"{float(value):.3f}")
        rows.append(cells)
    widths = [len(header) for header in headers]
    for row in rows:
        widths = [
            max(width, len(cell)) for width, cell in zip(widths, row, strict=True)
        ]
    lines = [
        "  ".join(
            header.ljust(width) for header, width in zip(headers, widths, strict=True)
        )
    ]
    lines.append("  ".join("-" * width for width in widths))
    lines.extend(
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True))
        for row in rows
    )
    return "\n".join(lines)


def read_file_lines(path: Path) -> Iterable[str]:
    """Yield the lines of a text file, ignoring decoding errors."""
    with path.open("r", encoding="utf-8", errors="ignore") as file:
        yield from file


def collect_records(
    args: argparse.Namespace,
) -> dict[str, list[dict[str, int | float]]]:
    """Read the timing records of the paths or of stdin."""
    records_by_group: dict[str, list[dict[str, int | float]]] = defaultdict(list)
    if not args.paths or args.paths == ["-"]:
        parsed = parse_lines(sys.stdin)
        for group, records in parsed.items():
            records_by_group[group].extend(records)
        return dict(records_by_group)

    for path in iter_input_paths(args.paths, args.recursive):
        parsed = parse_lines(read_file_lines(path))
        for group, records in parsed.items():
            records_by_group[group].extend(records)
    return dict(records_by_group)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line tool and return its exit code."""
    parser = argparse.ArgumentParser(
        description=(
            "Summarize Yuanrong SDK call, YuanrongL2Adapter task, "
            "AscendStoreConnector backend, multiprocess engine lookup/RPC/"
            "retrieve-wait and LMCache server retrieve/H2D/D2H/prefetch "
            "latency from service logs."
        )
    )
    parser.add_argument(
        "paths",
        nargs="*",
        help="Log files, directories, globs, or '-' for stdin.",
    )
    parser.add_argument(
        "--recursive", action="store_true", help="Recursively scan directories."
    )
    parser.add_argument(
        "--json", action="store_true", help="Print JSON instead of tables."
    )
    args = parser.parse_args(argv)

    records_by_group = collect_records(args)
    if not records_by_group:
        print("No KVC timing records found.", file=sys.stderr)
        return 1

    lookup_records = {
        group: records
        for group, records in sorted(records_by_group.items())
        if group == LOOKUP_GROUP
    }
    connector_records = {
        group: records
        for group, records in sorted(records_by_group.items())
        if group in CONNECTOR_GROUPS
    }
    server_retrieve_records = {
        group: records
        for group, records in sorted(records_by_group.items())
        if group == SERVER_RETRIEVE_GROUP
    }
    server_store_records = {
        group: records
        for group, records in sorted(records_by_group.items())
        if group == SERVER_STORE_GROUP
    }
    server_prefetch_records = {
        group: records
        for group, records in sorted(records_by_group.items())
        if group == SERVER_PREFETCH_GROUP
    }
    server_prefetch_stage_records = {
        group: records
        for group, records in sorted(records_by_group.items())
        if group == SERVER_PREFETCH_STAGES_GROUP
    }
    server_h2d_records = {
        group: records
        for group, records in sorted(records_by_group.items())
        if group == SERVER_H2D_GROUP
    }
    server_d2h_records = {
        group: records
        for group, records in sorted(records_by_group.items())
        if group == SERVER_D2H_GROUP
    }
    other_groups = (
        set(records_by_group)
        - {
            LOOKUP_GROUP,
            SERVER_RETRIEVE_GROUP,
            SERVER_STORE_GROUP,
            SERVER_PREFETCH_GROUP,
            SERVER_PREFETCH_STAGES_GROUP,
            SERVER_H2D_GROUP,
            SERVER_D2H_GROUP,
        }
        - set(CONNECTOR_GROUPS)
    )
    sdk_records = {
        group: records
        for group, records in sorted(records_by_group.items())
        if group in other_groups and not group.startswith(TASK_GROUP_PREFIX)
    }
    task_records = {
        group: records
        for group, records in sorted(records_by_group.items())
        if group in other_groups and group.startswith(TASK_GROUP_PREFIX)
    }

    sdk_summaries: dict[str, dict[str, int | float]] = {
        group: summarize(records) for group, records in sdk_records.items()
    }
    if sdk_records:
        sdk_summaries["overall"] = summarize(merge_records(sdk_records))
    task_summaries: dict[str, dict[str, int | float]] = {
        group: summarize_tasks(records) for group, records in task_records.items()
    }
    if task_records:
        task_summaries["overall"] = summarize_tasks(merge_records(task_records))
    lookup_fields = (
        "hit_tokens",
        "lookup_rpc_ms",
        "status_rpc_ms",
        "status_calls",
    )
    lookup_summaries: dict[str, dict[str, int | float]] = {
        group: summarize_parts(records, lookup_fields)
        for group, records in lookup_records.items()
    }
    if lookup_records:
        lookup_summaries["overall"] = summarize_parts(
            merge_records(lookup_records), lookup_fields
        )
    connector_summaries: dict[str, dict[str, int | float]] = {
        group: summarize(records) for group, records in connector_records.items()
    }
    if connector_records:
        connector_summaries["overall"] = summarize(merge_records(connector_records))
    server_retrieve_fields = ("l1_read_ms", "h2d_ms", "other_ms", "tokens")
    server_retrieve_summaries: dict[str, dict[str, int | float]] = {
        group: summarize_parts(records, server_retrieve_fields)
        for group, records in server_retrieve_records.items()
    }
    if server_retrieve_records:
        server_retrieve_summaries["overall"] = summarize_parts(
            merge_records(server_retrieve_records), server_retrieve_fields
        )
    server_store_fields = (
        "l1_reserve_ms",
        "d2h_ms",
        "other_ms",
        "tokens",
        "requested_tokens",
    )
    server_store_summaries: dict[str, dict[str, int | float]] = {
        group: summarize_parts(records, server_store_fields)
        for group, records in server_store_records.items()
    }
    if server_store_records:
        server_store_summaries["overall"] = summarize_parts(
            merge_records(server_store_records), server_store_fields
        )
    server_prefetch_fields = (
        "keys",
        "requested_keys",
        "l1_keys",
        "l2_keys",
    )
    server_prefetch_summaries: dict[str, dict[str, int | float]] = {
        group: summarize_parts(records, server_prefetch_fields)
        for group, records in server_prefetch_records.items()
    }
    if server_prefetch_records:
        server_prefetch_summaries["overall"] = summarize_parts(
            merge_records(server_prefetch_records), server_prefetch_fields
        )
    server_prefetch_stage_fields = (
        "wait_ms",
        "lookup_ms",
        "plan_ms",
        "load_ms",
        "finish_ms",
        "keys",
        "l1_hit",
        "l2_hit",
    )
    server_prefetch_stage_summaries: dict[str, dict[str, int | float]] = {
        group: summarize_parts(records, server_prefetch_stage_fields)
        for group, records in server_prefetch_stage_records.items()
    }
    if server_prefetch_stage_records:
        server_prefetch_stage_summaries["overall"] = summarize_parts(
            merge_records(server_prefetch_stage_records),
            server_prefetch_stage_fields,
        )
    server_transfer_fields = ("tokens",)
    server_h2d_summaries: dict[str, dict[str, int | float]] = {
        group: summarize_parts(records, server_transfer_fields)
        for group, records in server_h2d_records.items()
    }
    if server_h2d_records:
        server_h2d_summaries["overall"] = summarize_parts(
            merge_records(server_h2d_records), server_transfer_fields
        )
    server_d2h_summaries: dict[str, dict[str, int | float]] = {
        group: summarize_parts(records, server_transfer_fields)
        for group, records in server_d2h_records.items()
    }
    if server_d2h_records:
        server_d2h_summaries["overall"] = summarize_parts(
            merge_records(server_d2h_records), server_transfer_fields
        )

    if args.json:
        print(
            json.dumps(
                {
                    "sdk": sdk_summaries,
                    "tasks": task_summaries,
                    "lookup": lookup_summaries,
                    "connector": connector_summaries,
                    "server_retrieve": server_retrieve_summaries,
                    "server_store": server_store_summaries,
                    "server_prefetch": server_prefetch_summaries,
                    "server_prefetch_stages": server_prefetch_stage_summaries,
                    "server_h2d": server_h2d_summaries,
                    "server_d2h": server_d2h_summaries,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    sections: list[str] = []
    if sdk_summaries:
        sections.append(
            "Yuanrong SDK call timings:\n"
            + format_table(sdk_summaries, "backend/op", _SDK_COLUMNS)
        )
    if task_summaries:
        sections.append(
            "Yuanrong adapter task timings "
            "(queue + data_system + lmcache = total):\n"
            + format_table(task_summaries, "adapter/op", _TASK_COLUMNS)
        )
    if lookup_summaries:
        sections.append(
            "LMCache MP lookup timings:\n"
            + format_table(lookup_summaries, "name", _LOOKUP_COLUMNS)
        )
    if connector_summaries:
        sections.append(
            "LMCache MP engine RPC and retrieve wait timings:\n"
            + format_table(connector_summaries, "name", _SDK_COLUMNS)
        )
    if server_retrieve_summaries:
        sections.append(
            "LMCache server retrieve timings:\n"
            + format_table(server_retrieve_summaries, "name", _RETRIEVE_COLUMNS)
        )
    if server_store_summaries:
        sections.append(
            "LMCache server store timings:\n"
            + format_table(server_store_summaries, "name", _STORE_COLUMNS)
        )
    if server_prefetch_summaries:
        sections.append(
            "LMCache server prefetch timings:\n"
            + format_table(server_prefetch_summaries, "name", _PREFETCH_COLUMNS)
        )
    if server_prefetch_stage_summaries:
        sections.append(
            "LMCache server prefetch stage timings:\n"
            + format_table(
                server_prefetch_stage_summaries,
                "name",
                _PREFETCH_STAGE_COLUMNS,
            )
        )
    if server_h2d_summaries:
        sections.append(
            "LMCache server H2D transfer timings:\n"
            + format_table(server_h2d_summaries, "name", _TRANSFER_COLUMNS)
        )
    if server_d2h_summaries:
        sections.append(
            "LMCache server D2H transfer timings:\n"
            + format_table(server_d2h_summaries, "name", _TRANSFER_COLUMNS)
        )
    print("\n\n".join(sections))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
