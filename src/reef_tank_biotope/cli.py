"""Command-line entry point for demo, benchmark, fault replay, and HTTP server."""

from __future__ import annotations

import argparse
import json
import math
import time
import tracemalloc
from pathlib import Path
from typing import Any, Sequence

from reef_tank_biotope.http_api import create_http_server
from reef_tank_biotope.pipeline import ReefBiotopePipeline
from reef_tank_biotope.reef_parity_probe import (
    ReefParityProbe,
    generate_synthetic_colonies,
)
from reef_tank_biotope.tank_spec_ingest import candidate_from_mapping


def _load_sample_dataset(sample_name: str = "atoll_lagoon_guild.json") -> tuple[str, int, list[dict[str, Any]]]:
    """Load a bundled sample_data JSON file or fall back to deterministic synthetic data."""
    root = Path(__file__).resolve().parents[2]
    sample_path = root / "sample_data" / sample_name
    if sample_path.is_file():
        data = json.loads(sample_path.read_text(encoding="utf-8"))
        return str(data["tank_id"]), int(data["cutoff_day"]), list(data["candidates"])
    synthetic = generate_synthetic_colonies(count=16, seed=9823, cutoff_day=45)
    rows = [
        {
            "colony_id": c.colony_id,
            "guild_id": c.guild_id,
            "gallery_zone": c.gallery_zone,
            "acclimation_day": c.acclimation_day,
            "par_umol": c.par_umol,
            "alkalinity_dkh": c.alkalinity_dkh,
            "salinity_psu": c.salinity_psu,
            "flow_cms": c.flow_cms,
            "thermal_stress": c.thermal_stress,
            "allelopathy_score": c.allelopathy_score,
            "biotope_affinity": c.biotope_affinity,
            "rank_features": list(c.rank_features),
            "is_quarantined": c.is_quarantined,
            "is_padding": c.is_padding,
            "specimen_weight": c.specimen_weight,
        }
        for c in synthetic
    ]
    return "atoll-lagoon-01", 45, rows


def run_demo_command() -> dict[str, Any]:
    """Execute end-to-end sample ingestion, alignment commit, and 6-topology parity diagnostics."""
    tank_id, cutoff_day, raw_rows = _load_sample_dataset("atoll_lagoon_guild.json")
    wall_tank, wall_cutoff, wall_rows = _load_sample_dataset("fore_reef_wall_guild.json")

    pipeline = ReefBiotopePipeline(db_path=":memory:")
    try:
        lagoon_commit = pipeline.commit_batch(
            tank_id=tank_id,
            idempotency_key="demo-lagoon-v1",
            expected_revision=0,
            cutoff_day=cutoff_day,
            raw_candidates=raw_rows,
            microbatch_size=3,
        )
        wall_commit = pipeline.commit_batch(
            tank_id=wall_tank,
            idempotency_key="demo-wall-v1",
            expected_revision=0,
            cutoff_day=wall_cutoff,
            raw_candidates=wall_rows,
            microbatch_size=2,
        )
        probe = ReefParityProbe()
        cands = [candidate_from_mapping(r) for r in raw_rows]
        parity = probe.verify_parity(tank_id=tank_id, cutoff_day=cutoff_day, candidates=cands)
        return {
            "mode": "demo",
            "lagoon_commit": lagoon_commit,
            "fore_reef_wall_commit": wall_commit,
            "parity_summary": {
                "passed": parity.passed,
                "all_digests_exact_match": parity.all_digests_exact_match,
                "max_weight_drift": parity.max_weight_drift,
                "scenario_count": len(parity.scenarios),
            },
        }
    finally:
        pipeline.close()


def run_bench_command(items: int, batches: int) -> dict[str, Any]:
    """Benchmark sharded alignment throughput, p95 latency, and tracemalloc peak memory."""
    if items <= 0 or batches <= 0:
        raise ValueError("items and batches must be positive integers")

    per_batch = max(1, math.ceil(items / batches))
    pipeline = ReefBiotopePipeline(db_path=":memory:")
    latencies_ms: list[float] = []
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    else:
        tracemalloc.reset_peak()

    total_processed = 0
    t_start = time.perf_counter()
    try:
        for b_idx in range(batches):
            remaining = items - total_processed
            if remaining <= 0:
                break
            chunk_n = min(per_batch, remaining)
            colonies = generate_synthetic_colonies(count=chunk_n, seed=500 + b_idx, cutoff_day=60)
            b_start = time.perf_counter()
            pipeline.commit_batch(
                tank_id="bench-reef-01",
                idempotency_key=f"bench-k-{b_idx:04d}",
                expected_revision=b_idx,
                cutoff_day=60,
                raw_candidates=colonies,
                microbatch_size=max(1, chunk_n // 3),
            )
            latencies_ms.append((time.perf_counter() - b_start) * 1000.0)
            total_processed += chunk_n
    finally:
        elapsed_s = max(time.perf_counter() - t_start, 1e-9)
        _curr_b, peak_b = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()
        pipeline.close()

    sorted_lat = sorted(latencies_ms)
    p95_idx = min(len(sorted_lat) - 1, max(0, math.ceil(0.95 * len(sorted_lat)) - 1))
    time_budget_s = 3.0
    memory_budget_kb = 64 * 1024
    within_time = elapsed_s <= time_budget_s
    within_memory = peak_b / 1024.0 <= memory_budget_kb
    return {
        "mode": "bench",
        "items_processed": total_processed,
        "batches_executed": len(latencies_ms),
        "elapsed_ms": round(elapsed_s * 1000.0, 3),
        "throughput_items_per_sec": round(total_processed / elapsed_s, 2),
        "p95_ms": round(sorted_lat[p95_idx], 3) if sorted_lat else 0.0,
        "peak_memory_kb": round(peak_b / 1024.0, 2),
        "time_budget_s": time_budget_s,
        "memory_budget_kb": memory_budget_kb,
        "within_time_budget": within_time,
        "within_memory_budget": within_memory,
        "budget_passed": bool(within_time and within_memory),
    }


def run_fault_replay_command() -> dict[str, Any]:
    """Run multi-topology parity plus stale-version, rollback-fence, and retraction fault replay."""
    pipeline = ReefBiotopePipeline(db_path=":memory:")
    try:
        report = pipeline.run_fault_replay(cutoff_day=60)
        return {"mode": "fault-replay", **report}
    finally:
        pipeline.close()


def run_load_check_command(
    items: int = 1000,
    seed: int = 2026,
    max_seconds: float = 3.0,
    max_memory_mb: float = 64.0,
) -> dict[str, Any]:
    """Run the 1000-record exhibit budget probe plus isolation/re-report checks."""
    if items <= 0 or max_seconds <= 0 or max_memory_mb <= 0:
        raise ValueError("items, max_seconds and max_memory_mb must be positive")
    probe = ReefParityProbe()
    load = probe.probe_exhibit_load(
        item_count=items,
        seed=seed,
        time_budget_s=max_seconds,
        memory_budget_bytes=int(max_memory_mb * 1024 * 1024),
    )

    from reef_tank_biotope.tank_spec_ingest import ColonyCandidate

    def _colony(cid: str, day: int, thermal: float) -> ColonyCandidate:
        return ColonyCandidate(
            colony_id=cid, guild_id="sps_acropora", gallery_zone="north_shelf",
            acclimation_day=day, par_umol=340.0, alkalinity_dkh=8.4, salinity_psu=35.1,
            flow_cms=24.0, thermal_stress=thermal, allelopathy_score=0.12,
            biotope_affinity=0.9, rank_features=(0.8, 0.5, 0.6, 0.4),
        )

    narrative = ReefBiotopePipeline(db_path=":memory:")
    second: dict[str, Any] = {}
    resolved = None
    try:
        first = narrative.commit_batch(
            "load-check-tank", "lc-r1", 0, 60,
            [_colony("same-individual", 10, 0.2), _colony("peer-a", 12, 0.21), _colony("peer-b", 14, 0.19)],
            microbatch_size=2,
        )
        second = narrative.commit_batch(
            "load-check-tank", "lc-r2", int(first["revision_id"]), 60,
            [_colony("same-individual", 45, 0.24)],
            microbatch_size=2,
        )
        resolved = narrative._reducer.finalize_digest(
            "load-check-tank", narrative._guild_accs["load-check-tank"]
        )
        rereport_replace_ok = (
            resolved.total_active_colonies == 3
            and second.get("replaced_colony_ids") == ["same-individual"]
        )
    finally:
        narrative.close()

    budget_passed = bool(load.passed)
    narrative_passed = bool(load.isolated_colony_ids and rereport_replace_ok)
    return {
        "mode": "load-check",
        "items": items,
        "budget": {
            "max_seconds": max_seconds,
            "max_memory_mb": max_memory_mb,
            "elapsed_ms": load.elapsed_ms,
            "within_time": load.within_time_budget,
            "tracemalloc_peak_mb": round(load.tracemalloc_peak_bytes / 1024 / 1024, 3),
            "max_rss_mb": round(load.max_rss_bytes / 1024 / 1024, 2),
            "within_memory": load.within_memory_budget,
            "passed": budget_passed,
        },
        "isolation": {
            "isolated_colony_ids": list(load.isolated_colony_ids),
            "active_colonies": load.active_colonies,
            "guild_digest": load.guild_digest,
        },
        "rereport_replacement": {
            "replaced_colony_ids": second.get("replaced_colony_ids", []),
            "final_active_colonies": resolved.total_active_colonies if resolved else 0,
            "ok": rereport_replace_ok,
        },
        "all_checks_passed": bool(budget_passed and narrative_passed),
    }


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="reef-tank-biotope",
        description="Marine aquarium coral-reef biotope sharded microbatch alignment CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run sample coral guild alignment and parity diagnostics.")

    bench_p = sub.add_parser("bench", help="Run throughput, p95 latency, and memory benchmark.")
    bench_p.add_argument("--items", type=int, default=240, help="Total candidate colonies to process.")
    bench_p.add_argument("--batches", type=int, default=12, help="Number of committed cycles.")

    sub.add_parser("fault-replay", help="Run 6-topology parity and concurrency/retraction fault replay.")

    load_p = sub.add_parser("load-check", help="Verify 1000-record 3 s / 64 MiB budget plus isolation and re-report replacement.")
    load_p.add_argument("--items", type=int, default=1000, help="Number of exhibit candidates.")
    load_p.add_argument("--seed", type=int, default=2026, help="Deterministic generator seed.")
    load_p.add_argument("--max-seconds", type=float, default=3.0, help="Wall-clock time budget.")
    load_p.add_argument("--max-memory-mb", type=float, default=64.0, help="Peak memory budget in MiB.")

    serve_p = sub.add_parser("serve", help="Start stdlib ThreadingHTTPServer API.")
    serve_p.add_argument("--host", type=str, default="127.0.0.1", help="Bind host address.")
    serve_p.add_argument("--port", type=int, default=8080, help="Bind TCP port.")
    serve_p.add_argument("--db", type=str, default=":memory:", help="SQLite WAL database path.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI main entry point returning POSIX exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        print(json.dumps(run_demo_command(), indent=2, sort_keys=True))
        return 0
    if args.command == "bench":
        print(json.dumps(run_bench_command(items=args.items, batches=args.batches), indent=2, sort_keys=True))
        return 0
    if args.command == "fault-replay":
        result = run_fault_replay_command()
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result.get("all_checks_passed") else 1
    if args.command == "load-check":
        result = run_load_check_command(
            items=args.items,
            seed=args.seed,
            max_seconds=args.max_seconds,
            max_memory_mb=args.max_memory_mb,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result.get("all_checks_passed") else 1
    if args.command == "serve":
        pipeline = ReefBiotopePipeline(db_path=args.db)
        server = create_http_server(host=args.host, port=args.port, pipeline=pipeline)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipeline.close()
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
