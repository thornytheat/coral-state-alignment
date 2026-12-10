"""Narrative requirement tests: single-point isolation, latest re-report replacement,
shard/concurrency version parity, and the 1000-record / 3 s / 64 MiB exhibit budget."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import tracemalloc
import unittest
from pathlib import Path

from reef_tank_biotope.bleach_drift_gate import (
    AdaptivePointArbiter,
    DriftGatePolicy,
    isolate_point_anomalies,
)
from reef_tank_biotope.http_api import ReefApiRouter
from reef_tank_biotope.pipeline import ReefBiotopePipeline
from reef_tank_biotope.reef_parity_probe import ReefParityProbe, generate_synthetic_colonies
from reef_tank_biotope.tank_spec_ingest import (
    ColonyCandidate,
    GallerySliceRequest,
    TankSpecIngestor,
    candidate_from_mapping,
    candidate_to_mapping,
)

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
MEBIBYTE = 1024 * 1024


def _colony(
    colony_id: str,
    *,
    guild_id: str = "sps_acropora",
    zone: str = "north_shelf",
    day: int = 20,
    thermal: float = 0.2,
    allelo: float = 0.12,
    par: float = 340.0,
    affinity: float = 0.9,
    weight: float = 1.0,
    report_version: int = 0,
) -> ColonyCandidate:
    return ColonyCandidate(
        colony_id=colony_id,
        guild_id=guild_id,
        gallery_zone=zone,
        acclimation_day=day,
        par_umol=par,
        alkalinity_dkh=8.4,
        salinity_psu=35.1,
        flow_cms=24.0,
        thermal_stress=thermal,
        allelopathy_score=allelo,
        biotope_affinity=affinity,
        rank_features=(0.8, 0.5, 0.6, 0.4),
        is_quarantined=False,
        is_padding=False,
        specimen_weight=weight,
        report_version=report_version,
    )


def _consistent_healthy(n: int, *, seed_jitter: bool = False) -> tuple[ColonyCandidate, ...]:
    import random

    rng = random.Random(1234)
    rows = []
    for i in range(n):
        thermal = 0.2 + (rng.uniform(-0.01, 0.01) if seed_jitter else 0.0)
        rows.append(_colony(f"healthy-{i:04d}", thermal=thermal, par=340.0 + (i % 7) * 0.7))
    return tuple(rows)


class TestAdaptiveSinglePointIsolation(unittest.TestCase):
    def test_hidden_spike_in_majority_guild_isolated_and_digest_matches_clean_tank(self) -> None:
        clean = _consistent_healthy(500)
        dirty = clean + (_colony("single-hotspot", day=21, thermal=4.6),)

        clean_pipe = ReefBiotopePipeline(db_path=":memory:")
        dirty_pipe = ReefBiotopePipeline(db_path=":memory:")
        try:
            clean_commit = clean_pipe.commit_batch("tank", "clean-k", 0, 60, clean, microbatch_size=8)
            dirty_commit = dirty_pipe.commit_batch("tank", "dirty-k", 0, 60, dirty, microbatch_size=8)

            self.assertEqual(dirty_commit["isolated_colonies"], ["single-hotspot"])
            self.assertEqual(dirty_commit["point_isolation"]["adaptive_mode"], "adaptive_single_point_isolation")
            # The isolated point contributes exactly zero: the aligned digest is
            # bit-identical to the tank that never contained the spike.
            self.assertEqual(dirty_commit["guild_digest"], clean_commit["guild_digest"])
            self.assertEqual(dirty_commit["active_colonies"], clean_commit["active_colonies"])
            holds = dirty_pipe.store.list_holds("tank")
            self.assertTrue(any(h.severity == "point_quarantine" and "single-hotspot" in h.reason for h in holds))
        finally:
            clean_pipe.close()
            dirty_pipe.close()

    def test_moderate_spike_in_tight_stable_tank_caught_by_adaptive_band(self) -> None:
        rows = _consistent_healthy(300, seed_jitter=True) + (_colony("warm-creep", thermal=0.9),)
        report = isolate_point_anomalies(rows, tank_id="stable-tank")
        self.assertIn("warm-creep", report.isolated_colony_ids)
        decision = report.decisions["warm-creep"]
        self.assertEqual(decision.status, "isolated")
        self.assertGreaterEqual(decision.robust_z, decision.cutoff)

    def test_variable_healthy_tank_is_not_falsely_flagged(self) -> None:
        import random

        rng = random.Random(7)
        rows = tuple(
            _colony(
                f"variable-{i:04d}",
                thermal=rng.uniform(0.1, 1.0),
                allelo=rng.uniform(0.05, 0.5),
            )
            for i in range(500)
        )
        report = AdaptivePointArbiter().screen(rows, tank_id="variable-tank")
        self.assertEqual(report.isolated_colony_ids, ())
        self.assertEqual(report.collective_guilds, ())

    def test_sudden_spike_in_variable_tank_still_isolated(self) -> None:
        import random

        rng = random.Random(9)
        rows = list(
            (
                _colony(
                    f"variable-{i:04d}",
                    thermal=rng.uniform(0.1, 1.0),
                    allelo=rng.uniform(0.05, 0.5),
                )
                for i in range(500)
            )
        )
        rows.append(_colony("sudden-heat", thermal=3.1))
        report = AdaptivePointArbiter().screen(tuple(rows), tank_id="variable-tank")
        self.assertIn("sudden-heat", report.isolated_colony_ids)

    def test_collective_bleach_cluster_is_deferred_to_guild_gate(self) -> None:
        colonies = generate_synthetic_colonies(count=16, seed=303, cutoff_day=60, include_bleach_outlier=True)
        report = AdaptivePointArbiter(policy=DriftGatePolicy()).screen(colonies, tank_id="bleach-tank")
        self.assertEqual(report.isolated_colony_ids, ())
        self.assertIn("bleach_hotspot", report.collective_guilds)

    def test_arbiter_output_is_permutation_invariant(self) -> None:
        import random

        rows = list(generate_synthetic_colonies(count=60, seed=5, cutoff_day=60))
        rows.append(_colony("order-spike", thermal=4.0))
        ordered = AdaptivePointArbiter().screen(tuple(rows), tank_id="perm")
        shuffled = tuple(random.Random(9).sample(rows, len(rows)))
        permuted = AdaptivePointArbiter().screen(shuffled, tank_id="perm")
        self.assertEqual(ordered.isolated_colony_ids, permuted.isolated_colony_ids)
        self.assertEqual(set(ordered.decisions), set(permuted.decisions))

    def test_arbiter_disabled_policy_passes_everything_through(self) -> None:
        policy = DriftGatePolicy(point_isolation_enabled=False)
        report = AdaptivePointArbiter(policy).screen(
            (_colony("x", thermal=9.0),) * 40, tank_id="off"
        )
        self.assertEqual(report.isolated_colony_ids, ())
        self.assertEqual(report.adaptive_mode, "disabled")


class TestLatestReReportReplacement(unittest.TestCase):
    def test_ingest_keeps_newest_acclimation_report_regardless_of_input_order(self) -> None:
        old = _colony("same-individual", day=10, thermal=0.2)
        new = _colony("same-individual", day=40, thermal=0.31)
        ingestor = TankSpecIngestor()

        for ordered_rows in ((old, new), (new, old)):
            result = ingestor.ingest_slice(
                GallerySliceRequest("tank", cutoff_day=60, candidates=ordered_rows)
            )
            self.assertEqual(len(result.active_candidates), 1)
            winner = result.active_candidates[0]
            self.assertEqual(winner.colony_id, "same-individual")
            self.assertEqual(winner.acclimation_day, 40)
            self.assertAlmostEqual(winner.thermal_stress, 0.31)
            self.assertEqual(result.audit.duplicate_excluded_count, 1)

    def test_explicit_report_version_breaks_same_day_tie(self) -> None:
        older_seq = _colony("same-individual", day=20, thermal=0.2, report_version=1)
        newer_seq = _colony("same-individual", day=20, thermal=0.5, report_version=3)
        result = TankSpecIngestor().ingest_slice(
            GallerySliceRequest("tank", cutoff_day=60, candidates=(older_seq, newer_seq))
        )
        self.assertEqual(result.active_candidates[0].report_version, 3)
        self.assertAlmostEqual(result.active_candidates[0].thermal_stress, 0.5)

    def test_mapping_roundtrip_preserves_report_version(self) -> None:
        candidate = _colony("rt", day=18, report_version=7)
        restored = candidate_from_mapping(candidate_to_mapping(candidate))
        self.assertEqual(restored, candidate)
        self.assertEqual(candidate_to_mapping(candidate)["report_version"], 7)

    def test_pipeline_cross_commit_rereport_replaces_old_contribution(self) -> None:
        pipeline = ReefBiotopePipeline(db_path=":memory:")
        try:
            first = pipeline.commit_batch(
                "rereport-tank", "rr-1", 0, 60,
                [_colony("rep-x", day=10, thermal=0.2), _colony("peer-a"), _colony("peer-b")],
                microbatch_size=2,
            )
            second = pipeline.commit_batch(
                "rereport-tank", "rr-2", first["revision_id"], 60,
                [_colony("rep-x", day=45, thermal=0.25)],
                microbatch_size=2,
            )
            self.assertEqual(second["replaced_colony_ids"], ["rep-x"])
            digest = pipeline._reducer.finalize_digest(
                "rereport-tank", pipeline._guild_accs["rereport-tank"]
            )
            self.assertEqual(digest.total_active_colonies, 3)
            guild = digest.guild_summaries["sps_acropora"]
            self.assertAlmostEqual(guild.mean_thermal_stress, (0.25 + 0.2 + 0.2) / 3.0, places=9)

            # A late report carrying an older acclimation day must not clobber
            # the newer state already installed.
            pipeline.commit_batch(
                "rereport-tank", "rr-3", second["revision_id"], 60,
                [_colony("rep-x", day=5, thermal=0.9)],
                microbatch_size=2,
            )
            digest_after = pipeline._reducer.finalize_digest(
                "rereport-tank", pipeline._guild_accs["rereport-tank"]
            )
            self.assertAlmostEqual(
                digest_after.guild_summaries["sps_acropora"].mean_thermal_stress,
                (0.25 + 0.2 + 0.2) / 3.0,
                places=9,
            )
        finally:
            pipeline.close()

    def test_hot_rereport_isolated_and_retract_restores_previous_version(self) -> None:
        pipeline = ReefBiotopePipeline(db_path=":memory:")
        try:
            first = pipeline.commit_batch(
                "hot-rr", "hr-1", 0, 60,
                [_colony("rep-hot", day=10, thermal=0.2), _colony("peer-a"), _colony("peer-b")],
                microbatch_size=2,
            )
            second = pipeline.commit_batch(
                "hot-rr", "hr-2", first["revision_id"], 60,
                [_colony("rep-hot", day=45, thermal=4.4)],
                microbatch_size=2,
            )
            self.assertEqual(second["isolated_colonies"], ["rep-hot"])
            self.assertEqual(second["active_colonies"], 2)

            retraction = pipeline.retract_batch("hot-rr", "hr-2")
            self.assertEqual(retraction["post_retraction_digest"], first["guild_digest"])
            self.assertEqual(retraction["remaining_colonies"], 3)
        finally:
            pipeline.close()

    def test_permuted_duplicate_manifest_converges_to_same_digest(self) -> None:
        manifest_a = (
            _colony("rr", day=10, thermal=0.2),
            _colony("rr", day=40, thermal=0.3),
            _colony("c1"),
            _colony("c2"),
        )
        manifest_b = (
            _colony("c2"),
            _colony("rr", day=40, thermal=0.3),
            _colony("c1"),
            _colony("rr", day=10, thermal=0.2),
        )
        pipe_a = ReefBiotopePipeline(db_path=":memory:")
        pipe_b = ReefBiotopePipeline(db_path=":memory:")
        try:
            commit_a = pipe_a.commit_batch("t", "ka", 0, 60, manifest_a, microbatch_size=2)
            commit_b = pipe_b.commit_batch("t", "kb", 0, 60, manifest_b, microbatch_size=2)
            self.assertEqual(commit_a["guild_digest"], commit_b["guild_digest"])
            self.assertEqual(commit_a["active_colonies"], 3)
        finally:
            pipe_a.close()
            pipe_b.close()

    def test_same_day_correction_in_later_commit_wins(self) -> None:
        pipeline = ReefBiotopePipeline(db_path=":memory:")
        try:
            first = pipeline.commit_batch(
                "same-day", "sd-1", 0, 60,
                [_colony("corrected", day=20, thermal=0.2), _colony("peer")],
                microbatch_size=2,
            )
            second = pipeline.commit_batch(
                "same-day", "sd-2", first["revision_id"], 60,
                [_colony("corrected", day=20, thermal=0.28)],
                microbatch_size=2,
            )
            self.assertEqual(second["replaced_colony_ids"], ["corrected"])
            digest = pipeline._reducer.finalize_digest(
                "same-day", pipeline._guild_accs["same-day"]
            )
            # (0.28 new correction + 0.20 peer) / 2
            self.assertAlmostEqual(
                digest.guild_summaries["sps_acropora"].mean_thermal_stress, 0.24, places=9
            )
        finally:
            pipeline.close()

    def test_overlapping_rereport_shard_commit_orders_converge(self) -> None:
        # Two shards overlap on the same individual carrying distinct acclimation
        # days; whichever shard commits first, the newest day must win and the
        # final canonical digest must be identical.
        old_shard = [_colony("overlap-x", day=10, thermal=0.2), _colony("only-old")]
        new_shard = [_colony("overlap-x", day=50, thermal=0.25), _colony("only-new")]

        def _run(order: tuple[list[ColonyCandidate], list[ColonyCandidate]]) -> str:
            pipe = ReefBiotopePipeline(db_path=":memory:")
            try:
                first_rows, second_rows = order
                c1 = pipe.commit_batch("ov", "ov-k1", 0, 60, first_rows, microbatch_size=2)
                c2 = pipe.commit_batch("ov", "ov-k2", c1["revision_id"], 60, second_rows, microbatch_size=2)
                return c2["guild_digest"]
            finally:
                pipe.close()

        digest_old_first = _run((old_shard, new_shard))
        digest_new_first = _run((new_shard, old_shard))
        self.assertEqual(digest_old_first, digest_new_first)
        # The resolved winner is the day-50 report in both orderings.
        pipe = ReefBiotopePipeline(db_path=":memory:")
        try:
            c1 = pipe.commit_batch("ov", "ov-k1", 0, 60, old_shard, microbatch_size=2)
            pipe.commit_batch("ov", "ov-k2", c1["revision_id"], 60, new_shard, microbatch_size=2)
            versions = pipe._resolve_active_versions("ov")
            self.assertEqual(versions["overlap-x"].acclimation_day, 50)
        finally:
            pipe.close()


class TestShardConcurrencyParity(unittest.TestCase):
    def test_six_topology_parity_on_rereport_and_spike_manifest(self) -> None:
        manifest = list(generate_synthetic_colonies(count=200, seed=777, cutoff_day=60))
        manifest.extend(
            [
                _colony("dup-rr", day=12, thermal=0.2),
                _colony("dup-rr", day=58, thermal=0.22),
                _colony("ghost-spike", thermal=4.0),
            ]
        )
        report = ReefParityProbe(tolerance=1e-12).verify_parity("rr-parity", 60, tuple(manifest))
        self.assertTrue(report.passed)
        self.assertTrue(report.all_digests_exact_match)
        self.assertLessEqual(report.max_weight_drift, 1e-12)
        for scenario in report.scenarios:
            self.assertEqual(scenario.isolated_colony_ids, ("ghost-spike",))
            self.assertTrue(scenario.digest_matches_baseline)

    def test_concurrent_cas_version_switch_matches_serial_and_full_batch(self) -> None:
        report = ReefParityProbe().verify_concurrent_commit_parity(
            tank_id="narrative-concurrency",
            cutoff_day=60,
            shard_count=6,
            items_per_shard=40,
        )
        self.assertTrue(report.passed, report)
        self.assertTrue(report.all_digests_match)
        self.assertEqual(report.serial_digest, report.full_batch_digest)
        self.assertEqual(report.serial_digest, report.concurrent_digest)
        self.assertEqual(report.concurrent_revision_count, report.shard_count)
        self.assertGreaterEqual(report.concurrent_conflicts_retried, 0)

    def test_http_parity_endpoint_reports_all_topologies(self) -> None:
        pipeline = ReefBiotopePipeline(db_path=":memory:")
        try:
            router = ReefApiRouter(pipeline)
            rows = [candidate_to_mapping(c) for c in generate_synthetic_colonies(count=24, seed=4242, cutoff_day=60)]
            status, body = router.dispatch(
                "POST",
                "/api/v1/reef/parity",
                {"tank_id": "http-parity", "cutoff_day": 60, "candidates": rows},
            )
            self.assertEqual(status, 200)
            self.assertTrue(body["passed"])
            self.assertTrue(body["all_digests_exact_match"])
            self.assertEqual(len(body["scenarios"]), 6)
        finally:
            pipeline.close()


class TestExhibitLoadBudget(unittest.TestCase):
    def test_1000_records_finish_within_3s_and_64mib_tracemalloc(self) -> None:
        report = ReefParityProbe().probe_exhibit_load(item_count=1000, microbatch_size=16)
        self.assertLess(report.elapsed_ms, 3000.0, f"elapsed {report.elapsed_ms}ms exceeds 3s")
        # tracemalloc measures the pipeline's own Python allocation peak; the
        # fresh-process RSS ceiling is enforced by the subprocess CLI test.
        self.assertLess(report.tracemalloc_peak_bytes, 64 * MEBIBYTE)
        self.assertTrue(report.within_time_budget)
        self.assertEqual(report.isolated_colony_ids, ("col-00500",))

    def test_cli_load_check_subprocess_enforces_budgets_and_semantics(self) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
        proc = subprocess.run(
            [sys.executable, "-m", "reef_tank_biotope.cli", "load-check", "--items", "1000"],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr[-2000:])
        data = json.loads(proc.stdout)
        self.assertTrue(data["all_checks_passed"], data)
        self.assertLess(data["budget"]["elapsed_ms"], 3000.0)
        self.assertLess(data["budget"]["tracemalloc_peak_mb"], 64.0)
        self.assertLess(data["budget"]["max_rss_mb"], 64.0)
        self.assertTrue(data["budget"]["within_memory"])
        self.assertIn("col-00500", data["isolation"]["isolated_colony_ids"])
        self.assertTrue(data["rereport_replacement"]["ok"])


if __name__ == "__main__":
    unittest.main()
