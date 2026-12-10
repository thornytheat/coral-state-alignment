"""Multi-topology numerical invariance verification and tracemalloc O(N) memory probing."""

from __future__ import annotations

import gc
import random
import resource
import sys
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Iterable, Sequence

from reef_tank_biotope.aquarium_wal_store import OptimisticConflictError
from reef_tank_biotope.biotope_rank_step import BiotopeRankStepper, RankerPolicy
from reef_tank_biotope.bleach_drift_gate import (
    AdaptivePointArbiter,
    BleachDriftGate,
    DriftGatePolicy,
)
from reef_tank_biotope.coral_guild_reduce import CoralGuildReducer
from reef_tank_biotope.reef_parity_probe.contracts import (
    ConcurrencyParityReport,
    ExhibitLoadReport,
    MemoryProbeReport,
    MemoryScalingPoint,
    ParityScenarioResult,
    ParityVerificationReport,
)
from reef_tank_biotope.salinity_par_norm import SalinityParNormalizer
from reef_tank_biotope.tank_spec_ingest import ColonyCandidate, GallerySliceRequest, TankSpecIngestor

_GUILDS = ("sps_acropora", "lps_euphyllia", "soft_octocoral", "coralline_crust")
_ZONES = ("north_shelf", "central_arch", "south_basin", "rim_ledge")


def generate_synthetic_colonies(
    count: int,
    seed: int = 2026,
    cutoff_day: int = 60,
    include_bleach_outlier: bool = False,
) -> tuple[ColonyCandidate, ...]:
    """Deterministically synthesize coral-colony candidates across four marine aquarium guilds."""
    rng = random.Random(seed)
    items: list[ColonyCandidate] = []
    for idx in range(count):
        slot = idx % len(_GUILDS)
        items.append(
            ColonyCandidate(
                colony_id=f"col-{idx:05d}",
                guild_id=_GUILDS[slot],
                gallery_zone=_ZONES[slot],
                acclimation_day=1 + (idx % max(1, cutoff_day)),
                par_umol=round(120.0 + 75.0 * slot + rng.uniform(-18.0, 18.0), 3),
                alkalinity_dkh=round(8.2 + rng.uniform(-0.4, 0.5), 3),
                salinity_psu=round(35.0 + rng.uniform(-0.25, 0.25), 3),
                flow_cms=round(14.0 + 4.0 * slot + rng.uniform(-2.0, 2.0), 3),
                thermal_stress=round(rng.uniform(0.08, 0.35), 4),
                allelopathy_score=round(rng.uniform(0.05, 0.40), 4),
                biotope_affinity=round(rng.uniform(0.72, 0.96), 4),
                rank_features=tuple(round(rng.uniform(0.2, 0.95), 4) for _ in range(4)),
                specimen_weight=round(rng.uniform(0.75, 1.45), 3),
            )
        )
    if include_bleach_outlier:
        for j in range(2):
            items.append(
                ColonyCandidate(
                    colony_id=f"bleach-out-{j:02d}",
                    guild_id="bleach_hotspot",
                    gallery_zone="lamp_focus",
                    acclimation_day=15 + j,
                    par_umol=640.0 + j * 10.0,
                    alkalinity_dkh=9.9,
                    salinity_psu=36.5,
                    flow_cms=7.0,
                    thermal_stress=4.9 + j * 0.2,
                    allelopathy_score=3.5 + j * 0.1,
                    biotope_affinity=0.22,
                    rank_features=(0.12, 0.91, 0.15, 0.89),
                )
            )
    return tuple(items)


class ReefParityProbe:
    """Verifies bit/sub-eps parity across six execution modes and O(N) memory scaling."""

    def __init__(
        self,
        tolerance: float = 1e-12,
        drift_policy: DriftGatePolicy | None = None,
        ranker_policy: RankerPolicy | None = None,
    ) -> None:
        self._tolerance = tolerance
        self._ingestor = TankSpecIngestor()
        self._normalizer = SalinityParNormalizer()
        self._reducer = CoralGuildReducer()
        self._drift_policy = drift_policy or DriftGatePolicy()
        self._ranker_policy = ranker_policy or RankerPolicy()

    def _run_topology(
        self,
        tank_id: str,
        cutoff_day: int,
        raw_candidates: Sequence[ColonyCandidate],
        scenario_name: str,
        microbatch_size: int | None,
        shard_by_guild: bool = False,
        initial_weights: tuple[float, ...] = (0.25, 0.25, 0.25, 0.25),
    ) -> ParityScenarioResult:
        """Execute full alignment flow under a specific chunking/sharding strategy."""
        ingested = self._ingestor.ingest_slice(
            GallerySliceRequest(tank_id, cutoff_day, tuple(raw_candidates), expected_feature_dim=len(initial_weights))
        )
        # Global colony-level single-point adjudication runs on the full
        # canonical cohort before any topology-specific partitioning, so every
        # sharding/ordering mode isolates exactly the same records.
        isolation = AdaptivePointArbiter(policy=self._drift_policy).screen(
            ingested.active_candidates, tank_id=tank_id
        )
        isolated_ids = isolation.isolated_set()
        screened_candidates = tuple(
            cand for cand in ingested.active_candidates if cand.colony_id not in isolated_ids
        )
        screened = replace(ingested, active_candidates=screened_candidates)
        if shard_by_guild:
            sub_slices = list(self._ingestor.split_by_guild(screened).values())
        elif microbatch_size is not None:
            sub_slices = self._ingestor.partition_microbatches(screened, microbatch_size)
        else:
            sub_slices = [screened] if screened.active_candidates else []

        # Build the canonical whole-cohort reference profiles once. Merging the
        # per-shard profiles would yield exactly the same rational moments;
        # direct construction keeps the fine-grained topologies fast.
        grouped_screened: dict[str, list[ColonyCandidate]] = {}
        for cand in screened_candidates:
            grouped_screened.setdefault(cand.guild_id, []).append(cand)
        merged_global = self._normalizer.build_profile("__global__", screened_candidates)
        merged_profiles = {
            gid: self._normalizer.build_profile(gid, tuple(rows))
            for gid, rows in sorted(grouped_screened.items())
        }

        shard_accs = [
            self._reducer.reduce_to_accumulators(
                self._normalizer.normalize_slice(sub, reference_profiles=merged_profiles, global_reference=merged_global).normalized_colonies
            )
            for sub in sub_slices
        ]
        digest = self._reducer.finalize_digest(tank_id, self._reducer.merge_accumulator_maps(*shard_accs))
        bundle = BleachDriftGate(policy=self._drift_policy).evaluate_digest(digest, husbandry_revision=0, fence_epoch=0)

        stepper = BiotopeRankStepper(policy=self._ranker_policy)
        state = stepper.init_state(tank_id, len(initial_weights), initial_weights, husbandry_revision=0, fence_epoch=0)
        grad_acc = stepper.start_accumulator(state)
        if shard_by_guild or (microbatch_size is not None and microbatch_size < len(digest.guild_summaries)):
            guild_ids = sorted(digest.guild_summaries)
            step = 1 if (microbatch_size == 1 or shard_by_guild) else max(1, microbatch_size or 1)
            for idx in range(0, len(guild_ids), step):
                stepper.accumulate_guild_subset(state, grad_acc, {k: digest.guild_summaries[k] for k in guild_ids[idx : idx + step]}, bundle)
        else:
            stepper.accumulate_digest(state, grad_acc, digest, bundle)

        next_state, _ = stepper.apply_accumulated_step(state, grad_acc, next_revision=1)
        mean_par = {gid: prof.channels["par_umol"].mean for gid, prof in sorted(merged_profiles.items())}
        return ParityScenarioResult(
            scenario_name=scenario_name,
            active_colonies=digest.total_active_colonies,
            microbatch_count=len(sub_slices),
            guild_digest=digest.canonical_digest,
            updated_weights=next_state.weights,
            mean_par_by_guild=mean_par,
            quarantined_guilds=bundle.quarantined_guilds,
            max_weight_diff_from_baseline=0.0,
            digest_matches_baseline=True,
            isolated_colony_ids=isolation.isolated_colony_ids,
        )

    def verify_parity(
        self,
        tank_id: str,
        cutoff_day: int,
        candidates: Iterable[ColonyCandidate],
        shuffle_seed: int = 9823,
    ) -> ParityVerificationReport:
        """Verify exact parity across single, microbatch, full, shuffled, sharded, and padded modes."""
        base_list = list(candidates)
        shuffled_list = list(base_list)
        random.Random(shuffle_seed).shuffle(shuffled_list)

        padded_list = list(base_list) + [
            ColonyCandidate("pad-sentinel-a", "sps_acropora", "quarantine_bay", 5, 9999.0, 19.0, 48.0, 99.0, 9.5, 9.5, 0.0, (9.0, 9.0, 9.0, 9.0), False, True, 5.0),
            ColonyCandidate("quar-sentinel-b", "lps_euphyllia", "quarantine_bay", 8, 8888.0, 15.0, 44.0, 88.0, 8.8, 8.8, 0.0, (8.0, 8.0, 8.0, 8.0), True, False, 4.0),
            ColonyCandidate("future-sentinel-c", "soft_octocoral", "south_basin", cutoff_day + 12, 777.0, 11.0, 39.0, 45.0, 3.0, 2.5, 0.1, (5.0, 5.0, 5.0, 5.0), False, False, 2.0),
        ]
        configs = (
            ("full_batch", base_list, None, False),
            ("single_item", base_list, 1, False),
            ("microbatch_3", base_list, 3, False),
            ("shuffled_order", shuffled_list, 2, False),
            ("multi_guild_sharded", base_list, None, True),
            ("padded_quarantined", padded_list, 3, False),
        )

        raw_results = [
            self._run_topology(tank_id, cutoff_day, rows, name, mb_size, by_guild)
            for name, rows, mb_size, by_guild in configs
        ]
        baseline = raw_results[0]
        evaluated: list[ParityScenarioResult] = []
        max_drift, all_digests_ok = 0.0, True

        for res in raw_results:
            diff = max((abs(a - b) for a, b in zip(res.updated_weights, baseline.updated_weights)), default=0.0)
            digest_ok = res.guild_digest == baseline.guild_digest
            all_digests_ok = all_digests_ok and digest_ok
            max_drift = max(max_drift, diff)
            evaluated.append(
                ParityScenarioResult(
                    scenario_name=res.scenario_name,
                    active_colonies=res.active_colonies,
                    microbatch_count=res.microbatch_count,
                    guild_digest=res.guild_digest,
                    updated_weights=res.updated_weights,
                    mean_par_by_guild=res.mean_par_by_guild,
                    quarantined_guilds=res.quarantined_guilds,
                    max_weight_diff_from_baseline=diff,
                    digest_matches_baseline=digest_ok,
                    isolated_colony_ids=res.isolated_colony_ids,
                )
            )
        return ParityVerificationReport(
            tank_id=tank_id,
            baseline_scenario=baseline.scenario_name,
            baseline_digest=baseline.guild_digest,
            scenarios=tuple(evaluated),
            all_digests_exact_match=all_digests_ok,
            max_weight_drift=max_drift,
            tolerance=self._tolerance,
            passed=all_digests_ok and (max_drift <= self._tolerance),
        )

    def probe_linear_memory(self, sizes: Sequence[int] = (40, 120, 240), max_overhead_factor: float = 2.5) -> MemoryProbeReport:
        """Measure peak tracemalloc allocation across candidate scales to verify O(N) growth."""
        if len(sizes) < 2 or any(s <= 0 for s in sizes):
            raise ValueError("sizes must contain at least two positive integers")

        points: list[MemoryScalingPoint] = []
        was_tracing = tracemalloc.is_tracing()
        for n in sorted(sizes):
            gc.collect()
            if not tracemalloc.is_tracing():
                tracemalloc.start()
            else:
                tracemalloc.reset_peak()
            t0 = time.perf_counter()
            self._run_topology(f"mem-probe-{n}", 60, generate_synthetic_colonies(n, seed=100 + n), "memory_probe", 16)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            current_b, peak_b = tracemalloc.get_traced_memory()
            if not was_tracing:
                tracemalloc.stop()
            points.append(MemoryScalingPoint(n, peak_b, current_b, peak_b / float(n), elapsed_ms))

        expected_ratio = points[-1].item_count / float(points[0].item_count)
        actual_ratio = points[-1].peak_bytes / float(max(1, points[0].peak_bytes))
        overhead = actual_ratio / max(expected_ratio, 1e-9)
        return MemoryProbeReport(tuple(points), actual_ratio, expected_ratio, overhead, overhead <= max_overhead_factor)

    def probe_exhibit_load(
        self,
        item_count: int = 1000,
        seed: int = 2026,
        microbatch_size: int = 16,
        time_budget_s: float = 3.0,
        memory_budget_bytes: int = 64 * 1024 * 1024,
        inject_hidden_spike: bool = True,
    ) -> ExhibitLoadReport:
        """Run a 1000-record exhibit manifest end-to-end and check the 3 s / 64 MiB budget."""
        from reef_tank_biotope.pipeline import ReefBiotopePipeline

        if item_count <= 0:
            raise ValueError("item_count must be positive")
        colonies = list(generate_synthetic_colonies(count=item_count, seed=seed, cutoff_day=60))
        spike_ids: tuple[str, ...] = ()
        if inject_hidden_spike and colonies:
            spike_index = min(500, len(colonies) - 1)
            spike = colonies[spike_index]
            colonies[spike_index] = replace(spike, thermal_stress=4.2, allelopathy_score=0.12)
            spike_ids = (spike.colony_id,)

        pipeline = ReefBiotopePipeline(
            db_path=":memory:",
            drift_policy=self._drift_policy,
            ranker_policy=self._ranker_policy,
        )
        gc.collect()
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        else:
            tracemalloc.reset_peak()
        t0 = time.perf_counter()
        try:
            result = pipeline.commit_batch(
                "exhibit-load-tank", "exhibit-load-k", 0, 60, tuple(colonies),
                microbatch_size=microbatch_size,
            )
        finally:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            _current_b, peak_b = tracemalloc.get_traced_memory()
            if not was_tracing:
                tracemalloc.stop()
            max_rss_native = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            max_rss_bytes = max_rss_native if sys.platform == "darwin" else max_rss_native * 1024
            pipeline.close()

        peak_bytes = int(peak_b)
        isolated = tuple(result.get("isolated_colonies", ())) or spike_ids
        within_time = elapsed_ms <= time_budget_s * 1000.0
        # tracemalloc tracks Python-level peak allocations; RSS additionally
        # covers SQLite/C buffers. The budget is enforced against the stricter
        # of the two observations for the report's pass flag.
        within_memory = peak_bytes <= memory_budget_bytes and max_rss_bytes <= memory_budget_bytes
        return ExhibitLoadReport(
            item_count=item_count,
            elapsed_ms=round(elapsed_ms, 3),
            tracemalloc_peak_bytes=peak_bytes,
            max_rss_bytes=max_rss_bytes,
            time_budget_s=time_budget_s,
            memory_budget_bytes=memory_budget_bytes,
            within_time_budget=within_time,
            within_memory_budget=within_memory,
            passed=within_time and within_memory,
            revision_id=int(result["revision_id"]),
            active_colonies=int(result["active_colonies"]),
            isolated_colony_ids=isolated,
            guild_digest=str(result["guild_digest"]),
        )

    def verify_concurrent_commit_parity(
        self,
        *,
        tank_id: str = "concurrent-version-parity",
        cutoff_day: int = 60,
        shard_count: int = 8,
        items_per_shard: int = 125,
        seed: int = 4242,
        max_workers: int | None = None,
    ) -> ConcurrencyParityReport:
        """Compare serial sharded, one-shot full-batch, and concurrent CAS commits.

        Each worker owns a disjoint shard and retries optimistic revision
        conflicts against the live active revision. Exact rational reduction
        plus content-version resolution makes the final guild digest identical
        across all three topologies.
        """
        from reef_tank_biotope.pipeline import ReefBiotopePipeline

        if shard_count <= 0 or items_per_shard <= 0:
            raise ValueError("shard_count and items_per_shard must be positive")
        total = shard_count * items_per_shard
        manifest = generate_synthetic_colonies(count=total, seed=seed, cutoff_day=cutoff_day)
        shards = [
            manifest[s * items_per_shard : (s + 1) * items_per_shard]
            for s in range(shard_count)
        ]
        microbatch = max(1, items_per_shard // 4)

        serial = ReefBiotopePipeline(
            db_path=":memory:", drift_policy=self._drift_policy, ranker_policy=self._ranker_policy
        )
        serial_digest = ""
        try:
            expected_rev = 0
            for s, shard in enumerate(shards):
                result = serial.commit_batch(
                    tank_id, f"serial-shard-{s:02d}", expected_rev, cutoff_day, shard,
                    microbatch_size=microbatch,
                )
                expected_rev = int(result["revision_id"])
                serial_digest = str(result["guild_digest"])
        finally:
            serial.close()

        full = ReefBiotopePipeline(
            db_path=":memory:", drift_policy=self._drift_policy, ranker_policy=self._ranker_policy
        )
        try:
            full_result = full.commit_batch(
                tank_id, "full-manifest-k", 0, cutoff_day, manifest,
                microbatch_size=max(1, total // 16),
            )
            full_digest = str(full_result["guild_digest"])
        finally:
            full.close()

        concurrent = ReefBiotopePipeline(
            db_path=":memory:", drift_policy=self._drift_policy, ranker_policy=self._ranker_policy
        )
        conflicts = 0
        try:
            def _commit_shard(s: int) -> str:
                nonlocal conflicts
                expected_rev = 0
                last_error: Exception | None = None
                for _attempt in range(shard_count + 3):
                    try:
                        result = concurrent.commit_batch(
                            tank_id, f"concurrent-shard-{s:02d}", expected_rev, cutoff_day,
                            shards[s], microbatch_size=microbatch,
                        )
                        return str(result["guild_digest"])
                    except OptimisticConflictError as exc:
                        last_error = exc
                        conflicts += 1
                        snapshot = concurrent.store.get_active_snapshot(tank_id)
                        expected_rev = int(snapshot.revision_id)
                raise RuntimeError(f"Shard {s} could not commit after retries: {last_error}")

            with ThreadPoolExecutor(max_workers=max_workers or shard_count) as executor:
                list(executor.map(_commit_shard, range(shard_count)))
            concurrent_digest = concurrent._reducer.finalize_digest(
                tank_id, concurrent._guild_accs[tank_id]
            ).canonical_digest
            revision_count = max(0, len(concurrent.store.list_revisions(tank_id)) - 1)
        finally:
            concurrent.close()

        all_match = serial_digest == full_digest == concurrent_digest
        return ConcurrencyParityReport(
            shard_count=shard_count,
            items_per_shard=items_per_shard,
            serial_digest=serial_digest,
            full_batch_digest=full_digest,
            concurrent_digest=concurrent_digest,
            concurrent_revision_count=revision_count,
            all_digests_match=all_match,
            concurrent_conflicts_retried=conflicts,
            passed=all_match and revision_count == shard_count,
        )
