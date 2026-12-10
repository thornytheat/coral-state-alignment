"""End-to-end stateful reef biotope alignment pipeline coordinating all domain modules."""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from reef_tank_biotope.aquarium_wal_store import AquariumWalStore, OptimisticConflictError, RevisionSnapshot
from reef_tank_biotope.biotope_rank_step import (
    BiotopeRankStepper,
    RankerPolicy,
    RankGradientAccumulator,
    RankModelState,
    RevisionFenceError,
)
from reef_tank_biotope.bleach_drift_gate import (
    AdaptivePointArbiter,
    BleachDriftGate,
    DriftGatePolicy,
    PointIsolationReport,
    StaleRevisionError,
)
from reef_tank_biotope.coral_guild_reduce import CoralGuildReducer, QuantizedGuildAccumulator
from reef_tank_biotope.reef_parity_probe import ReefParityProbe, generate_synthetic_colonies
from reef_tank_biotope.salinity_par_norm import SalinityParNormalizer
from reef_tank_biotope.tank_spec_ingest import (
    ColonyCandidate,
    GallerySliceRequest,
    TankSpecIngestor,
    candidate_from_mapping,
    candidate_to_mapping,
)


@dataclass(frozen=True)
class _BatchReduction:
    """Numerical result of reducing one committed candidate batch."""

    accs: dict[str, QuantizedGuildAccumulator]
    microbatch_count: int
    serialized: list[dict[str, Any]]
    isolation: PointIsolationReport
    winners: tuple[ColonyCandidate, ...]


class ReefBiotopePipeline:
    """Stateful coordinator combining ingestion, normalization, exact reduction, gating, ranking, and WAL."""

    def __init__(
        self,
        db_path: str = ":memory:",
        feature_dim: int = 4,
        drift_policy: DriftGatePolicy | None = None,
        ranker_policy: RankerPolicy | None = None,
    ) -> None:
        self._feature_dim = feature_dim
        self._store = AquariumWalStore(db_path=db_path)
        self._ingestor = TankSpecIngestor()
        self._normalizer = SalinityParNormalizer()
        self._reducer = CoralGuildReducer()
        self._drift_policy = drift_policy or DriftGatePolicy()
        self._stepper = BiotopeRankStepper(policy=ranker_policy or RankerPolicy())
        self._gates: dict[str, BleachDriftGate] = {}
        self._states: dict[str, RankModelState] = {}
        self._guild_accs: dict[str, dict[str, QuantizedGuildAccumulator]] = {}
        # Authoritative per-individual version cache: colony_id -> newest
        # winning report across the active WAL commits.
        self._colony_versions: dict[str, dict[str, ColonyCandidate]] = {}
        self._inflight_grad_accs: dict[str, RankGradientAccumulator] = {}
        # Serializes stateful commit/rollback/retract critical sections so
        # concurrent version switching converges on the same resolved state.
        self._operation_lock = threading.RLock()

    @property
    def store(self) -> AquariumWalStore:
        return self._store

    def close(self) -> None:
        self._store.close()

    def _sync_tank_runtime(self, tank_id: str) -> RevisionSnapshot:
        snap = self._store.ensure_tank_initialized(tank_id, tuple(0.25 for _ in range(self._feature_dim)))
        if tank_id not in self._gates:
            gate = BleachDriftGate(policy=self._drift_policy)
            gate.advance_fence(snap.revision_id, snap.fence_epoch)
            self._gates[tank_id] = gate
        if tank_id not in self._states:
            self._states[tank_id] = RankModelState(
                tank_id=tank_id,
                husbandry_revision=snap.revision_id,
                fence_epoch=snap.fence_epoch,
                step_index=snap.step_index,
                weights=snap.weights,
            )
        self._guild_accs.setdefault(tank_id, {})
        self._colony_versions.setdefault(tank_id, {})
        return snap

    @staticmethod
    def _isolation_summary(report: PointIsolationReport) -> dict[str, Any]:
        """JSON-safe audit summary of colony-level point isolation."""
        return {
            "adaptive_mode": report.adaptive_mode,
            "cohort_size": report.cohort_size,
            "isolated_colonies": list(report.isolated_colony_ids),
            "isolated_by_channel": {ch: list(ids) for ch, ids in report.isolated_by_channel.items()},
            "collective_guilds": list(report.collective_guilds),
            "thresholds": [
                {
                    "channel": t.channel,
                    "scope": t.scope,
                    "cohort_size": t.cohort_size,
                    "center": t.center,
                    "mad": t.mad,
                    "robust_scale": t.robust_scale,
                    "z_soft_cutoff": t.z_soft_cutoff,
                    "z_hard_cutoff": t.z_hard_cutoff,
                    "absolute_cutoff": t.absolute_cutoff,
                    "basis": t.basis,
                }
                for t in report.thresholds
                if t.scope != "absolute" or t.channel in dict(report.isolated_by_channel)
            ],
            "decisions": {
                cid: {
                    "guild_id": d.guild_id,
                    "channel": d.channel,
                    "value": d.value,
                    "robust_z": d.robust_z,
                    "cutoff": d.cutoff,
                    "status": d.status,
                    "scope": d.scope,
                    "reason": d.reason,
                }
                for cid, d in report.decisions.items()
                if d.status != "accepted"
            },
        }

    def _reduce_candidates(
        self,
        tank_id: str,
        cutoff_day: int,
        candidates: Sequence[ColonyCandidate],
        microbatch_size: int = 4,
    ) -> _BatchReduction:
        """Ingest, adaptively isolate single-point anomalies, shard-reduce exactly.

        The point arbiter runs once over the whole ingested batch cohort so a
        lone spike hidden among a consistent majority is judged against the
        full peer distribution rather than a microbatch fragment.
        """
        ingested = self._ingestor.ingest_slice(
            GallerySliceRequest(
                tank_id=tank_id,
                cutoff_day=cutoff_day,
                candidates=tuple(candidates),
                expected_feature_dim=self._feature_dim,
            )
        )
        isolation = AdaptivePointArbiter(policy=self._drift_policy).screen(
            ingested.active_candidates, tank_id=tank_id
        )
        isolated_ids = isolation.isolated_set()
        screened = tuple(c for c in ingested.active_candidates if c.colony_id not in isolated_ids)
        screened_slice = type(ingested)(
            tank_id=ingested.tank_id,
            cutoff_day=ingested.cutoff_day,
            active_candidates=screened,
            guild_counts=TankSpecIngestor.guild_counts_for(screened),
            audit=ingested.audit,
            canonical_digest=TankSpecIngestor.compute_canonical_digest(
                ingested.tank_id, ingested.cutoff_day, screened
            ),
        )
        sub_slices = (
            self._ingestor.partition_microbatches(screened_slice, microbatch_size)
            if screened else []
        )

        # Reference moments are the exact whole-cohort profiles; building them
        # once is algebraically identical to merging every microbatch profile
        # (the normalizer's merge reconciliation is exact) and avoids O(k)
        # per-shard moment construction for fine-grained partitions.
        grouped_screened: dict[str, list[ColonyCandidate]] = {}
        for row in screened:
            grouped_screened.setdefault(row.guild_id, []).append(row)
        merged_global = self._normalizer.build_profile("__global__", screened)
        merged_profiles = {
            gid: self._normalizer.build_profile(gid, tuple(rows))
            for gid, rows in sorted(grouped_screened.items())
        }

        norm_reports = [
            self._normalizer.normalize_slice(
                sub, reference_profiles=merged_profiles, global_reference=merged_global
            )
            for sub in sub_slices
        ]
        shard_maps = [
            self._reducer.reduce_to_accumulators(report.normalized_colonies)
            for report in norm_reports
        ]
        accs = self._reducer.merge_accumulator_maps(*shard_maps)

        serialized = [candidate_to_mapping(c) for c in ingested.active_candidates]
        return _BatchReduction(
            accs=accs,
            microbatch_count=len(sub_slices),
            serialized=serialized,
            isolation=isolation,
            winners=ingested.active_candidates,
        )

    def _resolve_active_versions(self, tank_id: str) -> dict[str, ColonyCandidate]:
        """Resolve the newest report per colony across active commits.

        Primary version is the content coordinate ``(acclimation_day,
        report_version)`` so shard/arrival permutations cannot change the
        winner; equal-version corrections are resolved by ledger commit order
        (the later committed re-report is the late arrival and wins).
        """
        latest: dict[str, ColonyCandidate] = {}
        for _key, raw_rows in self._store.list_active_commit_payloads(tank_id):
            for row in raw_rows:
                cand = candidate_from_mapping(row)
                incumbent = latest.get(cand.colony_id)
                if incumbent is None or (cand.acclimation_day, cand.report_version) >= (
                    incumbent.acclimation_day,
                    incumbent.report_version,
                ):
                    latest[cand.colony_id] = cand
        return latest

    def _reduce_authoritative_set(
        self,
        tank_id: str,
        versions: Mapping[str, ColonyCandidate],
        microbatch_size: int = 16,
    ) -> _BatchReduction:
        """Run the partition-invariant kernel over the resolved authoritative set."""
        return self._reduce_candidates(
            tank_id=tank_id,
            cutoff_day=10_000,
            candidates=tuple(versions.values()),
            microbatch_size=microbatch_size,
        )

    def _rebuild_authoritative(self, tank_id: str) -> ShardReductionDigest:
        """Replay active commit payloads into the version-resolved colony state.

        Same-individual re-reports are resolved by content version
        (acclimation day + report sequence) and the whole resolved cohort is
        reduced through the shard-invariant kernel, so replay order, shard
        topology, and concurrent commit ordering cannot change the digest.
        """
        self._sync_tank_runtime(tank_id)
        versions = self._resolve_active_versions(tank_id)
        reduction = self._reduce_authoritative_set(tank_id, versions)
        self._colony_versions[tank_id] = dict(versions)
        self._guild_accs[tank_id] = reduction.accs
        return self._reducer.finalize_digest(tank_id=tank_id, accumulators=reduction.accs)

    @staticmethod
    def _compute_payload_digest(tank_id: str, cutoff_day: int, rows: Sequence[Mapping[str, Any]]) -> str:
        encoded = json.dumps({"tank_id": tank_id, "cutoff_day": cutoff_day, "candidates": list(rows)}, separators=(",", ":"), sort_keys=True)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def commit_batch(
        self,
        tank_id: str,
        idempotency_key: str,
        expected_revision: int,
        cutoff_day: int,
        raw_candidates: Sequence[Mapping[str, Any] | ColonyCandidate],
        microbatch_size: int = 4,
    ) -> dict[str, Any]:
        """Commit one sharded microbatch cycle atomically with exact alignment and WAL fencing.

        Same-individual re-reports replace the prior authoritative state by
        content version; single-point anomalies are isolated before reduction.
        """
        with self._operation_lock:
            snap = self._sync_tank_runtime(tank_id)
            candidates = [c if isinstance(c, ColonyCandidate) else candidate_from_mapping(c) for c in raw_candidates]
            # 1) Reduce the incoming shard for its WAL payload, shard guild ids,
            #    and shard-scoped audit context.
            batch = self._reduce_candidates(tank_id, cutoff_day, candidates, microbatch_size)
            payload_digest = self._compute_payload_digest(tank_id, cutoff_day, batch.serialized)

            # 2) Resolve the prospective authoritative individual state: the
            #    current version cache plus this batch's canonical winners,
            #    with content-version precedence so late older reports cannot
            #    overwrite a newer state.
            version_view: dict[str, ColonyCandidate] = dict(
                self._colony_versions.setdefault(tank_id, {})
            )
            replaced_colony_ids: list[str] = []
            for cand in batch.winners:
                cid = cand.colony_id
                incumbent = version_view.get(cid)
                incoming_semantic = (cand.acclimation_day, cand.report_version)
                if incumbent is not None:
                    incumbent_semantic = (incumbent.acclimation_day, incumbent.report_version)
                    if incoming_semantic < incumbent_semantic:
                        # An older-day/older-sequence late report cannot clobber
                        # the newer authoritative state.
                        continue
                    replaced_colony_ids.append(cid)
                # Equal semantic version: the incoming committed report is the
                # later arrival and supersedes the prior correction.
                version_view[cid] = cand

            # 3) Reduce the whole resolved cohort through the shard-invariant
            #    kernel. This is the digest that gates ranking and is persisted:
            #    sharded commits, one-shot batches, and concurrent version
            #    switching therefore converge on identical results.
            authoritative = self._reduce_authoritative_set(
                tank_id, version_view, microbatch_size=max(1, microbatch_size)
            )
            digest = self._reducer.finalize_digest(tank_id=tank_id, accumulators=authoritative.accs)
            isolation = authoritative.isolation

            gate, state = self._gates[tank_id], self._states[tank_id]
            bundle = gate.evaluate_digest(digest, husbandry_revision=state.husbandry_revision, fence_epoch=state.fence_epoch)

            grad_acc = self._stepper.start_accumulator(state)
            self._inflight_grad_accs[tank_id] = grad_acc
            for gid in sorted(digest.guild_summaries):
                self._stepper.accumulate_guild_subset(state, grad_acc, {gid: digest.guild_summaries[gid]}, bundle)
            next_state, step_receipt = self._stepper.apply_accumulated_step(state, grad_acc, next_revision=snap.revision_id + 1)

            commit_record, new_snap = self._store.commit_revision(
                tank_id=tank_id,
                idempotency_key=idempotency_key,
                expected_revision=expected_revision,
                expected_fence_epoch=snap.fence_epoch,
                payload_digest=payload_digest,
                guild_ids=sorted(batch.accs.keys()),
                shard_payload=batch.serialized,
                new_state=next_state,
                guild_digest=digest.canonical_digest,
                gated_bundle=bundle,
                point_isolation=isolation,
            )
            if not commit_record.deduplicated:
                self._colony_versions[tank_id] = version_view
                self._guild_accs[tank_id] = authoritative.accs
                self._states[tank_id] = RankModelState(
                    tank_id=tank_id,
                    husbandry_revision=new_snap.revision_id,
                    fence_epoch=new_snap.fence_epoch,
                    step_index=new_snap.step_index,
                    weights=new_snap.weights,
                    last_grad_norm=step_receipt.clipped_grad_norm,
                    last_effective_lr=step_receipt.effective_lr,
                )
                gate.advance_fence(new_snap.revision_id, new_snap.fence_epoch)

            return {
                "tank_id": tank_id,
                "idempotency_key": commit_record.idempotency_key,
                "deduplicated": commit_record.deduplicated,
                "revision_id": new_snap.revision_id,
                "fence_epoch": new_snap.fence_epoch,
                "step_index": new_snap.step_index,
                "microbatches_processed": batch.microbatch_count,
                "active_colonies": digest.total_active_colonies,
                "guild_digest": new_snap.guild_digest,
                "weights": list(new_snap.weights),
                "quarantined_guilds": list(bundle.quarantined_guilds),
                "attenuated_guilds": list(bundle.attenuated_guilds),
                "effective_weights": dict(bundle.effective_weights),
                "isolated_colonies": list(isolation.isolated_colony_ids),
                "replaced_colony_ids": sorted(set(replaced_colony_ids)),
                "point_isolation": self._isolation_summary(isolation),
            }

    def list_revisions(self, tank_id: str) -> dict[str, Any]:
        snap = self._sync_tank_runtime(tank_id)
        return {
            "tank_id": tank_id,
            "active_revision": snap.revision_id,
            "fence_epoch": snap.fence_epoch,
            "active_weights": list(snap.weights),
            "revisions": [
                {
                    "revision_id": r.revision_id,
                    "parent_revision": r.parent_revision,
                    "fence_epoch": r.fence_epoch,
                    "step_index": r.step_index,
                    "weights": list(r.weights),
                    "guild_digest": r.guild_digest,
                    "is_active": r.is_active,
                }
                for r in self._store.list_revisions(tank_id)
            ],
            "holds": [
                {
                    "hold_id": h.hold_id,
                    "revision_id": h.revision_id,
                    "guild_id": h.guild_id,
                    "reason": h.reason,
                    "severity": h.severity,
                    "active": h.active,
                }
                for h in self._store.list_holds(tank_id)
            ],
        }

    def rollback(self, tank_id: str, target_revision: int, reason: str = "operator_rollback") -> dict[str, Any]:
        """Roll back to target_revision and fence all downstream accumulators across modules."""
        with self._operation_lock:
            self._sync_tank_runtime(tank_id)
            receipt = self._store.rollback_to_revision(tank_id=tank_id, target_revision=target_revision, reason=reason)
            self._gates[tank_id].reset_for_rollback(receipt.restored_revision, receipt.new_fence_epoch)

            ckpt = RankModelState(
                tank_id=tank_id,
                husbandry_revision=receipt.restored_snapshot.revision_id,
                fence_epoch=receipt.previous_fence_epoch,
                step_index=receipt.restored_snapshot.step_index,
                weights=receipt.restored_snapshot.weights,
            )
            self._states[tank_id] = self._stepper.restore_state_with_new_fence(ckpt, receipt.new_fence_epoch)
            self._inflight_grad_accs.pop(tank_id, None)

            # Rebuild the version-resolved authoritative accumulators from the
            # commits that remain active after the ledger rollback.
            self._rebuild_authoritative(tank_id)

            return {
                "tank_id": tank_id,
                "from_revision": receipt.from_revision,
                "restored_revision": receipt.restored_revision,
                "previous_fence_epoch": receipt.previous_fence_epoch,
                "new_fence_epoch": receipt.new_fence_epoch,
                "invalidated_revisions": list(receipt.invalidated_revisions),
                "invalidated_commits": list(receipt.invalidated_commits),
                "restored_weights": list(receipt.restored_snapshot.weights),
                "reason": receipt.reason,
            }

    def retract_batch(self, tank_id: str, idempotency_key: str, reason: str = "late_guild_retraction") -> dict[str, Any]:
        """Retract a committed shard and rebuild the version-resolved active digest.

        Disjoint shards are removed by exact rational subtraction-equivalent
        replay; when the retracted shard carried a same-individual re-report,
        the previous content version is restored automatically by the
        authoritative rebuild.
        """
        with self._operation_lock:
            self._sync_tank_runtime(tank_id)
            pre_digest = self._reducer.finalize_digest(tank_id, self._guild_accs[tank_id])
            receipt = self._store.retract_commit(tank_id=tank_id, idempotency_key=idempotency_key, reason=reason)
            retracted_reduction = self._reduce_candidates(
                tank_id, 10_000, [candidate_from_mapping(row) for row in receipt.retracted_payload]
            )

            post_digest = self._rebuild_authoritative(tank_id)

            retracted_guilds = tuple(sorted(retracted_reduction.accs.keys()))
            pre_guilds = set(pre_digest.guild_summaries)
            post_guilds = set(post_digest.guild_summaries)
            removed_empty_guilds = tuple(sorted(pre_guilds - post_guilds))
            retracted_colony_count = sum(
                acc.active_count for acc in retracted_reduction.accs.values()
            )
            return {
                "tank_id": tank_id,
                "idempotency_key": idempotency_key,
                "retracted_revision_id": receipt.retracted_revision_id,
                "retracted_guilds": list(retracted_guilds),
                "removed_empty_guilds": list(removed_empty_guilds),
                "retracted_colony_count": retracted_colony_count,
                "remaining_colonies": post_digest.total_active_colonies,
                "post_retraction_digest": post_digest.canonical_digest,
                "reason": reason,
            }

    def run_fault_replay(self, candidates: Sequence[ColonyCandidate] | None = None, cutoff_day: int = 60) -> dict[str, Any]:
        """Execute multi-mode parity plus stale-version, rollback-fence, and retraction fault replays."""
        dataset = (
            tuple(candidates)
            if candidates is not None
            else generate_synthetic_colonies(count=24, seed=9823, cutoff_day=cutoff_day, include_bleach_outlier=True)
        )
        parity_probe = ReefParityProbe()
        parity = parity_probe.verify_parity("fault-replay-parity", cutoff_day, dataset)
        concurrency = parity_probe.verify_concurrent_commit_parity(
            tank_id="fault-replay-concurrency",
            cutoff_day=cutoff_day,
            shard_count=6,
            items_per_shard=40,
        )
        sim = ReefBiotopePipeline(db_path=":memory:", feature_dim=self._feature_dim)
        try:
            half = max(1, len(dataset) // 2)
            first_half, second_half = dataset[:half], dataset[half:]
            c1 = sim.commit_batch("replay-tank", "k-1", 0, cutoff_day, first_half, microbatch_size=3)
            c2 = sim.commit_batch("replay-tank", "k-2", c1["revision_id"], cutoff_day, second_half, microbatch_size=3)
            c2_dup = sim.commit_batch("replay-tank", "k-2", c1["revision_id"], cutoff_day, second_half, microbatch_size=3)

            optimistic_rejected = False
            try:
                sim.commit_batch("replay-tank", "k-stale-rev", 0, cutoff_day, second_half)
            except OptimisticConflictError:
                optimistic_rejected = True

            stale_acc = sim._stepper.start_accumulator(sim._states["replay-tank"])
            rb = sim.rollback("replay-tank", target_revision=c1["revision_id"], reason="bleach_surge_replay")

            gate_rejected_stale = False
            try:
                dig = sim._reducer.finalize_digest("replay-tank", sim._guild_accs["replay-tank"])
                sim._gates["replay-tank"].evaluate_digest(dig, c1["revision_id"], rb["previous_fence_epoch"])
            except StaleRevisionError:
                gate_rejected_stale = True

            ranker_rejected_stale = False
            try:
                sim._stepper.apply_accumulated_step(sim._states["replay-tank"], stale_acc)
            except RevisionFenceError:
                ranker_rejected_stale = True

            ret_a = sim.commit_batch("retract-tank", "rk-1", 0, cutoff_day, first_half, microbatch_size=2)
            sim.commit_batch("retract-tank", "rk-2", ret_a["revision_id"], cutoff_day, second_half, microbatch_size=2)
            retraction = sim.retract_batch("retract-tank", "rk-2", reason="late_quarantine_alert")
            exact_retraction_match = retraction["post_retraction_digest"] == ret_a["guild_digest"]

            checks = {
                "idempotent_dedupe_ok": bool(c2_dup["deduplicated"] and c2_dup["revision_id"] == c2["revision_id"]),
                "optimistic_conflict_rejected": optimistic_rejected,
                "rollback_fence_incremented": rb["new_fence_epoch"] > rb["previous_fence_epoch"],
                "drift_gate_rejected_stale_epoch": gate_rejected_stale,
                "rank_stepper_rejected_stale_accumulator": ranker_rejected_stale,
                "exact_late_retraction_matches_clean_state": exact_retraction_match,
                "concurrent_shard_version_parity_ok": bool(concurrency.passed),
            }
            return {
                "parity": {
                    "passed": parity.passed,
                    "all_digests_exact_match": parity.all_digests_exact_match,
                    "max_weight_drift": parity.max_weight_drift,
                    "baseline_digest": parity.baseline_digest,
                    "scenarios": [
                        {
                            "name": s.scenario_name,
                            "active_colonies": s.active_colonies,
                            "microbatch_count": s.microbatch_count,
                            "digest_match": s.digest_matches_baseline,
                            "max_weight_diff": s.max_weight_diff_from_baseline,
                            "quarantined_guilds": list(s.quarantined_guilds),
                            "isolated_colonies": list(s.isolated_colony_ids),
                        }
                        for s in parity.scenarios
                    ],
                },
                "concurrency_parity": {
                    "passed": concurrency.passed,
                    "all_digests_match": concurrency.all_digests_match,
                    "shard_count": concurrency.shard_count,
                    "items_per_shard": concurrency.items_per_shard,
                    "concurrent_revision_count": concurrency.concurrent_revision_count,
                    "concurrent_conflicts_retried": concurrency.concurrent_conflicts_retried,
                    "serial_digest": concurrency.serial_digest,
                    "full_batch_digest": concurrency.full_batch_digest,
                    "concurrent_digest": concurrency.concurrent_digest,
                },
                "fault_checks": checks,
                "all_checks_passed": bool(parity.passed and concurrency.passed and all(checks.values())),
            }
        finally:
            sim.close()
