"""Outlier coral-guild quarantine/attenuation gate and max-shifted logit normalization."""

from __future__ import annotations

import math
import statistics
from typing import Mapping, Sequence

from reef_tank_biotope.bleach_drift_gate.contracts import (
    AdaptiveChannelThreshold,
    DriftGatePolicy,
    GatedGuildBundle,
    GuildGateDecision,
    NormalizedWeightMap,
    PointAnomalyDecision,
    PointIsolationReport,
    StaleRevisionError,
)
from reef_tank_biotope.coral_guild_reduce.contracts import (
    GuildCompatibilitySummary,
    ShardReductionDigest,
)
from reef_tank_biotope.tank_spec_ingest.contracts import ColonyCandidate

# (candidate attribute, policy absolute-guard field, policy scale-floor field)
_POINT_CHANNEL_SPECS: tuple[tuple[str, str, str], ...] = (
    ("thermal_stress", "point_abs_thermal_isolate", "point_thermal_scale_floor"),
    ("allelopathy_score", "point_abs_allelopathy_isolate", "point_allelopathy_scale_floor"),
)


def stable_logit_weights(
    logits: Mapping[str, float],
    temperature: float = 1.0,
) -> NormalizedWeightMap:
    """Normalize arbitrary extreme logits via max-shift log-domain scaling without overflow."""
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError("temperature must be positive and finite")
    if not logits:
        return NormalizedWeightMap(weights={}, max_shifted_logit=0.0, log_normalizer=0.0)

    scaled: dict[str, float] = {}
    for key in sorted(logits):
        val = float(logits[key])
        if not math.isfinite(val):
            raise ValueError(f"Non-finite logit for {key!r}: {val!r}")
        scaled[key] = val / temperature

    max_val = max(scaled.values())
    shifted_exps: dict[str, float] = {}
    for key, s_val in scaled.items():
        diff = s_val - max_val
        shifted_exps[key] = 0.0 if diff < -745.0 else math.exp(diff)

    denom = math.fsum(shifted_exps.values())
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / len(scaled)
        return NormalizedWeightMap(
            weights={k: uniform for k in scaled},
            max_shifted_logit=max_val,
            log_normalizer=max_val,
        )

    log_norm = max_val + math.log(denom)
    weights = {
        key: 0.0 if (s_val - log_norm) < -745.0 else math.exp(s_val - log_norm)
        for key, s_val in scaled.items()
    }
    total = math.fsum(weights.values())
    if total > 0.0:
        weights = {k: v / total for k, v in weights.items()}
    return NormalizedWeightMap(
        weights=weights,
        max_shifted_logit=max_val,
        log_normalizer=log_norm,
    )


class BleachDriftGate:
    """Quarantines/attenuates bleaching or allelopathy outlier guilds and fences revisions."""

    def __init__(self, policy: DriftGatePolicy | None = None) -> None:
        self._policy = policy or DriftGatePolicy()
        self._min_revision: int = 0
        self._fence_epoch: int = 0

    @property
    def min_revision(self) -> int:
        return self._min_revision

    @property
    def fence_epoch(self) -> int:
        return self._fence_epoch

    def advance_fence(self, new_min_revision: int, new_fence_epoch: int) -> None:
        """Update minimum accepted husbandry revision and epoch fence after commit or rollback."""
        if new_min_revision < 0 or new_fence_epoch < 0:
            raise ValueError("Revision and fence epoch must be non-negative")
        self._min_revision = new_min_revision
        self._fence_epoch = new_fence_epoch

    def reset_for_rollback(self, restored_revision: int, new_fence_epoch: int) -> None:
        """Install a fresh fence epoch after rollback so pre-rollback batches are rejected."""
        if new_fence_epoch <= self._fence_epoch:
            raise ValueError(
                f"Rollback fence epoch must strictly increase ({new_fence_epoch} <= {self._fence_epoch})"
            )
        self._min_revision = restored_revision
        self._fence_epoch = new_fence_epoch

    @staticmethod
    def _robust_spread(values: list[float]) -> tuple[float, float]:
        """Return (median, MAD) for robust cross-guild anomaly scaling."""
        if not values:
            return 0.0, 0.0
        med = statistics.median(values)
        deviations = [abs(v - med) for v in values]
        mad = statistics.median(deviations)
        return float(med), float(mad)

    def screen_colonies(
        self,
        candidates: Sequence[ColonyCandidate],
        tank_id: str = "",
    ) -> PointIsolationReport:
        """Screen individual colonies for hidden single-point stress drift."""
        return AdaptivePointArbiter(policy=self._policy).screen(candidates, tank_id=tank_id)

    def _compute_attenuation(
        self,
        summary: GuildCompatibilitySummary,
        thermal_med: float,
        thermal_mad: float,
        allelo_med: float,
        allelo_mad: float,
        guild_count: int,
    ) -> tuple[str, float, str]:
        """Classify a guild into accepted, attenuated, or quarantined."""
        p = self._policy
        t_val = summary.mean_thermal_stress
        a_val = summary.mean_allelopathy

        if t_val >= p.hard_thermal_threshold:
            return "quarantined", 0.0, f"thermal_stress={t_val:.3f}>={p.hard_thermal_threshold:.3f}"
        if a_val >= p.hard_allelopathy_threshold:
            return "quarantined", 0.0, f"allelopathy={a_val:.3f}>={p.hard_allelopathy_threshold:.3f}"

        robust_z = 0.0
        if guild_count >= 3:
            if thermal_mad > 1e-9:
                robust_z = max(robust_z, (t_val - thermal_med) / (1.4826 * thermal_mad))
            if allelo_mad > 1e-9:
                robust_z = max(robust_z, (a_val - allelo_med) / (1.4826 * allelo_mad))

        if robust_z >= p.mad_z_hard_threshold:
            return "quarantined", 0.0, f"robust_outlier_z={robust_z:.3f}>={p.mad_z_hard_threshold:.3f}"

        attenuation = 1.0
        reasons: list[str] = []
        if t_val > p.soft_thermal_threshold:
            span = max(p.hard_thermal_threshold - p.soft_thermal_threshold, 1e-6)
            frac = min(1.0, (t_val - p.soft_thermal_threshold) / span)
            attenuation = min(attenuation, max(p.min_attenuation_factor, 1.0 - 0.85 * frac))
            reasons.append(f"thermal_drift={t_val:.3f}")
        if a_val > p.soft_allelopathy_threshold:
            span = max(p.hard_allelopathy_threshold - p.soft_allelopathy_threshold, 1e-6)
            frac = min(1.0, (a_val - p.soft_allelopathy_threshold) / span)
            attenuation = min(attenuation, max(p.min_attenuation_factor, 1.0 - 0.85 * frac))
            reasons.append(f"allelopathy_drift={a_val:.3f}")
        if robust_z > p.mad_z_soft_threshold:
            span = max(p.mad_z_hard_threshold - p.mad_z_soft_threshold, 1e-6)
            frac = min(1.0, (robust_z - p.mad_z_soft_threshold) / span)
            attenuation = min(attenuation, max(p.min_attenuation_factor, 1.0 - 0.75 * frac))
            reasons.append(f"robust_z={robust_z:.3f}")

        if reasons:
            return "attenuated", attenuation, ";".join(reasons)
        return "accepted", 1.0, "nominal"

    def evaluate_digest(
        self,
        digest: ShardReductionDigest,
        husbandry_revision: int,
        fence_epoch: int,
        logit_overrides: Mapping[str, float] | None = None,
    ) -> GatedGuildBundle:
        """Gate guilds against bleaching/allelopathy drift and normalize priority logits."""
        if fence_epoch != self._fence_epoch:
            raise StaleRevisionError(
                f"Stale fence epoch {fence_epoch}; active fence is {self._fence_epoch}"
            )
        if husbandry_revision < self._min_revision:
            raise StaleRevisionError(
                f"Stale husbandry revision {husbandry_revision} < minimum {self._min_revision}"
            )

        summaries = digest.guild_summaries
        guild_ids = sorted(summaries.keys())
        thermal_vals = [summaries[g].mean_thermal_stress for g in guild_ids]
        allelo_vals = [summaries[g].mean_allelopathy for g in guild_ids]
        t_med, t_mad = self._robust_spread(thermal_vals)
        a_med, a_mad = self._robust_spread(allelo_vals)

        prelim: dict[str, tuple[str, float, float, str]] = {}
        active_logits: dict[str, float] = {}
        quarantined: list[str] = []
        attenuated: list[str] = []

        for gid in guild_ids:
            summary = summaries[gid]
            status, factor, reason = self._compute_attenuation(
                summary=summary,
                thermal_med=t_med,
                thermal_mad=t_mad,
                allelo_med=a_med,
                allelo_mad=a_mad,
                guild_count=len(guild_ids),
            )
            if logit_overrides is not None and gid in logit_overrides:
                raw_logit = float(logit_overrides[gid])
            else:
                raw_logit = (
                    2.0 * summary.mean_aligned_score
                    + math.log1p(max(0.0, summary.total_weight))
                    - 0.4 * summary.mean_thermal_stress
                )
            prelim[gid] = (status, factor, raw_logit, reason)
            if status == "quarantined":
                quarantined.append(gid)
            else:
                if status == "attenuated":
                    attenuated.append(gid)
                active_logits[gid] = raw_logit + math.log(max(factor, 1e-12))

        weight_map = stable_logit_weights(active_logits, temperature=self._policy.logit_temperature)

        decisions: dict[str, GuildGateDecision] = {}
        effective_weights: dict[str, float] = {}
        for gid in guild_ids:
            status, factor, raw_logit, reason = prelim[gid]
            norm_w = weight_map.weights.get(gid, 0.0) if status != "quarantined" else 0.0
            summary = summaries[gid]
            decisions[gid] = GuildGateDecision(
                guild_id=gid,
                status=status,
                attenuation_factor=factor,
                raw_logit=raw_logit,
                normalized_weight=norm_w,
                thermal_stress=summary.mean_thermal_stress,
                allelopathy_score=summary.mean_allelopathy,
                reason=reason,
            )
            if status != "quarantined" and norm_w > 0.0:
                effective_weights[gid] = norm_w

        return GatedGuildBundle(
            tank_id=digest.tank_id,
            husbandry_revision=husbandry_revision,
            fence_epoch=fence_epoch,
            decisions=decisions,
            effective_weights=effective_weights,
            quarantined_guilds=tuple(sorted(quarantined)),
            attenuated_guilds=tuple(sorted(attenuated)),
            weight_map=weight_map,
        )


class AdaptivePointArbiter:
    """System-adjudicated colony-level isolation for hidden single-point drift.

    Fixed thresholds force a trade-off: tight bands false-flag healthy but
    variable tanks, loose bands miss one abruptly heated colony hidden inside
    a consistent majority. This arbiter instead derives the band from the
    observed cohort: median/MAD robust center and scale per channel and scope
    (tank-wide plus within-guild), an instrument-resolution floor when the
    cohort is perfectly consistent, and a conservative z hard cut with a
    small-cohort widening. A point is isolated only when it is a *single*
    extreme relative to its guild peers; a cluster of co-stressed colonies is
    deferred to the guild-level gate.
    """

    def __init__(self, policy: DriftGatePolicy | None = None) -> None:
        self._policy = policy or DriftGatePolicy()

    @staticmethod
    def _median_mad(values: Sequence[float]) -> tuple[float, float]:
        finite = [float(v) for v in values if math.isfinite(float(v))]
        if not finite:
            return 0.0, 0.0
        med = float(statistics.median(finite))
        mad = float(statistics.median([abs(v - med) for v in finite]))
        return med, mad

    def _z_cutoffs(self, cohort_size: int) -> tuple[float, float, bool]:
        p = self._policy
        widened = cohort_size < p.point_small_cohort_reference
        bonus = (
            p.point_small_cohort_bonus
            * (1.0 - cohort_size / float(p.point_small_cohort_reference))
            if widened and cohort_size > 0
            else 0.0
        )
        return p.point_mad_z_soft + bonus, p.point_mad_z_hard + bonus, widened

    def adjudicate_channel(
        self,
        channel: str,
        values: Sequence[float],
        scope: str,
        absolute_cutoff: float,
        scale_floor: float,
    ) -> AdaptiveChannelThreshold:
        """Compute the adjudicated robust band for one channel/scope."""
        cohort_size = len(values)
        center, mad = self._median_mad(values)
        sigma_mad = 1.4826 * mad
        if mad > 0.0 and sigma_mad >= scale_floor:
            robust_scale = sigma_mad
            basis = "robust_mad"
        else:
            robust_scale = scale_floor
            basis = "degenerate_scale_floor"
        _z_soft, z_hard, widened = self._z_cutoffs(cohort_size)
        if widened:
            basis = f"{basis}+small_cohort"
        return AdaptiveChannelThreshold(
            channel=channel,
            scope=scope,
            cohort_size=cohort_size,
            center=center,
            mad=mad,
            robust_scale=max(robust_scale, 1e-12),
            z_soft_cutoff=_z_soft,
            z_hard_cutoff=z_hard,
            absolute_cutoff=absolute_cutoff,
            basis=basis,
        )

    def screen(
        self,
        candidates: Sequence[ColonyCandidate],
        tank_id: str = "",
    ) -> PointIsolationReport:
        """Screen active candidates and return deterministic isolation verdicts."""
        p = self._policy
        rows = tuple(candidates)
        if not p.point_isolation_enabled:
            return PointIsolationReport(
                tank_id=tank_id, cohort_size=len(rows), screened_colony_count=len(rows),
                adaptive_mode="disabled", thresholds=(), decisions={},
                isolated_colony_ids=(), isolated_by_channel={}, collective_guilds=(),
            )
        if not rows:
            return PointIsolationReport(
                tank_id=tank_id, cohort_size=0, screened_colony_count=0,
                adaptive_mode="empty", thresholds=(), decisions={},
                isolated_colony_ids=(), isolated_by_channel={}, collective_guilds=(),
            )

        guild_members: dict[str, list[int]] = {}
        for idx, cand in enumerate(rows):
            guild_members.setdefault(cand.guild_id, []).append(idx)

        thresholds: list[AdaptiveChannelThreshold] = []
        # evidence[idx][channel] = dict(best_z=..., hard=..., soft=..., rule=..., scope=..., value=...)
        evidence: list[dict[str, dict[str, object]]] = [{} for _ in rows]
        # hard flags per (channel, guild) used for collective-cluster detection
        channel_guild_hard: dict[str, dict[str, list[int]]] = {
            spec[0]: {} for spec in _POINT_CHANNEL_SPECS
        }

        for channel, abs_attr, floor_attr in _POINT_CHANNEL_SPECS:
            absolute_cutoff = float(getattr(p, abs_attr))
            scale_floor = float(getattr(p, floor_attr))

            def _record(idx: int, th: AdaptiveChannelThreshold, scope: str) -> None:
                cand = rows[idx]
                raw_value = getattr(cand, channel)
                value = float(raw_value)
                if not math.isfinite(value):
                    z_val = float("inf")
                    hard = True
                    soft = True
                    rule = "non_finite_telemetry"
                else:
                    z_val = (value - th.center) / th.robust_scale
                    hard = z_val >= th.z_hard_cutoff or value >= th.absolute_cutoff
                    soft = z_val >= th.z_soft_cutoff
                    if value >= th.absolute_cutoff:
                        rule = f"absolute_guard:{channel}={value:.3f}>={th.absolute_cutoff:.3f}"
                    elif z_val >= th.z_hard_cutoff:
                        rule = f"adaptive_robust_z:{z_val:.2f}>={th.z_hard_cutoff:.2f}@{scope}"
                    elif z_val >= th.z_soft_cutoff:
                        rule = f"robust_soft_z:{z_val:.2f}>={th.z_soft_cutoff:.2f}@{scope}"
                    else:
                        rule = "nominal"
                slot = evidence[idx].get(channel)
                if slot is None or z_val > float(slot["best_z"]):
                    evidence[idx][channel] = {
                        "best_z": z_val if math.isfinite(z_val) else 1e18,
                        "hard": bool(hard),
                        "soft": bool(soft),
                        "rule": rule,
                        "scope": scope,
                        "value": value,
                        "cutoff": th.z_hard_cutoff,
                        "center": th.center,
                    }
                if hard:
                    bucket = channel_guild_hard[channel].setdefault(cand.guild_id, [])
                    bucket.append(idx)

            # Global catastrophic absolute guard applies even in tiny cohorts.
            abs_threshold = AdaptiveChannelThreshold(
                channel=channel, scope="absolute", cohort_size=len(rows), center=0.0, mad=0.0,
                robust_scale=scale_floor, z_soft_cutoff=p.point_mad_z_soft,
                z_hard_cutoff=p.point_mad_z_hard, absolute_cutoff=absolute_cutoff,
                basis="absolute_guard",
            )
            thresholds.append(abs_threshold)
            for idx, cand in enumerate(rows):
                value = float(getattr(cand, channel))
                if math.isfinite(value) and value >= absolute_cutoff:
                    _record(idx, abs_threshold, "absolute")

            if p.point_screen_tank_wide and len(rows) >= p.point_min_cohort_size:
                tank_values = [float(getattr(c, channel)) for c in rows]
                th = self.adjudicate_channel(channel, tank_values, "tank", absolute_cutoff, scale_floor)
                thresholds.append(th)
                for idx in range(len(rows)):
                    _record(idx, th, "tank")

            if p.point_screen_within_guild:
                for gid in sorted(guild_members):
                    member_idx = guild_members[gid]
                    if len(member_idx) < p.point_min_guild_cohort_size:
                        continue
                    guild_values = [float(getattr(rows[i], channel)) for i in member_idx]
                    th = self.adjudicate_channel(
                        channel, guild_values, f"guild:{gid}", absolute_cutoff, scale_floor
                    )
                    thresholds.append(th)
                    for idx in member_idx:
                        _record(idx, th, f"guild:{gid}")

        # Collective clusters: >=2 hard colonies of one channel inside one
        # guild are a guild-level drift/bleach event, not a single-point leak.
        collective_guilds: set[str] = set()
        collective_channel_guild: dict[str, set[str]] = {}
        for channel, guild_buckets in channel_guild_hard.items():
            for gid, idxs in guild_buckets.items():
                unique_idx = set(idxs)
                if len(unique_idx) >= 2:
                    collective_guilds.add(gid)
                    collective_channel_guild.setdefault(channel, set()).add(gid)

        isolated_by_channel: dict[str, list[str]] = {spec[0]: [] for spec in _POINT_CHANNEL_SPECS}
        isolated_ids: set[str] = set()
        primary: dict[int, tuple[str, dict[str, object]]] = {}

        for idx, cand in enumerate(rows):
            for channel, _abs, _floor in _POINT_CHANNEL_SPECS:
                slot = evidence[idx].get(channel)
                if slot is None or not bool(slot["hard"]):
                    continue
                gid = cand.guild_id
                if gid in collective_channel_guild.get(channel, set()):
                    continue
                isolated_by_channel[channel].append(cand.colony_id)
                isolated_ids.add(cand.colony_id)
                z_val = float(slot["best_z"])
                if idx not in primary or z_val > float(primary[idx][1]["best_z"]):
                    primary[idx] = (channel, slot)

        # Build one deterministic verdict per colony.
        decisions: dict[str, PointAnomalyDecision] = {}
        for idx, cand in enumerate(rows):
            chosen_channel: str | None = None
            chosen_slot: dict[str, object] | None = None
            status = "accepted"
            reason = "nominal"
            if idx in primary:
                chosen_channel, chosen_slot = primary[idx]
                status = "isolated"
                reason = str(chosen_slot["rule"])
            else:
                # Look for soft evidence or collective-deferred hard evidence.
                best_z = -math.inf
                for channel, _a, _f in _POINT_CHANNEL_SPECS:
                    slot = evidence[idx].get(channel)
                    if slot is None:
                        continue
                    z_val = float(slot["best_z"])
                    if bool(slot["hard"]):
                        status = "drift"
                        reason = (
                            f"collective_guild_cluster:{cand.guild_id} deferred to guild gate"
                        )
                        chosen_channel = channel
                        chosen_slot = slot
                        break
                    if bool(slot["soft"]) and z_val > best_z:
                        best_z = z_val
                        status = "drift"
                        reason = str(slot["rule"])
                        chosen_channel = channel
                        chosen_slot = slot
                if chosen_slot is None:
                    for channel, _a, _f in _POINT_CHANNEL_SPECS:
                        slot = evidence[idx].get(channel)
                        if slot is not None:
                            chosen_channel = channel
                            chosen_slot = slot
                            break
            if chosen_channel is None or chosen_slot is None:
                decisions[cand.colony_id] = PointAnomalyDecision(
                    colony_id=cand.colony_id, guild_id=cand.guild_id, channel="",
                    value=0.0, center=0.0, robust_z=0.0, cutoff=0.0,
                    status="accepted", scope="none", rule="no_screen_evidence",
                    reason="below screening cohorts",
                )
                continue
            slot = chosen_slot
            decisions[cand.colony_id] = PointAnomalyDecision(
                colony_id=cand.colony_id,
                guild_id=cand.guild_id,
                channel=chosen_channel,
                value=float(slot["value"]),
                center=float(slot["center"]),
                robust_z=float(slot["best_z"]),
                cutoff=float(slot["cutoff"]),
                status=status,
                scope=str(slot["scope"]),
                rule=str(slot["rule"]),
                reason=reason,
            )

        basis_tokens = tuple(sorted({th.basis for th in thresholds if th.scope != "absolute"}))
        if isolated_ids:
            mode = "adaptive_single_point_isolation"
        elif any("degenerate_scale_floor" in token for token in basis_tokens):
            mode = "adaptive_robust_with_scale_floor"
        elif basis_tokens:
            mode = "adaptive_robust_band"
        else:
            mode = "absolute_guard_only"

        return PointIsolationReport(
            tank_id=tank_id,
            cohort_size=len(rows),
            screened_colony_count=len(rows),
            adaptive_mode=mode,
            thresholds=tuple(thresholds),
            decisions={cid: decisions[cid] for cid in sorted(decisions)},
            isolated_colony_ids=tuple(sorted(isolated_ids)),
            isolated_by_channel={
                channel: tuple(sorted(ids))
                for channel, ids in isolated_by_channel.items()
                if ids
            },
            collective_guilds=tuple(sorted(collective_guilds)),
        )


def isolate_point_anomalies(
    candidates: Sequence[ColonyCandidate],
    policy: DriftGatePolicy | None = None,
    tank_id: str = "",
) -> PointIsolationReport:
    """Convenience facade for colony-level single-point anomaly isolation."""
    return AdaptivePointArbiter(policy=policy).screen(candidates, tank_id=tank_id)
