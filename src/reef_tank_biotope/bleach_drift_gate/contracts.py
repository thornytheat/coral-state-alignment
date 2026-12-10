"""Data contracts for thermal-bleaching outlier gating and extreme-logit normalization."""

from __future__ import annotations

from dataclasses import dataclass


class StaleRevisionError(ValueError):
    """Raised when a guild bundle arrives with a superseded husbandry revision or fence."""


@dataclass(frozen=True)
class DriftGatePolicy:
    """Thresholds controlling outlier guild attenuation and quarantine."""

    soft_thermal_threshold: float = 1.6
    hard_thermal_threshold: float = 3.2
    soft_allelopathy_threshold: float = 1.4
    hard_allelopathy_threshold: float = 2.8
    mad_z_soft_threshold: float = 2.5
    mad_z_hard_threshold: float = 4.5
    min_attenuation_factor: float = 0.15
    logit_temperature: float = 1.0

    # --- Colony-level single-point isolation with system-adjudicated bands ---
    # The guild gate sees guild means, so one abruptly heated/allelopathic
    # colony inside a large healthy guild is diluted and bypasses detection.
    # The point arbiter screens individual records against the tank-wide and
    # within-guild robust distribution and isolates the single point only.
    point_isolation_enabled: bool = True
    point_screen_tank_wide: bool = True
    point_screen_within_guild: bool = True
    point_min_cohort_size: int = 4
    point_min_guild_cohort_size: int = 2
    point_mad_z_soft: float = 4.0
    point_mad_z_hard: float = 6.0
    # Minimum robust scale (1.4826 * MAD) per stress channel so a perfectly
    # consistent cohort (MAD == 0) still has a finite adjudication scale.
    point_thermal_scale_floor: float = 0.05
    point_allelopathy_scale_floor: float = 0.05
    # Catastrophic absolute guards: a reading at/above these is isolated even
    # when the robust band is widened by a variable cohort.
    point_abs_thermal_isolate: float = 2.6
    point_abs_allelopathy_isolate: float = 2.2
    # A point is treated as a *collective* guild hotspot (left to the guild
    # gate) when another same-guild peer clears this robust-z peer band.
    point_cluster_peer_z: float = 4.0
    # Extra adaptive widening of the z cutoff for very small cohorts, where
    # robust estimates are unstable: cutoff = z_hard + small_cohort_bonus.
    point_small_cohort_bonus: float = 1.5
    point_small_cohort_reference: int = 12


@dataclass(frozen=True)
class GuildGateDecision:
    """Per-guild gating outcome before ranking gradient accumulation."""

    guild_id: str
    status: str  # "accepted" | "attenuated" | "quarantined"
    attenuation_factor: float
    raw_logit: float
    normalized_weight: float
    thermal_stress: float
    allelopathy_score: float
    reason: str


@dataclass(frozen=True)
class NormalizedWeightMap:
    """Overflow/underflow-safe normalized probability map across active guilds."""

    weights: dict[str, float]
    max_shifted_logit: float
    log_normalizer: float


@dataclass(frozen=True)
class GatedGuildBundle:
    """Audited, revision-fenced guild weight allocation for downstream ranking steps."""

    tank_id: str
    husbandry_revision: int
    fence_epoch: int
    decisions: dict[str, GuildGateDecision]
    effective_weights: dict[str, float]
    quarantined_guilds: tuple[str, ...]
    attenuated_guilds: tuple[str, ...]
    weight_map: NormalizedWeightMap


@dataclass(frozen=True)
class AdaptiveChannelThreshold:
    """System-adjudicated robust band for one stress channel in one scope."""

    channel: str
    scope: str
    cohort_size: int
    center: float
    mad: float
    robust_scale: float
    z_soft_cutoff: float
    z_hard_cutoff: float
    absolute_cutoff: float
    basis: str  # "robust_mad" | "degenerate_scale_floor" | "small_cohort"


@dataclass(frozen=True)
class PointAnomalyDecision:
    """Per-colony point-gate verdict for the worst offending stress channel."""

    colony_id: str
    guild_id: str
    channel: str
    value: float
    center: float
    robust_z: float
    cutoff: float
    status: str  # "accepted" | "drift" | "isolated"
    scope: str
    rule: str
    reason: str


@dataclass(frozen=True)
class PointIsolationReport:
    """Audit result of colony-level single-point anomaly screening."""

    tank_id: str
    cohort_size: int
    screened_colony_count: int
    adaptive_mode: str
    thresholds: tuple[AdaptiveChannelThreshold, ...]
    decisions: dict[str, PointAnomalyDecision]
    isolated_colony_ids: tuple[str, ...]
    isolated_by_channel: dict[str, tuple[str, ...]]
    collective_guilds: tuple[str, ...]

    def isolated_set(self) -> frozenset[str]:
        """Return the immutable set of colony ids that must contribute zero."""
        return frozenset(self.isolated_colony_ids)

    def is_isolated(self, colony_id: str) -> bool:
        return colony_id in self.isolated_colony_ids
