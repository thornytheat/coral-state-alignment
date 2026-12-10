"""Typed data contracts for marine aquarium coral-colony candidate ingestion."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ColonyCandidate:
    """Single coral-colony telemetry candidate submitted for reef biotope planning."""

    colony_id: str
    guild_id: str
    gallery_zone: str
    acclimation_day: int
    par_umol: float
    alkalinity_dkh: float
    salinity_psu: float
    flow_cms: float
    thermal_stress: float
    allelopathy_score: float
    biotope_affinity: float
    rank_features: tuple[float, ...]
    is_quarantined: bool = False
    is_padding: bool = False
    specimen_weight: float = 1.0
    # Monotonic report/sequence version for multi-day re-reports of the same
    # individual. 0 means "not supplied"; acclimation_day remains the primary
    # causal version coordinate.
    report_version: int = 0

    def canonical_sort_key(self) -> tuple[str, str, int, str]:
        """Deterministic key independent of upstream sensor arrival order."""
        return (self.guild_id, self.gallery_zone, self.acclimation_day, self.colony_id)

    def report_version_key(self) -> tuple[int, int, str]:
        """Order-independent precedence key for same-colony re-reports.

        Later acclimation days carry the newer husbandry state; an explicit
        monotonic report sequence breaks same-day ties; the canonical payload
        fingerprint is a final deterministic tie-break so shuffling arrival
        order never changes which record wins.
        """
        return (int(self.acclimation_day), int(self.report_version), self.canonical_fingerprint())

    def canonical_fingerprint(self) -> str:
        """Stable content fingerprint used as the final duplicate tie-break."""
        import hashlib
        import json

        payload = [
            self.colony_id, self.guild_id, self.gallery_zone, self.acclimation_day,
            repr(self.par_umol), repr(self.alkalinity_dkh), repr(self.salinity_psu),
            repr(self.flow_cms), repr(self.thermal_stress), repr(self.allelopathy_score),
            repr(self.biotope_affinity), repr(self.specimen_weight), int(self.report_version),
            [repr(v) for v in self.rank_features],
        ]
        return hashlib.sha256(
            json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        ).hexdigest()


@dataclass(frozen=True)
class GallerySliceRequest:
    """Request specification for causal windowing and gallery slicing."""

    tank_id: str
    cutoff_day: int
    candidates: tuple[ColonyCandidate, ...]
    allowed_guilds: frozenset[str] = field(default_factory=frozenset)
    deduplicate_by_id: bool = True
    expected_feature_dim: int | None = None


@dataclass(frozen=True)
class SliceAuditStats:
    """Accounting breakdown of accepted vs filtered colony candidates."""

    raw_count: int
    accepted_count: int
    future_excluded_count: int
    quarantined_excluded_count: int
    padding_excluded_count: int
    invalid_excluded_count: int
    duplicate_excluded_count: int
    guild_excluded_count: int


@dataclass(frozen=True)
class IngestedBatchSlice:
    """Causally filtered, unmasked, canonically ordered coral-colony slice."""

    tank_id: str
    cutoff_day: int
    active_candidates: tuple[ColonyCandidate, ...]
    guild_counts: dict[str, int]
    audit: SliceAuditStats
    canonical_digest: str
