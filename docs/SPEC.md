# API & Data Contract Specification

## 1. Core Candidate Record (`ColonyCandidate`)

| Field | Type | Constraints | Description |
| --- | --- | --- | --- |
| `colony_id` | `str` | non-empty | Unique coral specimen identifier |
| `guild_id` | `str` | non-empty | Taxonomic/functional guild key (e.g., `sps_acropora`) |
| `gallery_zone` | `str` | default `"main_reef"` | Exhibit sub-zone label |
| `acclimation_day` | `int` | `>= 0` | Acclimation day index checked against `cutoff_day` |
| `par_umol` | `float` | finite | Photosynthetically active radiation (umol/m^2/s) |
| `alkalinity_dkh` | `float` | finite | Carbonate alkalinity in dKH |
| `salinity_psu` | `float` | finite | Salinity in PSU |
| `flow_cms` | `float` | finite | Local flow velocity in cm/s |
| `thermal_stress` | `float` | finite | Thermal stress index |
| `allelopathy_score` | `float` | finite | Chemical competition index |
| `biotope_affinity` | `float` | finite | Baseline habitat compatibility score |
| `rank_features` | `list[float]` | finite, fixed dim (default 4) | Feature vector for linear biotope ranker |
| `is_quarantined` | `bool` | default `false` | Quarantine hold flag (zero contribution when true) |
| `is_padding` | `bool` | default `false` | Alignment padding flag (zero contribution when true) |
| `specimen_weight` | `float` | `> 0` | Positive colony biomass/size weight |

## 2. HTTP Endpoints

All responses use `application/json; charset=utf-8`.

### `GET /healthz`
Returns `200 OK` with `{"status": "ok", "service": "reef-tank-biotope", "journal_mode": "..."}`.

### `GET /routes`
Returns `200 OK` with `{"routes": [...]}` listing every registered method, path, and summary.

### `POST /api/v1/reef/commit`
Request JSON:
```json
{
  "tank_id": "atoll-lagoon-01",
  "idempotency_key": "cycle-2026-001",
  "expected_revision": 0,
  "cutoff_day": 45,
  "microbatch_size": 3,
  "candidates": []
}
```
Responses:
- `200 OK`: Commit metadata (`revision_id`, `fence_epoch`, `deduplicated`, `guild_digest`, `weights`, `quarantined_guilds`, `effective_weights`). The response additionally carries `isolated_colonies` (colony ids removed by the adaptive single-point gate), `replaced_colony_ids` (same-individual re-reports that superseded an older version), and `point_isolation` (adaptive bands, verdicts, and audit thresholds).
- `400 Bad Request`: Malformed JSON or missing/invalid fields.
- `409 Conflict`: Optimistic concurrency mismatch, stale revision/fence, or idempotency key reused with conflicting payload digest.

### `GET /api/v1/reef/revisions?tank_id=<tank_id>`
Returns `200 OK` with `active_revision`, `fence_epoch`, `active_weights`, `revisions[]`, and `holds[]`.

### `POST /api/v1/reef/rollback`
Request JSON: `{"tank_id": "...", "target_revision": 1, "reason": "..."}`.
Returns `200 OK` with `from_revision`, `restored_revision`, `previous_fence_epoch`, `new_fence_epoch`, `invalidated_revisions`, `invalidated_commits`, and `restored_weights`. Returns `404` if revision does not exist or `409` on invalid forward rollback.

### `POST /api/v1/reef/retract`
Request JSON: `{"tank_id": "...", "idempotency_key": "...", "reason": "..."}`.
Returns `200 OK` with `retracted_guilds`, `removed_empty_guilds`, `retracted_colony_count`, `remaining_colonies`, and `post_retraction_digest`. Returns `404` if commit key is unknown or `409` if already retracted/rolled back.

### `POST /api/v1/reef/parity`
Request JSON: `{"tank_id": "...", "cutoff_day": 60, "candidates": [...]}`.
Runs the six-topology parity verification (full / single-item / microbatch / shuffled / guild-sharded / padded-masked) over the uploaded manifest with the same adaptive point isolation and latest-version resolution as the commit path. Returns `200 OK` with `passed`, `all_digests_exact_match`, `max_weight_drift`, `baseline_digest`, and per-scenario digests, weights drift, quarantined guilds, and isolated colony ids.

## 3. SQLite WAL Tables (`aquarium_wal_store`)

- `tank_fences`: Tracks active revision pointer and monotonic `fence_epoch` per `tank_id`.
- `aquarium_revisions`: Immutable version checkpoints with parent pointer, step index, serialized weights, and canonical guild digest.
- `biotope_commits`: Idempotent commit log storing payload digest, guild IDs, canonical candidate payload, and lifecycle status (`committed` / `retracted` / `rolled_back`).
- `bleach_holds`: Audit ledger for quarantined guilds, late retractions, and operator rollbacks.

## 4. CLI Subcommands

- `python3 -m reef_tank_biotope.cli demo`
- `python3 -m reef_tank_biotope.cli bench --items 240 --batches 12`
- `python3 -m reef_tank_biotope.cli load-check --items 1000 --max-seconds 3 --max-memory-mb 64`
- `python3 -m reef_tank_biotope.cli fault-replay`
- `python3 -m reef_tank_biotope.cli serve --host 127.0.0.1 --port 8080 --db :memory:`

`load-check` processes a deterministic 1000-record exhibit manifest containing one
hidden single-point thermal spike and a same-individual multi-day re-report,
prints the measured elapsed time and tracemalloc/RSS peak memory, and exits
non-zero unless the 3 s / 64 MiB budgets and both isolation/replacement
checks pass. `bench` output additionally includes `within_time_budget`,
`within_memory_budget`, and `budget_passed` against the same limits.

## 5. Invariant Semantics for Single-Point Isolation and Re-Replacing Reports

1. **Colony-level point gate (`bleach_drift_gate.AdaptivePointArbiter`)**: after
   causal/mask filtering, each stress channel (`thermal_stress`,
   `allelopathy_score`) is adjudicated per tank-wide and within-guild scope
   from the observed median and MAD (`1.4826 * MAD` robust scale, with an
   instrument-resolution floor when the cohort is perfectly consistent and a
   small-cohort z widening). A colony is isolated (zero contribution,
   `severity='point_quarantine'` hold) when it clears the adaptive hard band
   or the absolute catastrophic guard and is the *single* extreme in its
   guild; a cluster of co-stressed colonies is left to the guild-level
   quarantine gate. The band is therefore data-adjudicated: tight stable tanks
   detect modest jumps while broad healthy cohorts are not false-flagged.
2. **Latest-report replacement (`tank_spec_ingest` + `pipeline`)**: duplicate
   `colony_id` rows inside one manifest resolve to the record with the greatest
   content version `(acclimation_day, report_version, canonical fingerprint)`,
   independent of input order. Across commits the pipeline resolves the semantic
   version `(acclimation_day, report_version)` over all active WAL payloads
   (newer day/sequence wins; equal-version corrections follow ledger commit
   order), then reduces the whole authoritative cohort through the
   shard-invariant kernel, so a late newer re-report replaces the old state
   (including removing its prior contribution), while an older late report
   cannot clobber newer data. Retraction and rollback rebuild this same view.
3. **Shard / concurrency parity**: serial sharded commits, one-shot full-batch
   commits, and thread-concurrent commits that retry `OptimisticConflictError`
   against the live revision converge on the same canonical guild digest
   (verified by `ReefParityProbe.verify_concurrent_commit_parity` and the
   `fault-replay` check `concurrent_shard_version_parity_ok`).

## 6. Future Contract Extensions

1. Versioned pagination cursor for `GET /api/v1/reef/revisions` when revision history exceeds thousands of cycles.
2. ~~Optional `POST /api/v1/reef/parity` endpoint~~ Implemented as `POST /api/v1/reef/parity`.
