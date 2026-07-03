# BFO SCORECARD — pong (model: entity_jepa_pong.pt · seed C2 · PIXELS-ONLY)

**Continuant separation: 3/3 SEPARATED** (decorrelated off-diagonal gate, threshold gap≥0.3). The separation gate is folded into the continuant probe, so no entity counts as bound on a confounded diagonal.

Legend: ✓ separated+used · ~ separated(use weak) · ! entangled (confounded) · — N/A

decorrelation sanity: max |entity-position corr| = 0.17 (OK)

## CONTINUANTS (separation = decorrelated off-diagonal; the confound-robust binding status)
- ✓ **ball** — `SEPARATED+USED`  ·  decorrelated diag R²0.998 | SPECIALIZATION GAP +0.829 (corr-play diag would be ~1.0 — confound) | dynamics predictor 0.032 vs CV 0.047 (beats)
- ~ **paddle** — `SEPARATED (use weak)`  ·  decorrelated diag R²1.000 | SPECIALIZATION GAP +0.724 (corr-play diag would be ~1.0 — confound) | dynamics predictor 0.075 vs CV 0.060 (ties)
- ~ **opponent** — `SEPARATED (use weak)`  ·  decorrelated diag R²1.000 | SPECIALIZATION GAP +0.717 (corr-play diag would be ~1.0 — confound) | dynamics predictor 0.024 vs CV 0.017 (ties)

## ROLES — 1/1
- ✓ **effector** — `USED`  ·  action→displacement detector lands on the true effector (G-seed 100%); action routed to the discovered effector slot.

## Notes
- The decorrelated separation gate is the institutionalized control vs the *-tracks-ball confound (opponent-tracks-ball here). On CORRELATED play every continuant's diagonal is ~1.0 and meaningless; the gap above is measured where inter-entity positions are uncorrelated (sanity corr shown).
- Adopted perception channel: C2 (configurable; `SEED_MODE`).
- OCCURRENTS/PARTICIPATIONS (bounces, scoring) not probed here — Pong has no field; this card focuses on the continuant-separation result that the portability work turned on.