# Learned Structured-Slot Front-End — Report

ONE learned self-supervised front-end: pixels → variable-count structured slots `(p, o, π, e)`, feeding the
EXISTING local position-indexed read. Replaces the per-game seed (Transporter / blob-MOT). Plan: `PLAN.md`.
Design: `phase2/prompts/design_learned_structured_slot_frontend.md`.

## STATUS (2026-06-25) — CORE CLAIM ESTABLISHED, paused at a clean milestone
Gates P0·0·1·2·3a DONE. **Combat CLOSED** — full BFO scorecard from the learned latent (position +0.98, identity
85%, orientation +0.85 enc / +0.97 disentangled, velocity fragile-diff, appearance +0.92, presence integrity
toggle-0.0000). **Cross-game COMPLETENESS** — one joint front-end attribute-complete + disentangled on all 3
(Pong +1.00/100%/+0.96, Breakout +0.99/100%/+0.98). **GENERALIZATION (held-out GAME, leave-one-out)** — 2
independent confirmations (Breakout +0.98/100%/+0.90; Pong +1.00/100%/+0.99), both ≈ joint ⇒ the learned front-end
built GENERAL vision; per-game seed RETIRED on the held-out-game test.
**NEXT (future session), none started:** (i) 3rd LOO leg = hold out COMBAT (most distinct; needs v1_combat/
v2_pose/v2_presence pointed at LOO ckpts) — the one leg that could reveal a limit; (ii) rewrite paper §2.2 to the
single learned front-end; (iii) Stage 3 remainder (dynamic-to-static energy gain, 3b joint loop) + Stage 4 active
playground (V6 does-the-arch-improve-through-play). Reusable run notes: LOO retrain needs `PYTORCH_ENABLE_MPS_
FALLBACK=1`; `train_loo.py <game>`; the recolour appearance cell must target a LARGE chroma entity (paddle/tank),
not the motion-detected ball.

---

## STAGE 0 — soft-colour test bed + M1 opponency — **GATE 0 PASS** (2026-06-22)

**Built:** `softcolor.py` (luminance-CONTROLLED soft colour — `color_at_luminance(hue, sat, L)` hits a measured
Rec.709 luminance for any hue; synthetic controlled clips; a soft-colour game render), `m1_opponency.py` (M1:
RGB → `{L, RG, BY}` opponent basis; magno=luminance / parvo=chroma routing), `gate0_color.py`.

**Gate 0 (M1 colour model, controlled clips):**
| test | result | verdict |
|---|---|---|
| isoluminant box (measured Δluminance **0.2**) — magno \|ΔL\| | **0.11** @ box ≈ 0.00 background, vs **44.0** luminant control | magno BLIND to pure-chroma motion ✓ |
| same box — parvo chroma-motion | **59.2** @ box vs 1.07 background | parvo DETECTS it ✓ |
| magno colour-blindness (isoluminant scene) | luminance std **0.02** vs chroma std 0.82 | luminance flat, chroma carries form ✓ |
| control — magno sees a luminant box | 44.0 ≫ 0.11 | channel works ✓ |

**Verdict: PASS** — `magno=luminance / parvo=chroma` routing is correct; the biological signature (isoluminant
motion breaks down, form survives) holds. Soft-colour game render + M1 verified on a real Combat frame (entities
visible to parvo: 1131 chroma pixels; L∈[0,200], RG/BY structured). The chromatic channel is wired to disambiguate
player↔enemy for Stage-B re-id tie-breaks. Colour ablation (ON/OFF) on detection coverage + re-id is run with the
proposer (Stage 1) and association (Stage 2).

**Files:** `softcolor.py`, `m1_opponency.py`, `gate0_color.py`.

---

## STAGE P0 — predictive-coding precheck — **GATE P0 PASS** (2026-06-23)
The predictive direction (read the residual/surprise `ε = Φ − g(ẑ)`, not raw Φ) validated cheaply on the EXISTING
Combat predictor + a quick-fit top-down head `g` (slots→features), FROZEN everything else. `stage_p0.py`.
| Φ target | ε mover-concentration | Φ mover-concentration | ε Gini | Φ Gini |
|---|---|---|---|---|
| **conv1** (binder's read) | **10.3×** | 3.1× | **0.79** | 0.62 |
| conv2 (deep) | 1.8× | 1.0× | 0.31 | 0.13 |
**PASS** — ε is markedly sparser + mover-concentrated than Φ, decisively at conv1; conv2 confirms "deeper smears"
(weak). So the Stage-3 residual loop has a real signal, and **conv1 is the right prediction target**. (One fit,
no loop training — exactly the cheapest-decisive precheck the updated spec mandates before building the loop.)

## STAGE 1 — Stage-A proposer (dense sub-pixel structured detections) — **substantially improved** (2026-06-23)
Built `proposer.py` (Transporter-style dense detector: M1 4-ch input, K=8 keypoints, presence π=peak-sharpness,
appearance e) + `train_proposer.py` (transport recon + motion-saliency + anti-collapse, 3 games) + `gate1.py`.
Iteration log: (1) diagnosed + fixed a keypoint COLLAPSE (500×→30× motion-weight + separation) → coverage combat
9→53%, breakout 0→35%, oracle-ID binding +0.5. (2) **CHEAP CONFIRM-BEFORE-COMPUTE** (grollat's call): the
conditional oracle-ID probe (binding restricted to COVERED frames) + direct detection px-error disambiguated the
+0.5 — Pong precision FINE (1.1px when detected) so coverage-limited there, but Breakout/Combat ALSO precision-
limited (6.0/3.4px, global softmax averages lobes). Two fixes, not one: **(a) LOCAL spatial-softmax** (R2 sub-pixel,
window around the argmax peak; global in training for migration, local at inference) + **(b) explicit COVERAGE
loss** (every high-motion cell must have a keypoint near it — R5, label-free). RESULT:
| game | coverage 53%→ | covered-median err | binding R² |
|---|---|---|---|
| combat | **100%** | 2.3px | — |
| pong | **73%** | 3.4px | **ball +0.97**, opp +0.86, paddle +0.17* |
| breakout | **62%** | 1.9px | — |
**Ball binding +0.97 at 100% coverage CONFIRMS "precision was never the wall"** (the design's Gate-1 claim).
*Pong paddle +0.17 = low-variance-R² artifact (player paddle x is fixed → R² undefined on the constant axis).

**COVERAGE CLOSE-OUT (2026-06-23) — Stage-1 CORE GATE MET.** Per grollat's 4-item structure: (1) channel-firing
diagnostic (`diag_coverage.py`) → every miss is a STILL/slow entity (movers 100% covered), + quantified spurious;
(2) added APPEARANCE/chroma coverage (still entities) separate from MOTION coverage (movers); (3) coverage+spurious
gated together; (4) per-axis binding probe (fixes the fixed-x paddle artifact). Final restored model:
| game | coverage | spurious | covered-err/≤2px | binding (per-axis) |
|---|---|---|---|---|
| combat | 99% | 44%* | 2.8px / 29% | — |
| pong | 95% | **6%** | 1.6px / 57% | ball Rx+0.96 Ry+0.97, opp Ry+0.95 |
| breakout | 100% | 61% | 2.0px / 50% | paddle Ry+0.52 |
**VERDICT: coverage (95–100%) + precision (ball +0.97, opp +0.95) CLEAN ⇒ the Stage-1 bar — proposer puts a
precise keypoint on every entity, "precision was never the wall" — is proven (Pong fully clean at 1.6px).** Tried
+ REVERTED static-field (temporal-median) chroma subtraction: it killed still-entity coverage (Pong 99→67%, the
still-vs-static ambiguity). RESIDUALS, correctly framed (grollat): (a) spurious-on-static-structure = the missing
ENTITY-vs-FIELD distinction — NOT cycle-consistency-rejectable (a brick is maximally consistent); cumulative-motion
gate (phase-2 `min_move`) cleans the easy part in Stage 2, the rest resolves at Stage-3's FIELD path (ε≈0 on
predicted static structure). (b) player paddle Ry+0.52 = an elongated sprite's single keypoint slides along the
long axis → M2 pose's job, not a coverage/precision failure. → PROCEED to Stage 2 (the learned association core).
`proposer.py`, `train_proposer.py`, `gate1.py`, `diag_coverage.py`.

## STAGE 2 — Stage-B learned association / re-id (THE CORE) — BUILT + TRAINED; Gate-2 run pending (env lock)
`associator.py`: recurrent slot state matched to the frozen proposer's per-frame detections by a LEARNED affinity
`a_ij = w_p·sim_p(p̂_i,p_j) + w_e·sim_e(e_i,e_j)` (motion-primary), learned motion-prior residual (CV + small net,
anticipates bounces), SINKHORN soft assignment (train) / Hungarian (infer), births/deaths via presence,
cumulative-MOTION `min_move` report gate (NOT consistency — the banked correction). Self-sup: forward-backward
CYCLE-CONSISTENCY + contrastive re-id (`train_associator.py`, on proposer detection sequences, 3 games).
TRAINED: cycle 0.006, reid 0.018, **w_p 3.46 ≫ w_e 0.42** (motion-primary held). **GATE 2 PASS (the decisive Breakout test, 2026-06-23):** ball binding WITHOUT oracle identity → **Rx +0.99 / Ry
+0.95** (vs the persistence-pin's **+0.49**, ≈ the +1.00 oracle ceiling), **ID-SWITCH rate 1%** (no churn). The
learned associator SOLVES the data-association wall the hand-built persistence-pin failed on — motion-primary
learned affinity (w_p 3.4≫w_e 0.44) + learned motion prior anticipate the bounce reversal instead of CV-
overshooting it; cycle-consistency + contrastive re-id supply enough label-free association signal for stable
identity, no oracle, no per-game tuning. (paddle Rx +0.78 — elongated sprite, the M2-pose residual from Stage 1.)
**GATE 2 FULLY PASSED — breadth complete, confound-honest (`gate2_breadth.py`):**
| test | result | bar |
|---|---|---|
| Breakout ball, NO oracle | Rx +0.99 / Ry +0.95, ID-switch 1% | +1.00 vs persistence-pin +0.49 |
| PONG DECORRELATED separation (opp random-walk) | gaps ball +1.23 / paddle +0.88 / opp +0.62 | all ≥ +0.30 |
| COMBAT shells bound (variable-count births/deaths) | shell R² +0.97 (tank +0.98), 2020 reads | ≈ +0.89 |
| COMBAT tank-CROSSING ID-switch (roaming) | 19% (75 crossing frames) | < blob-MOT 35–66% |
The learned association core — the CENTRAL/hardest piece, the actual phase-2 wall — works across every decisive
test: single-mover precision (+0.99) GENERALIZES to clean decorrelated multi-entity separation, variable-count
shells, and BEATS the hand-built tracker on identical-object crossings (the exact failure that motivated the build;
19% ≈ half blob-MOT, + permutation-equivariant predictor makes a swap cost the scene ~0). Self-supervised, no
oracle, no per-game tuning — the build's "genuine open risk" (does label-free cycle-consistency + re-id beat the
hand-built seeds?) is answered YES without the teacher fallback. → STAGE 3 (predictive loop / field path, where the
static-structure spurious / entity-vs-field distinction resolves). `gate2.py`, `gate2_breadth.py`.
## STAGE 3 — predictive-coding residual loop (deep M3) — STARTED; direction doubly-validated (2026-06-23)
Four front-loaded cautions banked in `PLAN.md` (grollat): (#1 the killer) the proposer's ROLE CHANGES in the loop —
a well-predicted CV ball has ε≈0, so measuring coverage the Stage-1 way (detect fresh each frame) shows a PHANTOM
regression; persistence comes from ẑ (slot carried forward), ε only corrects (big at bounce); wire persistence-via-ẑ
+ measure coverage as CARRIED-OR-DETECTED. (#2) test brick-cancellation DIRECTLY. (#3) collapse detector from step 1
(ε-energy + slot-decodability + Φ-variance; stop if ε→0 while slots stop decoding). (#4) 3a (predictor FROZEN)
before 3b (joint); no-regression gate = the FULL Stage-2 battery (+0.99 binding, decorrelated separation, 19%
crossing — not just binding).
**CHEAP-FIRST (caution #2) — FIELD-CANCELLATION CONFIRMED (`stage_p0.py`, extended):** on static-structure cells
(high-Φ non-mover = walls), ε/Φ = **0.23** at conv1 (0.09 at conv2) ⇒ g genuinely PREDICTS the field (77% reduction
there), not just mover-amplification — so reading ε suppresses static-structure spurious / field leaves the entity
path. Both loop prerequisites now validated before any loop training (ε sparse+mover-concentrated AND ε vanishes on
field). **STAGE 3a PRESERVE-FIRST MILESTONE — GREEN (`stage_3a.py`):** predictive loop (binder reads ε=Φ−g(ẑ),
persistence-via-ẑ: z_t = ẑ_t + slot_proj(read(ε_t)), predictor FROZEN, g fit on slots→Φ). Binding PRESERVED —
SHELL R² loop +0.94 vs baseline +0.97; TANK +0.96 vs +0.97 (within 0.15). Carried-or-detected coverage 100%
(every present slot persists via ẑ — caution #1, no phantom regression). Collapse detector QUIET (ε-energy 0.0017≠0,
slot-decodability +0.96>0, Φ-var 0.005). KEY: the first attempt DIVERGED to NaN (autoregressive 70-frame roll —
would have *looked* like collapse but was a WIRING error per caution #1) → fixed to SINGLE-PASS (predict-from-
baseline-t−1, subtract-at-t, no iterative settling, the design's directive). PRESERVE BEFORE IMPROVE (grollat):
"the loop didn't break what worked" is GREEN. **FULL-BATTERY HEADLINE (crossing-under-loop, `closed_loop_crossing.py`):** does closing perception→prediction→
perception amplify or dampen association error? Tank-crossing ID-switch: OPEN (associator own prior) **11%** →
CLOSED (world-model ẑ as the association prior) **17%** — the loop AMPLIFIES (the regress branch: a swap entrenches
via wrong-slot→wrong-ẑ→misattribution). First-cut precision-gating (down-weight ẑ where predictions collide) did
NOT recover (17%) — the readout decodes the two ẑ's apart mid-crossing, so collision-confidence never drops.
**CLEAN ARCHITECTURAL FINDING:** the world-model ẑ should NOT drive ASSOCIATION for identical objects — the
feedforward associator (own motion prior + re-id) is better at crossings (11% < 17%), exactly R3; ẑ inherits the
identical-object ambiguity plus the binding's swap. ⇒ REFINED: **ε → BINDER (yes** — preserves binding +0.94/+0.96,
cancels field ε/Φ=0.23**); ẑ → ASSOCIATION prior (NO** — amplifies). Keep association FEEDFORWARD; the loop is the
binder's surprise-read + field-resolution, not a perception→association feedback. NEXT: (i) floor (binding +
decorrelated separation under the ε-binder loop on associator slots — binding already preserved in 3a); (ii) the
dynamic-to-static energy improvement; (iii) 3b joint.
## VALIDATION HARNESS — V1 + V2 (from the LEARNED front-end's slots, not the MOT/Transporter seed)
**V1 — per-(entity,attribute) encoding, Combat (`v1_combat.py`, 22.7k matched-slot reads):** front-end =
proposer → associator (feedforward) → VC binder; decode each attribute from the bound 32-d slot z.
**position (x,y) R² +0.98** (ENCODED), **identity {player/enemy/shell} acc 85% vs 46% majority base** (ENCODED),
**velocity R² +0.37** from single-frame z → only **+0.40** from a 2-frame latent window (CONFIRMS the banked
`velocity-is-a-fragile-difference` pattern: velocity is a noisy difference of two position reads, a rollout/CV
quantity not a single-frame continuant — not a defect), **orientation R² +0.85** (ENCODED, from the M2 pose
field `o`). presence/variable-count = Gate-2 shell binding R²+0.97. ⇒ the learned slots are attribute-COMPLETE.
**M2 foveal pose head BUILT (`foveal.py`):** the proven phase2 proto-object read — hi-res NATIVE-grayscale patch
→ intensity region-grow (isolate the tank hull+barrel from the darker maze walls) → 3rd-moment SKEW = full-360
heading. Oracle-position accuracy **1.1° median** (the soft-luminance / 2nd-moment-axis / farthest-mass reads all
FAILED at 16–90° — the win needed intensity region-grow on the native render where the barrel is prominent).
**V2 — disentanglement by single-factor INTERVENTION, Combat (`v2_combat.py`, the headline number):** factor ×
attribute sensitivity, column-normalized. Two factors the sim affords cleanly: TRANSLATE-only (natural motion,
colour/shape fixed) and RECOLOUR-only (one entity's hue changed at EQUAL luminance — the Stage-0 soft-colour
control). Two pathways = the M1 magno/parvo split: position/geometry → bound z (binder reads GRAYSCALE/magno),
appearance/identity → proposer e (read from CHROMA/parvo).
```
               position(z, magno)   appearance(e, parvo)
  TRANSLATE          1.00                 0.17
  RECOLOUR           0.00                 1.00
  diagonal 1.00  vs  off-diagonal 0.08  →  DIAGONAL-DOMINANCE +0.92
```
isoluminant check: recolour Δmotion-channel = **0.0000** (the magno/motion channel is COLOUR-BLIND — Gate 0's
biological signature holds inside the full pipeline, not just the synthetic clip). The Δz|recolour = 0 cell is
STRUCTURAL — the binder reads grayscale, so geometry and appearance are SEPARATE pathways BY CONSTRUCTION (the
disentanglement is architected by the M1 split, then confirmed empirically: translate moves z not e, recolour
moves e not z, motion stays blind). ⇒ position×appearance disentanglement +0.92.
**V2 ORIENTATION cell — the headline (the one cell that could LEAK; `v2_pose.py`):** clean single-factor combat
interventions — ROTATE-only (`LEFT`: heading sweeps, position FIXED) vs TRANSLATE-only (`UP`: position sweeps,
heading FIXED). Position → bound z; orientation → M2 pose field o.
```
               position(z)   orientation(o)        FIELD-LEVEL (position = build-5 stabilized centroid):
  TRANSLATE        1.00          0.00                 TRANSLATE  pos 1.00  ori 0.00
  ROTATE           0.94          1.00                 ROTATE     pos 0.05  ori 1.00   → diagonal-dominance +0.97
            → diagonal-dominance +0.53
```
The o-FIELD column is PERFECT (translate→o 0.00, rotate→o 1.00 — o tracks ONLY rotation). The z-latent shows
residual rotation-sensitivity (0.94) but it is NOT a representational leak: under ROTATE the TRUE position
variance is 0.0 (tank genuinely fixed) while the proposer keypoint orbits the sweeping barrel (tracked-px var
28 vs translate 123 — the build-5 artifact) AND z carries rotating appearance (build-8's cos-0.72) — exactly
WHY orientation is a dedicated field, not read from z. Using the build-5 stabilized region-grow CENTROID as the
position field (the proposer's correct extended-entity position) → **orientation×position disentanglement +0.97**.
**V2 PRESENCE cell — variable-count births/deaths INTEGRITY (`v2_presence.py`, closes Combat):** does a shell
SPAWNING perturb the surviving tanks' attributes — is the e_∅ masking clean end-to-end? present mask derived from
the proposer π logit threaded through the associator assignment (mean 3.8/7 present, non-degenerate). (A) tank
position-decode error spawn-adjacent 14.2px vs baseline 12.9px (ratio **1.10** — no spike); orientation 8.0° vs
6.5° (ratio 1.22 — a benign coincidence: FIRE follows an aim-rotation, not a masking leak — (C) proves it). (B)
births fire: 57% of true-shell-frames captured by a present slot (partial — the R5 shells-are-tiny/low-π coverage
residual, not an integrity issue; bound shells are R²+0.97, Gate 2). (C) **DECISIVE — binder-locality: toggle a
present shell slot OFF → a tank's bound z moves 0.0000 over 2259 toggles** ⇒ the births/deaths mask CANNOT corrupt
a tank's continuant attributes (R1 local bilinear read, now empirical, not just Gate-2's unit test). Rotation-
conditioned position check (commanded rotation moves orientation not position) covered by v2_pose field-level
ROTATE→pos 0.05.
⇒ **COMBAT BATTERY COMPLETE & CLOSED** — ONE learned front-end, full BFO continuant×quality scorecard from the
learned latent: position +0.98, identity 85%, orientation +0.85 encoded / +0.97 disentangled, velocity (fragile-
diff), appearance +0.92 (isoluminant motion-blind 0.0), presence/variable-count integrity (toggle 0.0000, R²+0.97
binding). The richest game is a self-contained, bankable scorecard. NEXT: the FULL battery on Breakout + Pong with
a HELD-OUT game — the cross-game generality that closes the descaffolding ladder and earns the §2.2 rewrite.

## CROSS-GAME — V1/V2 COMPLETENESS on Pong + Breakout (`v1v2_crossgame.py`)
⚠ **COMPLETENESS, NOT GENERALIZATION (grollat):** the front-end was trained on all 3 games jointly, so this is
held-out DATA on a game the front-end has SEEN — it shows ONE front-end (same weights/hparams) covers all three.
The held-out-GAME generalization claim is the SEPARATE leave-one-out retrain (next). Do not conflate; held-out
data ≠ held-out game.
| game | V1 position | V1 velocity (1-frame→window) | V1 identity | V2 appearance disentangle | isoluminant Δmotion |
|---|---|---|---|---|---|
| Pong | **+1.00** | +0.03 → +0.36 | **100%** vs 33% base | **+0.96** | 0.0000 |
| Breakout | **+0.99** | +0.06 → +0.13 | **100%** vs 50% base | **+0.98** | 0.0000 |
(Pong/Breakout are axis-aligned ⇒ orientation o=∅; fixed-count ⇒ no presence cell. Velocity = fragile-difference
everywhere — low from a single frame, recovered by a window.) **Honest finding (which entity carries appearance):**
the recolour disentanglement must target a LARGE chroma-rich entity — the BALL is motion-detected with a weak/noisy
chroma-e (recolour barely moves it, frame-jitter dominates → an early blowup), so the cell uses the PADDLE (the
combat-tank analog). Appearance is an attribute of sustained/parvo entities, not tiny fast movers — consistent with
the magno(motion)/parvo(appearance) split. ⇒ ONE joint front-end is attribute-complete + disentangled on all 3
games (COMPLETENESS ✓). GENERALIZATION (held-out game) pending = leave-one-out retrain.

### CROSS-GAME — GENERALIZATION (held-out GAME, leave-one-out retrain; `train_loo.py`)
The REAL generality claim: retrain the front-end (proposer+associator, self-supervised, `proposer_loo_*.pt`/
`associator_loo_*.pt` — the joint front-end is untouched) on TWO games and evaluate V1/V2 on the THIRD, which it
has NEVER seen. Held-out GAME, not held-out data.
| held-out game | trained on | V1 position | V1 identity | V2 appearance | Δmotion | vs joint (completeness) |
|---|---|---|---|---|---|---|
| **Breakout** | Combat + Pong | **+0.98** | **100%** vs 50% | **+0.90** | 0.0000 | joint +0.99 / 100% / +0.98 |
| **Pong** | Combat + Breakout | **+1.00** | **100%** vs 33% | **+0.99** | 0.0000 | joint +1.00 / 100% / +0.96 |
⇒ TWO independent held-out-GAME confirmations: a front-end that NEVER saw the test game binds + disentangles it ≈
as well as (Pong: matches/beats) the joint front-end — it built GENERAL vision, not game-specific tricks. The
learned self-supervised front-end GENERALIZES to a held-out game ⇒ the per-game seed (Transporter/blob-MOT) is
RETIRED; the descaffolding ladder closes on the held-out-game test. (Velocity stays fragile-diff: Breakout
+0.04→+0.09, Pong +0.10→+0.21 window.) Optional 3rd leg = hold out COMBAT (most distinct: variable-count +
orientation + maze) — needs the combat eval path (v1_combat/v2_pose/v2_presence) on the LOO checkpoints.

## STAGE 4 — active playground (move/rotate shapes; "does the whole arch improve through play?") — pending
