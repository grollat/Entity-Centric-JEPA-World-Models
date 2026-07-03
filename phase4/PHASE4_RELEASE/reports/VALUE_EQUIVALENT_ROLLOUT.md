# Value-equivalent direct-horizon prediction — "imprecise path, precise hit"

**VERDICT (isolation experiment, `phase4/si_motion_isolation.py`, 2026-06-30): NOT DEMONSTRATED on SI — the head's
win is RICHER STATIC REPRESENTATION, not learned forward dynamics.** Same head, same binder, same slots, varying ONLY
the temporal content (motion-stack latent vs the current frame repeated ×STACK = zero motion): the single-frame latent
matches the motion latent — ALL 0.883 vs 0.895; REVERSAL-in-flight 0.681 vs 0.690 (motion lift +0.009, 95% bootstrap
CI [−0.012,+0.030], INCLUDES 0; n_rev=751). The motion/dynamics content adds nothing significant, including on the
reversal frames where forward dynamics should matter most. ROOT CAUSE: SI's deterministic lockstep formation means the
STATIC configuration already encodes the velocity (position-vs-edge → direction; extent → depletion → speed), so the
leading-shot outcome is inferable from a SINGLE FRAME — the task never required forward dynamics, a rich static
descriptor suffices, and the autoregressive rollout was unnecessary not because the head has better dynamics but
because the outcome is a function of the current state. ⇒ the precision-wall-dissolution / rollout-replacement story is
NOT supported on SI; isolating learned dynamics needs a task where the outcome is NOT statically determined (genuine
motion-dependence — velocity not inferable from position). Everything below is the prior (over-claimed) write-up,
kept for the record but SUPERSEDED by this verdict.

---

**(superseded) Claim:** a value-equivalent ENTITY-CENTRIC world model predicts a decision-relevant, DYNAMICS-REQUIRING
event better than a current-state / CV control — so trajectory precision is off the critical path and the
autoregressive rollout's precision wall (error grows ~1px/frame; rollout worse than no-motion until ~24f) is sidestepped.

## ⚠️ FIRST CUT RETRACTED (trivial — grollat audit 2026-06-30)
The first cut (`si_value_equiv.py`, straight-falling-bomb near-hit) was a CURRENT-STATE READOUT, not value-equivalence:
a straight-falling bomb's near-hit is ≈ determined by the PRESENT |bomb_x−ship_x|, so no dynamics were tested. Tells:
AUC FLAT across horizons (0.99/0.98/0.98 — real dynamics degrade with T); the "global control" was a ship-latent-only
strawman that couldn't see the bomb; the path-imprecise test was vacuous. Those numbers are RETRACTED.

## Corrected, dynamics-requiring task (`phase4/si_leadshot.py`)
"Does firing NOW hit an alien?" The bullet takes ~flight frames to reach the formation's row; the formation moves
LATERALLY (lockstep) and reverses/steps-down at the edges during that flight — so PRESENT alignment does NOT determine
the hit (you must LEAD, and CV-leading breaks at a reversal). Label = TRUE outcome of firing now (sim roll →
alien_destroyed). The head reads the bound ENTITY-CENTRIC slot latents {z[ship], z[alien]} (oracle seed — isolates
"does the world model beat CV" from perception; perceived-seed is the follow-on).

**The bar is a CURRENT-STATE classifier**, two forms (not the ship-only strawman): a LINEAR logistic and a CV-capable
NON-LINEAR MLP, both on the current decoded state [alien_x−ship_x, alien_y, ship_x, alien_vx]. The head must beat the
MLP (else its win is mere non-linearity), especially on REVERSAL-during-flight frames (where CV-leading fails).

## Result (AUC; n=6000 fire-decisions, hit-rate 0.54, reversal-in-flight 8%)
| frames | head (slot latents) | linear ctrl | MLP ctrl (CV-capable) |
|---|---|---|---|
| ALL | **0.875** | 0.516 (chance) | 0.726 |
| reversal-in-flight | **0.662** | 0.435 (anti-predictive) | 0.588 |
| no-reversal | 0.883 | 0.525 | 0.731 |

- The linear current-state classifier is at CHANCE (0.516): the hit is a non-linear, dynamics-dependent LEAD it can't
  express. The head predicts it (0.875).
- The head beats even the CV-capable MLP control by ~0.15 → the slot latent carries info beyond explicit position+
  velocity.
- On REVERSAL frames (non-CV), CV goes anti-predictive (lin 0.435, MLP 0.588) while the head holds 0.662 — the clean
  signal it captures LEARNED non-CV dynamics, not present alignment.

⇒ value-equivalence SUPPORTED (non-trivially): the entity-centric world model beats a CV control on a dynamics-
requiring outcome. **Honest nuances:** (i) part of the +0.15 over the MLP is the richer slot REPRESENTATION (sub-pixel
position / formation context beyond the 5 hand-features), not purely non-CV dynamics; the cleanest learned-dynamics
signal is the reversal edge (modest +0.07, 0.662 vs 0.588 — reversals are hard for everyone). (ii) Oracle-seed;
perceived-seed is the next variable. (iii) Re-plumbing the GATE-1 saliency onto a direct head is downstream of this
corrected task, not the retracted bomb one.

## Visualization (`phase4/si_leadshot_viz.py` → `phase4/results/leadshot_value_equivalent.{gif,mp4}`)
"Imprecise path, precise hit" on the CORRECTED leading-shot task: per fire-decision the AUTOREGRESSIVE rollout's
decoded target-alien path (red) DRIFTS from the true formation path (white, ~29px), while the value-equivalent head's
direct anchor — "FIRE NOW → HIT/MISS  P(hit)" (HUD, ✓/✗ vs the true sim outcome) — is correct. Head HIT/MISS call
matches the true outcome **86%** over the demo episode. (The earlier `value_equivalent_rollout.{gif,mp4}` on the
straight-falling-bomb task is SUPERSEDED — that was the retracted current-state-readout task.)
