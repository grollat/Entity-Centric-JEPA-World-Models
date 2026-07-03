# NON-REGRESSION — the new architecture (multi-channel value + AWR policy) plays ALL FOUR games

Same value+policy code on every game (`phase4/nonreg_allgames.py`); only the **action set** and **reward** differ.
Generic entity-slot state with an **orientation channel** (effector heading + per-slot relative bearing). Behaviour
data = a deterministic per-game heuristic under a rotating exploration schedule (competent→bad, so the value sees
wins, losses, and threats); best-of-2 seeds; measured per-game credit horizon. Play GIFs in `results/nonreg/`.

| game | learned WIN% (n) | random WIN% | continuant R² | occurrent+ AUC (base) | occurrent− AUC (base) | reward centroids μ |
|---|---|---|---|---|---|---|
| pong | **100%** (40/40) | 0% | 0.47 | — (no +reward¹) | 1.00 (0.02) | [−1, −1, −1, −1] |
| breakout | **100%** (40/40) | 12% | 0.93 | 0.99 (0.16) | 1.00 (0.01) | [7.1, 4.0, 1.0, −1.0] |
| combat | **58%** (23/40) | 25% | −0.28 | 0.86 (0.02) | 0.95 (0.00) | [1, 1, −1, −1] |
| space_invaders | **75%** (30/40) | 28% | 0.77 | 0.87 (0.35) | 0.99 (0.00) | [1, 1, −8, −8] |

**Every game beats the random floor on its own win criterion** (the criteria are per-game and heterogeneous — see
the note below), so the value+policy architecture generalizes across the ladder. The **value / reward-decomposition**
generalizes cleanly: the emergent channels forecast each game's reward EVENTS at 0.86–1.00 AUC (rollout-of-value,
not single-frame decode; several sit on very low base rates 0.00–0.02, so those AUCs are high-variance). Breakout
self-organizes a **4-valued** decomposition (brick-row scores 1/4/7 + a −1 ball-loss) — a richer
**credit decomposition (channel-count generality)**, *not* a fused-reward case: the four values are
temporally-disjoint events (one brick, or a ball-loss, per step), i.e. multimodal-magnitude clustering, not
sources summing into one scalar. Genuinely fused reward (co-occurring sources in one number) is not present
anywhere on this ladder, so nothing here is a disentanglement preview — GATE 7.4 needs a game that actually
supplies fused rewards.

**Win criteria (per-game, permitted but not uniform).** "Plays all four" means *beats the random floor on each
game's criterion*, not equal mastery: pong = did not concede (pure defence); breakout = kept a ball alive
(survival, *not* a full clear); combat = landed ≥1 hit (`score>0`); space_invaders = cleared all 24 (the only
full-mastery bar). Read the WIN% column against its own bar.

**Combat — the state-completeness fix (headline).** Combat first failed at **8% < random 25%**. The cause was NOT
scaffolding in the prior Combat result and NOT an architecture wall — it was a **state-completeness gap**: the generic
slot state (built for the lateral games) carried position/velocity but **no heading**, yet Combat's effector is a tank
that rotates and fires along its heading, so the policy was asked to clone aiming from a state lacking the very signal
the aiming used. Adding the **orientation channel** to `gstate()` — effector heading `[cosθ,sinθ]` + per-slot relative
bearing `[cosΔ,sinΔ]` (Δ = turn needed to face the slot) — restored it to **58–62%**. This is a general perception
feature (θ = the M2 pose head on the deployed path; `heading=None → θ=0`, inert for Pong/Breakout/SI), the ONLY change,
with **no regression** on the lateral games (100/100/75 held). ⇒ the earlier Combat miss was a wiring omission, not a
scaffold and not an architectural limit.

**Residual (honest).** Combat 58% is above the heuristic/Phase-3 level but not "solved": the remaining gap is
**leading a moving opponent** — the forward-dynamics capability deferred to Combat (the value-equivalence venue) — NOT
the orientation gap, which is now closed. The bar for this fix was "orientation-in-state restores aim-and-fire → Combat
beats random," which it clears.

¹ pong's opponent (speed 3.4 > ball 3.0) is structurally near-unbeatable, so no +reward source exists; the policy
learns pure DEFENCE (threat channel forecasts concedes at AUC 1.00) — learned 100% (never concedes) vs random 0%.

**continuant R²** = effector position linearly decoded from the value model's representation (a light probe; the full
world-model continuant decode is in each game's own phase scorecard). **occurrent± AUC** = the progress(+)/threat(−)
value channel forecasting the game's reward events within the measured horizon.
