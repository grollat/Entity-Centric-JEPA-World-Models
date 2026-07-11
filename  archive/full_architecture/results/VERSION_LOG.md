# Model version log

- **unified-v1-base** (2026-07-07) — first unified cross-game model (NS=12, K=16, 6-action); results/gifs were lost before versioning; model preserved under archive/unified-v1-base/
- **unified-motiondecorr** (2026-07-07) — motion-decorrelation term in proposer + unified WM retrain · previous `unified-v1-base` → `archive/unified-v1-base/`
- **ROLLBACK → unified-v1-base** (2026-07-08) — motion-decorrelation regressed duplicates (25→65% pong etc; hackable by independent jitter). v2 preserved under archive/unified-motiondecorr/; v1 checkpoints restored.
- **unified-parsimony** (2026-07-08) — presence-gated transport + sparsity penalty (learned keypoint count; prunes duplicates, recon keeps needed) · previous `unified-v1-base` → `archive/unified-v1-base/`
- **unified-redundancy** (2026-07-08) — asymmetric redundancy penalty (kills weaker co-located head) + presence-gated transport + warmup · previous `unified-parsimony` → `archive/unified-parsimony/`

## unified-redundancy — BANKED (2026-07-09)
Current model. Presence-gated transport + ℓ1 parsimony + **asymmetric redundancy** (kills the weaker of two co-located
present heads) + warmup ramp. Duplicate-slot rate @R8 (v1 → parsimony → **redundancy**):
- pong 25→2→**2%** · breakout 50→51→**28%** · combat 52→54→**37%** · space_invaders 30→13→**20%** · pacman 34→38→**27%**
- pacman ghost coverage 2.1→**2.7**/4 (asymmetry protected the weak lone ghosts).
- BFO: slot-std healthy 4/5 (SI collapsed 0.07, pre-existing); junction SI+pacman beat CV. WM not regressed.
Honest: duplicates HALVED vs v1 (not eliminated; ~27–37% remain on breakout/combat/pacman). Kept as-is — unknown
how much residual duplication hurts downstream play; revisit by raising λ_r (0.5→~1.5) / σ_r (0.12→~0.18) if needed.
Prior failed attempt archived: `unified-motiondecorr` (motion-decorrelation — hackable by jitter, regressed).
- **unified-tracker** (2026-07-09) — render margin (border-slot fix) + birth/death/cooldown tracker with birth loss-mask (shell-teleport fix) · previous `unified-redundancy` → `archive/unified-redundancy/`
- **unified-covgate** (2026-07-09) — seed + coverage-gated proposer seed-selection (fixes unseeded ghost lottery 53%; scorer-only g.info coverage over role movers) · previous `unified-tracker` → `archive/unified-tracker/`
  - (amended 2026-07-09) pacman sim: ghost_rand=0.25 — random turns break permanent ghost-ghost occlusion locks (a ghost hidden behind another for a whole episode was unlearnable).
- **unified-nodedup** (2026-07-09) — revert dedup — pre-dedupe proposer (remove sparsity+asymmetric-redundancy+presence-gated transport; duplicates accepted, WM down-weights); keep seed+coverage-gate + ghost_rand sim · previous `unified-covgate` → `archive/unified-covgate/`
