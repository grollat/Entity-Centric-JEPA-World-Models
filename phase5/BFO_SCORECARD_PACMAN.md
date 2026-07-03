# BFO SCORECARD — pacman  (entity_jepa_pacman.pt · foveal-role slots · P5.0 world model)

Legend: ✓ ENCODED (decode ≪ field) · maze-respect = beats free-2D CV at junction turns.

## CONTINUANTS — position decoded from the bound slot latent (readout R², 84-px field)
- **pacman** — `~ weak`  ·  decode err 27.1px | R² -0.02  (n=7068)
- **ghost** — `~ weak`  ·  decode err 20.1px | R² 0.02  (n=28272)
- **power** — `~ weak`  ·  decode err 41.6px | R² -0.02  (n=6889)

## MAZE DYNAMICS — rollout (4×stride3=12f) vs free-2D CV (median px)
              slot    model       CV   m/CV
      pacman (all)    28.0p    11.9p   2.36
  pacman @JUNCTION    26.1p    15.8p   1.65  loses  (n=964)
       ghost (all)    18.0p     4.9p   3.64
   ghost @JUNCTION    15.0p    12.5p   1.20  loses  (n=3349)

## ROLE
- **effector = pacman** — action→x-displacement R² 0.08

Occurrents (pellet/power/ghost-eaten/caught) are forecast by the multi-channel value in P5.1, not decoded here.
PASS(P5.0): continuants ENCODED; predictor BEATS CV at junction turns (maze respected); effector = pacman.

## VERDICT (2026-07-02): RED — latent COLLAPSE on the forked architecture
After the game redesign (distinct sprites, brighter movers, coarser maze) the world model's DYNAMICS became
learnable (align 0.76→0.01) but the bound-slot latent COLLAPSED: per-dim std 0.067 (healthy ~0.3–1.0), continuant
readout R² −0.88 linear / −0.76 MLP (both negative → no position info). Cause: the forked plain EntityJEPA (no field
module, no associator) collapses on Pac-Man's DENSE FIELD — the motion-weighted recon over a ~90%-field frame drives
the slots to the field-average, and 4 near-identical ghost slots have nothing holding them apart. This is the W3
field-module + P4 associator gaps (FULL_ARCHITECTURE.md). P5.0 stays RED on the forked arch; fixed by FA.1 (unify) →
FA.3 (re-run P5.0 on the unified architecture). The redesign was necessary (perception) but not sufficient (binding).
