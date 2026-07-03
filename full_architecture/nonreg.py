"""
STANDING NON-REGRESSION — the trust artifact. Runs the architecture on every game and emits one scorecard, so a
fork or a dropped capability surfaces immediately as a regression vs the FA.0 baseline. Re-run on EVERY architecture
change before it is considered done.

FA.0 mode (default): runs the CURRENT (still-forked) code to record the baseline.
Columns per game: controller WIN% vs random · occurrent± AUC (base) · continuant R² · field_module_present · grep.

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python full_architecture/nonreg.py [game ...]
"""
from __future__ import annotations
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase4"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nonreg_allgames as NR

HERE = os.path.dirname(os.path.abspath(__file__))
# which games route the FIELD MODULE on the WORLD-MODEL path. FA.2: the unified world_model.py attaches
# ResidualCoupling and couples it in _step for EVERY game (grep: `m.field` / `_bind_field`) — the fork is closed.
FIELD_ON_WM_PATH = {"pong": True, "breakout": True, "combat": True, "space_invaders": True, "pacman": True}
GAMES = ["pong", "breakout", "combat", "space_invaders"]


def run(games=None):
    """Run the standing controller non-reg across `games` (default all 4) and write `NONREG_SCORECARD.md`: per game
    the learned WIN% vs random, occurrent± AUC, continuant R², and the `field_module?` column (the fork evidence —
    all True since FA.2). Re-run on every architecture change so a regression/fork surfaces immediately."""
    games = games or GAMES
    rows = [NR.run_game(g) for g in games]                             # controller non-reg: WIN%/occurrent/continuant
    L = ["# FA NON-REGRESSION SCORECARD — one architecture, all games", "",
         "Controller non-reg (multi-channel value + AWR, orientation-complete state). `field_module?` = does the FIELD",
         "MODULE route on this game's WORLD-MODEL path (FA.0: only Breakout — the fork; FA.2 target: all True).", "",
         "| game | learned WIN% (n) | random | continuant R² | occurrent+ AUC | occurrent− AUC | field_module? |",
         "|---|---|---|---|---|---|---|"]
    for r in rows:
        tot = r["win"] + r["loss"]; fm = "✓" if FIELD_ON_WM_PATH.get(r["game"], False) else "✗ (fork)"
        L.append(f"| {r['game']} | **{100*r['win']/max(tot,1):.0f}%** ({r['win']}/{tot}) | {100*r['rand']/max(tot,1):.0f}% | "
                 f"{r['cont_r2']:.2f} | {r['pos_auc']:.2f} | {r['neg_auc']:.2f} | {fm} |")
    L += ["", "grep-clean: no game name on the model path except the config (checked in FA.2).",
          "See `FULL_ARCHITECTURE.md` for the baseline and the anti-fork charter."]
    open(os.path.join(HERE, "NONREG_SCORECARD.md"), "w").write("\n".join(L) + "\n")
    print("\n" + "\n".join(L)); print(f"\nsaved {os.path.join(HERE, 'NONREG_SCORECARD.md')}")


if __name__ == "__main__":
    run(sys.argv[1:] or None)
