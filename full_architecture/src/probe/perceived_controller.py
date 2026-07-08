"""
FA.2.5 — the NO-ORACLE, end-to-end, controller-connected non-reg. Same learned architecture as the oracle
non-reg (multi-channel value + horizon-AWR policy, reused verbatim from `phase4/nonreg_allgames.py`), but the
STATE is the PERCEIVED state (proposer detections → agency effector → mover salience → velocity), NOT g.info().

  • data-gen: a behaviour policy (heuristic/random, a teacher) drives exploration; the value LEARNS from the
    PERCEIVED state + reward. The behaviour policy is not the deployed path.
  • deployed PLAY: action = argmax learned-policy(PERCEIVED state). g.info() is used ONLY by the eval-only
    win() scorer (groundtruth), never for an action.

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python full_architecture/perceived_controller.py [game ...]
"""
from __future__ import annotations
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model"))
import numpy as np
import torch
import nonreg_allgames as NR                                     # reuse MultiChannel + train_value + train_policy + bfo
import perceived_state as PS
from perceived_state import states_from_episode, PerceivedState
from simulator import GAMES, Renderer
from softcolor import render_soft
from train_proposer import _chan

dev = NR.dev; HERE = os.path.dirname(os.path.abspath(__file__))
# FAIR horizons = real per-game budgets, capped at 2000 to bound the per-frame perception cost. Win metrics are the
# ADAPT (oracle-baseline) metrics, so PERCEIVED WIN% is directly comparable to the oracle number.
MAXSTEP = {"pong": 2000, "breakout": 1500, "combat": 1200, "space_invaders": 2000, "pacman": 2400}
GEN_EPS = {}                                                    # per-game demonstration-episode override (else the default)
TEACHER = {}                                                    # per-game demonstration-policy override (else the ADAPT heur)
# NOTE (Combat, 2026-07-03): a COMPETENT combat teacher (lead+close+timed-fire, 82% win vs the ADAPT spammer's 55%)
# was built and tested per grollat's request. It made the PERCEIVED controller WORSE (18% vs the spammer's 28%),
# because its play is heading/position-CONDITIONED and the deployed perceived state can't reproduce those features.
# An oracle-heading diagnostic (perceived state + TRUE θ) also stayed at 18% → the limit is BROAD perception
# precision (enemy/shell position+velocity in a fast duel), not the teacher and not the heading alone. So no combat
# teacher override is wired into the standing non-reg — the honest parity result stands. (See FULL_ARCHITECTURE.md.)


def _reward(game, info, r, prev_lives):
    """Shape the training reward (mirrors config._reward): SI dense event reward; others native + a life-loss penalty.
    game       : str — game id; only "space_invaders" takes the dense event branch.
    info       : dict — sim state AFTER the step; reads `info["events"]` (SI) and `info["lives"]`.
    r          : float — native per-step sim reward, returned as-is (or −1) for non-SI games.
    prev_lives : int — life count BEFORE this step; a drop triggers the −1 penalty.
    returns: float — the shaped reward."""
    if game == "space_invaders":
        return 1.0 * info["events"].count("alien_destroyed") - 8.0 * info["events"].count("player_hit")
    if info["lives"] < prev_lives:
        return r - 1.0
    return r


def gen(game, n_eps, base):
    """offline: the BEHAVIOUR/demonstration policy = the ADAPT heuristic + rotating exploration (a TEACHER — it may
    read g.info; it is the data source, NOT the deployed agent). Record frames+actions+rewards, then batch-build the
    PERCEIVED states the value learns from. Competent demonstrations are what let AWR learn to PLAY (random data
    trains the world model but gives the planner no competent action to up-weight).
    game  : str — game id keying NR.ADAPT (acts/heur), MAXSTEP, TEACHER, and the reward branch.
    n_eps : int — number of demonstration episodes to collect.
    base  : int — base seed; episode ep uses seed `base+ep` for both sim reset and the rng.
    returns: list[dict] episodes with keys s (perceived state),a,r,eff,ent,ev,pos,neg (np arrays over timesteps)."""
    A = NR.ADAPT[game]; ms = MAXSTEP[game]; a2i = {a: i for i, a in enumerate(A["acts"])}; eps = []
    heur = TEACHER.get(game, A["heur"])                          # competent per-game demonstration policy (data-gen only)
    for ep in range(n_eps):
        g = GAMES[game](); g.reset(base + ep); rng = np.random.default_rng(base + ep)
        info = g.info(); prev_lives = info["lives"]; eps_expl = [0.1, 0.3, 0.55, 0.85][ep % 4]   # rotating competence
        M1, ACT, R = [], [], []; Lprev = None
        for t in range(ms):
            m1, Lprev = _chan(render_soft(g, Renderer), Lprev); M1.append(m1)
            a = heur(g, info, rng) if rng.random() > eps_expl else int(rng.choice(A["acts"]))   # teacher (may use g.info)
            info, r, done = g.step(int(a)); r = _reward(game, info, r, prev_lives); prev_lives = info["lives"]
            ACT.append(a2i.get(int(a), 0)); R.append(float(r))
            if done:
                break
        S, EFF, ENT = states_from_episode(game, dev, np.array(M1, np.float32), ACT)  # PERCEIVED state (no oracle)
        R = np.array(R, np.float32)
        eps.append(dict(s=S, a=np.array(ACT), r=R, eff=EFF, ent=ENT, ev=1.0 * (np.abs(R) > 1e-6),
                        pos=1.0 * (R > 1e-6), neg=1.0 * (R < -1e-6)))
    return eps


@torch.no_grad()
def play(game, pol, seed):
    """DEPLOYED path (perception-only): action ← learned policy on the PERCEIVED state. pol=None → random baseline.
    g.info is read ONLY by the eval-only ADAPT win() scorer, never for an action.
    game : str — game id keying NR.ADAPT (acts/win), MAXSTEP, and GAMES for the sim.
    pol  : Policy or None — learned policy over the perceived state (argmax logits); None → uniform-random action.
    seed : int — sim reset seed; the random baseline's rng uses `seed ^ 7`.
    returns: bool — win per the eval-only ADAPT["win"] groundtruth scorer."""
    A = NR.ADAPT[game]; ms = MAXSTEP[game]; g = GAMES[game](); g.reset(seed); info = g.info()
    rng = np.random.default_rng(seed ^ 7); ps = PerceivedState(game, dev, len(A["acts"])); Lprev = None; prev_i = 0
    for t in range(ms):
        m1, Lprev = _chan(render_soft(g, Renderer), Lprev)
        pst, _, _ = ps.step(m1, prev_i)                         # prev_i = action INDEX in [0,na) (agency needs indices)
        if pol is None:
            ai = int(rng.integers(len(A["acts"])))
        else:
            ai = int(torch.argmax(pol(torch.from_numpy(pst[None]).to(dev))[0]).item())
        info, r, done = g.step(int(A["acts"][ai])); prev_i = ai
        if done:
            break
    return bool(A["win"](g, info))                             # eval-only groundtruth scorer (ADAPT metric)


def scoreboard(game, pol, n=24, base=90000):
    """Play `n` matched episodes with the learned policy and with random, returning (wins, losses, random_wins).
    game : str — game id, forwarded to `play`.
    pol  : Policy — the learned perceived-state policy scored against random.
    n    : int — number of episodes (each played once with pol and once with random).
    base : int — base seed; episode ep uses seed `base+ep` for both plays.
    returns: (win int learned wins, n-win int learned losses, rand int random wins)."""
    win = rand = 0
    for ep in range(n):
        win += play(game, pol, base + ep); rand += play(game, None, base + ep)
    return win, n - win, rand


def run_game(game, n_score=24):
    """Full no-oracle pipeline for one game: gen demonstration data (teacher) → learn value+AWR on the PERCEIVED
    state (best of 2 seeds by a short validation) → deployed scoreboard vs random (`n_score` episodes). Returns
    win/loss/rand counts.
    game    : str — game id keying NR.ADAPT and GEN_EPS (episode-count override).
    n_score : int — number of scoreboard episodes played (with pol and with random each).
    returns: dict(game, win, loss, rand) counts for the summary table."""
    print(f"\n===== {game} (PERCEIVED, no oracle) =====", flush=True); t0 = time.time()
    ne = GEN_EPS.get(game, 48)                                  # more demonstration episodes for sparse-reward games
    A = NR.ADAPT[game]; tr = gen(game, ne, 10000); te = gen(game, max(8, ne // 6), 40000)
    rr = np.concatenate([e["r"] for e in tr]); Hp, Ht = NR.measure_hp(game, tr)
    print(f"  reward nonzero {np.mean(np.abs(rr)>1e-6):.3f}; horizon Hp={Hp} Ht={Ht}  ({time.time()-t0:.0f}s data)", flush=True)
    best = None
    for seed in (0, 1):
        m, Hv = NR.train_value(tr, Hp, Ht, seed); pol = NR.train_policy(m, tr, len(A["acts"]), Hv, seed)
        val = sum(play(game, pol, 200000 + seed * 999 + i) for i in range(10))
        if best is None or val > best[0]:
            best = (val, m, Hv, pol)
    _, m, Hv, pol = best
    win, loss, rand = scoreboard(game, pol, n=n_score)
    print(f"  SCOREBOARD  PERCEIVED WIN {win}/{win+loss} ({100*win/max(win+loss,1):.0f}%)  vs random {100*rand/max(win+loss,1):.0f}%  ({time.time()-t0:.0f}s)", flush=True)
    return dict(game=game, win=win, loss=loss, rand=rand)


def run(games):
    """Run the no-oracle controller non-reg over `games` and write NONREG_PERCEIVED.md (perceived WIN% vs random,
    with the oracle-state baseline for comparison).
    games : list[str] — game ids to run through `run_game`, in order.
    returns: None (prints the table and writes NONREG_PERCEIVED.md)."""
    rows = [run_game(g) for g in games]
    L = ["# FA.2.5 NON-REGRESSION — PERCEIVED deployed controller (no oracle on the deployed path)", "",
         "DEPLOYED path = proposer detections → agency effector → mover salience → velocity → M2 heading → learned",
         "value/AWR → action. g.info is NOT read for any action (only the eval-only ADAPT win() scorer). Data-gen uses",
         "the ADAPT heuristic as a demonstration TEACHER (may read g.info — it is the data source, not the deployed",
         "agent; random-action data trains the world model but gives the planner no competent action to imitate).", "",
         "| game | PERCEIVED WIN% (n) | random | oracle-state baseline |",
         "|---|---|---|---|"]
    base = {"pong": 100, "breakout": 100, "combat": 58, "space_invaders": 75}
    for r in rows:
        tot = r["win"] + r["loss"]
        L.append(f"| {r['game']} | **{100*r['win']/max(tot,1):.0f}%** ({r['win']}/{tot}) | {100*r['rand']/max(tot,1):.0f}% | {base.get(r['game'],'—')}% |")
    L += ["", "PASS = every game beats its random floor with the PERCEIVED controller (no oracle). The gap to the",
          "oracle baseline is the honest cost of perception."]
    open(os.path.join(HERE, "NONREG_PERCEIVED.md"), "w").write("\n".join(L) + "\n")
    print("\n" + "\n".join(L)); print(f"\nsaved NONREG_PERCEIVED.md")


if __name__ == "__main__":
    run(sys.argv[1:] or ["pong", "breakout", "combat", "space_invaders"])
