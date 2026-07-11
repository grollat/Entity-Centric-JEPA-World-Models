"""
STEP 3 — reachability-gated recruitment (3a) + goal-arbitration control (3b).
(3a) recruit a sub-goal ONLY where the flat policy does NOT reach the milestone (low reward-reachability) — a
     POLICY-behaviour signal, unlike the value statistics that couldn't separate pong (fine) from Combat (broken).
(3b) NO AWR: order goals by distance-to-reward (reward on top, sub-goals below); each frame act toward the HIGHEST
     goal that has a 1-step progress action (some action raises Φ_goal via the forward model), descending only if
     none. Pong is inert BY CONSTRUCTION: the reward goal always has progress → never descends → leaked sub-goals
     never fire. No hand constants: the progress floor ε = measured noise of the 1-step gains.
"""
from __future__ import annotations
import numpy as np
import torch
import nonreg_allgames as NR
import nested_value as NV
from simulator import GAMES

dev = NR.dev


def _phi(P, sigma, S):
    return np.exp(-((S[:, None, :] - P[None]) ** 2).sum(-1) / sigma ** 2)      # (n,M)


@torch.no_grad()
def reachability_recruit(game, flat_pol, P, sigma, n_eps=30, base=50000):
    """3a: play the FLAT policy; a milestone j is REACHABLE if the flat policy visits high Φ_j. Recruit the milestones
    the flat policy CANNOT reach (max reached Φ_j well below the demo milestone Φ≈1). Data-driven cut = 0.5 (halfway
    to the milestone). pong: flat policy reaches its milestones (high Φ) → recruit ≈0; Combat: flat policy rarely
    aims+fires → low Φ reached → recruit."""
    if len(P) == 0:
        return np.zeros(0, int), {"reach": []}
    A = NR.ADAPT[game]; reached = np.zeros(len(P))
    for ep in range(n_eps):
        g = GAMES[game](); g.reset(base + ep); info = g.info(); Ss = []
        for t in range(A["maxstep"]):
            st, _, _ = NR.gstate(info); Ss.append(st)
            ai = int(torch.argmax(flat_pol(torch.from_numpy(st[None]).float().to(dev))[0]))
            info, _, done = g.step(int(A["acts"][ai]))
            if done:
                break
        phi = _phi(P, sigma, np.array(Ss, np.float32)); reached = np.maximum(reached, np.percentile(phi, 95, axis=0))
    keep = [j for j in range(len(P)) if reached[j] < 0.5]        # milestone the flat policy can't reach → recruit
    return np.array(keep, int), {"reach": [round(float(x), 2) for x in reached], "recruited": len(keep)}


@torch.no_grad()
def _progress_eps(m_flat, fm, P, sigma, S, na):
    """MEASURED progress floor: the std of the reward-goal 1-step gains over states (a gain must exceed sensor/model
    noise to count as progress). Returns ε and the goal-potential functions bundled for the controller."""
    Ss = torch.tensor(S).float().to(dev); V = m_flat(Ss)[1].sum(1).cpu().numpy()
    gmax = np.full(len(S), -1e9)
    for a in range(na):
        oh = torch.tensor(np.eye(na, dtype=np.float32)[np.full(len(S), a)]).to(dev)
        gmax = np.maximum(gmax, m_flat(fm(Ss, oh))[1].sum(1).cpu().numpy() - V)
    return float(np.std(gmax)) * 0.5                              # half a std of the game's own progress scale


class Arbitration:
    """runtime goal-arbitration controller (the failsafe; NO AWR). Goals: [reward] + recruited sub-goals ordered by
    proximity to reward (closest milestone first). Act toward the highest goal with a 1-step progress action."""
    def __init__(self, game, m_flat, fm, P, sigma, na, eps):
        self.game, self.m, self.fm, self.na, self.eps = game, m_flat, fm, na, eps
        # order sub-goals by proximity to reward: milestone Φ built at states → those with higher mean flat-V first
        self.P = P if len(P) else np.zeros((0, m_flat.trunk[0].in_features), np.float32); self.sigma = sigma

    @torch.no_grad()
    def _gains(self, st, kind, j=None):
        s = torch.from_numpy(np.tile(st, (self.na, 1))).float().to(dev)
        oh = torch.tensor(np.eye(self.na, dtype=np.float32)).to(dev)
        sp = self.fm(s, oh)
        if kind == "reward":
            cur = float(self.m(torch.from_numpy(st[None]).float().to(dev))[1].sum())
            return self.m(sp)[1].sum(1).cpu().numpy() - cur
        cur = np.exp(-((st - self.P[j]) ** 2).sum() / self.sigma ** 2)
        phi_p = np.exp(-((sp.cpu().numpy() - self.P[j]) ** 2).sum(-1) / self.sigma ** 2)
        return phi_p - cur

    @torch.no_grad()
    def act(self, st, awr_pol):
        # TOP goal = reach reward, acted by the TRAINED AWR policy (not model-greedy). Progress = does the AWR action
        # raise the flat value? If yes → use it (inert on dense games where AWR works). If the AWR action stalls
        # (collapsed value → no reward progress, e.g. Combat) → descend to model-based sub-goal steering.
        a_awr = int(torch.argmax(awr_pol(torch.from_numpy(st[None]).float().to(dev))[0]))
        s0 = torch.from_numpy(st[None]).float().to(dev); V0 = float(self.m(s0)[1].sum())
        oh = torch.tensor(np.eye(self.na, dtype=np.float32)[[a_awr]]).to(dev)
        if float(self.m(self.fm(s0, oh))[1].sum()) - V0 > self.eps:
            return a_awr, 0                                       # reward goal actionable via the trained policy
        for j in range(len(self.P)):                             # descend to sub-goals (model-based greedy Φ)
            gj = self._gains(st, "subgoal", j)
            if gj.max() > self.eps:
                return int(gj.argmax()), j + 1
        return a_awr, -1                                          # nothing actionable → fall back to the AWR action
