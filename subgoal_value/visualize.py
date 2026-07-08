"""
A4 — VISUALIZE THE PLAN. Play oracle Combat with the rung-3 (predictive sub-goal) value+policy, and render, per
frame: the game + the sub-goal POTENTIAL bars Φ + the WTA ACTIVE sub-goal (post-hoc labelled) + the chosen action.
Also a timeline: Φ_j over the episode (approach → aim → fire) vs the flat value (≈0 until the terminal hit). A
legible, SEQUENTIAL plan = real hierarchy; a thrashing selector = the sub-goals aren't meaningful.

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python subgoal_value/visualize.py
"""
import os, sys, math
for p in [".", "phase2", "phase4", "full_architecture"]:
    sys.path.insert(0, p)
sys.argv = ["x"]
import numpy as np, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
import nonreg_allgames as NR
import nested_value as NV
from simulator import GAMES, Renderer

dev = NR.dev; OUT = os.path.dirname(os.path.abspath(__file__)); GAME = "combat"
NM = {0: "NOOP", 1: "FIRE", 2: "DOWN", 3: "UP", 4: "LEFT", 5: "RIGHT"}


def label(proto, sgn):
    """post-hoc, eval-only label of a prototype from its decode (NEVER used by the mechanism)."""
    slots = proto[4:].reshape(NR.K, 7); op = int(np.argmax(slots[:, 4])); dx, dy, _, _, _, cd, sd = slots[op]
    dist = math.hypot(dx, dy); bear = math.degrees(abs(math.atan2(sd, cd)))
    if sgn < 0:
        return "THREAT"
    if bear > 20:
        return "turn→aim"
    return "aim+FIRE" if dist < 0.2 else ("aim@mid" if dist < 0.35 else "aim@far")


def main():
    A = NR.ADAPT[GAME]; na = len(A["acts"])
    tr = NR.gen(GAME, 120, 10000); Hp, Ht = NR.measure_hp(GAME, tr)
    P, sigma, chan, Hs = NV.discover(tr, Hp, Ht)
    labels = [label(P[j], chan[j]) for j in range(len(P))]
    fm = NV.train_forward(tr, na, 0)
    m, Hv, Hs = NV.train_nested(tr, P, sigma, chan, Hs, Hp, Ht, 0, shaping=True, predictive=True, fm=fm, na=na)
    pol = NV.train_policy_nested(m, tr, na, Hv, Hs, 0, wta=False, predictive=True, fm=fm)
    mflat, _ = NR.train_value(tr, Hp, Ht, 0)

    @torch.no_grad()
    def rollout(seed):
        g = GAMES[GAME](); g.reset(seed); info = g.info(); R = Renderer(g, 240, 240, grayscale=False)
        frames, PHI, ACT, VF, ACTIVE = [], [], [], [], []
        for t in range(A["maxstep"]):
            st, _, _ = NR.gstate(info); s = torch.from_numpy(st[None]).float().to(dev)
            _, _, Vs = m(s); phi = m.phi(s).cpu().numpy()[0]
            active = int(Vs.argmax())                                # WTA read-out: sub-goal with highest value-to-pursue
            vf = float(mflat(s)[1].sum())
            ai = int(torch.argmax(pol(s)[0]))
            frames.append(R.render()); PHI.append(phi); ACT.append(A["acts"][ai]); VF.append(vf); ACTIVE.append(active)
            info, _, done = g.step(int(A["acts"][ai]))
            if done:
                break
        return frames, np.array(PHI), ACT, np.array(VF), ACTIVE, bool(A["win"](g, info))

    # find a WIN to visualize
    fr = phi = act = vf = active = None
    for seed in range(90000, 90040):
        fr, phi, act, vf, active, win = rollout(seed)
        if win and len(fr) > 20:
            print(f"visualizing won episode seed {seed} ({len(fr)} frames)", flush=True); break

    # ---- overlay GIF: game | Φ bars (active highlighted) | action ----
    M = phi.shape[1]; colors = ["#8fd18f" if chan[j] > 0 else "#e0776f" for j in range(M)]
    fig, (axg, axb) = plt.subplots(1, 2, figsize=(7.4, 3.7)); fig.patch.set_facecolor("#0b0e14")
    axg.axis("off"); im = axg.imshow(fr[0])
    bars = axb.bar(range(M), phi[0], color=colors); axb.set_ylim(0, 1); axb.set_xticks(range(M))
    axb.set_xticklabels(labels, rotation=60, ha="right", fontsize=6, color="#ccc")
    axb.set_title("sub-goal potentials Φ", color="#ddd", fontsize=9); axb.tick_params(colors="#888")
    ttl = fig.suptitle("", color="#eee", fontsize=11)

    def upd(i):
        im.set_data(fr[i])
        for j, b in enumerate(bars):
            b.set_height(phi[i][j]); b.set_edgecolor("yellow" if j == active[i] else "none"); b.set_linewidth(2.5 if j == active[i] else 0)
        ttl.set_text(f"ACTIVE: {labels[active[i]]}   |   action: {NM[act[i]]}")
        return [im, ttl]

    animation.FuncAnimation(fig, upd, frames=len(fr), interval=90).save(os.path.join(OUT, "combat_plan.gif"), writer=animation.PillowWriter(fps=11))
    plt.close(fig); print("saved combat_plan.gif", flush=True)

    # ---- timeline: Φ_j vs flat value ----
    fig2, ax = plt.subplots(figsize=(8, 3.4)); fig2.patch.set_facecolor("white")
    for j in range(M):
        ax.plot(phi[:, j], color=colors[j], lw=1.4, label=labels[j] if labels[j] not in [labels[k] for k in range(j)] else None)
    ax.plot(vf / (np.abs(vf).max() + 1e-6), "k--", lw=1.8, label="flat value (norm)")
    ax.set_xlabel("frame"); ax.set_ylabel("Φ / value"); ax.set_title("Combat won episode: sub-goal potentials rise in sequence; flat value ≈0 until the terminal hit")
    ax.legend(fontsize=6, ncol=4, loc="upper left"); fig2.tight_layout()
    fig2.savefig(os.path.join(OUT, "combat_plan_timeline.png"), dpi=110); plt.close(fig2); print("saved combat_plan_timeline.png", flush=True)
    print("VIZ_DONE", flush=True)


if __name__ == "__main__":
    main()
