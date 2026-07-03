"""
Visualize the GATE-4 LEARNED, perception-only policy actually playing Space Invaders — and failing the way the
diagnosis says it does: it FIRES, but the fast-falling bomb's descent is not reliably perceived, so the bomb rarely
lands in the policy's THREAT slot → it doesn't dodge → it gets hit.

Overlays (all from PERCEPTION, except the true-bomb markers which are eval-only to show what was MISSED):
  • small grey dots  = proposer detections (what perception sees);
  • cyan box         = the policy's SHIP slot (lowest detection);
  • red box          = the policy's THREAT slot (top-attended descender) — often EMPTY = the bug made visible;
  • orange ▼         = the TRUE bombs (eval-only) — when one is orange-but-not-red, the threat was missed;
  • HUD              = action taken, V(s), and "threat seen? Y/N".

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python phase4/si_policy_gif.py
→ phase4/results/si_policy_play.{gif,mp4}
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation, patches
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase0"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import GAMES, Renderer
from sim.core import NOOP, FIRE, LEFT, RIGHT
import si_perceived_value as PV
import si_policy as SP

dev = SP.dev
HH, WW = 360, 300
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "si_policy_play")
ANAME = {NOOP: "NOOP", FIRE: "FIRE", LEFT: "LEFT", RIGHT: "RIGHT"}


def _foveae(feats, mask, attn):
    """mirror policy_state's slot picks → (ship, target, threat) indices (or None)."""
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return None, None, None
    kp = feats[:, :2]; vel = feats[:, 2:4]
    ship = idx[int(np.argmax(kp[idx, 1]))]
    rest = sorted([i for i in idx if i != ship], key=lambda i: -attn[i])[:2]
    desc = [i for i in rest if vel[i, 1] > 0]; lat = [i for i in rest if vel[i, 1] <= 0]
    thr = max(desc, key=lambda i: vel[i, 1]) if desc else None
    tgt = max(lat, key=lambda i: attn[i]) if lat else None
    return ship, tgt, thr


@torch.no_grad()
def capture(seed, crit, prop, pol):
    g = GAMES["space_invaders"](); g.reset(seed); prev = None; rec = []
    for t in range(2400):
        rgb = Renderer(g, HH, WW, grayscale=False).render()
        feats, mask, gist, prev = PV.perceive(g, prop, prev)
        V, attn = SP.critic_V_attn(crit, feats, mask, gist)
        st, _ = SP.policy_state(feats, mask, gist, attn)
        a = SP.ACTIONS[int(torch.argmax(pol(torch.from_numpy(st[None]).to(dev))[0]).item())]
        ship, tgt, thr = _foveae(feats, mask, attn)
        kp = feats[:, :2]
        dets = [((kp[i, 0] + 1) / 2 * WW, (kp[i, 1] + 1) / 2 * HH) for i in np.where(mask)[0]]
        def slotpx(i):
            return None if i is None else ((kp[i, 0] + 1) / 2 * WW, (kp[i, 1] + 1) / 2 * HH)
        bombs = [(b.x / g.width * WW, b.y / g.height * HH) for b in g.info()["entities"] if b.name == "bomb"]
        rec.append(dict(rgb=rgb, dets=dets, ship=slotpx(ship), thr=slotpx(thr), bombs=bombs,
                        a=a, V=V, seen=thr is not None))
        _, _, done = g.step(int(a))
        if done:
            rec.append(dict(rgb=Renderer(g, HH, WW, grayscale=False).render(), dets=[], ship=None, thr=None,
                            bombs=[], a=a, V=V, seen=False, dead=(g.lives <= 0), won=(g.alive.sum() == 0)))
            break
    return rec


def render():
    crit = SP.load_critic(); prop = PV._proposer()
    pol = SP.Policy().to(dev); pol.load_state_dict(torch.load(SP.CKPT, map_location=dev)["model"]); pol.eval()
    best = None
    for s in range(40):                                            # pick a watchable episode: lives a bit, then dies
        rec = capture(80000 + s, crit, prop, pol)
        if 40 <= len(rec) <= 400:
            best = rec; seed = 80000 + s; break
        best = best or rec; seed = 80000 + s
    print(f"seed {seed}: {len(best)} frames, outcome={'WON' if best[-1].get('won') else 'DIED' if best[-1].get('dead') else 'timeout'}", flush=True)

    fig, ax = plt.subplots(figsize=(5.2, 6.2), dpi=95); ax.set_xlim(0, WW); ax.set_ylim(HH, 0); ax.axis("off")
    fig.patch.set_facecolor("#0b0e14")
    im = ax.imshow(best[0]["rgb"], extent=[0, WW, HH, 0])
    detsc = ax.scatter([], [], s=14, c="#8a93a3", alpha=0.7, marker="o")
    shipbox = patches.Rectangle((0, 0), 0, 0, fill=False, ec="#39d0ff", lw=2.0); ax.add_patch(shipbox)
    thrbox = patches.Rectangle((0, 0), 0, 0, fill=False, ec="#ff4d4d", lw=2.2); ax.add_patch(thrbox)
    bombsc = ax.scatter([], [], s=70, c="#ffa033", marker="v", edgecolors="#5a3000", linewidths=0.5)
    hud = ax.text(8, 22, "", color="#e8eef5", fontsize=12, fontweight="bold", family="monospace")
    leg = ax.text(8, HH - 12, "cyan=ship  red=threat-slot (often EMPTY)  orange▼=true bomb (missed when no red box)",
                  color="#cdd6df", fontsize=6.8, family="monospace")

    def upd(i):
        d = best[i]; im.set_data(d["rgb"])
        detsc.set_offsets(np.array(d["dets"]) if d["dets"] else np.empty((0, 2)))
        bombsc.set_offsets(np.array(d["bombs"]) if d["bombs"] else np.empty((0, 2)))
        if d["ship"]:
            shipbox.set_bounds(d["ship"][0] - 13, d["ship"][1] - 13, 26, 26)
        else:
            shipbox.set_bounds(0, 0, 0, 0)
        if d["thr"]:
            thrbox.set_bounds(d["thr"][0] - 13, d["thr"][1] - 13, 26, 26)
        else:
            thrbox.set_bounds(0, 0, 0, 0)
        if d.get("dead"):
            hud.set_text("SHIP HIT — could not dodge"); hud.set_color("#ff5d5d")
        elif d.get("won"):
            hud.set_text("CLEARED"); hud.set_color("#7CFC8A")
        else:
            hud.set_text(f"act={ANAME[d['a']]:4s}  V={d['V']:.2f}  threat seen? {'Y' if d['seen'] else 'N'}")
            hud.set_color("#7CFC8A" if d["seen"] else "#ffd27f")
        return im, detsc, bombsc, shipbox, thrbox, hud, leg

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    anim = animation.FuncAnimation(fig, upd, frames=len(best), interval=120, blit=False)
    anim.save(OUT + ".gif", writer=animation.PillowWriter(fps=8)); print(f"saved {OUT}.gif", flush=True)
    try:
        import imageio_ffmpeg; matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
        anim.save(OUT + ".mp4", writer=animation.FFMpegWriter(fps=8, bitrate=2200)); print(f"saved {OUT}.mp4", flush=True)
    except Exception as e:
        print(f"(mp4 skipped: {e})", flush=True)
    plt.close(fig)
    seen = np.mean([r["seen"] for r in best[:-1]]) if len(best) > 1 else 0
    print(f"threat-slot occupied on {100*seen:.0f}% of frames (the dodge-blindness, visualized)")


if __name__ == "__main__":
    render()
