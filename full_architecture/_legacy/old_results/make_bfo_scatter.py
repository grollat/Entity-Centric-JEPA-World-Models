"""FIG 4a — BFO continuant: decoded-vs-true entity position (px) from the frozen latent, per game, annotated with R²
(effector + movers). Same readout as world_model_eval."""
import os, sys
for p in [".", "phase1", "phase2", "phase4", "full_architecture"]:
    sys.path.insert(0, p)
sys.argv = ["x"]
import numpy as np, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
import world_model as WM
import config as C
import portability.combat_orientation_state as cos

dev = cos.get_device(); FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
G = ["pong", "breakout", "combat", "space_invaders", "pacman"]


@torch.no_grad()
def collect(game, wm, base, n):
    Z, PX, ISEFF = [], [], []
    for ep in range(n):
        f, pos, pres, a, ori = WM.episode(game, base + ep)
        for t in range(WM.STACK, len(f)):
            z = WM._bind_field(wm, torch.from_numpy(f[t][None]).float().to(dev), torch.from_numpy(pos[t][None]).float().to(dev),
                               torch.from_numpy(ori[t][None]).float().to(dev), torch.from_numpy(pres[t][None]).float().to(dev))[0].cpu().numpy()
            for s in range(C.NS[game]):
                if pres[t][s]:
                    Z.append(z[s]); PX.append([(pos[t][s, 0] + 1) / 2 * 84, (pos[t][s, 1] + 1) / 2 * 84]); ISEFF.append(s == 0)
    return np.array(Z), np.array(PX), np.array(ISEFF)


def main():
    fig, ax = plt.subplots(1, 5, figsize=(18, 3.7))
    for i, game in enumerate(G):
        wm = WM._model(game, dev); wm.load_state_dict(torch.load(WM.CKPT(game), map_location=dev)["model"]); wm.eval()
        Ztr, Ytr, _ = collect(game, wm, 40000, 8); R = Ridge(10.0).fit(Ztr, Ytr)
        Zte, Yte, eff = collect(game, wm, 60000, 8); Pd = R.predict(Zte)
        def r2(m):
            yy, pp = Yte[m], Pd[m]; ss = ((yy - yy.mean(0)) ** 2).sum(); return 1 - ((pp - yy) ** 2).sum() / ss if ss > 1e-6 else float("nan")
        ax[i].scatter(Yte[eff, 0], Pd[eff, 0], s=3, alpha=.3, color="#4c78a8", label="effector")
        ax[i].scatter(Yte[~eff, 0], Pd[~eff, 0], s=3, alpha=.3, color="#e15759", label="movers")
        ax[i].plot([0, 84], [0, 84], "k--", lw=.8)
        ax[i].set_title(f"{game}\nR² eff {r2(eff):.2f} · mov {r2(~eff):.2f}", fontsize=9)
        ax[i].set_xlabel("true x (px)"); ax[i].set_xlim(0, 84); ax[i].set_ylim(0, 84)
        if i == 0:
            ax[i].set_ylabel("decoded x (px)"); ax[i].legend(fontsize=7)
    fig.suptitle("FIG 4a — BFO continuant: entity position decodes from the frozen bound latent (all 5 games)", y=1.03, fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_bfo_continuant.png"), dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)
    print("wrote fig_bfo_continuant.png\nBFO_SCATTER_DONE")


if __name__ == "__main__":
    main()
