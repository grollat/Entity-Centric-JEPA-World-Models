"""
A1 — DISCOVER sub-goals (no hand-coding): cluster the oracle-STATE vectors in the ~H frames before each reward event,
per channel (progress r>0, threat r<0). Cluster count is SWEPT (silhouette), σ = MEASURED (median pairwise distance).
Prototypes are decoded eval-only (distance / |relative bearing| to the opponent) for interpretation ONLY — the
mechanism never names them. Gate: coherent clusters ⇒ proceed to A2; noisy ⇒ the state doesn't support sub-goals.

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python subgoal_value/discover_subgoals.py [game]
"""
from __future__ import annotations
import os, sys, math, json
import numpy as np
for p in [".", "phase2", "phase4", "full_architecture"]:
    sys.path.insert(0, p)
sys.argv_game = sys.argv[1] if len(sys.argv) > 1 else "combat"
sys.argv = ["x"]
import nonreg_allgames as NR
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

K = NR.K


def pre_event_states(eps, sign, H):
    """all state vectors in the H frames strictly before each reward event of the given sign, pooled over episodes."""
    out = []
    for e in eps:
        s, r = e["s"], e["r"]
        ev = np.where((r > 0) if sign > 0 else (r < 0))[0]
        for t in ev:
            out.append(s[max(0, t - H):t])
    return np.concatenate(out) if out else np.zeros((0, s.shape[1]))


def best_k(X, kmax=6):
    """sweep k by silhouette (measured, not hand-set). k=1 if no split beats a small silhouette floor."""
    if len(X) < 20:
        return 1, {}
    scores = {}
    for k in range(2, min(kmax, len(X) // 5) + 1):
        lab = KMeans(k, n_init=5, random_state=0).fit_predict(X)
        scores[k] = float(silhouette_score(X, lab)) if len(set(lab)) > 1 else -1
    if not scores or max(scores.values()) < 0.15:
        return 1, scores
    return max(scores, key=scores.get), scores


def sigma(X):
    """MEASURED bandwidth = median pairwise distance (subsample for speed)."""
    if len(X) < 2:
        return 1.0
    idx = np.random.default_rng(0).choice(len(X), min(len(X), 400), replace=False)
    Y = X[idx]; D = np.sqrt(((Y[:, None] - Y[None]) ** 2).sum(-1))
    return float(np.median(D[D > 0]))


def decode(centroid):
    """eval-only interpretation of a prototype: opponent = the most-present slot; report its distance + |bearing|
    (how much the tank must still rotate to aim) + effector speed. NOT used by the mechanism."""
    eff = centroid[:4]; slots = centroid[4:].reshape(K, 7)
    op = int(np.argmax(slots[:, 4]))                                    # most-present slot ≈ the opponent
    dx, dy, vx, vy, pres, cd, sd = slots[op]
    dist = math.hypot(dx, dy); bearing = math.degrees(abs(math.atan2(sd, cd)))
    return dict(dist=round(dist, 2), bearing_deg=round(bearing, 0), opp_speed=round(math.hypot(vx, vy), 2))


def main(game):
    tr = NR.gen(game, 120, 10000); Hp, Ht = NR.measure_hp(game, tr)
    print(f"[{game}] {len(tr)} eps · horizons Hp={Hp} Ht={Ht}", flush=True)
    L = [f"# A1 — DISCOVERED sub-goals ({game}); pre-reward oracle-state clustering (silhouette-swept k, measured σ)", ""]
    found = {}
    for name, sgn, H in (("PROGRESS (pre +reward / sub-win)", +1, Hp), ("THREAT (pre −reward / sub-loss)", -1, Ht)):
        X = pre_event_states(tr, sgn, H)
        k, sc = best_k(X)
        L.append(f"## {name} — {len(X)} pre-event states")
        if k <= 1:
            L.append(f"- silhouette by k: {json.dumps({kk: round(v,2) for kk,v in sc.items()})} → **1 cluster (no coherent split)**")
            found[name] = []
            continue
        km = KMeans(k, n_init=8, random_state=0).fit(X); sg = sigma(X)
        L.append(f"- silhouette by k: {json.dumps({kk: round(v,2) for kk,v in sc.items()})} → **k={k}** · measured σ={sg:.2f}")
        protos = []
        for j in range(k):
            c = km.cluster_centers_[j]; d = decode(c); n = int((km.labels_ == j).sum())
            protos.append(dict(decoded=d, n=n))
            L.append(f"    prototype {j}: n={n} · dist={d['dist']} · |bearing|={d['bearing_deg']:.0f}° · opp_speed={d['opp_speed']}")
        found[name] = protos
    # gate verdict
    nprog = len(found.get("PROGRESS (pre +reward / sub-win)", [])); nthr = len(found.get("THREAT (pre −reward / sub-loss)", []))
    coherent = nprog >= 2 or nthr >= 1
    L += ["", f"VERDICT: {'COHERENT sub-goals discovered → proceed to A2' if coherent else 'NO coherent sub-goals → the state does not support decomposition (report + stop)'}",
          f"  (progress prototypes={nprog}, threat prototypes={nthr})"]
    rep = "\n".join(L); print("\n" + rep)
    os.makedirs(os.path.dirname(os.path.abspath(__file__)), exist_ok=True)
    open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"A1_subgoals_{game}.md"), "w").write(rep + "\n")


if __name__ == "__main__":
    main(sys.argv_game)
