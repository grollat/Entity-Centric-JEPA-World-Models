"""
Stage-1 self-supervised training of the Stage-A proposer on ALL 3 games (soft-colour → M1 channels).
Objective: TRANSPORT RECONSTRUCTION of luminance, MOTION-SALIENCY-weighted (R5 — upweight moving pixels so
tiny/rare movers, esp. Combat shells, get a keypoint) + a light presence-variance anti-collapse term.
ONE backbone, ONE objective, no per-game branch. Frames: phase2 unified sim + render_soft + m1.opponent.

    python train_proposer.py            # train + save proposer.pt
"""
from __future__ import annotations
import os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import GAMES, Renderer, NOOP, FIRE, UP, DOWN, LEFT, RIGHT
from softcolor import render_soft
import m1_opponency as m1
from proposer import Proposer
import config as C
from simulator.render import MARGIN as _MARGIN

HERE = os.path.dirname(os.path.abspath(__file__)); CKPT = os.path.join(HERE, "proposer.pt")
GAP = 3; ACTS = {"combat": [UP, UP, LEFT, RIGHT, FIRE, NOOP], "pong": [UP, DOWN, NOOP], "breakout": [LEFT, RIGHT, FIRE, NOOP],
                 "space_invaders": [LEFT, RIGHT, FIRE, NOOP], "pacman": [UP, DOWN, LEFT, RIGHT, NOOP]}
EVAL_WARMUP = 2000                                              # don't run the coverage gate before this many steps (the
#                                                                 keypoint heads are still forming; early evals are noise).
# DEDUP REMOVED (grollat 2026-07-09): the sparsity ℓ1 + asymmetric-redundancy + presence-gated transport that pruned
# duplicate slots are gone. They were unproven and destabilized training — the redundancy term killed a real pacman
# ghost head when two distinct ghosts transiently overlapped, and even collapsed pong's opponent. Duplicate slots are
# now accepted; the world model can down-weight them. Only the core objective remains (recon + anti-collapse + coverage).


def _chan(rgb, Lprev):
    """RGB (84,84,3) → (4,84,84) [L, RG, BY, motion] normalized ~[0,1]; also returns this frame's L.
    rgb : ndarray (84,84,3) uint8 — soft-colour render of the current frame.
    Lprev : ndarray (84,84) float | None — previous frame's raw luminance (0-255 scale); None ⇒ zero motion channel.
    returns : (ch, L) — ch (4,84,84) float32 [L/255, (RG+128)/256, (BY+128)/256, clip(|ΔL|/128,0,1)];
              L (84,84) this frame's raw luminance (0-255) to pass as Lprev next call."""
    opp = m1.opponent(rgb); L = opp[..., 0]
    motion = np.abs(L - Lprev) if Lprev is not None else np.zeros_like(L)
    ch = np.stack([L / 255.0, (opp[..., 1] + 128) / 256.0, (opp[..., 2] + 128) / 256.0, np.clip(motion / 128.0, 0, 1)])
    return ch.astype(np.float32), L


def _episode_channels(game_name, seed, steps=80):
    """roll out one random-action episode and stack its M1 channels + luminance.
    game_name : str — key into GAMES / ACTS selecting the game and its allowed action list.
    seed : int — RNG + env reset seed (episode reset on `done` uses seed+10000+t for determinism).
    steps : int — number of frames to roll out (default 80).
    returns : (chans, lums) — chans (steps,4,84,84) float32 M1 channels; lums (steps,84,84) float32 luminance/255."""
    g = GAMES[game_name](); g.reset(seed); rng = np.random.default_rng(seed); acts = ACTS[game_name]
    chans, lums = [], []; Lprev = None
    for t in range(steps):
        rgb = render_soft(g, Renderer); ch, L = _chan(rgb, Lprev); chans.append(ch); lums.append(L / 255.0); Lprev = L
        _, _, done = g.step(int(rng.choice(acts)))
        if done:
            g.reset(seed + 10000 + t)
    return np.array(chans, np.float32), np.array(lums, np.float32)


class ClipSet(Dataset):
    def __init__(self, n_eps=18, games=("combat", "pong", "breakout")):
        """build the (source,target) pair index over rolled-out episodes of each game.
        n_eps : int — episodes rolled out per game (seed 1000·game_index + ep).
        games : tuple[str] — game names to include; ONE shared backbone/objective over all of them.
        Populates self.X (per-ep channels), self.Lum (per-ep luminance), self.Static (per-ep temporal-median
        chroma field), self.idx (list of (episode, t) with t up to len-GAP)."""
        self.X, self.Lum, self.Static, self.idx = [], [], [], []
        for gi, gname in enumerate(games):
            for ep in range(n_eps):
                ch, lum = _episode_channels(gname, 1000 * gi + ep)
                # STATIC chroma field (the temporal median) — bricks/walls persist, entities move out. Subtracted
                # from the chroma evidence so the appearance channel covers ENTITIES, not the static field.
                chroma = np.abs(ch[:, 1] - 0.5) + np.abs(ch[:, 2] - 0.5)        # (T,84,84)
                static = np.median(chroma, axis=0).astype(np.float32)
                e = len(self.X); self.X.append(ch); self.Lum.append(lum); self.Static.append(static)
                for t in range(len(ch) - GAP):
                    self.idx.append((e, t))
        print(f"proposer dataset: {len(self.idx)} (src,tgt) pairs over {len(self.X)} eps ({len(games)} games)", flush=True)

    def __len__(self):
        """returns : int — number of (source,target) training pairs in the index."""
        return len(self.idx)

    def __getitem__(self, i):
        """i : int — flat index into self.idx → its (episode e, start frame t) pair.
        returns : (xs, xt, lum_t, mw, static) — xs (4,84,84) source frame, xt (4,84,84) target frame t+GAP,
                  lum_t (1,84,84) target luminance, mw (1,84,84) motion-saliency weight 1+30·|ΔL|/max,
                  static (1,84,84) the episode's temporal-median chroma field (all torch tensors)."""
        e, t = self.idx[i]
        xs = torch.from_numpy(self.X[e][t]); xt = torch.from_numpy(self.X[e][t + GAP])
        lum_t = torch.from_numpy(self.Lum[e][t + GAP])[None]
        # motion-saliency weight: upweight recon where luminance CHANGES (movers, R5) — but MODERATELY: a huge
        # weight collapses all keypoints onto the single biggest motion blob (diagnosed). 30× covers shells
        # without starving the static entities; keypoint SEPARATION (in the loss) prevents spatial collapse.
        mw = np.abs(self.Lum[e][t + GAP] - self.Lum[e][t])
        mw = 1.0 + 30.0 * mw / (mw.max() + 1e-6)
        return (xs, xt, lum_t, torch.from_numpy(mw.astype(np.float32))[None],
                torch.from_numpy(self.Static[e])[None])


GAMES5 = ("pong", "breakout", "combat", "space_invaders", "pacman")
EVAL_PAD = 0.03                                                 # eval-only: normalized tolerance ADDED to the sprite's own
#                                                                 half-extent when counting a keypoint as "on" a target
#                                                                 (a few px). A SCORER threshold (box test handles big
#                                                                 paddles AND small ghosts uniformly), not on the model path.


def _cov_targets(game, info):
    """EVAL-ONLY (uses g.info(), permitted in a scorer): the entity instances the proposer MUST detect for `game` —
    the effector plus the config role movers (ghost0..3, opponent, ball, shell, bomb, bullet). Aliens/pellets are a
    FIELD, never targets. returns list[(type_key:str, x, y, w, h)] — center + sprite extent (for the on-sprite test)."""
    ents = info["entities"]; out = []
    eff = next((e for e in ents if getattr(e, "effector", False)), None)
    if eff is not None:
        out.append(("effector", eff.x, eff.y, eff.w, eff.h))
    names = set(C._ROLES.get(game, []))                          # role names to slot (shell repeats → matched by name)
    for e in ents:
        if e.name in names:
            out.append((e.name, e.x, e.y, e.w, e.h))
    return out


@torch.no_grad()
def _coverage(m, games, dev, n_eps=3, steps=120, base=90000):
    """held-out per-object coverage: roll out random-action episodes (seeds disjoint from the training data's
    1000·gi+ep), run the proposer, and for every ground-truth target measure the fraction of its present-frames
    that have SOME present keypoint within EVAL_R. m : Proposer.  games : tuple[str].  dev : device.
    returns dict {"game/type": coverage∈[0,1]} over target types with ≥20 present-frames (stable estimate)."""
    was_training = m.training; m.eval()
    per = {}
    for gi, game in enumerate(games):
        for ep in range(n_eps):
            sd = base + gi * 100 + ep; g = GAMES[game](); g.reset(sd); rng = np.random.default_rng(sd); acts = ACTS[game]
            M1, TGT, WH, Lprev = [], [], None, None
            for t in range(steps):
                ch, L = _chan(render_soft(g, Renderer), Lprev); M1.append(ch); Lprev = L
                info = g.info(); WH = (info["width"], info["height"]); TGT.append(_cov_targets(game, info))
                _, _, done = g.step(int(rng.choice(acts)))
                if done:
                    g.reset(sd + 50000)
            kp, pres, _, _ = m.detect(torch.from_numpy(np.array(M1, np.float32)).to(dev))
            kp = kp.cpu().numpy(); pres = pres.cpu().numpy(); Wd, Hd = WH; K = kp.shape[1]
            sxn = (2 - 4 * _MARGIN) / Wd; syn = (2 - 4 * _MARGIN) / Hd     # sim→normalized scale (matches render margin)
            nx = lambda x, W: x / W * (2 - 4 * _MARGIN) + (2 * _MARGIN - 1)
            for t, tg in enumerate(TGT):
                for typ, x, y, w, h in tg:
                    gx, gy = nx(x, Wd), nx(y, Hd)
                    hx, hy = w / 2 * sxn + EVAL_PAD, h / 2 * syn + EVAL_PAD   # on-sprite box (half-extent + tolerance)
                    hit = any(pres[t, c] > 0.5 and abs(kp[t, c, 0] - gx) < hx and abs(kp[t, c, 1] - gy) < hy for c in range(K))
                    k = f"{game}/{typ}"; hn = per.setdefault(k, [0, 0]); hn[1] += 1; hn[0] += int(hit)
    if was_training:
        m.train()
    return {k: h / n for k, (h, n) in per.items() if n >= 20}


def train(steps=2500, games=("combat", "pong", "breakout"), ckpt=CKPT, K=8,
          seed=0, eval_every=500, target=0.85):
    """self-supervised proposer training loop (motion-weighted transport recon + anti-collapse + coverage + spur).
    SEEDED + coverage-gated: instead of running to a fixed step count and blindly saving the last weights, this seeds
    init+shuffle (reproducible), evaluates held-out per-object coverage every `eval_every` steps, keeps the BEST
    checkpoint by WORST-object coverage (so ghosts/shells can't be silently dropped), and early-stops once the worst
    object clears `target`.
    steps : int — max optimizer steps (upper bound; may early-stop when the coverage bar is met).
    games : tuple[str] — games to build the ClipSet from (one shared backbone/objective).
    ckpt : str | None — output path for the best {"model": state_dict}; None ⇒ don't write (caller keeps best_state).
    K : int — number of proposer keypoint heads (unified cross-game proposer uses 16).
    seed : int — seeds torch (init) + the DataLoader generator (shuffle) → reproducible run (was UNSEEDED = a lottery).
    eval_every : int — steps between held-out coverage evaluations.
    target : float — worst-object coverage that triggers early-stop (a healthy run; e.g. all ghosts covered).
    returns : (best_score, best_cov, best_state) — best worst-object coverage, its per-type dict, and the state_dict."""
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(seed); np.random.seed(seed)                 # SEED init + numpy; DataLoader shuffle seeded below
    gen = torch.Generator().manual_seed(seed)
    dl = DataLoader(ClipSet(games=games), batch_size=32, shuffle=True, drop_last=True, generator=gen)
    m = Proposer(K=K, C=128, in_ch=4).to(dev); opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    best_score, best_cov, best_state = -1.0, None, None
    def _mover_min(cov):                                          # worst MOVER coverage (effector is agency-latched → excluded)
        mv = [v for k, v in cov.items() if not k.endswith("/effector")]
        return min(mv) if mv else 0.0
    def _evaluate():                                              # eval → keep the best STEP by worst-mover; return early-stop
        nonlocal best_score, best_cov, best_state
        cov = _coverage(m, games, dev); score = _mover_min(cov)
        worst = min((k for k in cov if not k.endswith("/effector")), key=cov.get, default="-")
        print(f"    [eval it={it}] worst-mover cov {score:.2f} ({worst})  best-so-far {max(best_score,score):.2f}", flush=True)
        for k in sorted(cov): print(f"        {k:26s} {cov[k]:.2f}", flush=True)
        if score > best_score:
            best_score = score; best_cov = cov
            best_state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        return best_score >= target
    m.train(); it = 0; t0 = time.time(); stop = False
    while it < steps and not stop:
        for xs, xt, lum_t, mw, static in dl:
            xs, xt, lum_t, mw, static = xs.to(dev), xt.to(dev), lum_t.to(dev), mw.to(dev), static.to(dev)
            recon, kt = m(xs, xt)
            rl = (mw * (recon - lum_t) ** 2).sum() / mw.sum()             # motion-weighted transport recon
            _, pres, _, _ = m.detect(xt)
            anti = F.relu(0.05 - pres.std(0)).mean()                      # presence anti-collapse (slots differ)
            # keypoint SEPARATION (anti-collapse) — reduced now that coverage pulls keypoints to evidence (high
            # separation also forces keypoints onto background = spurious, the diagnosed pong/breakout problem).
            D = torch.cdist(kt, kt)
            off = D + torch.eye(kt.shape[1], device=kt.device)[None] * 9.0
            sep = F.relu(0.25 - off).mean()
            # EVIDENCE per 21×21 cell = MOTION (magno, movers) OR CHROMA (parvo, STILL entities). The diagnostic:
            # 100% of misses were STILL → motion-coverage alone can't cover them; the appearance/chroma term does.
            mwd = F.avg_pool2d(mw, 4).flatten(2).squeeze(1)               # (B,441) motion (1+30·|ΔL|)
            # NOTE: static-field (temporal-median) chroma subtraction was tried + REVERTED — it removed STILL
            # ENTITIES (opponent/paddle that barely move over an episode) along with the field, dropping Pong/
            # Breakout coverage 99→67% / 100→64%. The still-entity-vs-static-field split has no clean label-free
            # resolution (phase-2 finding). Keep raw chroma; breakout brick-spurious is left for Stage-2 association.
            chroma = (xt[:, 1:3] - 0.5).abs().sum(1, keepdim=True)        # (B,1,84,84) chroma magnitude (RG,BY)
            chd = F.avg_pool2d(chroma, 4).flatten(2).squeeze(1)          # (B,441) chroma per cell
            ev = F.relu(mwd - 1.5) + 8.0 * F.relu(chd - 0.05)            # FULL motion ∪ chroma evidence (for spur)
            evn = ev / (ev.amax(1, keepdim=True) + 1e-6)                 # per-sample normalized [0,1] (spur uses this)
            # R5 PER-REGION NORMALIZATION via MOTION-DOMINANT coverage. Plain magnitude-weighting let a dense FIELD
            # (24-alien block / brick wall) dominate the coverage gradient by cell COUNT and pull every keypoint onto
            # it, starving the isolated continuants. Fix: gate coverage on MOTION-DOMINANT evidence (chroma ×2 not
            # ×8) — the continuants are motion-salient (ship/bullet/bomb 27-34% of max-motion vs the field's 13%),
            # the field is chroma-salient — then a soft gate at the continuant/field gap (chroma keeps full weight in
            # `spur` for still-entity validation). Cost (banked): demotes SLOW chroma-only continuants in field-light
            # games (breakout paddle 100→70, pong opponent 84→74) — the "still entity needs chroma" finding; hence
            # proposer.pt (validated games) is kept SEPARATE from this SI-tuned proposer_si.pt.
            # DENSITY-NORMALIZED unification (÷ local density) was TRIED + REVERTED: it rewards ANY isolated evidence
            # incl. background-noise specks → keypoints chase noise (spurious 70%, SI ship/bullet collapse). Negative.
            ev_cov = F.relu(mwd - 1.5) + 2.0 * F.relu(chd - 0.05)        # motion-dominant evidence for COVERAGE
            evcn = ev_cov / (ev_cov.amax(1, keepdim=True) + 1e-6)
            evw = torch.sigmoid((evcn - 0.5) / 0.06)                     # gate: motion-salient continuant > slow field
            gy, gx = torch.meshgrid(torch.linspace(-1, 1, 21, device=dev), torch.linspace(-1, 1, 21, device=dev), indexing="ij")
            cells = torch.stack([gx.reshape(-1), gy.reshape(-1)], -1)[None].expand(kt.shape[0], -1, -1)  # (B,441,2)
            mind = torch.cdist(cells, kt).min(-1).values                 # (B,441) nearest keypoint per cell
            cover = (evw * mind).sum() / (evw.sum() + 1e-6)             # spatial covering of every significant cell
            # SPURIOUS (item 3): a present keypoint must be backed by EVIDENCE — penalize presence where the
            # keypoint sits on no motion-or-chroma (the K≫entities extras firing on background).
            ev_at_kp = F.grid_sample(evn.reshape(-1, 1, 21, 21), kt[:, :, None, :], align_corners=True).squeeze(-1).squeeze(1)  # (B,K)
            spur = (pres * F.relu(0.15 - ev_at_kp)).mean()
            # PRE-DEDUPE loss: core objective only — motion-weighted transport recon + presence anti-collapse (anti) +
            # keypoint separation (sep) + evidence coverage (cover) + spurious-presence penalty (spur). The sparsity/
            # redundancy/floor dedup terms were removed (see EVAL_WARMUP note): duplicate slots are accepted.
            loss = rl + 0.1 * anti + 0.2 * sep + 2.0 * cover + 1.0 * spur
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 10.0); opt.step()
            if it % 250 == 0:
                print(f"  step {it} recon {rl.item():.4f} presΣ {pres.mean().item():.2f} ({time.time()-t0:.0f}s)", flush=True)
            it += 1
            if it % eval_every == 0 and it > EVAL_WARMUP:         # gate only AFTER warmup (heads have found movers)
                if _evaluate():
                    print(f"    target {target:.2f} met at it={it} — early stop", flush=True); stop = True; break
            if it >= steps:
                break
    if best_state is None:                                        # steps < first eval — evaluate the final weights
        _evaluate()
    if ckpt is not None:
        torch.save({"model": best_state}, ckpt); print(f"saved {ckpt}  worst-object cov {best_score:.2f} ({time.time()-t0:.0f}s)", flush=True)
    return best_score, best_cov, best_state


def train_gated(seeds=(0, 1, 2), target=0.6, steps=5000, games=GAMES5, ckpt=CKPT, K=16, eval_every=500):
    """SEED LOTTERY → GATE. The old path ran one UNSEEDED run and saved whatever it landed on — init+shuffle variance
    dropped pacman ghosts to 53% on a bad draw. This runs `train` across seeds and selects the run where NO object
    collapsed RELATIVE to what the pool proves is achievable: bar per object = (best across seeds) — so SI-bullet
    (achievable ≈0.25) has a low bar while ghosts (achievable ≈1.0) have a high one. No per-game constants; the pool
    self-calibrates each object's difficulty. A run that reaches absolute worst-mover ≥ `target` short-circuits the
    rest (already strong). seeds : tuple[int] tried in order. target : absolute worst-mover early-stop.
    steps/games/K/eval_every : forwarded to `train`. ckpt : final checkpoint. returns (rel_score, winning cov)."""
    runs = []                                                     # (seed, worst_mover, cov, state)
    for s in seeds:
        print(f"\n===== proposer seed {s} =====", flush=True)
        score, cov, state = train(steps, games, None, K, seed=s, eval_every=eval_every, target=target)
        print(f"  seed {s}: worst-mover cov {score:.2f}", flush=True)
        runs.append((s, score, cov, state))
        if score >= target:                                       # a genuinely strong run — no need for more seeds
            break
    movers = sorted({k for _, _, cov, _ in runs for k in cov if not k.endswith("/effector")})
    best_across = {k: max(cov.get(k, 0.0) for _, _, cov, _ in runs) for k in movers}   # per-object achievable ceiling
    def _rel(cov):                                                # worst object RELATIVE to its achievable ceiling
        return min((cov.get(k, 0.0) / best_across[k] if best_across[k] > 1e-6 else 1.0) for k in movers)
    gseed, _, gcov, gstate = max(runs, key=lambda r: (_rel(r[2]), np.mean([r[2].get(k, 0.0) for k in movers])))
    torch.save({"model": gstate}, ckpt)
    print(f"\nSAVED proposer seed {gseed} — no object below {_rel(gcov):.0%} of achievable → {ckpt}", flush=True)
    for k in sorted(gcov):
        tag = "" if k.endswith("/effector") else f"  ({gcov[k]/best_across[k]:.0%} of best)"
        print(f"    {k:26s} {gcov[k]:.2f}{tag}", flush=True)
    return _rel(gcov), gcov


if __name__ == "__main__":
    train_gated()
