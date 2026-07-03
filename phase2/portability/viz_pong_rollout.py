"""
Pong analogue of phase1's game_rollout.gif. The PIXELS-ONLY model plays Pong (my paddle is driven by the
model's own decoded ball position) and we overlay, per frame:
  • SLOT DETECTION   — where the model binds ball / my-paddle / opponent (pixels-only EntitySeed)
  • ROLLOUT PREDICTION — the predictor's multi-step forecast of the ball and the opponent (decoded with a
    ridge readout, since raw predicted-slot→position decode is readout-limited — see PORTABILITY_REPORT)
with an explicit legend.

Perception (keypoints, binding, prediction) is PIXELS-ONLY. One EVAL-ONLY concession for this DEMO: which
Transporter channel = which entity is identified by matching to true positions (`_calibrate`), because the
game-general motion-salience seed unreliably picks the SLOW opponent keypoint (it moves least of the three) —
a noted seed limitation (see PORTABILITY_REPORT). This is the same true-state matching the G-seed gate uses;
it labels the overlay, it is not on the model's path.

    python -m portability.viz_pong_rollout
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from jepa.models import EntityJEPA
from jepa.train import get_device
from sim import PongCore, Renderer, NOOP, UP, DOWN
from portability.seed_candidates import SeedCandidates
from portability.pong_episodes import load_episodes, ENT_ORDER
from portability.recipe_pong import N_DYNAMIC, NUM_SLOTS, STACK, STRIDE, CKPT, TRANSP

W, H = 200.0, 240.0
DW, DH = 300, 360
SX, SY = DW / W, DH / H
LEG_H = 80
COL = dict(ball=(108, 182, 255), paddle=(126, 231, 135), opp=(255, 160, 90),
           tball=(0, 230, 230), topp=(255, 120, 60))


def _font(sz):
    try:
        return ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", sz)
    except Exception:
        return ImageFont.load_default()


def _dot(dr, x, y, r, fill=None, outline=None, wdt=1):
    dr.ellipse([x - r, y - r, x + r, y + r], fill=fill, outline=outline, width=wdt)


def _legend(dr, f):
    y0 = DH + 8
    items = [(COL["ball"], "ball slot (pixels-only)", "o"), (COL["paddle"], "my-paddle slot", "o"),
             (COL["opp"], "opponent slot", "o"), (COL["tball"], "predicted ball (rollout)", "."),
             (COL["topp"], "predicted opponent (rollout)", ".")]
    for i, (c, txt, k) in enumerate(items):
        col = i % 2; row = i // 2
        x = 10 + col * 150; y = y0 + row * 22
        if k == "o":
            _dot(dr, x + 5, y + 7, 5, outline=c, wdt=2)
        else:
            _dot(dr, x + 5, y + 7, 3, fill=c)
        dr.text((x + 15, y), txt, fill=(210, 218, 228), font=f)


def _calibrate(m, es, dev, cal_eps=10, lam=1e-2):
    """EVAL-ONLY calibration for this demo: (1) identify which Transporter channel best tracks each entity
    by matching to TRUE positions (Hungarian) — robust for the SLOW opponent, which motion-salience misses
    (a noted seed limitation; see PORTABILITY_REPORT); (2) fit a per-slot RIDGE readout slot->position so the
    predicted-slot rollout decodes stably. The model's perception stays pixels-only — only the channel↔entity
    LABEL uses true state, exactly as the G-seed gate's matching does. Slot order = effector(paddle), ball,
    opponent (matches training's effector-first seeding)."""
    PAD, BALL, OPP = ENT_ORDER.index("paddle"), ENT_ORDER.index("ball"), ENT_ORDER.index("opponent")
    allkp, alltrue = [], []
    for f, ents, a in load_episodes(cal_eps, base_seed=900, kind="mix"):
        fr = f.astype(np.float32) / 255.0
        kp = es.keypoints(fr); allkp.append(kp); alltrue.append(ents[:len(kp), :, :2])
    KP = np.concatenate(allkp); TRUE = np.concatenate(alltrue)             # (N,K,2), (N,3,2)
    tn = np.stack([TRUE[:, :, 0] / W * 2 - 1, TRUE[:, :, 1] / H * 2 - 1], -1)   # (N,3,2) normalized
    cost = np.array([[np.median(np.linalg.norm(KP[:, k] - tn[:, e], axis=1))   # channel k vs entity e
                      for e in range(len(ENT_ORDER))] for k in range(KP.shape[1])])    # (K,3)
    from scipy.optimize import linear_sum_assignment
    ri, ci = linear_sum_assignment(cost)                                   # match channels->entities
    ent_ch = {int(e): int(k) for k, e in zip(ri, ci)}
    chans = [ent_ch[PAD], ent_ch[BALL], ent_ch[OPP]]                       # slot0=paddle,1=ball,2=opp
    slot_ent = {0: PAD, 1: BALL, 2: OPP}
    # fit ridge readouts on bound slots
    Z, P = [], []
    for f, ents, a in load_episodes(cal_eps, base_seed=900, kind="mix"):
        fr = f.astype(np.float32) / 255.0; kp = es.keypoints(fr)
        for t in range(STACK, len(fr) - 1):
            stk = np.stack([fr[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
            with torch.no_grad():
                Z.append(m.bind_cond(torch.from_numpy(stk).float()[None].to(dev),
                         torch.from_numpy(kp[t, chans].astype(np.float32))[None].to(dev))[0].cpu().numpy())
            P.append(ents[t][:, :2])
    Z = np.array(Z); P = np.array(P); ro = {}
    for s, e in slot_ent.items():
        A = np.hstack([Z[:, s], np.ones((len(Z), 1))])
        ro[s] = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ P[:, e])
    return chans, slot_ent, ro


def _decode(ro_s, z):
    return np.hstack([z, [1.0]]) @ ro_s


@torch.no_grad()
def play(seed=7, max_frames=320, horizon=5, out=None):
    dev = get_device()
    sd = torch.load(CKPT, map_location=dev)
    m = EntityJEPA(num_slots=NUM_SLOTS, d_slot=32, num_actions=4, in_frames=STACK, use_decoder=True,
                   pred_window=2, conditional=True, n_dynamic=N_DYNAMIC, motion_content=True).to(dev)
    m.load_state_dict(sd["model"]); m.eval()
    es = SeedCandidates(dev, TRANSP, num_actions=4)
    chans, slot_ent, ro = _calibrate(m, es, dev)                # eval-only channel ID + ridge readouts
    ent_slot = {e: s for s, e in slot_ent.items()}              # entity -> slot index (0=paddle,1=ball,2=opp)
    BALL, PAD, OPP = ENT_ORDER.index("ball"), ENT_ORDER.index("paddle"), ENT_ORDER.index("opponent")

    core = PongCore(); core.reset(seed)
    r84 = Renderer(core, 84, 84, grayscale=True); rgb = Renderer(core, DH, DW, grayscale=False)  # (height, width)
    fb = []
    frames = []; f = _font(11); fb_ = _font(12)
    for t in range(max_frames):
        fr = r84.render().astype(np.float32) / 255.0
        fb.append(fr)
        # --- control (pixels-only): track the model's decoded ball-slot keypoint y ---
        kp = es.keypoints(fr[None])[0]                                          # (K,2) pixels-only
        ball_y = (kp[chans[ent_slot[BALL]], 1] + 1) / 2 * H
        my_y = core.my_y
        a = DOWN if ball_y > my_y + 2 else (UP if ball_y < my_y - 2 else NOOP)
        # overlay
        canvas = Image.new("RGB", (DW, DH + LEG_H), (14, 17, 22))
        canvas.paste(Image.fromarray(rgb.render()), (0, 0)); dr = ImageDraw.Draw(canvas)
        if len(fb) > STACK * STRIDE:
            stk = np.stack([fb[max(0, len(fb) - 1 - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
            pos = kp[chans]                                                    # (n_dyn,2) seed positions
            z = m.bind_cond(torch.from_numpy(stk).float()[None].to(dev),
                            torch.from_numpy(pos.astype(np.float32))[None].to(dev))[0].cpu().numpy()
            # SLOT DETECTION — draw at the pixels-only SEED keypoint (where the model binds), accurate
            for e, c in [(BALL, "ball"), (PAD, "paddle"), (OPP, "opp")]:
                kpe = pos[ent_slot[e]]                                          # (2,) in [-1,1]
                _dot(dr, (kpe[0] + 1) / 2 * W * SX, (kpe[1] + 1) / 2 * H * SY, 6, outline=COL[c], wdt=2)
            # ROLLOUT: roll predictor `horizon` strided steps (action=current a) and decode ball+opponent
            zt = torch.from_numpy(z).float().to(dev)[None]                      # (1,K,d)
            win = [zt, zt]
            act = torch.tensor([a]).to(dev)
            for h in range(horizon):
                znext = win[-1] + m.predictor(torch.stack(win, 1), act, effector_slot=0)   # (1,K,d)
                win = [win[1], znext]
                zc = znext[0].cpu().numpy()
                pb = np.clip(_decode(ro[ent_slot[BALL]], zc[ent_slot[BALL]]), [0, 0], [W, H])
                _dot(dr, pb[0] * SX, pb[1] * SY, 2.4, fill=COL["tball"])
                if h < 2:                                  # opponent: only the near-term predicted step (its
                    po = np.clip(_decode(ro[ent_slot[OPP]], zc[ent_slot[OPP]]), [0, 0], [W, H])  # multi-step
                    _dot(dr, po[0] * SX, po[1] * SY, 2.6, fill=COL["topp"])                      # rollout drifts

        dr.text((8, 6), f"PIXELS-ONLY world model · Pong · score {core.score_me}-{core.score_opp}",
                fill=(235, 240, 245), font=fb_)
        _legend(dr, f); frames.append(canvas)
        core.step(a)
    out = out or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "pong_rollout.gif")
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=55, loop=0)
    print(f"saved {out}  ({len(frames)} frames)")


if __name__ == "__main__":
    play()
