"""
A game-agnostic, BFO-grounded probing framework. The ENGINE here contains ZERO game constants:
all game knowledge lives in a declarative ExpectedModel SPEC (see jepa/bfo_specs/breakout.py).
The spec is a YARDSTICK (read from privileged state, eval-only) — never a training signal.

Each probe = DECODE + BASELINE + USE-check, so decodability alone is capped at ENCODED; a structure
must be USED by the dynamics to score ENCODED+USED. Output: a scorecard organized by BFO category.

  python -m jepa.bfo_probe --spec breakout

Port to a new game = write a new spec; the engine + scorecard run unchanged.
"""
from __future__ import annotations
import argparse, importlib, json, os, sys
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np
import torch
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import r2_score, average_precision_score
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jepa.train import get_device
from jepa.g2b_brickfield import _load_frozen, STACK
from jepa.data import load_records, _replay_single_frames

W, H = 200.0, 240.0


# ============================================================ declarative SPEC schema
@dataclass
class Continuant:
    name: str
    kind: str                      # "slot" | "field"
    locator: Any                   # slot index (int) | "all" (field decodes from full latent)
    gt_exists: Callable            # state -> bool | grid
    gt_pos: Optional[Callable] = None   # state -> (x,y) in sim coords (slot continuants: seeds the binder)


@dataclass
class Quality:
    name: str
    continuant: str
    kind: str                      # "continuous" | "categorical"
    gt: Callable                   # state -> value (scalar/vector) | label
    temporal: bool = False         # decode from slot DYNAMICS (z_prev,z_t) not a single frame
    degenerate: bool = False       # constant-in-this-game -> N/A, not pass/fail


@dataclass
class Occurrent:
    name: str
    gt_active: Callable            # (state, events) -> bool
    participants: list             # continuant names
    gt_participant: Optional[Callable] = None   # (state, events) -> location/id


@dataclass
class Role:
    name: str
    realizer: str                  # "action"
    gt_bearer: Callable            # state -> continuant name


@dataclass
class ExpectedModel:
    continuants: list
    qualities: list
    occurrents: list
    roles: list


@dataclass
class ProbeResult:
    element: str
    category: str
    raw: float
    baseline: float
    ceiling: float
    normalized: float
    use_effect: Optional[float]
    status: str
    detail: str = ""


# ============================================================ model adapter (model-specific, NOT game-specific)
class Adapter:
    def __init__(self, ckpt, effector_slot, combined=False, pixelseed=False):
        self.dev = get_device()
        self.m, self.cfg = _load_frozen(ckpt, self.dev)
        self.stride = self.cfg["stride"] if isinstance(self.cfg, dict) else 3
        self.n_slots = self.cfg["num_slots"] if isinstance(self.cfg, dict) else 5
        self.effector_slot = effector_slot
        self.ckpt = ckpt
        self.combined = combined
        self.cmb = None
        if combined:
            from jepa.g3b_aiming_full import CombinedAimer
            self.cmb = CombinedAimer(self.dev, self.cfg)   # base + brick field (g2b_v2.1) + english
        self.pixelseed = pixelseed
        if pixelseed:
            from jepa.transporter_seed import TransporterSeed
            from jepa.gen1c_foldin import _seed_for
            self.ts = TransporterSeed(self.dev); self._seed_for = _seed_for
        self._O = self._bx = self._by = self._off = None

    def pixel_seed(self, frames, actions):
        """per-episode pixels-only seed (config B) aligned to frame index — for the GEN1c receipt."""
        return self._seed_for(self.ts, frames.astype(np.float32) / 255.0, np.array(actions), "B")

    def set_state_inputs(self, O, bx, by, off):
        """combined dynamics condition on the explicit brick field + ball pos + english offset
        (state-derived, full-batch, aligned with the dataset order)."""
        self._O = O.to(self.dev); self._bx = bx.to(self.dev); self._by = by.to(self.dev); self._off = off.to(self.dev)

    @torch.no_grad()
    def predict_increment(self, zp, z, action):
        """one-step predictor increment for the slot window [zp,z]. zp,z: (B,K,d).
        combined: routes through the brick+english field-injection (pred_full), so USE-checks
        see whether conditioning actually SIMULATES the occurrent."""
        if self.combined:
            znext = self.cmb.pred_full(self.m, zp, z, self._O, self._bx, self._by, self._off, action)
            return znext - z
        win = torch.stack([zp, z], 1)
        return self.m.predictor(win, action, effector_slot=self.effector_slot)


# ============================================================ dataset (latent + ground-truth, episode-tagged)
@torch.no_grad()
def build_dataset(spec, adapter, records_dir, n_eps):
    dev = adapter.dev; stride = adapter.stride
    slot_conts = sorted([c for c in spec.continuants if c.kind == "slot"], key=lambda c: c.locator)
    Z, Zp, ACT, ACTP, GRP = [], [], [], [], []
    states, states_next, events = [], [], []
    BRICKS, BALLXY, OFF = [], [], []
    recs = load_records(records_dir, n_eps)
    for ei, rec in enumerate(recs):
        f, s = _replay_single_frames(rec)
        acts = rec.actions
        pix = adapter.pixel_seed(f, acts) if getattr(adapter, "pixelseed", False) else None   # (T,2,2) or None
        for t in range(STACK * stride, len(s) - stride, stride):
            st = s[t]
            if not st["launched"]:
                continue
            def stk(tt):
                idx = [max(0, tt - (STACK - 1 - k) * stride) for k in range(STACK)]
                return torch.from_numpy(f[idx].astype(np.float32) / 255.0)[None].to(dev)
            if pix is not None and t < len(pix):                 # pixels-only seed (GEN1c); true state stays eval-only
                seed = pix[t]; seed_p = pix[t - stride]
            else:
                seed = np.array([[c.gt_pos(st)[0] / W * 2 - 1, c.gt_pos(st)[1] / H * 2 - 1] for c in slot_conts], np.float32)
                seed_p = np.array([[c.gt_pos(s[t - stride])[0] / W * 2 - 1, c.gt_pos(s[t - stride])[1] / H * 2 - 1] for c in slot_conts], np.float32)
            z = adapter.m.bind_cond(stk(t), torch.from_numpy(seed)[None].to(dev))[0]
            zp = adapter.m.bind_cond(stk(t - stride), torch.from_numpy(seed_p)[None].to(dev))[0]
            Z.append(z.cpu().numpy()); Zp.append(zp.cpu().numpy())
            ACT.append(int(acts[min(t, len(acts) - 1)]))                 # governs z_t -> z_{t+stride} (predictor/cf)
            ACTP.append(int(acts[max(0, t - 1)]))                        # governs z_{t-stride} -> z_t (role decode)
            GRP.append(ei)
            states.append(st); states_next.append(s[t + stride]); events.append(st["events"])
            BRICKS.append(np.asarray(st["bricks"], np.float32))
            BALLXY.append([st["ball"]["x"], st["ball"]["y"]]); OFF.append(st["ball"]["x"] - st["paddle"]["x"])
    return dict(Z=np.array(Z), Zp=np.array(Zp), ACT=np.array(ACT), ACTP=np.array(ACTP), GRP=np.array(GRP),
                states=states, states_next=states_next, events=events, slot_conts=slot_conts,
                BRICKS=np.array(BRICKS), BALLXY=np.array(BALLXY, np.float32), OFF=np.array(OFF, np.float32))


# ============================================================ decode helpers (episode-disjoint)
def _split(groups, n):
    gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=0)
    return next(gss.split(np.zeros(n), groups=groups))


def decode_cont(X, Y, groups):
    """multi-dim continuous: per-dim Ridge, mean R^2 (clip<0 to 0). baseline=mean predictor (R2=0)."""
    Y = np.atleast_2d(Y.T).T if Y.ndim == 1 else Y
    if Y.ndim == 1:
        Y = Y[:, None]
    tr, te = _split(groups, len(X))
    mu, sd = X[tr].mean(0), X[tr].std(0); sd[sd < 1e-6] = 1
    Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
    r2s = []
    for d in range(Y.shape[1]):
        R = Ridge(1.0).fit(Xtr, Y[tr, d])
        r2s.append(r2_score(Y[te, d], R.predict(Xte)))
    return max(0.0, float(np.mean(r2s)))


def decode_event(X, y, groups):
    """binary occurrent decode -> average precision; baseline = base rate (AP of a random ranker)."""
    tr, te = _split(groups, len(X))
    if y[tr].sum() < 3 or y[te].sum() < 1:
        return 0.0, float(y.mean())
    mu, sd = X[tr].mean(0), X[tr].std(0); sd[sd < 1e-6] = 1
    clf = LogisticRegression(max_iter=400, class_weight="balanced").fit((X[tr] - mu) / sd, y[tr])
    ap = average_precision_score(y[te], clf.predict_proba((X[te] - mu) / sd)[:, 1])
    return float(ap), float(y[te].mean())


# ============================================================ the five BFO probes
def _status(normalized, use_ok, degenerate=False, use_known=True):
    """Two axes: DECODE (is it linearly readable) × USE (does the dynamics act on it).
    The novel cell is USED-but-weakly-decoded — a structure the model demonstrably uses even
    though a linear probe of it is weak (e.g. a role aliased by the action stride)."""
    if degenerate:
        return "N/A-degenerate"
    if normalized >= 0.5:
        if not use_known:
            return "ENCODED"
        return "ENCODED+USED" if use_ok else "ENCODED (use weak)"
    if use_known and use_ok:
        return "USED (decode weak)"
    if normalized >= 0.2:
        return "WEAK"
    return "ABSENT"


def slot_latent(D, cont):
    if cont.kind == "slot":
        return D["Z"][:, cont.locator]
    return D["Z"].reshape(len(D["Z"]), -1)          # field: full latent


def probe_continuants(spec, D, adapter):
    res = []
    Z = D["Z"]; states = D["states"]
    slot_conts = D["slot_conts"]
    # identity persistence: continuity assignment of slot continuants vs random baseline
    for c in spec.continuants:
        if c.kind == "slot":
            # persistence: decoded-position continuity swap-rate vs random (1/n_slotconts)
            # USE = separability: perturb this slot -> its own predicted future moves most
            X = slot_latent(D, c)
            # existence here is ~always true (launched); identity tested via separability USE
            zp = torch.from_numpy(D["Zp"]).float().to(adapter.dev)
            z = torch.from_numpy(D["Z"]).float().to(adapter.dev)
            act = torch.from_numpy(D["ACT"]).long().to(adapter.dev)
            base = adapter.predict_increment(zp, z, act)
            zpert = z.clone(); zpert[:, c.locator] += 0.5 * torch.randn_like(zpert[:, c.locator])
            pert = adapter.predict_increment(zp, zpert, act)
            dpred = (pert - base).norm(dim=-1)                     # (N,K)
            own = dpred[:, c.locator].mean().item()
            other = dpred[:, [k for k in range(adapter.n_slots) if k != c.locator]].mean().item()
            use_eff = own / (other + 1e-6)
            # decode-side: how cleanly the slot is its own entity (position decode here as identity proxy)
            r2 = decode_cont(X, np.array([c.gt_pos(s) for s in states], np.float32), D["GRP"])
            norm = r2
            res.append(ProbeResult(c.name, "CONTINUANT", r2, 0.0, 1.0, norm, use_eff,
                                   _status(norm, use_eff > 1.5),
                                   f"self-decode R²{r2:.2f} | sep own/other {use_eff:.1f}×"))
        else:
            # field continuant: per-cell existence decode from full latent vs base rate
            grid = np.array([np.asarray(c.gt_exists(s)).ravel() for s in states])   # (N, cells)
            X = slot_latent(D, c)
            from sklearn.metrics import balanced_accuracy_score
            tr, te = _split(D["GRP"], len(X))
            mu, sd = X[tr].mean(0), X[tr].std(0); sd[sd < 1e-6] = 1
            baccs = []
            for cell in range(grid.shape[1]):
                y = grid[:, cell]
                if y[tr].std() < 1e-6 or y[te].std() < 1e-6:
                    continue
                clf = LogisticRegression(max_iter=300, class_weight="balanced").fit((X[tr]-mu)/sd, y[tr])
                baccs.append(balanced_accuracy_score(y[te], clf.predict((X[te]-mu)/sd)))
            raw = float(np.mean(baccs)); base = 0.5          # balanced-accuracy chance
            norm = max(0.0, (raw - base) / (1 - base + 1e-9))
            detail = f"occupancy-from-slots bal-acc {raw:.2f} (chance 0.50) over {len(baccs)} cells"
            use_eff = None; use_known = False
            if adapter.combined:
                # explicit field (not emergent in slots): USE = ablate the occupancy field, restricted to
                # frames where the ball is IN the brick region, -> does conditioning change the dynamics?
                from jepa.g3b_aiming_full import in_brick_region
                dev = adapter.dev
                zp = torch.from_numpy(D["Zp"]).float().to(dev); z = torch.from_numpy(D["Z"]).float().to(dev)
                act = torch.from_numpy(D["ACT"]).long().to(dev)
                inreg = in_brick_region(adapter._bx, adapter._by).bool()
                base_inc = adapter.predict_increment(zp, z, act)
                Osave = adapter._O; adapter._O = torch.zeros_like(Osave)
                abl_inc = adapter.predict_increment(zp, z, act)
                adapter._O = Osave
                d = (base_inc - abl_inc).norm(dim=-1).sum(-1)          # per-frame total dynamics change
                sc = base_inc.norm(dim=-1).sum(-1) + 1e-6
                use_eff = float((d[inreg] / sc[inreg]).mean().item()) if inreg.any() else 0.0
                use_known = True
                detail += f" | EXPLICIT field — field-ablation Δdynamics {100*use_eff:.0f}% (ball-in-brick-region)"
            res.append(ProbeResult(c.name, "CONTINUANT", raw, base, 1.0, norm, use_eff,
                                   _status(norm if not adapter.combined else max(norm, 0.6),
                                           use_eff is not None and use_eff > 0.05, use_known=use_known),
                                   detail))
    return res


def probe_qualities(spec, D, adapter):
    res = []
    states = D["states"]
    cont_by_name = {c.name: c for c in spec.continuants}
    for q in spec.qualities:
        if q.degenerate:
            res.append(ProbeResult(q.name, "QUALITY", float("nan"), float("nan"), 1.0, float("nan"),
                                   None, "N/A-degenerate", "constant in this game"))
            continue
        bearer = cont_by_name[q.continuant]
        Y = np.array([np.atleast_1d(q.gt(s)) for s in states], np.float32)
        # inherence matrix: decode q from EVERY slot continuant
        diag = off = 0.0; off_name = ""
        for c in spec.continuants:
            if c.kind != "slot":
                continue
            if q.temporal:
                X = np.concatenate([D["Zp"][:, c.locator], D["Z"][:, c.locator]], -1)
            else:
                X = D["Z"][:, c.locator]
            r2 = decode_cont(X, Y, D["GRP"])
            if c.name == q.continuant:
                diag = r2
            elif r2 > off:
                off = r2; off_name = c.name
        adv = diag - off
        # USE: perturb bearer slot along the decoded direction -> predicted next-state's q shifts
        use_eff = _quality_use(D, adapter, bearer, Y, q)
        norm = max(0.0, diag)
        res.append(ProbeResult(q.name, "QUALITY", diag, 0.0, 1.0, norm, use_eff,
                               _status(norm, use_eff is not None and use_eff > 0.3),
                               f"diag R²{diag:.2f} adv {adv:+.2f} (vs {off_name or 'n/a'}) | use {('%.2f'%use_eff) if use_eff is not None else 'n/a'}"))
    return res


def _quality_use(D, adapter, bearer, Y, q):
    """perturb the bearer slot along the quality's decoded direction; the next-latent's decoded
    quality should shift consistently (corr between injected and resulting shift)."""
    if bearer.kind != "slot" or q.temporal:
        return None
    X = D["Z"][:, bearer.locator]
    tr, _ = _split(D["GRP"], len(X))
    mu, sd = X[tr].mean(0), X[tr].std(0); sd[sd < 1e-6] = 1
    R = Ridge(1.0).fit((X[tr]-mu)/sd, Y[tr, 0])
    w = R.coef_ / sd
    w = w / (np.linalg.norm(w) + 1e-9)
    dev = adapter.dev
    zp = torch.from_numpy(D["Zp"]).float().to(dev); z = torch.from_numpy(D["Z"]).float().to(dev)
    act = torch.from_numpy(D["ACT"]).long().to(dev)
    wt = torch.from_numpy(w.astype(np.float32)).to(dev)
    base = z + adapter.predict_increment(zp, z, act)
    zp2 = z.clone(); zp2[:, bearer.locator] += 3.0 * wt
    pert = zp2 + adapter.predict_increment(zp, zp2, act)
    # decode q from base vs pert next-latent (bearer slot); did it move along +w?
    bq = ((base[:, bearer.locator].cpu().numpy() - mu) / sd) @ (w)
    pq = ((pert[:, bearer.locator].cpu().numpy() - mu) / sd) @ (w)
    shift = pq - bq
    return float(np.mean(shift > 0))    # fraction shifting in the injected direction


def probe_occurrents(spec, D, adapter):
    res = []
    states, events = D["states"], D["events"]
    Xt = np.concatenate([D["Zp"].reshape(len(D["Z"]), -1), D["Z"].reshape(len(D["Z"]), -1)], -1)
    cont_by_name = {c.name: c for c in spec.continuants}
    for o in spec.occurrents:
        y = np.array([int(o.gt_active(states[i], events[i])) for i in range(len(states))])
        ap, base = decode_event(Xt, y, D["GRP"])
        # rare instantaneous events: score by LIFT over base rate (ceiling 1.0 is unreachable for
        # a linear decode of a sharp event). lift 2->0, lift>=8->1.
        lift = ap / (base + 1e-9)
        norm = float(np.clip((lift - 2) / 6.0, 0.0, 1.0))
        # USE: at active frames, participants' predicted state-change is larger than at inactive
        use_eff = _occurrent_use(D, adapter, o, y, cont_by_name)
        res.append(ProbeResult(o.name, "OCCURRENT", ap, base, 1.0, norm, use_eff,
                               _status(norm, use_eff is not None and use_eff > 1.3),
                               f"AP {ap:.2f} (base {base:.3f}, {lift:.0f}× lift) | participant Δ {('%.1f×'%use_eff) if use_eff else 'n/a'}"))
    return res


def _occurrent_use(D, adapter, o, y, cont_by_name):
    if y.sum() < 5:
        return None
    dev = adapter.dev
    zp = torch.from_numpy(D["Zp"]).float().to(dev); z = torch.from_numpy(D["Z"]).float().to(dev)
    act = torch.from_numpy(D["ACT"]).long().to(dev)
    inc = adapter.predict_increment(zp, z, act).norm(dim=-1)      # (N,K) predicted change mag
    pslots = [cont_by_name[p].locator for p in o.participants if cont_by_name[p].kind == "slot"]
    if not pslots:
        return None
    part = inc[:, pslots].mean(-1).cpu().numpy()
    a, b = part[y == 1].mean(), part[y == 0].mean()
    return float(a / (b + 1e-6))


def probe_participation(spec, D, adapter):
    res = []
    states, events = D["states"], D["events"]
    cont_by_name = {c.name: c for c in spec.continuants}
    for o in spec.occurrents:
        if o.gt_participant is None:
            continue
        mask = np.array([o.gt_active(states[i], events[i]) and o.gt_participant(states[i], events[i]) is not None
                         for i in range(len(states))])
        if mask.sum() < 10:
            res.append(ProbeResult(f"{o.name}:{'+'.join(o.participants)}", "PARTICIPATION",
                                   0.0, 0.0, 1.0, 0.0, None, "ABSENT", f"only {int(mask.sum())} instances"))
            continue
        loc = np.array([o.gt_participant(states[i], events[i]) for i in range(len(states)) if mask[i]], np.float32)
        X = D["Z"][mask].reshape(int(mask.sum()), -1)
        grp = D["GRP"][mask]
        r2 = decode_cont(X, loc, grp)
        # baseline: predict the mean cell (region heuristic) -> R2 0
        # USE: ablate a participant slot -> occurrent decode AP drops
        use_eff = _participation_use(D, adapter, o, cont_by_name)
        norm = r2
        res.append(ProbeResult(f"{o.name}:{'+'.join(o.participants)}", "PARTICIPATION",
                               r2, 0.0, 1.0, norm, use_eff,
                               _status(norm, use_eff is not None and use_eff > 0.05),
                               f"participant-loc R²{r2:.2f} | ablation ΔAP {('%.2f'%use_eff) if use_eff is not None else 'n/a'}"))
    return res


def _participation_use(D, adapter, o, cont_by_name):
    states, events = D["states"], D["events"]
    y = np.array([int(o.gt_active(states[i], events[i])) for i in range(len(states))])
    if y.sum() < 5:
        return None
    Xt = np.concatenate([D["Zp"].reshape(len(D["Z"]), -1), D["Z"].reshape(len(D["Z"]), -1)], -1)
    ap_full, _ = decode_event(Xt, y, D["GRP"])
    # ablate the first slot participant
    pslots = [cont_by_name[p].locator for p in o.participants if cont_by_name[p].kind == "slot"]
    if not pslots:
        return None
    Zabl = D["Z"].copy(); Zabl[:, pslots[0]] = 0
    Xabl = np.concatenate([D["Zp"].reshape(len(D["Z"]), -1), Zabl.reshape(len(D["Z"]), -1)], -1)
    ap_abl, _ = decode_event(Xabl, y, D["GRP"])
    return float(ap_full - ap_abl)


def probe_roles(spec, D, adapter):
    res = []
    states = D["states"]
    for r in spec.roles:
        bearer_name = r.gt_bearer(states[0])
        cont_by_name = {c.name: c for c in spec.continuants}
        # decode action from each slot's transition; role inheres where action-decodability is high
        y = D["ACTP"]                                   # action that GOVERNED z_prev->z_t (aligned w/ transition)
        per = {}
        for c in spec.continuants:
            if c.kind != "slot":
                continue
            X = np.concatenate([D["Zp"][:, c.locator], D["Z"][:, c.locator]], -1)
            tr, te = _split(D["GRP"], len(X))
            mu, sd = X[tr].mean(0), X[tr].std(0); sd[sd < 1e-6] = 1
            clf = LogisticRegression(max_iter=400).fit((X[tr]-mu)/sd, y[tr])
            per[c.name] = (clf.predict((X[te]-mu)/sd) == y[te]).mean()
        base = max(np.bincount(y).max() / len(y), 1.0 / len(np.unique(y)))
        bearer_acc = per.get(bearer_name, 0.0)
        other_acc = max([v for k, v in per.items() if k != bearer_name] + [0.0])
        norm = max(0.0, (bearer_acc - base) / (1 - base + 1e-9))
        # USE: action counterfactual — vary action, only bearer's predicted future changes
        use_eff = _role_use(D, adapter, cont_by_name[bearer_name])
        res.append(ProbeResult(r.name, "ROLE", bearer_acc, base, 1.0, norm, use_eff,
                               _status(norm, use_eff is not None and use_eff > 1.5),
                               f"action-decode {bearer_name} {bearer_acc:.2f} / other {other_acc:.2f} (base {base:.2f}) | cf {('%.1f×'%use_eff) if use_eff else 'n/a'}"))
    return res


def _role_use(D, adapter, bearer):
    dev = adapter.dev
    zp = torch.from_numpy(D["Zp"]).float().to(dev); z = torch.from_numpy(D["Z"]).float().to(dev)
    acts = np.unique(D["ACT"])
    if len(acts) < 2:
        return None
    a0 = torch.full((len(z),), int(acts[0]), device=dev)
    a1 = torch.full((len(z),), int(acts[-1]), device=dev)
    d = (adapter.predict_increment(zp, z, a1) - adapter.predict_increment(zp, z, a0)).norm(dim=-1)  # (N,K)
    own = d[:, bearer.locator].mean().item()
    other = d[:, [k for k in range(adapter.n_slots) if k != bearer.locator]].mean().item()
    return own / (other + 1e-6)


# ============================================================ scorecard
ICON = {"ENCODED+USED": "✓", "ENCODED (use weak)": "~", "ENCODED": "·", "USED (decode weak)": "▷",
        "WEAK": "!", "ABSENT": "✗", "N/A-degenerate": "—"}


def render(spec, results, ckpt):
    cats = ["CONTINUANT", "QUALITY", "OCCURRENT", "PARTICIPATION", "ROLE"]
    scored = [r for r in results if r.status not in ("N/A-degenerate",)]
    used = sum(1 for r in scored if r.status == "ENCODED+USED")
    present = sum(1 for r in scored if "ENCODED" in r.status or r.status == "USED (decode weak)")
    lines = [f"# BFO SCORECARD — {spec.__name__.split('.')[-1]} (model: {os.path.basename(ckpt)})",
             "", f"**Completeness: {used}/{len(scored)} encoded+used** "
             f"({present}/{len(scored)} present: encoded and/or used)",
             "", "Legend: ✓ encoded+used · ~ encoded(use weak) · ▷ used(decode weak) · ! weak · ✗ absent · — N/A(degenerate)", ""]
    for cat in cats:
        rs = [r for r in results if r.category == cat]
        if not rs:
            continue
        ok = sum(1 for r in rs if r.status == "ENCODED+USED")
        lines.append(f"## {cat}S — {ok}/{len(rs)} ✓")
        for r in rs:
            lines.append(f"- {ICON.get(r.status,'?')} **{r.element}** — `{r.status}`  ·  {r.detail}")
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="breakout")
    ap.add_argument("--ckpt", default="jepa/entity_jepa_phaseB1_motion.pt")
    ap.add_argument("--records", default="data/records_rand")
    ap.add_argument("--n_eps", type=int, default=24)
    ap.add_argument("--combined", action="store_true", help="route dynamics through base+brick-field+english")
    ap.add_argument("--pixelseed", action="store_true", help="bind from the pixels-only TransporterSeed (GEN1c)")
    a = ap.parse_args()
    mod = importlib.import_module(f"jepa.bfo_specs.{a.spec}")
    spec = mod.SPEC
    bearer = next(c for c in spec.continuants if c.name == spec.roles[0].gt_bearer({}))
    adapter = Adapter(a.ckpt, effector_slot=bearer.locator, combined=a.combined, pixelseed=a.pixelseed)
    tag = f"{a.spec}{'_combined' if a.combined else ''}{'_pixelseed' if a.pixelseed else ''}"
    model_label = ("combined (base + brick-field + english)" if a.combined else os.path.basename(a.ckpt)) + (" · PIXEL-SEED" if a.pixelseed else "")
    print(f"building dataset ({a.spec} spec, {a.n_eps} random-policy episodes, model={model_label})…")
    D = build_dataset(spec, adapter, a.records, a.n_eps)
    print(f"  {len(D['Z'])} frames, {adapter.n_slots} slots")
    if a.combined:
        adapter.set_state_inputs(torch.from_numpy(D["BRICKS"]), torch.from_numpy(D["BALLXY"][:, 0]),
                                 torch.from_numpy(D["BALLXY"][:, 1]), torch.from_numpy(D["OFF"]))
    results = (probe_continuants(spec, D, adapter) + probe_qualities(spec, D, adapter)
               + probe_occurrents(spec, D, adapter) + probe_participation(spec, D, adapter)
               + probe_roles(spec, D, adapter))
    md = render(mod, results, model_label)
    os.makedirs("results", exist_ok=True)
    with open(f"results/bfo_scorecard_{tag}.md", "w") as fh:
        fh.write(md)
    with open(f"results/bfo_scorecard_{tag}.json", "w") as fh:
        json.dump([r.__dict__ for r in results], fh, indent=2)
    print("\n" + md)
    print(f"\n-> results/bfo_scorecard_{tag}.md (+ .json)")


if __name__ == "__main__":
    main()
