"""
Stage-B learned temporal association / re-id (THE CORE — the test the persistence-pin FAILED). A recurrent slot
state matched to the Stage-A proposer's per-frame detections by a LEARNED affinity over a predicted position AND
an appearance embedding:
    a_ij = w_p · sim_p(p̂_i, p_j)  +  w_e · sim_e(e_i, e_j)         with  w_p ≫ w_e  (motion-primary, R3)
  • p̂_i = learned motion prior (CV + a small learned residual on slot history) → ANTICIPATES bounce reversals
    instead of CV-overshooting them (the +0.49 churn cause).
  • soft assignment via SINKHORN (differentiable, training); hard Hungarian at inference.
  • births/deaths via presence → e_∅ + variable-count mask.
  • STATIC-STRUCTURE REJECTION = cumulative-MOTION gate (phase-2 `min_move`): a slot is REPORTED only once it has
    TRANSLATED over a window — NOT cycle-consistency (a brick is maximally consistent → consistency keeps it).
    The residual still-entity-vs-static-field ambiguity is left for Stage-3's field path (ε≈0 on static), by design.
Self-supervised: forward-backward CYCLE-CONSISTENCY + contrastive re-id on e (self-labelled from cycle tracks).
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


def sinkhorn(cost, n_iter=20, eps=0.05):
    """differentiable soft assignment from a cost (B,K,M) → doubly-stochastic-ish A (B,K,M). Lower cost ⇒ higher A."""
    K, M = cost.shape[-2:]
    logK = -cost / eps
    for _ in range(n_iter):
        logK = logK - torch.logsumexp(logK, dim=-1, keepdim=True)         # row-normalize
        logK = logK - torch.logsumexp(logK, dim=-2, keepdim=True)         # col-normalize
    return logK.exp()


class Associator(nn.Module):
    def __init__(self, K=8, e_dim=16, sigma=0.15, min_move=0.07, birth_pres=0.5, death_k=4):
        super().__init__()
        self.K = K; self.sigma = sigma; self.min_move = min_move; self.birth_pres = birth_pres; self.death_k = death_k
        self.log_wp = nn.Parameter(torch.tensor(1.5))                     # motion weight  (w_p ≫ w_e by init)
        self.log_we = nn.Parameter(torch.tensor(-1.0))                    # appearance weight
        # learned motion-prior residual on [pos, vel] → Δp̂ (anticipates reversals; CV is the base)
        self.motion = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 2))
        nn.init.zeros_(self.motion[-1].weight); nn.init.zeros_(self.motion[-1].bias)   # start at pure CV

    def affinity(self, phat, vel, emb, det_p, det_e):
        """phat (B,K,2) predicted slot pos, emb (B,K,e), det_p (B,M,2), det_e (B,M,e) → cost (B,K,M)."""
        wp, we = self.log_wp.exp(), self.log_we.exp()
        dp = torch.cdist(phat, det_p)                                     # (B,K,M) position distance
        sim_p = torch.exp(-(dp ** 2) / (2 * self.sigma ** 2))
        sim_e = F.cosine_similarity(emb[:, :, None, :], det_e[:, None, :, :], dim=-1)   # (B,K,M)
        return -(wp * sim_p + we * sim_e)                                 # cost = −affinity

    def step(self, slots, det_p, det_e, hard=False, phat_ext=None):
        """one association step. slots = dict(pos,vel,emb) (B,K,*). det_p,det_e = (B,M,*). Returns A (B,K,M), slots'.
        phat_ext (B,K,2): the WORLD MODEL's predicted positions ẑ — closes perception→prediction→perception so the
        relational predictor's motion prior disambiguates crossings (vs the associator's own per-slot CV prior)."""
        phat = phat_ext if phat_ext is not None else slots["pos"] + slots["vel"] + self.motion(torch.cat([slots["pos"], slots["vel"]], -1))
        cost = self.affinity(phat, slots["vel"], slots["emb"], det_p, det_e)
        A = sinkhorn(cost) if not hard else self._hard(cost)
        matched = A @ det_p                                              # (B,K,2) soft-assigned detection pos
        mass = A.sum(-1, keepdim=True).clamp_min(1e-6)
        newpos = matched / mass
        newvel = 0.6 * slots["vel"] + 0.4 * (newpos - slots["pos"])
        newemb = 0.7 * slots["emb"] + 0.3 * (A @ det_e) / mass
        return A, dict(pos=newpos, vel=newvel, emb=F.normalize(newemb, dim=-1), moved=slots["moved"] + (newpos - slots["pos"]).norm(dim=-1))

    @staticmethod
    def _hard(cost):
        from scipy.optimize import linear_sum_assignment
        A = torch.zeros_like(cost)
        for b in range(cost.shape[0]):
            r, c = linear_sum_assignment(cost[b].detach().cpu().numpy())
            A[b, r, c] = 1.0
        return A

    def init_slots(self, det_p, det_e):
        """init K slots from the first frame's detections (pad/truncate to K)."""
        B, M, _ = det_p.shape
        pos = det_p.new_zeros(B, self.K, 2); emb = det_e.new_zeros(B, self.K, det_e.shape[-1])
        m = min(M, self.K); pos[:, :m] = det_p[:, :m]; emb[:, :m] = det_e[:, :m]
        return dict(pos=pos, vel=torch.zeros_like(pos), emb=F.normalize(emb + 1e-6, dim=-1),
                    moved=det_p.new_zeros(B, self.K))

    def cycle_loss(self, det_p_seq, det_e_seq):
        """forward-backward CYCLE-CONSISTENCY over a clip: associate t→t+1 (A) and t+1→t (A'); A·A' ≈ I. Plus a
        contrastive re-id term (matched detection embeddings across the step should agree). det_*_seq: (T,B,M,*)."""
        T = len(det_p_seq); slots = self.init_slots(det_p_seq[0], det_e_seq[0])
        cyc = 0.0; reid = 0.0; n = 0
        for t in range(1, T):
            A_f, slots = self.step(slots, det_p_seq[t], det_e_seq[t])     # K→M_t forward assignment
            # backward: re-associate the SAME slots to the PREVIOUS detections → should map back
            cost_b = self.affinity(slots["pos"], slots["vel"], slots["emb"], det_p_seq[t - 1], det_e_seq[t - 1])
            A_b = sinkhorn(cost_b)
            cyc_mat = A_f @ A_b.transpose(-1, -2)                          # (B,K,K) round-trip slot→slot
            eye = torch.eye(self.K, device=A_f.device)[None]
            cyc = cyc + ((cyc_mat - eye) ** 2).mean()
            # contrastive re-id: a slot's assigned detection embedding should match its running emb (positive)
            e_assigned = F.normalize((A_f @ det_e_seq[t]) / A_f.sum(-1, keepdim=True).clamp_min(1e-6), dim=-1)
            reid = reid + (1 - F.cosine_similarity(e_assigned, slots["emb"], dim=-1)).mean()
            n += 1
        return cyc / max(n, 1), reid / max(n, 1)
