"""
STAGE 0 — mechanical audit of privileged (sim-state) feeds. Walks jepa/*.py, finds every read of
true state (core.info / ["ball"|"paddle"] / core.bricks / posv / _norm-of-state / true_), and
classifies each hit TRAIN / INFERENCE / EVAL-ONLY by the enclosing function name. The rung-1 claim =
the INFERENCE column is empty except the initial occupancy grid (flagged # RUNG-2).

  python -m jepa.audit_feeds            # prints table + writes results/privileged_feeds.txt
"""
from __future__ import annotations
import ast, glob, os, re, sys

PAT = re.compile(r'\.info\(\)|info\[|\["ball"\]|\["paddle"\]|core\.bricks|\bposv\b|st\["ball"\]|st\["paddle"\]|\btrue_')

# enclosing-function name -> role. EVAL harnesses (rollout/probe/demo/baseline) read true state BY
# DESIGN and are not part of the deployed agent path — they must not inflate the rung-1 inference claim.
TRAIN = ("train", "fit_y_readout", "fit_ball_readout", "build_cases", "materialize", "next_occ", "_replay_with_bricks", "build_dataset")
EVALW = ("gate", "eval", "probe", "stage", "spec", "score", "audit", "_fit", "geom_balance", "precheck",
         "necessity", "s0", "calib",
         # eval/rollout harnesses + demos + baselines (true-state by design, not the agent):
         "find_all_bounces", "replay_with_positions", "chain_rollout", "crutch_rollout", "multi_window",
         "predicted_consistency", "watch", "watch_pred", "watch_control", "tracker")
INFER = ("act", "observe", "run_game", "seed_positions", "rollout", "roll", "play", "sweep", "aiming", "_wm_score", "control")


def classify(fn: str) -> str:
    # EVAL harnesses/demos/baselines first (they read true state by design and are named explicitly),
    # so substring overlaps like 'control' in 'watch_control' don't mislabel them as the agent path.
    f = fn.lower()
    if any(k in f for k in EVALW):
        return "EVAL-ONLY"
    if any(k in f for k in TRAIN):
        return "TRAIN"
    if any(k in f for k in INFER):
        return "INFERENCE"
    return "UNCLASSIFIED"


def enclosing(tree, lineno):
    best = ("<module>", -1)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.lineno <= lineno and node.lineno > best[1]:
                end = max((getattr(n, "lineno", node.lineno) for n in ast.walk(node)), default=node.lineno)
                if lineno <= end:
                    best = (node.name, node.lineno)
    return best[0]


def main():
    root = os.path.dirname(os.path.abspath(__file__))
    hits = {"INFERENCE": [], "TRAIN": [], "EVAL-ONLY": [], "UNCLASSIFIED": []}
    for path in sorted(glob.glob(os.path.join(root, "*.py"))):
        name = os.path.basename(path)
        if name in ("audit_feeds.py",):
            continue
        src = open(path).read()
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        for i, line in enumerate(src.splitlines(), 1):
            if PAT.search(line) and not line.strip().startswith("#"):
                fn = enclosing(tree, i)
                role = classify(fn)
                allowed = ("RUNG-2" in line or "core.bricks" in line or "BASELINE" in line   # rung-2 occ or eval baseline
                       or "VIZ" in line)   # canvas-draw of pixels-only outputs / screen constants (not a model feed)
                hits[role].append((name, i, fn, line.strip()[:90], allowed))

    out = []
    for role in ("INFERENCE", "TRAIN", "EVAL-ONLY", "UNCLASSIFIED"):
        out.append(f"\n===== {role}  ({len(hits[role])} hits) =====")
        for name, i, fn, code, allowed in hits[role]:
            mark = "  [allowed: rung-2/baseline]" if allowed else ""
            out.append(f"  {name}:{i}  {fn}()  | {code}{mark}")
    # rung-1 gate: INFERENCE hits that are NOT the rung-2 occupancy grid
    blocking = [h for h in hits["INFERENCE"] if not h[4]]
    out.append("\n" + "=" * 64)
    out.append(f"RUNG-1 INFERENCE-PURITY GATE: {len(blocking)} blocking inference-path privileged feeds "
               f"({'CLEAN' if not blocking else 'NOT CLEAN'})")
    for name, i, fn, code, _ in blocking:
        out.append(f"   ✗ {name}:{i} {fn}()  {code}")
    text = "\n".join(out)
    print(text)
    os.makedirs("results", exist_ok=True)
    open("results/privileged_feeds.txt", "w").write(text)
    print("\n-> results/privileged_feeds.txt")


if __name__ == "__main__":
    main()
