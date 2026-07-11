"""Unit tests for the dataset recorder: timestamped output layout + transition array shapes.
Runs under pytest OR as a plain script. Writes to a temp dir (never pollutes data/)."""
import os, sys, json, tempfile, shutil
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from data.record import record


def test_record_layout_and_shapes():
    tmp = tempfile.mkdtemp(prefix="ds_test_")
    try:
        out = record("pacman", n_episodes=2, policy="random", max_steps=40, out_root=tmp, stamp="TESTSTAMP")
        # layout: <tmp>/pacman/TESTSTAMP/{meta.json, records.npz, transitions.npz}
        assert out == os.path.join(tmp, "pacman", "TESTSTAMP")
        assert os.path.isdir(out)
        for fname in ("meta.json", "records.npz", "transitions.npz"):
            assert os.path.exists(os.path.join(out, fname)), f"missing {fname}"
        meta = json.load(open(os.path.join(out, "meta.json")))
        assert meta["game"] == "pacman" and meta["episodes"] == 2
        z = np.load(os.path.join(out, "transitions.npz"))
        N = z["obs"].shape[0]
        assert N == meta["transitions"] and N > 0
        assert z["obs"].shape == (N, 1, 84, 84)
        assert z["next_obs"].shape == (N, 1, 84, 84)
        assert z["action"].shape == (N,)
        assert z["reward"].shape == (N,)
        assert z["done"].shape == (N,)
        assert z["true_entities"].shape[0] == N and z["true_entities"].shape[2] == 5
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_record_all_games_smoke():
    tmp = tempfile.mkdtemp(prefix="ds_test_")
    try:
        from games import GAMES
        for g in GAMES:
            out = record(g, n_episodes=1, policy="random", max_steps=25, out_root=tmp, stamp="S")
            assert os.path.exists(os.path.join(out, "transitions.npz"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn(); print(f"  ok  {fn.__name__}")
    print(f"PASS test_data.py ({len(fns)} tests)")


if __name__ == "__main__":
    _run_all()
