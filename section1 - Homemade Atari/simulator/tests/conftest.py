"""Put the repo root on sys.path so `core`, `games`, `data` import under pytest (run from anywhere)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
