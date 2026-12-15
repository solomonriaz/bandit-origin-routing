"""Settings beyond the edges of the tuning grid, scored on the tuning seeds.

    python tools/edge_probe.py   # writes edge_probe.json

experiment.py flags tuned settings that land on a grid edge. This checks
the next settings out, to see whether a baseline was held back by the grid.
"""
import json
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiment import TUNE_SEEDS, score  # noqa: E402

CFGS = ([("Discounted UCB", dict(gamma=g, xi=x)) for g in (0.95, 0.98) for x in (1e-6, 1e-5)]
        + [("Discounted UCB", dict(gamma=0.99, xi=1e-6))]
        + [("Discounted TS", dict(gamma=g, sd0=s)) for g in (0.95, 0.98) for s in (0.1, 0.3)]
        + [("Discounted TS", dict(gamma=0.99, sd0=0.1))])


def f(c):
    n, kw = c
    return {"policy": n, "params": kw,
            "regret_ms_tuning": float(np.mean([score(("tuning", s, n, kw))["regret_ms_per_request"] for s in TUNE_SEEDS]))}


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as ex:
        rows = list(ex.map(f, CFGS))
    (ROOT / "edge_probe.json").write_text(json.dumps(rows, indent=1) + "\n")
    for r in rows:
        print(r)
