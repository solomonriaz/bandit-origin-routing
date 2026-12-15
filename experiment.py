"""Routing requests across origin paths with non-stationary bandits.

    python experiment.py     # writes metrics.json; ~35 min on an M4

Each policy's knobs are tuned on three tuning-world seeds, then frozen and
scored on ten fresh seeds of the tuning world and ten of the held-out
world. Regret is measured against a dynamic oracle that always takes the
route with the lowest true current mean latency. Every number in the
README comes from metrics.json.
"""
import itertools
import json
import pathlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from src.env import HELD_OUT, TUNING, Env
from src.policies import DiscountedTS, DiscountedUCB, EWMAProbe, FactoredTS, SlidingWindowUCB, run

ROOT = pathlib.Path(__file__).resolve().parent
TUNE_SEEDS = (100, 101, 102)
TEST_SEEDS = tuple(range(10))
GRIDS = {
    "EWMA + probes": (EWMAProbe, {"eps": [0.01, 0.03, 0.1], "alpha": [0.2, 0.5, 0.8]}),
    "UCB1": (DiscountedUCB, {"xi": [0.01, 0.1, 1.0]}),
    "Discounted UCB": (DiscountedUCB, {"gamma": [0.99, 0.995, 0.999], "xi": [1e-5, 3e-5, 1e-4, 3e-4, 1e-3]}),
    "Sliding-window UCB": (SlidingWindowUCB, {"window": [150, 300, 1000], "xi": [1e-5, 3e-5, 1e-4, 3e-4, 1e-3]}),
    "Discounted TS": (DiscountedTS, {"gamma": [0.99, 0.995, 0.999], "sd0": [0.3, 1.0, 2.0]}),
    "Factored TS": (FactoredTS, {"gamma_shared": [0.98, 0.995, 0.999], "sd0": [2.0, 5.0, 10.0]}),
}
WORLDS = {"tuning": TUNING, "held_out": HELD_OUT}


def score(job):
    world, seed, name, kw = job
    env = Env(WORLDS[world], seed)
    cls = GRIDS[name][0]
    lat, chosen, best = run(env, cls(env.w.regions, env.w.routes, np.random.default_rng(seed + 7), **kw))
    small = env.region >= env.w.regions // 2  # the six least-busy regions
    return {"world": world, "seed": seed, "policy": name, "params": kw,
            "regret_ms_per_request": float((chosen - best).mean()),
            "regret_ms_small_regions": float((chosen - best)[small].mean()),
            "mean_latency_ms": float(lat.mean()), "p95_latency_ms": float(np.percentile(lat, 95)),
            "oracle_mean_latency_ms": float(best.mean())}


def grid(name):
    keys, vals = zip(*GRIDS[name][1].items())
    return [dict(zip(keys, v)) for v in itertools.product(*vals)]


def main():
    with ProcessPoolExecutor(2) as ex:
        tune_jobs = [("tuning", s, n, kw) for n in GRIDS for kw in grid(n) for s in TUNE_SEEDS]
        tune = list(ex.map(score, tune_jobs))
        chosen, edges = {}, {}
        for n in GRIDS:
            by = {}
            for r in tune:
                if r["policy"] == n:
                    by.setdefault(json.dumps(r["params"], sort_keys=True), []).append(r["regret_ms_per_request"])
            chosen[n] = json.loads(min(by, key=lambda k: np.mean(by[k])))
            for key, vals in GRIDS[n][1].items():  # flag settings on the edge of their grid
                if len(vals) > 1 and chosen[n][key] in (vals[0], vals[-1]):
                    edges.setdefault(n, []).append(key)
            print(n, chosen[n], min(np.mean(v) for v in by.values()), flush=True)
        test = list(ex.map(score, [(w, s, n, chosen[n]) for w in WORLDS for n in GRIDS for s in TEST_SEEDS]))
    summary = {}
    for w in WORLDS:
        summary[w] = {}
        for n in GRIDS:
            rows = [r for r in test if r["world"] == w and r["policy"] == n]
            reg = np.array([r["regret_ms_per_request"] for r in rows])
            summary[w][n] = {
                "regret_ms_mean": float(reg.mean()), "regret_ms_se": float(reg.std(ddof=1) / np.sqrt(len(reg))),
                "regret_ms_small_regions_mean": float(np.mean([r["regret_ms_small_regions"] for r in rows])),
                "mean_latency_ms": float(np.mean([r["mean_latency_ms"] for r in rows])),
                "p95_latency_ms": float(np.mean([r["p95_latency_ms"] for r in rows])),
                "oracle_mean_latency_ms": float(np.mean([r["oracle_mean_latency_ms"] for r in rows])),
            }
        # Paired comparison on the same seeds: Factored TS vs the best other policy.
        others = {n: v["regret_ms_mean"] for n, v in summary[w].items() if n != "Factored TS"}
        rival = min(others, key=others.get)
        a = np.array([r["regret_ms_per_request"] for r in sorted(test, key=lambda r: r["seed"]) if r["world"] == w and r["policy"] == "Factored TS"])
        b = np.array([r["regret_ms_per_request"] for r in sorted(test, key=lambda r: r["seed"]) if r["world"] == w and r["policy"] == rival])
        summary[w]["_paired"] = {"rival": rival, "factored_wins": int((a < b).sum()), "seeds": len(a),
                                 "mean_regret_ratio_rival_over_factored": float(b.mean() / a.mean())}
    out = {"setup": {"regions": TUNING.regions, "routes": TUNING.routes, "requests": TUNING.requests,
                     "tune_seeds": TUNE_SEEDS, "test_seeds": TEST_SEEDS}, "chosen_params": chosen, "params_on_grid_edge": edges,
           "summary": summary, "runs": test}
    (ROOT / "metrics.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
