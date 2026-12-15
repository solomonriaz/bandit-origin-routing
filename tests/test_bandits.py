import math

import numpy as np

from src.env import HELD_OUT, TUNING, Env, World
from src.policies import DiscountedTS, DiscountedUCB, EWMAProbe, FactoredTS, SlidingWindowUCB, run


def test_ucb1_regret_below_auer_bound():
    """Stationary Bernoulli costs, one region: UCB1's expected regret must sit
    under Auer, Cesa-Bianchi & Fischer (2002), Theorem 1:
    sum_k 8 ln T / gap_k + (1 + pi^2 / 3) gap_k."""
    means = np.array([0.2, 0.3, 0.35, 0.5])
    T, runs = 20_000, 20
    rng = np.random.default_rng(0)
    regrets = []
    for _ in range(runs):
        pol = DiscountedUCB(1, 4, rng, gamma=1.0, xi=2.0)
        reg = 0.0
        for t in range(T):
            k = pol.choose(t, 0)
            cost = float(rng.random() < means[k])
            pol.update(t, 0, k, cost * 1000.0)
            reg += means[k] - means.min()
        regrets.append(reg)
    gaps = means[1:] - means.min()
    bound = sum(8 * math.log(T) / g + (1 + math.pi**2 / 3) * g for g in gaps)
    assert np.mean(regrets) < bound
    assert np.mean(regrets) < 0.05 * T  # and it actually learns


def small_world(**kw):
    return World(regions=4, routes=3, requests=20_000, **kw)


def test_env_shapes_and_noise_is_mean_one():
    env = Env(small_world(), 0)
    assert env.mu.shape == (20_000, 4, 3)
    assert abs(env.noise.mean() - 1) < 0.01


def test_partial_incidents_only_hit_some_regions():
    env = Env(small_world(incident_rate=5 / 20_000, partial_share=1.0, incident_mean_len=2000), 1)
    base_free = env.mu - env.base[None]
    cong = base_free.min(axis=1, keepdims=True)  # congestion is shared, incidents add on top
    hit = (base_free - cong) > 50
    per_t = hit.any(axis=1) & ~hit.all(axis=1)
    assert per_t.any()


def test_oracle_is_a_lower_bound_and_policies_learn():
    env = Env(small_world(), 2)
    rng = np.random.default_rng(0)
    random_regret = np.mean([(env.mu[t, env.region[t]].mean() - env.mu[t, env.region[t]].min()) for t in range(20_000)])
    for pol in (EWMAProbe(4, 3, rng), DiscountedUCB(4, 3, rng, gamma=0.999, xi=0.05),
                SlidingWindowUCB(4, 3, rng, window=1000, xi=0.05), DiscountedTS(4, 3, rng), FactoredTS(4, 3, rng)):
        _, chosen, best = run(env, pol)
        assert np.all(chosen >= best - 1e-4)
        assert (chosen - best).mean() < 0.5 * random_regret


def test_worlds_differ():
    assert HELD_OUT.incident_rate > TUNING.incident_rate and HELD_OUT.partial_share > 0 == TUNING.partial_share
