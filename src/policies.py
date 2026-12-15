"""Routing policies. Each has choose(t, region) -> route and
update(t, region, route, latency_ms).

Classic bandits treat (region, route) cells independently:
- EWMAProbe: the common production heuristic: send to the route with the
  lowest recent (EWMA) latency, and probe a random route with prob. eps.
- UCB1 (Auer et al., 2002), DiscountedUCB (Garivier & Moulines, 2011),
  SlidingWindowUCB (same paper), on cost = latency / 1000 clipped to [0, 1].
- DiscountedTS: Gaussian Thompson sampling with discounted statistics.

FactoredTS (this repo's model): latency of route k for region r is
base[r, k] + shared[k](t). It keeps a slowly discounted estimate of each
base and a fast-discounted estimate of each route's shared offset learnt
from every region's traffic, and Thompson-samples both. Small regions
then learn about a route incident from big regions' requests.
"""
import math

import numpy as np

COST_SCALE = 1000.0


class EWMAProbe:
    def __init__(self, regions, routes, rng, eps=0.05, alpha=0.1):
        self.est = np.full((regions, routes), np.nan)
        self.eps, self.alpha, self.rng, self.routes = eps, alpha, rng, routes

    def choose(self, t, r):
        e = self.est[r]
        if np.isnan(e).any():
            return int(np.flatnonzero(np.isnan(e))[0])
        if self.rng.random() < self.eps:
            return int(self.rng.integers(self.routes))
        return int(np.argmin(e))

    def update(self, t, r, k, lat):
        e = self.est[r, k]
        self.est[r, k] = lat if np.isnan(e) else (1 - self.alpha) * e + self.alpha * lat


class DiscountedUCB:
    """gamma = 1 is UCB1. Cost in [0, 1]; picks the lowest lower confidence bound."""

    def __init__(self, regions, routes, rng, gamma=1.0, xi=2.0):
        self.n = np.zeros((regions, routes))
        self.s = np.zeros((regions, routes))
        self.gamma, self.xi = gamma, xi

    def choose(self, t, r):
        n = self.n[r]
        if (n < 1e-9).any():
            return int(np.argmin(n))
        total = n.sum()
        lcb = self.s[r] / n - np.sqrt(self.xi * math.log(max(total, 2)) / n)
        return int(np.argmin(lcb))

    def update(self, t, r, k, lat):
        self.n[r] *= self.gamma
        self.s[r] *= self.gamma
        self.n[r, k] += 1
        self.s[r, k] += min(lat / COST_SCALE, 1.0)


class SlidingWindowUCB:
    def __init__(self, regions, routes, rng, window=2000, xi=2.0):
        self.hist = [[] for _ in range(regions)]
        self.routes, self.window, self.xi = routes, window, xi
        self.n = np.zeros((regions, routes))
        self.s = np.zeros((regions, routes))

    def choose(self, t, r):
        n = self.n[r]
        if (n < 1).any():
            return int(np.argmin(n))
        lcb = self.s[r] / n - np.sqrt(self.xi * math.log(min(len(self.hist[r]), self.window) + 1) / n)
        return int(np.argmin(lcb))

    def update(self, t, r, k, lat):
        c = min(lat / COST_SCALE, 1.0)
        h = self.hist[r]
        h.append((k, c))
        self.n[r, k] += 1
        self.s[r, k] += c
        if len(h) > self.window:
            k0, c0 = h.pop(0)
            self.n[r, k0] -= 1
            self.s[r, k0] -= c0


class DiscountedTS:
    """Gaussian TS on latency (ms) with discounted sufficient statistics;
    noise sd is estimated per cell, floored at `sd0`."""

    def __init__(self, regions, routes, rng, gamma=0.999, sd0=20.0):
        self.n = np.zeros((regions, routes))
        self.s = np.zeros((regions, routes))
        self.ss = np.zeros((regions, routes))
        self.gamma, self.sd0, self.rng = gamma, sd0, rng

    def choose(self, t, r):
        n = self.n[r]
        if (n < 1e-9).any():
            return int(np.argmin(n))
        m = self.s[r] / n
        var = np.maximum(self.ss[r] / n - m**2, self.sd0**2)
        return int(np.argmin(self.rng.normal(m, np.sqrt(var / n))))

    def update(self, t, r, k, lat):
        g = self.gamma
        self.n[r] *= g
        self.s[r] *= g
        self.ss[r] *= g
        self.n[r, k] += 1
        self.s[r, k] += lat
        self.ss[r, k] += lat * lat


class FactoredTS:
    def __init__(self, regions, routes, rng, gamma_base=0.9999, gamma_shared=0.995, sd0=20.0):
        R, K = regions, routes
        self.bn, self.bs = np.zeros((R, K)), np.zeros((R, K))  # base: residual after shared offset
        self.cn, self.cs = np.zeros(K), np.zeros(K)  # shared offset per route: residual after base
        self.var_n, self.var_s = np.zeros(K), np.zeros(K)  # residual variance per route
        self.gb, self.gc, self.sd0, self.rng = gamma_base, gamma_shared, sd0, rng

    def _shared(self):
        return np.where(self.cn > 1e-9, self.cs / np.maximum(self.cn, 1e-9), 0.0)

    def _base(self, r):
        return self.bs[r] / np.maximum(self.bn[r], 1e-9)

    def choose(self, t, r):
        bn = self.bn[r]
        if (bn < 1e-9).any():
            return int(np.argmin(bn))
        sd = np.sqrt(np.maximum(self.var_s / np.maximum(self.var_n, 1e-9), self.sd0**2))
        base = self.rng.normal(self._base(r), sd / np.sqrt(bn))
        shared = self.rng.normal(self._shared(), sd / np.sqrt(self.cn + 1))
        return int(np.argmin(base + shared))

    def update(self, t, r, k, lat):
        shared = self._shared()[k]
        known = self.bn[r, k] > 1e-9
        base = self._base(r)[k] if known else lat - shared
        # Shared offset: what this request says about route k beyond its base.
        self.cn *= self.gc
        self.cs *= self.gc
        self.cn[k] += 1
        self.cs[k] += lat - base
        # Base: what it says about (r, k) beyond the current shared offset.
        self.bn[r] *= self.gb
        self.bs[r] *= self.gb
        self.bn[r, k] += 1
        self.bs[r, k] += lat - shared
        resid = lat - base - shared
        self.var_n[k] = self.gc * self.var_n[k] + 1
        self.var_s[k] = self.gc * self.var_s[k] + resid * resid


def run(env, policy):
    """Returns per-request latency, the oracle's expected latency (best
    route by true current mean), and the chosen route's expected latency."""
    T = env.w.requests
    lat = np.zeros(T, dtype=np.float32)
    exp_chosen = np.zeros(T, dtype=np.float32)
    exp_best = np.zeros(T, dtype=np.float32)
    for t in range(T):
        r = int(env.region[t])
        k = policy.choose(t, r)
        x = env.latency(t, r, k)
        policy.update(t, r, k, x)
        mu = env.mean(t, r)
        lat[t], exp_chosen[t], exp_best[t] = x, mu[k], mu.min()
    return lat, exp_chosen, exp_best
