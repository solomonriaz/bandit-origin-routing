"""Simulated latency of routing requests from client regions to an origin
over several paths (transit providers / tunnels).

Mean latency of route k for region r at request t:

  mu[r, k](t) = base[r, k] + congestion[k](t) + incident[k](t)

- base: fixed RTT per region and route, 20-150 ms.
- congestion: a daily cycle per route (amplitude 0-40 ms, own phase),
  shared by all regions using that route.
- incidents: per route, Poisson in time; while active they add 100-400 ms.
  In the tuning world they are steps that hit every region on the route.
  The held-out world has 3x as many, half of them slow ramps, half of
  them hitting only a random third of the regions (so the shared-offset
  assumption FactoredTS makes is wrong for them), and a different daily
  period.

Each request's observed latency is mu * lognormal noise (sigma 0.3), so
latencies are skewed like real ones. Regions send traffic in Zipf
proportions, so small regions see few of their own samples per route.
Only the chosen route's latency is observed (bandit feedback).
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class World:
    regions: int = 12
    routes: int = 6
    requests: int = 200_000
    days: float = 3.0
    incident_rate: float = 1 / 60_000  # per route per request
    incident_mean_len: float = 6_000
    ramp_share: float = 0.0
    partial_share: float = 0.0
    noise_sigma: float = 0.3


TUNING = World()
HELD_OUT = World(incident_rate=3 / 60_000, incident_mean_len=3_000, ramp_share=0.5, partial_share=0.5, days=5.0)


class Env:
    def __init__(self, world: World, seed: int):
        w = self.w = world
        rng = self.rng = np.random.default_rng(seed)
        self.base = rng.uniform(20, 150, (w.regions, w.routes))
        amp = rng.uniform(0, 40, w.routes)
        phase = rng.uniform(0, 2 * np.pi, w.routes)
        t = np.arange(w.requests)
        cong = amp[None, :] * (1 + np.sin(2 * np.pi * w.days * t[:, None] / w.requests + phase[None, :])) / 2
        inc = np.zeros((w.requests, w.regions, w.routes), dtype=np.float32)
        for k in range(w.routes):
            n = rng.poisson(w.incident_rate * w.requests)
            for start in rng.integers(0, w.requests, n):
                length = int(rng.exponential(w.incident_mean_len)) + 100
                size = rng.uniform(100, 400)
                end = min(start + length, w.requests)
                shape = np.linspace(0, 1, end - start) if rng.random() < w.ramp_share else np.ones(end - start)
                hit = rng.random(w.regions) < 1 / 3 if rng.random() < w.partial_share else np.ones(w.regions, bool)
                inc[start:end, hit, k] += (size * shape)[:, None].astype(np.float32)
        # Mean latency for every request, region and route: (T, regions, routes).
        self.mu = (self.base[None, :, :] + cong[:, None, :] + inc).astype(np.float32)
        p = np.arange(1, w.regions + 1) ** -1.0
        self.region = rng.choice(w.regions, w.requests, p=p / p.sum())
        self.noise = rng.lognormal(-w.noise_sigma**2 / 2, w.noise_sigma, (w.requests, w.routes)).astype(np.float32)

    def mean(self, t, r):
        return self.mu[t, r]

    def latency(self, t, r, k):
        return float(self.mu[t, r, k] * self.noise[t, k])
