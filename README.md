# Picking the fastest path to an origin with non-stationary bandits

[![tests](https://github.com/solomonriaz/bandit-origin-routing/actions/workflows/tests.yml/badge.svg)](https://github.com/solomonriaz/bandit-origin-routing/actions/workflows/tests.yml)

A CDN that can reach an origin over several paths (transit providers, tunnels) has to keep choosing one for every request, from every client region. Each path's latency drifts through the day and jumps during incidents. The router only learns the latency of the path it actually picks.

That is a non-stationary contextual bandit. The question here is how close the standard answers get to an oracle that always knows the currently fastest path. The answers tested:

- the EWMA-plus-probes heuristic common in production;
- UCB1, discounted UCB and sliding-window UCB;
- discounted Thompson sampling.

One model-based variant is added. **Factored TS** assumes a path's latency is the region's fixed RTT plus a congestion offset that the path shares across regions. It learns the offset from every region's traffic.

**Result.**

- Factored TS has **2.1× lower regret** than the best tuned classic bandit on the tuning world: 1.37 vs 2.86 ms per request.
- On a held-out world, half the incidents hit only some regions, which breaks its sharing assumption. It is still **1.6× lower** (2.48 vs 3.91 ms), winning on 9 of 10 seeds.
- Most of the gain is in the least busy regions, where per-region learners see too few samples to notice an incident.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.svg">
  <img src="assets/results-light.svg" alt="Sharing what each region learns cuts the added delay. UCB1 7.11 ms; EWMA + probes 5.34 ms; discounted TS 4.40 ms; sliding-window UCB 4.28 ms; discounted UCB 3.91 ms; factored TS (this repo) 2.48 ms">
</picture>

## Method

**Simulator** ([`src/env.py`](src/env.py)). 12 client regions and 6 routes, 200,000 requests per run, with region traffic in Zipf proportions. The mean latency of route k from region r at request t is

    base[r, k] (20–150 ms)  +  congestion[k](t)  +  incident[k](t)

- **congestion**: a daily cycle per route, amplitude 0–40 ms, shared by all regions.
- **incidents**: Poisson in time per route, adding 100–400 ms while active.
- **noise**: each observed latency is the mean times a log-normal factor (σ = 0.3).

| | tuning world | held-out world |
|---|---|---|
| incidents per route | ~3.3 per run | 3× as many, shorter |
| incident shape | step | half steps, half slow ramps |
| incident reach | every region on the route | half hit only a random third of regions |
| daily period | 3 cycles per run | 5 cycles per run |

**Policies** ([`src/policies.py`](src/policies.py)):

- UCB-type policies work on cost = latency / 1 s, clipped to [0, 1].
- Thompson sampling uses Gaussian posteriors on latency in ms with discounted sufficient statistics.
- Everything except Factored TS treats each (region, route) cell on its own.
- **Factored TS** keeps two estimates and samples both before choosing:
  - a slowly discounted estimate of each (region, route) base, learnt from residuals after the shared offset;
  - a fast-discounted estimate of each route's shared offset, learnt from all regions' residuals after their bases.

**Protocol.**

- Each policy's knobs are tuned by grid search on 3 tuning-world seeds (100–102), then frozen.
- They are scored on 10 fresh seeds (0–9) of the tuning world and 10 of the held-out world.
- Regret is measured per request against a **dynamic oracle**: the route with the lowest true current mean latency.
- The grids were widened twice after settings landed on their edges. A final probe past the remaining edges ([`tools/edge_probe.py`](tools/edge_probe.py), `edge_probe.json`) found no setting better than the chosen one by more than 0.8% for discounted UCB or 3.5% for discounted TS.

## Results

From `metrics.json`. Regret is in ms per request, mean ± s.e. over 10 seeds. "Least busy regions" means the 6 regions with the least traffic.

| policy | tuning world: regret | tuning: least busy regions | tuning: p95 latency | held out: regret | held out: least busy regions | held out: p95 latency |
|---|---|---|---|---|---|---|
| oracle | 0 | 0 | — | 0 | 0 | — |
| **Factored TS** | **1.37 ± 0.12** | **1.65** | **100.3** | **2.48 ± 0.27** | **3.69** | **102.5** |
| Discounted UCB | 2.86 ± 0.24 | 5.05 | 104.5 | 3.91 ± 0.30 | 6.82 | 106.8 |
| Sliding-window UCB | 3.53 ± 0.21 | 5.26 | 106.0 | 4.28 ± 0.26 | 7.01 | 108.2 |
| Discounted TS | 3.85 ± 0.21 | 5.98 | 106.9 | 4.40 ± 0.21 | 6.98 | 108.5 |
| EWMA + 3% probes | 4.77 ± 0.23 | 6.57 | 110.4 | 5.34 ± 0.26 | 7.75 | 111.7 |
| UCB1 | 8.70 ± 0.90 | 10.19 | 121.2 | 7.11 ± 0.34 | 9.82 | 118.4 |

The oracle's mean latency is 50.4 ms (tuning) and 49.9 ms (held out).

- **Forgetting matters more than the exploration rule.** UCB1 never forgets, and it is worst by far. Every discounted or windowed method beats it by 2.7–5.8 ms. The tuned memories are short: γ = 0.99 is about the last 100 requests from that region, and the sliding window is 300 of them.
- **Discounted UCB is the best classic bandit, tuned to explore very little** (ξ = 10⁻⁵). Under drift, stale estimates cost more than missed exploration. Discounting already forces revisits, because an unvisited cell's count decays.
- **The production heuristic is middling.** EWMA with 3% random probes is 1.7× worse than discounted UCB on the tuning world and 1.4× worse on the held-out world.
- **Sharing across regions is the biggest single gain.**
  - In the least busy regions, Factored TS's regret is 3.1× lower than discounted UCB's on the tuning world and 1.8× lower on the held-out world.
  - Those regions see a route only every few hundred requests, so a per-region learner finds an incident late. Factored TS learns of it from the busy regions' traffic.
- **The held-out world erodes, but does not erase, the advantage.** When an incident hits only some regions, Factored TS first attributes it to the shared offset, wrongly penalising the route for unaffected regions too. Its base estimates then absorb the difference. The paired ratio against the best rival falls from 2.08× to 1.58×.

**Check of the UCB implementation** (in the tests): on a stationary 4-armed Bernoulli problem, UCB1's mean regret over 20 runs of 20,000 steps stays below the bound of [Auer, Cesa-Bianchi & Fischer (2002)](https://link.springer.com/article/10.1023/A:1013689704352), Theorem 1.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                 # 5 tests, ~6 s
python experiment.py      # ~30 min on an M4 (2 processes); writes metrics.json
python tools/edge_probe.py
```

## Limitations

- **The latency model is simulated, and its additive structure is exactly what Factored TS assumes** in the tuning world. That is the reason to report the held-out world, where it is partly wrong. Real path latency also has structure not modelled here:
  - routes that share links;
  - load that the router's own choices create (sending everyone to the fastest path makes it slower);
  - loss and timeouts as well as delay.
- **Regret is against the mean-latency oracle.** Tail latency, which often matters more, is shown only through p95. No policy here optimises for it.
- **The dynamic oracle is not achievable.** It knows incidents the instant they start, so some regret is unavoidable for any learner.
- **Feedback is per request and immediate.** Real systems see latencies with a delay, aggregated in batches.

## Data

No data are downloaded. All latencies are simulated from seeds.

## License

MIT
