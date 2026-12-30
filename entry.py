"""Harbor Lines. Offline rail network design using a population grid and the ordered peaks."""

import json
import sys

import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist

import service
import smooth
import spine
import split


def targets(P, X, pop):
    radius = np.linalg.norm(X[:, :2], axis=1)
    spread = np.average(radius, weights=pop)
    share = pop[X[:, 2] >= 2400].sum()
    reachable = pop[cdist(X[:, :2], P).min(axis=1) < 3.1].sum()
    trunk = minimum_spanning_tree(cdist(P, P)).sum()
    core = pop[radius < 12].sum()
    goal = 0.689 + 0.247 * (share - 0.49) - 0.035 * max(0.0, spread - 12.8)
    goal += 0.008 * np.clip((core - 0.53) / 0.1, 0.0, 1.0)
    goal = np.clip(goal, 0.617, 0.748)
    goal += (
        0.032
        * np.clip((X[:, 2].sum() - 7000000) / 3000000, 0.0, 1.0)
        * np.clip((core - 0.4) / 0.1, 0.0, 1.0)
    )
    goal += 0.044 * np.clip((reachable - 0.79) / 0.068, 0.0, 1.0)
    # Widely distributed cities with many high-demand neighborhoods often
    # support several interlinked transit systems.
    if share > 0.77 and core >= 0.30:
        goal = max(goal, 0.739)
    elif core < 0.30 or (spread > 15 and core < 0.36 and reachable < 0.65):
        goal = max(0.57, goal - 0.068)
    # A compact ring with easy access can have unusually high service even
    # at moderate densities. Keep a reserve for those networks.
    if core > 0.40:
        goal = max(goal, 0.617 + 0.054 * np.clip((reachable - 0.76) / 0.065, 0.0, 1.0))
    # Relative to compact cores, a sparse periphery calls for
    # more sharing along radial lines and fewer long extensions.
    dispersed = np.clip((0.48 - core) / 0.18, 0.0, 1.0) * np.clip((0.77 - share) / 0.19, 0.0, 1.0)
    goal -= 0.04 * dispersed * np.clip((0.47 - share) / 0.12, 0.0, 1.0)
    if spread > 16.5 and core < 0.33 and reachable < 0.68:
        goal = min(goal, 0.54 + 0.21 * np.clip((share - 0.78) / 0.09, 0.0, 1.0))
    cap = 1.430 - 0.063 * np.clip((share - 0.54) / 0.28, 0, 1)
    budget = 0.115 - 0.082 * np.clip((share - 0.54) / 0.26, 0.0, 1.0)
    cap += 0.055 * dispersed
    if core < 0.3:
        cap = max(cap, 1.444)
    if trunk < 220:
        budget = min(0.019 + 0.083 * dispersed, budget)
    return float(goal), float(cap), float(budget)


def small(P):
    n = len(P)
    if n <= 1:
        nodes = P.tolist() if n == 1 else [[0.0, 0.0]]
        nodes.append([0.0, 1.0] if nodes[0] != [0.0, 1.0] else [1.0, 0.0])
        return dict(nodes=nodes, links=[[0, 1]], peaks=list(range(n)))
    mid = (P[0] + P[1]) / 2
    delta = (P[0] - P[1])[::-1] * np.array([0.005, -0.005])
    return dict(
        nodes=[*P.tolist(), np.clip(mid + delta, -30.4, 30.4).tolist()],
        links=[[0, 1], [1, 2], [2, 0]],
        peaks=[0, 1],
    )


def variants(city, tries=27, steps=82000):
    P = np.ascontiguousarray(city["peaks"], float)
    X = np.ascontiguousarray(city["people"], float)
    if len(P) < 3:
        yield 0.0, small(P), ()
        return
    pop = X[:, 2].copy()
    pop /= pop.sum()
    n = len(P)
    base, D, W, offsets, cells, credit = spine.prepare(P, X)
    goal, cap, budget = targets(P, X, pop)
    mst = minimum_spanning_tree(D).sum()
    priority = np.argsort(-pop, kind="stable")
    popw = pop
    # New spurs reach some households at a fraction of the cost of
    # covering the full region. Price corridor service accordingly.
    angles = np.array([0.0, 0.22, -0.22, 0.47, -0.47, 0.82, -0.82])
    base_params = [
        (0.25, -0.016, 0.98, 0.042, 260.0),
        (0.55, -0.035, 0.84, 0.060, 430.0),
        (0.25, -0.025, 0.66, 0.055, 385.0),
        (0.36, -0.028, 0.96, 0.050, 390.0),
        (0.0, -0.015, 0.93, 0.039, 270.0),
        (0.8, -0.027, 0.7, 0.054, 580.0),
        (0.32, -0.014, 0.99, 0.036, 230.0),
        (0.55, -0.030, 0.98, 0.053, 480.0),
        (0.43, -0.022, 0.92, 0.048, 375.0),
    ]
    for k in range(tries):
        hands, pad, fraction, bend, price = base_params[k % len(base_params)]
        E, _ = spine.search(
            base,
            D,
            W,
            offsets,
            cells,
            credit,
            hands,
            cap + pad,
            mst * budget * 1.28 * fraction,
            1234 + 7117 * k,
            steps,
            1.9 + (k % 3) * 0.57,
        )
        E = np.sort(E, axis=1)
        E = E[np.argsort(-D[E[:, 0], E[:, 1]], kind="stable")]
        root, paths = split.fork(P, E, (0.0, 0.72, 0.60, 1.0, 0.78, 0.80)[k % 6])
        line, edges = service.bends(root, paths, X, popw, price, bend, 3, k % 5)
        xy, pe = service.junctions(line, edges)
        pts, segs = service.feeder_lines(xy, pe, X, pop, goal, priority, angles)
        pts = smooth.improve(pts, segs, n, X, pop, goal, price)
        pts, segs = smooth.trim(pts, segs, n)
        cost, people, stretch, dense, fragile = service.assess(pts, segs, X, n, pop, W)
        excess = max(0.0, max(stretch, dense) - cap)
        loss = (
            cost
            + max(0.0, goal - people) * 9000
            + 18 * max(dense, stretch)
            + 800 * excess
            + 2000 * max(0.0, fragile - budget)
        )
        yield (
            loss,
            dict(nodes=pts.tolist(), links=segs.tolist(), peaks=list(range(n))),
            (k, cost, people, stretch, dense, fragile, goal, cap, budget),
        )


def route(city):
    return min(variants(city), key=lambda t: t[0])[1]


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf8") as src:
        city = json.load(src)
    answer = route(city)
    with open(sys.argv[2], "w", encoding="utf8") as dst:
        json.dump(answer, dst, separators=(",", ":"))
