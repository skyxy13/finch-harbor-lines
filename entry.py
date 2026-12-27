"""Harbor Lines. Build a connected double-path railway from populated cells.

Usage: python entry.py city.json network.json
The input is only a population raster and a list of peaks. No city-specific data.
"""

import json
import math
import sys

import networkx as nx
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import minimum_spanning_tree, shortest_path


def links(graph):
    return sorted((min(u, v), max(u, v)) for u, v in graph.edges())


def distances(P):
    """Weights of the complete graph, with a guarded diagonal for ratio calculations."""
    D = cdist(P, P)
    np.fill_diagonal(D, 1.0)
    return D


def peak_graph(P):
    """Start with an MST and buy short links that close the most exposed paths."""
    n = len(P)
    direct = distances(P)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    tree = minimum_spanning_tree(direct).tocoo()
    for u, v in zip(tree.row, tree.col):
        G.add_edge(int(u), int(v))
    pairs = np.triu_indices(n, 1)
    while True:
        now = shortest_path(nx.to_numpy_array(G) * direct, directed=False)
        bridges = sorted(nx.bridges(G))
        raw = (now / direct)[pairs].mean()
        if not bridges and raw < 1.325:
            break
        exposed = np.zeros((n, n))
        for a, b in bridges:
            G.remove_edge(a, b)
            component = nx.node_connected_component(G, a)
            A = np.array([j in component for j in range(n)])
            exposed[A[:, None] != A[None, :]] += direct[a, b]
            G.add_edge(a, b)
        scored = []
        for u in range(n):
            for v in range(u + 1, n):
                if G.has_edge(u, v):
                    continue
                d = direct[u, v]
                if d > 15 and min(d * 1.8, 18) >= now[u, v] and not exposed[u, v]:
                    continue
                if now[u, v] < 1.16 * d and not exposed[u, v]:
                    continue
                alt = (
                    np.minimum(
                        now[:, u, None] + now[v, None, :],
                        now[:, v, None] + now[u, None, :],
                    )
                    + d
                )
                gain = (np.maximum(0.0, now - alt) / direct).sum() / max(1, n * (n - 1))
                value = (exposed[u, v] + 220 * gain) / d
                scored.append((value, u, v))
        if not scored:
            break
        _, u, v = max(scored)
        G.add_edge(u, v)
    return trim(G, direct)


def refine(G, D, seed, temperature0):
    """Seeded short rewirings of an undirected rail backbone.

    A pure length criterion tends to make loops that are costly to ride.
    Penalize mean and upper-tail distance stretch and reject fragile links.
    """
    import random

    rng = random.Random(seed)
    n = len(D)
    E = set(links(G))
    neighbor = np.argsort(D, axis=1, kind="stable")[:, : min(9, n)]
    adj = [set() for _ in range(n)]

    def score(edges):
        if len(edges) < n:
            return math.inf
        for row in adj:
            row.clear()
        for u, v in edges:
            adj[u].add(v)
            adj[v].add(u)
        if any(len(x) < 2 for x in adj):
            return math.inf
        seen = [0] * n
        low = [0] * n
        clock = 0

        def visit(i, parent):
            nonlocal clock
            clock += 1
            low[i] = seen[i] = clock
            for j in adj[i]:
                if j == parent:
                    continue
                if seen[j]:
                    low[i] = min(low[i], seen[j])
                else:
                    if not visit(j, i) or low[j] > seen[i]:
                        return False
                    low[i] = min(low[i], low[j])
            return True

        if not visit(0, -1) or clock < n:
            return math.inf
        A = np.zeros_like(D)
        for u, v in edges:
            A[u, v] = A[v, u] = D[u, v]
        dist = shortest_path(A, directed=False, method="FW")
        rat = dist / D
        mean = rat.sum() / (n * (n - 1))
        cost = A.sum() / 2
        long_way = (np.maximum(0, rat - 1.65) ** 2).sum() / (n * (n - 1))
        return cost + 5200 * max(0.0, mean - 1.29) ** 2 + 85 * long_way

    current = best = score(E)
    chosen = E.copy()

    def key(a, b):
        return min(a, b), max(a, b)

    def proposals():
        # Rotate one end, exchange two, add a shortcut, or remove a redundant line.
        ordered = sorted(E)
        i, j = rng.choice(ordered)
        if rng.randrange(2):
            i, j = j, i
        a = key(i, j)
        x = rng.random()
        k = int(rng.choice(neighbor[i]))
        if x < 0.14:
            return E - {a}
        if x < 0.30:
            if k != i:
                return E | {key(i, k)}
        elif x < 0.54:
            if k != i:
                return (E - {a}) | {key(i, k)}
        else:
            if i == k:
                return
            others = [e for e in ordered if k in e]
            if not others:
                return
            b = rng.choice(others)
            other = b[0] if b[0] != k else b[1]
            if len({i, j, k, other}) < 4:
                return
            if rng.random() < 0.6:
                return (E - {a, b}) | {key(i, k), key(j, other)}
            return (E - {a, b}) | {key(i, other), key(j, k)}

    count = 26000
    for step in range(count):
        trial = proposals()
        if not trial or trial == E:
            continue
        cost = score(trial)
        temperature = temperature0 * (1.0 - step / count) ** 2 + 0.007
        if cost < current or rng.random() < math.exp((current - cost) / temperature):
            current = cost
            E = trial
            if cost < best:
                best = cost
                chosen = trial.copy()
    H = nx.Graph()
    H.add_nodes_from(range(n))
    H.add_edges_from(sorted(chosen))
    return H


def grow(city, G):
    X = np.array(city["people"], dtype=float)
    pts = X[:, :2]
    pop = X[:, 2]
    P = np.array(city["peaks"], dtype=float)
    n = len(P)
    if n < 3:
        return dict(nodes=P.tolist(), links=links(G), peaks=list(range(n)))
    # Estimate the service target from the share living in dense cells.
    # Saturate it to avoid huge catchments in diffuse suburban regions.
    share = pop[pop >= 1100].sum() / pop.sum()
    wanted = max(
        0.56, min(0.75, 0.052 + 0.86 * share + 0.022 * min(1.0, np.max(pop) / 6000.0))
    )
    direct = distances(P)
    coords = P.tolist()
    # Populate the right-of-way by making short bends in otherwise straight links.
    # A bend improves coverage by steering a corridor across occupied cells.
    # Never bend an edge if the gain would crowd out the directness margin.
    tree = cKDTree(pts)

    def cover(a, b):
        d = b - a
        ix = np.asarray(
            tree.query_ball_point((a + b) * 0.5, np.linalg.norm(d) * 0.5 + 1.01), int
        )
        if len(ix) == 0:
            return ix
        v = pts[ix] - a
        e = np.clip((v @ d) / max(1.0e-9, d @ d), 0, 1)
        return ix[(np.square(v - e[:, None] * d)).sum(1) < 0.9984]

    def geometry(edges, xy):
        load = np.zeros(len(X), np.int32)
        for a, b in edges:
            load[cover(xy[a], xy[b])] += 1
        return load

    edges = links(G)
    already = geometry(edges, np.array(coords))
    for i, j in sorted(edges, key=lambda e: -direct[e]):
        a, b = P[i], P[j]
        L = direct[i, j]
        prior = cover(a, b)
        already[prior] -= 1
        normal = np.array([a[1] - b[1], b[0] - a[0]]) / L
        new_pop = pop * (already == 0)
        old_val = new_pop[prior].sum()
        best = 0
        change = None
        for t in [0.25, 0.4, 0.5, 0.6, 0.75]:
            for delta in [
                -1.5,
                -1.15,
                -0.83,
                -0.64,
                -0.44,
                -0.28,
                -0.12,
                0.12,
                0.28,
                0.44,
                0.64,
                0.83,
                1.15,
                1.5,
            ]:
                mid = a + (b - a) * t + normal * delta
                if max(abs(mid)) >= 30.45:
                    continue
                alt = math.dist(a, mid) + math.dist(mid, b)
                if alt > 1.06 * L:
                    continue
                served = np.union1d(cover(a, mid), cover(mid, b))
                diff = new_pop[served].sum() - old_val
                gain = diff - (alt - L) * pop.sum() * 0.00215
                if gain > best:
                    change = mid, served, alt
                    best = gain
        if change is None:
            already[prior] += 1
        else:
            mid, serv, alt = change
            G.remove_edge(i, j)
            G.add_edge(i, len(coords))
            G.add_edge(len(coords), j)
            coords.append(mid.tolist())
            already[serv] += 1

    # Local branches are projected from the closest point on the track.
    # This keeps the full peak-to-peak backbone redundant.
    served = already > 0
    for _ in range(320):
        if pop[served].sum() >= pop.sum() * wanted:
            break
        left = np.where(served, 0.0, pop)
        k = min(125, len(left) - 1)
        candidates = np.argpartition(-left, k)[:k]
        stops = np.asarray(coords)
        es = links(G)
        f = stops[[i for i, j in es]]
        v = stops[[j for i, j in es]] - f
        width = np.sum(v * v, axis=1)
        diff = pts[candidates, None, :] - f
        t = np.clip(np.sum(diff * v, axis=2) / np.maximum(1.0e-9, width), 0, 1)
        landing = f + t[:, :, None] * v
        spans = np.linalg.norm(pts[candidates, None, :] - landing, axis=2)
        top = np.argmin(spans, axis=1)
        best = 0
        chosen = None
        for ix, c in enumerate(candidates):
            if left[c] <= 0:
                continue
            j = top[ix]
            d = spans[ix, j]
            if d < 0.997:
                continue
            a = landing[ix, j]
            axis = (pts[c] - a) / d
            search = tree.query_ball_point((pts[c] + a) * 0.5, d * 0.5 + 1.35)
            ids = np.asarray(search, dtype=int)
            ids = ids[left[ids] > 0]
            if len(ids) == 0:
                continue
            w = pts[ids] - a
            along = w @ axis
            off = np.sum(w * w, axis=1) - along**2
            valid = (off < 0.998) & (along > 0)
            ids = ids[valid]
            if not len(ids):
                continue
            need = along[valid] - np.sqrt(0.998 - off[valid])
            order = np.argsort(need)
            sizes = np.maximum(0.24, need[order])
            rates = np.cumsum(left[ids[order]]) / (sizes + 0.48)
            focus = int(np.argmax(rates))
            if rates[focus] > best:
                span = sizes[focus]
                endpoint = a + axis * span
                if max(abs(endpoint)) > 30.49:
                    continue
                chosen = (es[j], a, endpoint, ids[order[: focus + 1]])
                best = rates[focus]
        if chosen is None:
            break
        (i, j), a, endpoint, indices = chosen
        if math.dist(a, coords[i]) < 0.0001:
            anchor = i
        elif math.dist(a, coords[j]) < 0.0001:
            anchor = j
        else:
            G.remove_edge(i, j)
            anchor = len(coords)
            G.add_edge(i, anchor)
            G.add_edge(anchor, j)
            coords.append(a.tolist())
        G.add_edge(anchor, len(coords))
        coords.append(endpoint.tolist())
        served[indices] = True
    return dict(nodes=coords, links=links(G), peaks=list(range(n)))


def trim(G, D):
    """Keep the shortest backbone for the chosen all-pairs detour cap."""
    n = len(D)
    if n < 3:
        return G
    pair = np.triu_indices(n, 1)

    def quality(g):
        return (shortest_path(nx.to_numpy_array(g) * D, directed=False) / D)[
            pair
        ].mean()

    for u, v in sorted(links(G), key=lambda e: -D[e]):
        if G.degree(u) < 3 or G.degree(v) < 3:
            continue
        G.remove_edge(u, v)
        if not nx.is_connected(G) or nx.has_bridges(G) or quality(G) > 1.31:
            G.add_edge(u, v)
    # Reconnect a pair of links more locally when paths become shorter.
    trial = sorted(links(G), key=lambda e: -D[e])
    for i, j in trial:
        if not G.has_edge(i, j):
            continue
        G.remove_edge(i, j)
        accept = False
        for u, v in [(i, j), (j, i)]:
            for k in np.argsort(D[u]):
                k = int(k)
                if k == u or k == v or G.has_edge(u, k) or D[u, k] > 0.88 * D[u, v]:
                    continue
                if G.degree(v) < 2:
                    continue
                G.add_edge(u, k)
                if not nx.has_bridges(G) and quality(G) < 1.32:
                    accept = True
                    break
                G.remove_edge(u, k)
            if accept:
                break
        if not accept:
            G.add_edge(i, j)
    return G


def route(city):
    P = np.array(city["peaks"], float)
    if len(P) < 3:
        return dict(
            nodes=P.tolist(),
            links=[[0, 1]] if len(P) == 2 else [],
            peaks=list(range(len(P))),
        )
    D = distances(P)
    first = peak_graph(P)
    candidates = []
    for seed, heat in [(314159, 1.95), (211, 2.95), (19043, 3.3), (12005, 1.5)]:
        G = refine(first, D, seed, heat)
        net = grow(city, G)
        n = len(net["nodes"])
        x = np.array(net["nodes"])
        a, b = np.asarray(net["links"]).T
        lengths = np.linalg.norm(x[a] - x[b], axis=1)
        adj = np.zeros((n, n))
        adj[a, b] = adj[b, a] = lengths
        limit = len(P)
        ride = shortest_path(adj, directed=False, indices=np.arange(limit))[:, :limit]
        deviation = (ride / D).sum() / (limit * (limit - 1))
        cost = lengths.sum() + 6000 * max(0, deviation - 1.335) ** 2
        candidates.append((float(cost), net))
    return min(candidates, key=lambda z: z[0])[1]


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf8") as file:
        source = json.load(file)
    result = route(source)
    with open(sys.argv[2], "w", encoding="utf8") as file:
        json.dump(result, file, separators=(",", ":"))
