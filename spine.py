"""Sparse rail backbones with demand, robustness and journey time objectives."""

import math

import numpy as np
from numba import njit
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist


@njit
def coverage_table(P, points):
    # The two endpoints will be served whatever the set of edges.
    n, m = len(P), len(points)
    terminal = np.zeros(m, np.uint8)
    for i in range(n):
        for r in range(m):
            dx = points[r, 0] - P[i, 0]
            dy = points[r, 1] - P[i, 1]
            if dx * dx + dy * dy <= 1.0:
                terminal[r] = 1
    cells = []
    offsets = np.zeros((n, n, 2), np.int32)
    for i in range(n):
        x, y = P[i]
        for j in range(i):
            head = len(cells)
            vx = P[j, 0] - x
            vy = P[j, 1] - y
            length2 = vx * vx + vy * vy
            for r in range(m):
                if terminal[r]:
                    continue
                dx, dy = points[r, 0] - x, points[r, 1] - y
                t = dx * vx + dy * vy
                if 0 < t < length2 and (dy * vx - dx * vy) ** 2 < 0.9992 * length2:
                    cells.append(r)
            tail = len(cells)
            offsets[j, i, 0] = offsets[i, j, 0] = head
            offsets[j, i, 1] = offsets[i, j, 1] = tail
    return offsets, np.array(cells, dtype=np.int32)


def starter(P, distance):
    n = len(P)
    tree = minimum_spanning_tree(distance).tocoo()
    G = np.zeros((n, n), np.bool_)
    for i, j in zip(tree.row, tree.col):
        G[i, j] = G[j, i] = True
    # Close each gap on the tree with a short, reasonably direct alternative.
    from scipy.sparse.csgraph import shortest_path

    candidates = [(distance[i, j], i, j) for i in range(n) for j in range(i)]
    for length, i, j in sorted(candidates):
        if not G[i, j] and shortest_path(distance * G, directed=False, indices=i)[j] > 1.88 * length:
            G[i, j] = G[j, i] = True
    for i in range(n):
        for j in np.argsort(distance[i]):
            if G[i].sum() >= 2:
                break
            if j != i:
                G[i, j] = G[j, i] = True
    import networkx as nx

    # Even a short hop between two well-connected suburbs can be a bridge.
    H = nx.from_numpy_array(G)
    for x, y in sorted(nx.bridges(H.copy())):
        H.remove_edge(x, y)
        if not nx.has_path(H, x, y):
            side = nx.node_connected_component(H, x)
            for _, i, j in sorted(candidates):
                if ((i in side) != (j in side)) and {i, j} != {x, y}:
                    G[i, j] = G[j, i] = True
                    H.add_edge(i, j)
                    break
        H.add_edge(x, y)
    return np.array([(i, j) for i in range(n) for j in range(i) if G[i, j]], dtype=np.int32)


@njit
def score_edges(
    edges,
    count,
    D,
    weights,
    offsets,
    cells,
    credit,
    hands,
    max_stretch,
    cut_budget,
    visits,
    mark,
    deg,
    adj,
    state,
    walk,
):
    n = len(D)
    deg[:] = 0
    length = 0.0
    gain = 0.0
    for z in range(count):
        a, b = edges[z]
        length += D[a, b]
        adj[a, deg[a]] = b
        adj[b, deg[b]] = a
        deg[a] += 1
        deg[b] += 1
        if hands > 0:
            for ix in range(offsets[a, b, 0], offsets[a, b, 1]):
                r = cells[ix]
                if visits[r] != mark:
                    visits[r] = mark
                    gain += credit[r]
    # Low-link traversal counts the length exposed to a single track failure.
    exposed = 0.0
    lower_bound = 0.0
    for i in range(n):
        if deg[i] == 0:
            return 1.0e20
        if deg[i] == 1:
            lower_bound += D[i, adj[i, 0]]
    if lower_bound > cut_budget + 3.0:
        return 1.0e20
    level, low, par, idx = state
    level[:] = 0
    idx[:] = 0
    level[0] = low[0] = 1
    par[0] = -1
    order = 1
    i = 0
    while i >= 0:
        if idx[i] < deg[i]:
            j = adj[i, idx[i]]
            idx[i] += 1
            if level[j] == 0:
                order += 1
                par[j] = i
                level[j] = low[j] = order
                i = j
            elif j != par[i]:
                low[i] = min(low[i], level[j])
        else:
            j = par[i]
            if j >= 0:
                if low[i] > level[j]:
                    exposed += D[i, j]
                low[j] = min(low[j], low[i])
            i = j
    if order != n or exposed > cut_budget + 5.0:
        return 1.0e20
    # All pairs, with the same normalization regardless of the city's units.
    for a in range(n):
        for b in range(n):
            walk[a, b] = 1.0e6
        walk[a, a] = 0.0
    for z in range(count):
        a, b = edges[z]
        walk[a, b] = walk[b, a] = D[a, b]
    for k in range(n):
        for a in range(n):
            via = walk[a, k]
            if via >= 1.0e5 or a == k:
                continue
            for b in range(n):
                walk[a, b] = min(walk[a, b], via + walk[k, b])
    mean = 0.0
    upper = 0.0
    for i in range(n):
        for j in range(i):
            r = walk[i, j] / D[i, j]
            mean += weights[i, j] * r
            if r > 1.8:
                upper += weights[i, j] * (r - 1.8) ** 2
    delay = max(0.0, mean - max_stretch)
    return (
        length
        - hands * gain
        + 45.0 * mean
        + 29.0 * upper
        + 7800.0 * delay**2
        + 0.07 * exposed
        + 4.0 * max(0.0, exposed - cut_budget)
    )


@njit
def search(
    source, D, weights, offsets, cells, credit, hands, max_stretch, cut_budget, seed, steps, heat
):
    np.random.seed(seed)
    n = len(D)
    seen = np.zeros(len(credit), np.int32)
    deg = np.zeros(n, np.int32)
    adj = np.zeros((n, n), np.int32)
    state = np.zeros((4, n), np.int32)
    walk = np.empty((n, n))
    nbr = np.empty((n, n), np.int32)
    for i in range(n):
        nbr[i] = np.argsort(D[i])
    live = np.zeros((n, n), np.bool_)
    current = np.zeros((n * n, 2), np.int32)
    m = len(source)
    current[:m] = source
    for k in range(m):
        a, b = source[k]
        live[a, b] = live[b, a] = True
    best = current.copy()
    nbest = m
    bestval = cost = score_edges(
        current,
        m,
        D,
        weights,
        offsets,
        cells,
        credit,
        hands,
        max_stretch,
        cut_budget,
        seen,
        -1,
        deg,
        adj,
        state,
        walk,
    )
    for it in range(steps):
        e = np.random.randint(m)
        a, b = current[e]
        if np.random.random() < 0.5:
            a, b = b, a
        trial = np.random.random()
        choices = min(n - 1, 7 if np.random.random() < 0.88 else 17)
        k = nbr[a, np.random.randint(1, choices + 1)]
        u, v = -1, -1
        w, x = -1, -1
        f = -1
        drop = 1
        if trial < 0.10:
            if m <= n - 1:
                continue
        elif trial < 0.22:
            drop = 0
            u, v = a, k
        elif trial < 0.53:
            if np.random.random() < 0.45:
                u, v = b, k
            else:
                u, v = a, k
        elif trial < 0.91:
            if k == b:
                continue
            f = np.random.randint(m)
            for h in range(m):
                index = (h + f) % m
                if current[index, 0] == k or current[index, 1] == k:
                    f = index
                    break
            if f == e:
                continue
            other = current[f, 0] + current[f, 1] - k
            if other == a or other == b:
                continue
            if np.random.random() < 0.57:
                u, v = a, k
                w, x = b, other
            else:
                u, v = a, other
                w, x = b, k
            drop = 2
        else:
            if k == b:
                continue
            u, v = a, k
            w, x = b, k
        if u >= 0 and (u == v or live[u, v]):
            continue
        if w >= 0 and (w == x or live[w, x]):
            continue
        old0, old1 = current[e, 0], current[e, 1]
        old2, old3 = current[max(f, 0), 0], current[max(f, 0), 1]
        if drop == 1 and u < 0:
            current[e, 0] = current[m - 1, 0]
            current[e, 1] = current[m - 1, 1]
            nm = m - 1
        else:
            pos = e if drop > 0 else m
            current[pos, 0] = u
            current[pos, 1] = v
            nm = m if drop else m + 1
            if w >= 0:
                pos = f if drop == 2 else m
                current[pos, 0] = w
                current[pos, 1] = x
                if drop == 1:
                    nm += 1
        val = score_edges(
            current,
            nm,
            D,
            weights,
            offsets,
            cells,
            credit,
            hands,
            max_stretch,
            cut_budget,
            seen,
            it + 1,
            deg,
            adj,
            state,
            walk,
        )
        temp = 0.003 + heat * (1 - it / steps) ** 2.8
        if val < 1.0e19 and (val < cost or np.random.random() < math.exp((cost - val) / temp)):
            cost = val
            if drop:
                live[old0, old1] = live[old1, old0] = False
            if drop == 2:
                live[old2, old3] = live[old3, old2] = False
            if u >= 0:
                live[u, v] = live[v, u] = True
            if w >= 0:
                live[w, x] = live[x, w] = True
            m = nm
            if cost < bestval:
                bestval = cost
                best[:m] = current[:m]
                nbest = m
        else:
            current[e, 0] = old0
            current[e, 1] = old1
            if drop == 2:
                current[f, 0] = old2
                current[f, 1] = old3
    return best[:nbest].copy(), bestval


def prepare(P, X):
    D = cdist(P, P)
    ds = cdist(P, X[:, :2])
    pop = X[:, 2]
    hubs = (ds < 3.2) @ pop
    mass = np.sqrt(hubs + 0.02 * np.mean(hubs))
    weight = 0.60 + 0.40 * np.clip(mass / np.mean(mass), 0.32, 1.55)
    W = weight[:, None] * weight[None, :]
    W[np.diag_indices_from(W)] = 0
    W /= W.sum() / 2
    offsets, cells = coverage_table(P, X)
    credit = np.minimum(pop / pop.sum() * 500, 0.19)
    base = starter(P, D)
    return base, D, W, offsets, cells, credit
