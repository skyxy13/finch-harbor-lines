"""Geometric optimization of through tracks, interchanges and local service."""

import math

import networkx as nx
import numpy as np
from numba import njit
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import cdist

# The official distance test samples each line every 50 m or less.
# A small clearance keeps counted households safely inside the 1 km corridor.
R2 = 0.99912


@njit(inline="always")
def d2(x, y, a, b, c, d):
    vx, vy = c - a, d - b
    t = ((x - a) * vx + (y - b) * vy) / max(1.0e-12, vx * vx + vy * vy)
    t = max(0.0, min(1.0, t))
    dx, dy = x - a - t * vx, y - b - t * vy
    return dx * dx + dy * dy


@njit
def geometry(X, nodes, edges):
    m = len(X)
    cover = np.zeros(m, np.int32)
    for i, j in edges:
        a, b = nodes[i]
        c, d = nodes[j]
        xmin = min(a, c) - 1
        xmax = max(a, c) + 1
        ymin = min(b, d) - 1
        ymax = max(b, d) + 1
        for r in range(m):
            x, y = X[r, 0], X[r, 1]
            if xmin <= x <= xmax and ymin <= y <= ymax and d2(x, y, a, b, c, d) <= R2:
                cover[r] += 1
    return cover


@njit
def bends(P, pairs, X, weight, price, turn, repeats, phase):
    # Replace any corridor by up to four straight pieces. The short curves
    # trade a measured increase in path length for service to additional homes.
    n = len(P)
    nodes = np.zeros((n + len(pairs) * 8, 2), np.float64)
    nodes[:n] = P
    m = len(pairs)
    edges = np.zeros((m * 8, 2), np.int32)
    edges[:m] = pairs
    base = np.empty(len(edges))
    delta = np.empty(len(edges))
    for h in range(m):
        i, j = edges[h]
        base[h] = math.hypot(P[i, 0] - P[j, 0], P[i, 1] - P[j, 1])
        delta[h] = turn * base[h]
    load = geometry(X, nodes, edges[:m])
    spare = np.empty((len(X), 3))
    for depth in range(repeats):
        start = m
        for ix in range(start):
            e = (phase + ix) % start
            i, j = edges[e]
            a, b = nodes[i]
            c, d = nodes[j]
            length = math.hypot(c - a, d - b)
            if length < 0.65 or delta[e] < 0.0009:
                continue
            px, py = (c - a) / length, (d - b) / length
            reach = math.sqrt((length + delta[e]) ** 2 - length**2) * 0.5
            q = 0
            old = 0.0
            for r in range(len(X)):
                x, y = X[r, 0], X[r, 1]
                if abs((y - b) * px - (x - a) * py) > reach + 1:
                    continue
                along = (x - a) * px + (y - b) * py
                if along < -1.0 or along > length + 1.0:
                    continue
                if d2(x, y, a, b, c, d) <= R2:
                    load[r] -= 1
                    if not load[r]:
                        old += weight[r]
                if not load[r] and weight[r] > 0:
                    spare[q, 0] = x
                    spare[q, 1] = y
                    spare[q, 2] = weight[r]
                    q += 1
            top = 0.0
            newx, newy, spent = 0.0, 0.0, 0.0
            if q > 0:
                scale = max(0.015, min(0.084, reach / 12))
                for ii in range(-int(reach / scale), int(reach / scale) + 1):
                    if ii == 0:
                        continue
                    shift = scale * ii
                    kmax = min(15, max(4, int(length / 0.58)))
                    for part in range(1, kmax):
                        frac = part / kmax
                        x1 = a + (c - a) * frac - shift * py
                        y1 = b + (d - b) * frac + shift * px
                        if max(abs(x1), abs(y1)) > 30.49:
                            continue
                        det = math.hypot(x1 - a, y1 - b) + math.hypot(x1 - c, y1 - d) - length
                        if det > delta[e]:
                            continue
                        pop = 0.0
                        for r in range(q):
                            x, y = spare[r, 0], spare[r, 1]
                            if d2(x, y, a, b, x1, y1) <= R2 or d2(x, y, x1, y1, c, d) <= R2:
                                pop += spare[r, 2]
                        benefit = price * (pop - old) - det
                        if benefit > top + 1e-10:
                            top = benefit
                            newx, newy, spent = x1, y1, det
            if top > 0:
                nodes[n, 0], nodes[n, 1] = newx, newy
                edges[e, 1] = n
                edges[m, 0], edges[m, 1] = n, j
                rest = delta[e] - spent
                delta[e] = rest * math.hypot(newx - a, newy - b) / (length + spent)
                delta[m] = rest - delta[e]
                m += 1
                n += 1
            for r in range(len(X)):
                x, y = X[r, 0], X[r, 1]
                if top > 0:
                    if d2(x, y, a, b, newx, newy) <= R2:
                        load[r] += 1
                    if d2(x, y, newx, newy, c, d) <= R2:
                        load[r] += 1
                elif d2(x, y, a, b, c, d) <= R2:
                    load[r] += 1
    return nodes[:n].copy(), edges[:m].copy()


@njit
def junctions(P, edges):
    # Intersecting at-grade lines share a stop, even if no peak is nearby.
    n, m = len(P), len(edges)
    points = np.empty((n + 6 * m, 2), np.float64)
    points[:n] = P
    t = np.empty((m, 32))
    stop = np.empty((m, 32), np.int32)
    count = np.zeros(m, np.int32)
    for i in range(m):
        a, b = edges[i]
        x, y = P[a]
        dx, dy = P[b, 0] - x, P[b, 1] - y
        for j in range(i):
            c, d = edges[j]
            if c == a or c == b or d == a or d == b:
                continue
            px, py = P[c]
            ex, ey = P[d, 0] - px, P[d, 1] - py
            denom = dx * ey - dy * ex
            if abs(denom) < 1.0e-8:
                continue
            f = ((px - x) * ey - (py - y) * ex) / denom
            g = ((px - x) * dy - (py - y) * dx) / denom
            if not (0.00001 < f < 0.99999 and 0.00001 < g < 0.99999):
                continue
            if n == len(points) or count[i] >= 32 or count[j] >= 32:
                continue
            X, Y = x + dx * f, y + dy * f
            cross = -1
            for k in range(len(P), n):
                if (points[k, 0] - X) ** 2 + (points[k, 1] - Y) ** 2 < 1.0e-12:
                    cross = k
                    break
            if cross < 0:
                cross = n
                points[n, 0], points[n, 1] = X, Y
                n += 1
            t[i, count[i]] = f
            t[j, count[j]] = g
            stop[i, count[i]] = stop[j, count[j]] = cross
            count[i] += 1
            count[j] += 1
    lines = np.empty((m + count.sum(), 2), np.int32)
    z = 0
    for i in range(m):
        a, b = edges[i]
        if count[i] > 0:
            for k in np.argsort(t[i, : count[i]]):
                v = stop[i, k]
                if v != a:
                    lines[z, 0], lines[z, 1] = a, v
                    a = v
                    z += 1
        lines[z, 0], lines[z, 1] = a, b
        z += 1
    return points[:n].copy(), lines[:z].copy()


@njit
def feeder_lines(P, links, X, pop, goal, priority, angles):
    # Candidate centers are reached by the nearest point on existing rail.
    # Test several ray angles. A cell becomes reachable at the first
    # intersection of the ray and the cell's 1 km walking circle.
    n = len(P)
    e = len(links)
    m = len(X)
    coords = np.empty((n + 1600, 2))
    coords[:n] = P
    edges = np.zeros((e + 1600, 2), np.int32)
    edges[:e] = links
    served = geometry(X, P, links)
    total = 0.0
    for j in range(m):
        if served[j] > 0:
            total += pop[j]
    dist = np.full(m, 1.0e8)
    nearx = np.empty(m)
    neary = np.empty(m)
    on = np.empty(m, np.int32)
    lengths = np.empty(m)
    weights = np.empty(m)
    seen = 0
    for it in range(795):
        if total >= goal:
            break
        for h in range(seen, e):
            i, j = edges[h]
            a, b = coords[i]
            c, d = coords[j]
            vx, vy = c - a, d - b
            norm = max(vx * vx + vy * vy, 1.0e-12)
            for r in range(m):
                if served[r]:
                    continue
                x, y = X[r, 0] - a, X[r, 1] - b
                t = max(0.0, min(1.0, (x * vx + y * vy) / norm))
                rr = (x - t * vx) ** 2 + (y - t * vy) ** 2
                if rr < dist[r]:
                    dist[r] = rr
                    nearx[r], neary[r] = a + t * vx, b + t * vy
                    on[r] = h
        seen = e
        best = 0.0
        xo, yo, xe, ye = 0.0, 0.0, 0.0, 0.0
        at = 0
        count = 0
        for ix in priority:
            if served[ix] or pop[ix] <= 0:
                continue
            count += 1
            if count > 112:
                break
            u, v = nearx[ix], neary[ix]
            d_0 = math.sqrt(dist[ix])
            if d_0 < 0.99:
                continue
            dx, dy = (X[ix, 0] - u) / d_0, (X[ix, 1] - v) / d_0
            for angle in angles:
                sn, cs = math.sin(angle), math.cos(angle)
                vx, vy = dx * cs - dy * sn, dy * cs + dx * sn
                size = 0
                max_length = min(d_0 + 2.2, 12.0)
                for r in range(m):
                    if served[r]:
                        continue
                    x, y = X[r, 0] - u, X[r, 1] - v
                    across = x * vy - y * vx
                    if abs(across) >= 1:
                        continue
                    along = x * vx + y * vy
                    if across * across >= R2 or along <= 0.0 or along > max_length + 1.0:
                        continue
                    need = along - math.sqrt(R2 - across * across)
                    if need > max_length:
                        continue
                    lengths[size] = max(need + 0.00003, 0.05)
                    weights[size] = pop[r]
                    size += 1
                if size == 0:
                    continue
                accum = 0.0
                for z in np.argsort(lengths[:size]):
                    accum += weights[z]
                    span = lengths[z]
                    value = min(accum, goal - total + 0.00008) / (span + 0.095)
                    if value <= best:
                        continue
                    hx, hy = u + span * vx, v + span * vy
                    if max(abs(hx), abs(hy)) > 30.49:
                        continue
                    best = value
                    xo, yo, xe, ye = u, v, hx, hy
                    at = on[ix]
        if best == 0:
            break
        # A segment split changes the segment ID for projections between
        # the interchange and the old endpoint. Refresh that half.
        i, j = edges[at]
        if math.hypot(xo - coords[i, 0], yo - coords[i, 1]) < 0.0001:
            base = i
        elif math.hypot(xo - coords[j, 0], yo - coords[j, 1]) < 0.0001:
            base = j
        else:
            base = n
            coords[n, 0], coords[n, 1] = xo, yo
            n += 1
            edges[at, 1] = base
            edges[e, 0], edges[e, 1] = base, j
            for r in range(m):
                if (
                    not served[r]
                    and on[r] == at
                    and (nearx[r] - xo) * (coords[j, 0] - xo) + (neary[r] - yo) * (coords[j, 1] - yo)
                    > 0.0
                ):
                    on[r] = e
            e += 1
        coords[n, 0], coords[n, 1] = xe, ye
        edges[e, 0], edges[e, 1] = base, n
        n += 1
        e += 1
        for r in range(m):
            if served[r]:
                continue
            if d2(X[r, 0], X[r, 1], xo, yo, xe, ye) <= R2 + 1.0e-6:
                served[r] = 1
                total += pop[r]
    return coords[:n].copy(), edges[:e].copy()


def assess(P, edges, X, count, pop, weighted):
    first, second = edges.T
    dist = np.linalg.norm(P[first] - P[second], axis=1)
    G = nx.Graph()
    G.add_nodes_from(range(len(P)))
    G.add_weighted_edges_from([(int(a), int(b), float(d)) for (a, b), d in zip(edges, dist)])
    if not nx.is_connected(G):
        raise ValueError("incomplete backbone")
    adj = nx.to_scipy_sparse_array(G, format="csr")
    adj.indices = adj.indices.astype(np.int32)
    adj.indptr = adj.indptr.astype(np.int32)
    paths = shortest_path(adj, method="D", directed=False, indices=np.arange(count))[:, :count]
    D = cdist(P[:count], P[:count])
    D[np.diag_indices(count)] = 1.0
    ratios = paths / D
    taper = np.sum(ratios * weighted) * 0.5
    direct = ratios.sum() / (count * (count - 1))
    served = pop[geometry(X, P, edges) > 0].sum()
    total = dist.sum()
    cut = 0.0
    for a, b in list(nx.bridges(G)):
        L = G[a][b]["weight"]
        G.remove_edge(a, b)
        sided = sum(int(z < count) for z in nx.node_connected_component(G, a))
        if 0 < sided < count:
            cut += L
        G.add_edge(a, b, weight=L)
    return float(total), float(served), float(direct), float(taper), float(cut / total)
