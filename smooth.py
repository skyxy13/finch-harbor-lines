"""Move branch junctions and shorten curves subject to corridor coverage."""

import math

import numpy as np
from numba import njit

from service import R2, d2, geometry


@njit
def improve(points, pairs, n, X, pop, goal, price, passes=4):
    """Coordinate descent with exact incremental local population counts.

    A population centre contributes once, even at a multi-line junction. Demand
    lost by moving the node trades against length until the aggregate target
    is almost binding. Route lengths and single-break risk are checked after.
    """
    pts = points.copy()
    N, M = len(pts), len(X)
    visited = geometry(X, pts, pairs)
    served = pop[visited > 0].sum()
    order = np.zeros(N + 1, np.int32)
    for a, b in pairs:
        order[a + 1] += 1
        order[b + 1] += 1
    for i in range(N):
        order[i + 1] += order[i]
    cur = order.copy()
    adj = np.empty(len(pairs) * 2, np.int32)
    for a, b in pairs:
        adj[cur[a]] = b
        cur[a] += 1
        adj[cur[b]] = a
        cur[b] += 1
    open_cells = np.empty(M, np.int32)
    cand = np.empty((34, 2))
    # Use several directions even for a bend that seems straight. A short
    # lateral move can put it on a better service contour.
    directions = np.arange(16) * (math.pi / 8)
    cs, sn = np.cos(directions), np.sin(directions)
    for step in range(passes):
        for u in range(n, N):
            v = u if step % 2 == 0 else N - 1 - (u - n)
            near = adj[order[v] : order[v + 1]]
            deg = len(near)
            if not deg or deg > 8:
                continue
            x, y = pts[v]
            max_shift = 0.85 if deg <= 2 else 0.45
            lo_x, hi_x, lo_y, hi_y = x - max_shift, x + max_shift, y - max_shift, y + max_shift
            length = 0.0
            for a in near:
                ax, ay = pts[a]
                lo_x, hi_x = min(lo_x, ax), max(hi_x, ax)
                lo_y, hi_y = min(lo_y, ay), max(hi_y, ay)
                length += math.hypot(x - ax, y - ay)
            if length < 0.001:
                continue
            # Remove only the incident links. The rest of the network is fixed.
            lost = 0.0
            k = 0
            for h in range(M):
                px, py = X[h, 0], X[h, 1]
                if not (lo_x - 1 <= px <= hi_x + 1 and lo_y - 1 <= py <= hi_y + 1):
                    continue
                prev = visited[h]
                if prev > 0:
                    for a in near:
                        if d2(px, py, x, y, pts[a, 0], pts[a, 1]) <= R2:
                            visited[h] -= 1
                if visited[h] == 0:
                    if prev:
                        lost += pop[h]
                    open_cells[k] = h
                    k += 1
            common = served - lost
            # A trial that dips below target pays a steep penalty. Above the
            # target let a single short branch be exchanged for other demand.
            bx, by = x, y
            keep = lost
            premium = price if step == 0 else 0.33 * price
            limit = goal + (0.001 if step == 0 else 0.0)
            best = length + premium * max(0.0, limit - served) + 8000 * max(0.0, goal - served)
            delta = min(max_shift * 0.63, 0.3 * length / deg)
            for depth in range(8):
                for h in range(16):
                    cand[h, 0] = bx + delta * cs[h]
                    cand[h, 1] = by + delta * sn[h]
                count = 16
                if deg == 1:
                    a = near[0]
                    cand[count, 0], cand[count, 1] = pts[a, 0], pts[a, 1]
                    count += 1
                if deg == 2:
                    a, b = near
                    vx, vy = pts[b, 0] - pts[a, 0], pts[b, 1] - pts[a, 1]
                    t = ((bx - pts[a, 0]) * vx + (by - pts[a, 1]) * vy) / max(1e-12, vx * vx + vy * vy)
                    t = max(0.0, min(1.0, t))
                    sx, sy = pts[a, 0] + vx * t, pts[a, 1] + vy * t
                    for alpha in (0.25, 0.5, 1.0):
                        cand[count, 0] = bx + alpha * (sx - bx)
                        cand[count, 1] = by + alpha * (sy - by)
                        count += 1
                for h in range(count):
                    a1, b1 = cand[h]
                    if max(abs(a1), abs(b1)) > 30.48 or (a1 - x) ** 2 + (b1 - y) ** 2 > max_shift**2:
                        continue
                    cost = 0.0
                    valid = True
                    for a in near:
                        r = math.hypot(a1 - pts[a, 0], b1 - pts[a, 1])
                        if deg > 1 and r < 0.0005:
                            valid = False
                        cost += r
                    if not valid or cost >= best - 1e-9:
                        continue
                    gain = 0.0
                    for z in range(k):
                        cell = open_cells[z]
                        for a in near:
                            if d2(X[cell, 0], X[cell, 1], a1, b1, pts[a, 0], pts[a, 1]) <= R2:
                                gain += pop[cell]
                                break
                    now = common + gain
                    objective = cost + premium * max(0.0, limit - now) + 8000 * max(0.0, goal - now)
                    if objective < best - 1e-9:
                        best = objective
                        bx, by, keep = a1, b1, gain
                delta *= 0.46
            pts[v, 0], pts[v, 1] = bx, by
            served = common + keep
            for h in range(M):
                px, py = X[h, 0], X[h, 1]
                if lo_x - 1 <= px <= hi_x + 1 and lo_y - 1 <= py <= hi_y + 1:
                    for a in near:
                        if d2(px, py, bx, by, pts[a, 0], pts[a, 1]) <= R2:
                            visited[h] += 1
    return pts


def trim(points, links, count):
    """Drop spent terminal spurs and their redundant vertices."""
    keep = np.ones(len(links), bool)
    for _ in range(len(links)):
        degree = np.bincount(links[keep].ravel(), minlength=len(points))
        a, b = links.T
        leaves = ((a >= count) & (degree[a] == 1)) | ((b >= count) & (degree[b] == 1))
        length = np.linalg.norm(points[a] - points[b], axis=1)
        remove = keep & leaves & (length < 0.0005)
        if not np.any(remove):
            break
        keep[remove] = False
    live = np.unique(links[keep])
    return points[live], np.searchsorted(live, links[keep]).astype(np.int32)
