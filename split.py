"""Share the first portion of lines that leave a hub in similar directions."""

from itertools import combinations

import numpy as np


def fork(points, links, scale):
    if scale <= 0.0:
        return points, links
    nodes = list(points)
    adjacent = [set() for _ in points]
    for a, b in links:
        adjacent[a].add(int(b))
        adjacent[b].add(int(a))
    candidates = []
    for i, group in enumerate(adjacent):
        if len(group) < 3:
            continue
        for a, b in combinations(sorted(group), 2):
            first, second = points[a] - points[i], points[b] - points[i]
            la, lb = np.linalg.norm(first), np.linalg.norm(second)
            if min(la, lb) < 1.0e-7:
                continue
            bisect = first / la + second / lb
            norm = np.linalg.norm(bisect)
            if norm < 1.20:
                continue
            direction = bisect / norm
            step = scale * min(la, lb) * min(0.59, (norm - 1.0) * 0.71)
            p = points[i] + step * direction
            da, db = np.linalg.norm(p - points[a]), np.linalg.norm(p - points[b])
            gain = la + lb - step - da - db
            delta = max(0.0, step + da - la) + max(0.0, step + db - lb)
            if gain > 0.10 and gain > 0.49 * delta:
                candidates.append((gain - 0.40 * delta, i, a, b, p))
    for _, i, a, b, p in sorted(candidates, key=lambda x: -x[0]):
        if len(adjacent[i]) < 3 or a not in adjacent[i] or b not in adjacent[i]:
            continue
        j = len(nodes)
        nodes.append(p)
        adjacent.append({a, b, i})
        adjacent[i].difference_update([a, b])
        adjacent[i].add(j)
        for v in (a, b):
            adjacent[v].remove(i)
            adjacent[v].add(j)
    edges = np.array(
        [(i, j) for i, ls in enumerate(adjacent) for j in sorted(ls) if j < i], dtype=np.int32
    )
    coords = np.array(nodes)
    d = np.linalg.norm(coords[edges[:, 0]] - coords[edges[:, 1]], axis=1)
    return coords, edges[np.argsort(-d, kind="stable")]
