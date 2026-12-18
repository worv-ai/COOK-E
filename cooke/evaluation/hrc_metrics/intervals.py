"""Time-interval arithmetic for the human delayed time W (stdlib only).

Intervals are ``(start_s, end_s)`` pairs in simulated seconds. ``union`` and ``intersect`` return sorted, disjoint
``[start, end]`` lists; empty or reversed intervals are dropped.
"""

from __future__ import annotations


def union(iv):
    """Merge overlapping or touching intervals into sorted, disjoint ``[a, b]`` pairs (``b > a`` only)."""
    out = []
    for a, b in sorted((a, b) for a, b in iv if b > a):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def minus(a_iv, b_union):
    """The parts of the intervals ``a_iv`` that lie outside the union ``b_union``."""
    out = []
    for a, b in a_iv:
        segs = [(a, b)]
        for c, d in b_union:
            nxt = []
            for s, e in segs:
                if d <= s or c >= e:
                    nxt.append((s, e))
                else:
                    if s < c:
                        nxt.append((s, c))
                    if d < e:
                        nxt.append((d, e))
            segs = nxt
        out += segs
    return out


def length(iv):
    """Total length of the intervals (no overlap removal: pass a union)."""
    return sum(b - a for a, b in iv)


def cut(iv, lo, hi):
    """The union of the intervals clipped to the window ``[lo, hi]``."""
    return union([(max(x, lo), min(y, hi)) for x, y in iv if min(y, hi) > max(x, lo)])


def intersect(a_iv, b_iv):
    """The union of the parts that lie in both ``a_iv`` and ``b_iv``."""
    a, b = union(a_iv), union(b_iv)
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if hi > lo:
            out.append([lo, hi])
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out
