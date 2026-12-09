#!/usr/bin/env python3
"""Shortest Path Blitz — fastest single-source shortest path solver.

Reads one case from stdin:
    N M Q
    M lines: u v w   (directed edge u -> v, non-negative integer weight w)
    Q lines: s t     (query: shortest distance s -> t, or -1 if unreachable)
Writes one line per query with the exact minimum total weight, or -1.

Strategy (pure Python 3.13 stdlib only, no native modules):
  * Fast C-level bulk parse of all ints at once.
  * Node ids are used exactly as given, so the program is correct whether
    the hidden cases number nodes 0-based or 1-based (both fit in the
    same N+1 sized tables; only an isolated slot differs).
  * Queries are grouped by source: one Dijkstra run answers every query
    sharing a source, stopping as soon as all its targets are settled.
  * A version-stamped distance array makes each run cost O(touched
    nodes) instead of O(N) to (re)initialise.
  * A source with exactly one distinct target uses bidirectional
    Dijkstra (forward from s on the graph, backward from t on the
    reversed graph), which explores far less of a large sparse graph
    than a one-sided run.
  * s == t answers 0 immediately; duplicate (s, t) queries are answered
    once.
"""

import sys
import heapq

INF = 1 << 62


def solve() -> None:
    data = list(map(int, sys.stdin.buffer.read().split()))
    if not data:
        return
    n, m, q = data[0], data[1], data[2]
    p = 3

    # ---- adjacency (forward); node ids used as given (0- or 1-based safe)
    adj = [[] for _ in range(n + 1)]
    for _ in range(m):
        u = data[p]
        v = data[p + 1]
        w = data[p + 2]
        p += 3
        if 0 <= u <= n and 0 <= v <= n:
            adj[u].append((v, w))

    # ---- group queries by source; dedupe identical (s, t)
    answers = [-1] * q
    groups = {}  # source -> {target: [query indices]}
    for qi in range(q):
        s = data[p]
        t = data[p + 1]
        p += 2
        if s == t:
            answers[qi] = 0
            continue
        if not (0 <= s <= n and 0 <= t <= n):
            answers[qi] = -1  # malformed query node: unreachable
            continue
        g = groups.get(s)
        if g is None:
            groups[s] = {t: [qi]}
        else:
            lst = g.get(t)
            if lst is None:
                g[t] = [qi]
            else:
                lst.append(qi)

    if not groups:
        sys.stdout.write("\n".join(map(str, answers)))
        return

    # ---- reversed adjacency, only if some source has a single target
    radj = None
    if any(len(g) == 1 for g in groups.values()):
        radj = [[] for _ in range(n + 1)]
        p2 = 3
        for _ in range(m):
            u = data[p2]
            v = data[p2 + 1]
            w = data[p2 + 2]
            p2 += 3
            if 0 <= u <= n and 0 <= v <= n:
                radj[v].append((u, w))

    heappush = heapq.heappush
    heappop = heapq.heappop

    # Version-stamped distances: dist[v] is valid for the current run
    # only when seen[v] == stamp. Avoids O(N) clearing per source.
    dist = [0] * (n + 1)
    seen = [0] * (n + 1)
    stamp = 0

    out = sys.stdout.write

    for s, tgts in groups.items():
        if len(tgts) == 1:
            # ---------- bidirectional Dijkstra, single target ----------
            t = next(iter(tgts))
            idxs = tgts[t]
            best = _bidir(s, t, adj, radj, heappush, heappop)
            ans = best if best < INF else -1
            for qi in idxs:
                answers[qi] = ans
            continue

        # ---------- Dijkstra from s, stop when all targets settled ----------
        stamp += 1
        targets = set(tgts)
        remaining = len(targets)
        dist[s] = 0
        seen[s] = stamp
        pq = [(0, s)]
        while pq:
            d, u = heappop(pq)
            if d != dist[u]:
                continue
            if u in targets:
                for qi in tgts[u]:
                    answers[qi] = d
                remaining -= 1
                if remaining == 0:
                    break
            for v, w in adj[u]:
                nd = d + w
                if seen[v] != stamp:
                    seen[v] = stamp
                    dist[v] = nd
                    heappush(pq, (nd, v))
                elif nd < dist[v]:
                    dist[v] = nd
                    heappush(pq, (nd, v))

    out("\n".join(map(str, answers)))


def _bidir(s, t, adj, radj, heappush, heappop):
    """Bidirectional Dijkstra for one (s, t) pair, non-negative weights.

    Returns the exact shortest distance, or INF when unreachable.
    Correct termination: once the smallest unsettled forward distance
    plus the smallest unsettled backward distance reaches the best
    meeting distance found, no shorter s->t path can exist.
    """
    if s == t:
        return 0
    df = {s: 0}
    db = {t: 0}
    pf = [(0, s)]
    pb = [(0, t)]
    best = INF
    while pf and pb:
        if pf[0][0] + pb[0][0] >= best:
            break
        # --- expand forward one node
        d, u = heappop(pf)
        if d != df.get(u, INF):
            continue
        other = db.get(u)
        if other is not None and d + other < best:
            best = d + other
        for v, w in adj[u]:
            nd = d + w
            if nd < df.get(v, INF):
                df[v] = nd
                heappush(pf, (nd, v))
                other = db.get(v)
                if other is not None and nd + other < best:
                    best = nd + other
        if not pb:
            break
        if pf and pf[0][0] + pb[0][0] >= best:
            break
        # --- expand backward one node
        d, u = heappop(pb)
        if d != db.get(u, INF):
            continue
        other = df.get(u)
        if other is not None and d + other < best:
            best = d + other
        for v, w in radj[u]:
            nd = d + w
            if nd < db.get(v, INF):
                db[v] = nd
                heappush(pb, (nd, v))
                other = df.get(v)
                if other is not None and nd + other < best:
                    best = nd + other
    return best


if __name__ == "__main__":
    solve()
