"""
CSA17 - Artificial Intelligence - Assignment 1
Hospital medicine-delivery robot: uninformed search (BFS, UCS, IDDFS)
Run:  python3 hospital_search.py            (tests + experiments, writes results.json)
Seeds: graph seed = 1000 + n_index ; start/goal pair seed = 2026
"""
import heapq, json, random, sys, time
from collections import deque
import numpy as np

sys.setrecursionlimit(10000)
CUTOFF = "cutoff"


# ----------------------------------------------------------------- graph model
def make_hospital_graph(n, seed):
    """Connected random 'hospital' graph, n locations, ~2n undirected corridors,
    integer travel times 1..10.  Spanning tree (guarantees connectivity) + n extra edges."""
    rng = np.random.default_rng(seed)
    child = np.arange(1, n)
    parent = (rng.random(n - 1) * child).astype(np.int64)          # parent in [0, i-1]
    ex_u = rng.integers(0, n, n)
    ex_v = rng.integers(0, n, n)
    keep = ex_u != ex_v
    u = np.concatenate([child, ex_u[keep]])
    v = np.concatenate([parent, ex_v[keep]])
    w = rng.integers(1, 11, len(u))
    # ---- preprocessing: adjacency lists  (cost O(V+E)) ----
    adj = [[] for _ in range(n)]
    for a, b, c in zip(u.tolist(), v.tolist(), w.tolist()):
        adj[a].append((b, c))
        adj[b].append((a, c))
    return adj


def add_isolated_ward(adj):
    """Append an unreachable ward (no corridors) -> used for 'unreachable goal' test."""
    adj.append([])
    return len(adj) - 1


# ------------------------------------------------------------------ algorithms
class Stats:
    def __init__(self):
        self.generated = 0      # nodes created / inserted in frontier
        self.expanded = 0       # nodes whose successors were generated
        self.max_frontier = 0   # memory proxy (max frontier size, or max recursion depth for DFS family)


def path_cost(adj, path):
    tot = 0
    for a, b in zip(path, path[1:]):
        tot += min(c for (x, c) in adj[a] if x == b)
    return tot


def bfs(adj, s, g):
    st = Stats()
    if s == g:
        return [s], st
    parent = {s: None}
    frontier = deque([s])
    st.generated = 1
    st.max_frontier = 1
    while frontier:
        u = frontier.popleft()
        st.expanded += 1
        for v, _ in adj[u]:
            if v not in parent:                      # duplicate detection (explored set)
                parent[v] = u
                st.generated += 1
                if v == g:                           # goal test at generation
                    return _trace(parent, v), st
                frontier.append(v)
        if len(frontier) > st.max_frontier:
            st.max_frontier = len(frontier)
    return None, st


def ucs(adj, s, g):
    st = Stats()
    dist = {s: 0}
    parent = {s: None}
    pq = [(0, s)]
    st.generated = 1
    st.max_frontier = 1
    done = set()
    while pq:
        d, u = heapq.heappop(pq)
        if u in done:                                # stale (lazy-deleted) entry
            continue
        done.add(u)
        st.expanded += 1
        if u == g:                                   # goal test at expansion -> optimal
            return _trace(parent, u), st
        for v, c in adj[u]:
            nd = d + c
            if v not in dist or nd < dist[v]:
                dist[v] = nd
                parent[v] = u
                heapq.heappush(pq, (nd, v))
                st.generated += 1
        if len(pq) > st.max_frontier:
            st.max_frontier = len(pq)
    return None, st


class Budget(Exception):
    pass


def iddfs(adj, s, g, budget=10_000_000):
    """Iterative deepening; each iteration is the RECURSIVE depth-limited search below.
    Cycle check only along the current path -> memory O(b*d), not O(V)."""
    st = Stats()
    on_path = set()
    path = []

    def dls(u, limit):
        # returns True (goal found), CUTOFF, or False
        path.append(u)
        if u == g:
            return True                  # path = s ... g
        if limit == 0:
            path.pop()
            return CUTOFF
        on_path.add(u)
        if len(path) > st.max_frontier:
            st.max_frontier = len(path)
        st.expanded += 1
        cut = False
        for v, _ in adj[u]:
            if v in on_path:
                continue
            st.generated += 1
            if st.generated > budget:
                raise Budget()
            r = dls(v, limit - 1)
            if r is True:
                return True
            if r == CUTOFF:
                cut = True
        on_path.discard(u)
        path.pop()
        return CUTOFF if cut else False

    st.generated = 1
    if s == g:
        return [s], st
    try:
        for limit in range(0, len(adj)):
            on_path.clear(); path.clear()
            r = dls(s, limit)
            if r is True:
                return list(path), st
            if r is False:
                return None, st
    except Budget:
        st.budget_exceeded = True
        return "DNF", st
    return None, st


def _trace(parent, v):
    out = []
    while v is not None:
        out.append(v)
        v = parent[v]
    return out[::-1]


ALGOS = {"BFS": bfs, "UCS": ucs, "IDDFS": iddfs}


# ------------------------------------------------------------------- testing
def valid_path(adj, p, s, g):
    if not p or p[0] != s or p[-1] != g:
        return False
    return all(any(x == b for x, _ in adj[a]) for a, b in zip(p, p[1:]))


def run_tests():
    print("=== CORRECTNESS TESTS (n=1000, seed=1000) ===")
    adj = make_hospital_graph(1000, 1000)
    iso = add_isolated_ward(adj)
    rng = random.Random(2026)
    rows = []
    # reachable goal x 50 pairs
    ok = {a: 0 for a in ALGOS}
    cost_ok = 0
    for _ in range(50):
        s, g = rng.randrange(1000), rng.randrange(1000)
        res = {}
        for name, f in ALGOS.items():
            p, _ = f(adj, s, g)
            res[name] = p
            ok[name] += valid_path(adj, p, s, g)
        c = {k: path_cost(adj, v) for k, v in res.items()}
        cost_ok += (c["UCS"] <= c["BFS"] and c["UCS"] <= c["IDDFS"]
                    and len(res["BFS"]) == len(res["IDDFS"]))
    print("Reachable goal (50 random pairs): valid routes ->", ok,
          "| UCS cost <= BFS,IDDFS and BFS/IDDFS same hops ->", cost_ok, "/ 50")
    # start == goal
    for name, f in ALGOS.items():
        p, st = f(adj, 7, 7)
        print(f"Start==Goal  {name:6s}: path={p} generated={st.generated}")
    # unreachable
    for name, f in ALGOS.items():
        t0 = time.perf_counter()
        p, st = (f(adj, 0, iso) if name != "IDDFS" else f(adj, 0, iso, 300_000))
        print(f"Unreachable  {name:6s}: result={p} generated={st.generated} expanded={st.expanded} "
              f"({time.perf_counter()-t0:.2f}s)")
    # tiny hand-checkable graph
    tiny = [[(1, 4), (2, 1)], [(0, 4), (3, 1)], [(0, 1), (3, 5)], [(1, 1), (2, 5)]]
    for name, f in ALGOS.items():
        p, _ = f(tiny, 0, 3)
        print(f"Tiny graph 0->3 {name:6s}: path={p} cost={path_cost(tiny, p)}")


# --------------------------------------------------------------- experiments
def experiments():
    sizes = [1_000, 10_000, 100_000, 1_000_000]
    results = []
    for idx, n in enumerate(sizes):
        t0 = time.perf_counter()
        adj = make_hospital_graph(n, 1000 + idx)
        pre = time.perf_counter() - t0
        E = sum(len(a) for a in adj) // 2
        print(f"\n--- n={n:,}  edges={E:,}  adjacency-list build={pre:.2f}s", flush=True)
        rng = random.Random(2026)
        pairs = []
        while len(pairs) < 5:
            s, g = rng.randrange(n), rng.randrange(n)
            if s != g:
                pairs.append((s, g))
        per_alg = {a: [] for a in ALGOS}
        for (s, g) in pairs:
            opt = None
            for name, f in ALGOS.items():
                t = time.perf_counter()
                p, st = f(adj, s, g)
                el = time.perf_counter() - t
                if p == "DNF":
                    per_alg[name].append(dict(dnf=True, gen=st.generated, exp=st.expanded, time=el))
                    continue
                c = path_cost(adj, p)
                per_alg[name].append(dict(dnf=False, gen=st.generated, exp=st.expanded,
                                          front=st.max_frontier, depth=len(p) - 1, cost=c, time=el))
            opt = per_alg["UCS"][-1]["cost"]
            for name in ALGOS:
                r = per_alg[name][-1]
                if not r["dnf"]:
                    r["optimal"] = (r["cost"] == opt)
            print("  pair", (s, g), {k: (("DNF" if v[-1]["dnf"] else
                  f"gen={v[-1]['gen']} depth={v[-1]['depth']} cost={v[-1]['cost']} t={v[-1]['time']:.3f}s"))
                  for k, v in per_alg.items()}, flush=True)
        results.append(dict(n=n, edges=E, pre=pre, pairs=pairs, algs=per_alg))
    json.dump(results, open("results.json", "w"), indent=1)
    return results


if __name__ == "__main__":
    run_tests()
    experiments()
