import os
import sys
from functools import lru_cache

sys.setrecursionlimit(10000)


def popcount(x):
    return x.bit_count()


def max_clique_size(adj, n):
    """Tomita-style branch and bound with greedy coloring on bitmasks."""
    best = [0]
    order = sorted(range(n), key=lambda v: -popcount(adj[v]))
    # relabel by degree for a tighter coloring
    pos = [0] * n
    for i, v in enumerate(order):
        pos[v] = i
    radj = [0] * n
    for i, v in enumerate(order):
        m = adj[v]
        rm = 0
        while m:
            lsb = m & -m
            rm |= 1 << pos[lsb.bit_length() - 1]
            m ^= lsb
        radj[i] = rm

    def color_sort(p):
        verts = []
        colors = []
        color = 0
        rest = p
        while rest:
            color += 1
            avail = rest
            while avail:
                lsb = avail & -avail
                v = lsb.bit_length() - 1
                verts.append(v)
                colors.append(color)
                rest ^= lsb
                avail ^= lsb
                avail &= ~radj[v]
        return verts, colors

    def expand(size, p):
        verts, colors = color_sort(p)
        for i in range(len(verts) - 1, -1, -1):
            if size + colors[i] <= best[0]:
                return
            v = verts[i]
            new_p = p & radj[v]
            if new_p:
                expand(size + 1, new_p)
            elif size + 1 > best[0]:
                best[0] = size + 1
            p ^= 1 << v

    expand(0, (1 << n) - 1)
    return best[0]


def min_cover_sparse(adj, n):
    """Branch on a max-degree vertex: take it, or take all its neighbours."""
    full = (1 << n) - 1
    # drop isolated vertices up front
    alive = 0
    for v in range(n):
        if adj[v]:
            alive |= 1 << v

    @lru_cache(maxsize=None)
    def solve(mask):
        # kernel: strip isolated, fold leaves (take the neighbour)
        extra = 0
        while True:
            changed = False
            m = mask
            while m:
                lsb = m & -m
                v = lsb.bit_length() - 1
                m ^= lsb
                nbrs = adj[v] & mask
                if not nbrs:
                    mask ^= lsb
                    changed = True
                elif nbrs & (nbrs - 1) == 0:
                    # leaf: its neighbour is in some minimum cover
                    u = nbrs.bit_length() - 1
                    extra += 1
                    mask &= ~(1 << u)
                    mask &= ~lsb
                    changed = True
                    break
            if not changed:
                break
        if not mask:
            return extra
        # split into components
        comp = 0
        seed = mask & -mask
        frontier = seed
        seen = seed
        while frontier:
            lsb = frontier & -frontier
            v = lsb.bit_length() - 1
            frontier ^= lsb
            new = adj[v] & mask & ~seen
            seen |= new
            frontier |= new
        comp = seen
        if comp != mask:
            return extra + solve(comp) + solve(mask & ~comp)
        # matching lower bound + greedy upper bound for pruning order
        # pick max-degree vertex
        best_v = -1
        best_d = -1
        m = mask
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            m ^= lsb
            d = popcount(adj[v] & mask)
            if d > best_d:
                best_d = d
                best_v = v
        v = best_v
        nbrs = adj[v] & mask
        take_v = 1 + solve(mask & ~(1 << v))
        # excluding v forces every neighbour in; only worth it if cheaper
        if best_d < take_v:
            take_nbrs = best_d + solve(mask & ~(1 << v) & ~nbrs)
            if take_nbrs < take_v:
                take_v = take_nbrs
        return extra + take_v

    return solve(alive & full)


def min_vertex_cover(n, edges):
    if n == 0 or not edges:
        return 0
    adj = [0] * n
    for u, v in edges:
        if u == v:
            continue
        adj[u] |= 1 << v
        adj[v] |= 1 << u
    m = sum(popcount(a) for a in adj) // 2
    if m == 0:
        return 0
    density = (2.0 * m) / (n * (n - 1)) if n > 1 else 0.0
    if density > 0.45:
        # dense: minimum cover = n - maximum independent set,
        # and an independent set is a clique in the complement
        full = (1 << n) - 1
        comp = [full & ~adj[v] & ~(1 << v) for v in range(n)]
        return n - max_clique_size(comp, n)
    return min_cover_sparse(adj, n)


def solve_text(text):
    data = list(map(int, text.split()))
    if not data:
        return ""
    t = data[0]
    idx = 1
    out = []
    for _ in range(t):
        if idx + 1 >= len(data):
            break
        n, m = data[idx], data[idx + 1]
        idx += 2
        edges = []
        for _ in range(m):
            if idx + 1 >= len(data):
                break
            edges.append((data[idx], data[idx + 1]))
            idx += 2
        out.append(str(min_vertex_cover(n, edges)))
    return "\n".join(out) + ("\n" if out else "")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    files = []
    if os.path.isdir(in_dir):
        files = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if files:
        os.makedirs(out_dir, exist_ok=True)
        for name in files:
            with open(os.path.join(in_dir, name), encoding="utf-8") as fh:
                result = solve_text(fh.read())
            target = os.path.join(out_dir, name[:-3] + ".out")
            with open(target, "w", encoding="utf-8") as fh:
                fh.write(result)
    else:
        sys.stdout.write(solve_text(sys.stdin.read()))


if __name__ == "__main__":
    main()
