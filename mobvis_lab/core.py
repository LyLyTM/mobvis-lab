"""Exact small-scale mobile mutual-visibility.

Reference: Ndjatchi, Ibarra-Perez, Seka, Correa-Aguado, Carrera-Escobedo,
"Mobile mutual-visibility of disjointness graphs of segments differs from
the static visibility variants", arXiv:2612.29284 (submitted 17 Dec 2026).

A set U of vertices of a connected graph G is a mutual-visibility (MV) set
if every two vertices of U are joined by a shortest path whose internal
vertices avoid U.  Robots on an MV set move one at a time along edges to
unoccupied vertices, keeping the occupied set MV after every move; U is
mobile if some move sequence occupies every vertex at some moment.
mu(G) is the largest MV set size, Mob_mu(G) the largest mobile one.

For the disjointness graph D(P) of the segments spanned by n points P in
general position (vertices = segments, adjacent iff disjoint), the paper
shows binom(n,2)-5 <= Mob_mu(D(P)) <= binom(n,2)-4 for n large, equality
at the lower end for convex position (n>=12), and at the upper end for
double chains C_{p,q} iff min(p,q)>=4 and max(p,q)>=8 -- so the mobile
number can be one less than all four static variants on infinitely many
double chains.

Everything here is exact and standard-library only.  Configurations are
described by their set of *holes* H (unoccupied vertices); H is
*admissible* iff the complement is an MV set.  Admissibility is decided
by a hitting-set formulation: for a non-adjacent pair (a,b) at distance 2,
some hole must lie in {a,b} u (N(a) cap N(b)); for distance >=3 pairs we
precompute the internal vertex sets of all shortest a-b paths and require
a hole at an endpoint or a whole internal set among the holes.  All
admissible hole sets of a given size are enumerated by bounded branching
on a violated constraint (never by scanning all combinations), and the
reconfiguration classes under legal moves are computed exactly.  By
Lemma 6.1 of the paper, a class is mobile iff no vertex is a hole in
every state of the class.
"""
import itertools
import random
from collections import deque


# ---------------------------------------------------------------- geometry
def orient(p, q, r):
    """Twice the signed area of triangle pqr (exact for integer points)."""
    return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])


def _sgn(x):
    return (x > 0) - (x < 0)


def segments_intersect(a, b, c, d):
    """Closed segments ab and cd meet (shared endpoint or proper crossing).

    Assumes no three of the underlying points are collinear.
    """
    if len({a, b} & {c, d}):
        return True
    return (_sgn(orient(a, b, c)) * _sgn(orient(a, b, d)) < 0
            and _sgn(orient(c, d, a)) * _sgn(orient(c, d, b)) < 0)


def segments_cross(a, b, c, d):
    """Segments ab and cd cross in their interiors."""
    if len({a, b} & {c, d}):
        return False
    return segments_intersect(a, b, c, d)


def general_position(points):
    return all(orient(points[i], points[j], points[k]) != 0
               for i, j, k in itertools.combinations(range(len(points)), 3))


def convex_points(n):
    """n points in convex position: (i, i^2), hull order = index order."""
    return [(i, i * i) for i in range(n)]


def _double_chain_candidate(p, q, height, ca, cb):
    pts = []
    if p == 1:
        pts.append(((q - 1) // 2 if q > 1 else 0, height))
    else:
        for i in range(p):
            x = i * (q - 1) if q > 1 else i
            pts.append((x, height + ca * (2 * i - (p - 1)) ** 2))
    if q == 1:
        pts.append(((p - 1) // 2 if p > 1 else 0, 0))
    else:
        for j in range(q):
            x = j * (p - 1) if p > 1 else j
            pts.append((x, -cb * (2 * j - (q - 1)) ** 2))
    return pts


def is_double_chain(points, p, q):
    """Check the defining separation of a double chain C_{p,q}.

    First p points form the cup A, last q the cap B; every B point lies
    below every line spanned by two A points and vice versa.
    """
    A, B = points[:p], points[p:]
    if len(A) != p or len(B) != q or not general_position(points):
        return False
    for a1, a2 in itertools.combinations(A, 2):
        for b in B:
            if a2[0] > a1[0] and orient(a1, a2, b) >= 0:
                return False
            if a2[0] < a1[0] and orient(a1, a2, b) <= 0:
                return False
    for b1, b2 in itertools.combinations(B, 2):
        for a in A:
            if b2[0] > b1[0] and orient(b1, b2, a) <= 0:
                return False
            if b2[0] < b1[0] and orient(b1, b2, a) >= 0:
                return False
    return True


def double_chain_points(p, q):
    """Integer realization of the double chain C_{p,q} (A cup over B cap).

    Both chains span the same x-range; A is a shallow cup high above a
    shallow cap B.  Parameters are searched deterministically until the
    separation conditions and general position hold exactly.
    """
    for height in range(50, 20000, 50):
        for ca in (1, 2, 3, 5):
            for cb in (1, 2, 3, 5):
                pts = _double_chain_candidate(p, q, height, ca, cb)
                if len(set(pts)) == p + q and is_double_chain(pts, p, q):
                    return pts
    raise ValueError(f"no realization found for C_{{{p},{q}}}")


# The 11-point set of Proposition 5.9 of the paper: Mob_mu = binom(11,2)-4
# although it is not a double chain (its hull is a triangle).
P11_POINTS = [(5, 57), (-4, 9), (64, -27), (-2, 12), (-45, -19), (-28, -17),
              (-8, -3), (0, -15), (-56, -24), (29, -13), (43, -19)]
P11_HOLE_SETS = [((0, 2), (1, 3), (4, 8), (9, 10)),
                 ((0, 2), (1, 3), (5, 6), (9, 10)),
                 ((0, 6), (4, 8), (5, 7), (9, 10)),
                 ((1, 3), (2, 5), (6, 7), (9, 10)),
                 ((1, 3), (2, 7), (4, 8), (5, 6)),
                 ((1, 3), (4, 8), (5, 6), (9, 10)),
                 ((1, 3), (4, 8), (5, 7), (9, 10)),
                 ((1, 3), (4, 8), (6, 7), (9, 10))]


def random_points(n, seed, grid=60):
    """Random integer points in general position (rejection sampling)."""
    rng = random.Random(seed)
    while True:
        pts = []
        seen = set()
        while len(pts) < n:
            pt = (rng.randrange(grid), rng.randrange(grid))
            if pt not in seen:
                seen.add(pt)
                pts.append(pt)
        if general_position(pts):
            return pts


def hull_size(points):
    """Number of points on the convex hull (monotone chain, exact)."""
    pts = sorted(set(points))
    if len(pts) <= 1:
        return len(pts)

    def half(seq):
        out = []
        for pt in seq:
            while len(out) >= 2 and orient(out[-2], out[-1], pt) <= 0:
                out.pop()
            out.append(pt)
        return out

    return len(half(pts)) + len(half(pts[::-1])) - 2


def in_convex_position(points, idxs):
    """True iff the points at idxs are in convex position (none inside
    the convex hull of the others).  Exact orientation test."""
    idxs = list(idxs)
    if len(idxs) <= 2:
        return True
    for i in idxs:
        others = [j for j in idxs if j != i]
        signs = set()
        for a, b in itertools.combinations(others, 2):
            signs.add(_sgn(orient(points[a], points[b], points[i])))
        # i inside/on hull of others iff it sees them in all directions,
        # i.e. it is not strictly separable: signs contain both + and -
        # for every choice is not the criterion; use hull size instead.
        _ = signs
    sub = [points[i] for i in idxs]
    return hull_size(sub) == len(idxs)


# ------------------------------------------------------------- graph oracle
def _bits(mask):
    while mask:
        lsb = mask & -mask
        yield lsb.bit_length() - 1
        mask ^= lsb


class VisibilityGraph:
    """Exact mu / Mob_mu oracle for a connected graph given by adjacency
    bitmasks.  States are hole masks; see module docstring."""

    def __init__(self, adj):
        self.adj = list(adj)
        self.N = len(adj)
        self.neighbours = [list(_bits(a)) for a in self.adj]
        self.dist = [self._bfs(s) for s in range(self.N)]
        if any(d < 0 for row in self.dist for d in row):
            raise ValueError("graph is not connected")
        self.diameter = max(max(row) for row in self.dist)
        # Distance-2 constraints: hole set must hit {a,b} u (N(a) cap N(b)).
        cons = []
        self.hard = []          # (a, b, [internal masks of shortest paths])
        for a, b in itertools.combinations(range(self.N), 2):
            if self.adj[a] >> b & 1:
                continue
            d = self.dist[a][b]
            if d == 2:
                cons.append((1 << a) | (1 << b) | (self.adj[a] & self.adj[b]))
            else:
                opts = set()
                self._shortest_internals(a, b, d, [a], opts)
                self.hard.append((a, b, sorted(opts)))
        cons = sorted(set(cons), key=lambda s: bin(s).count("1"))
        self.constraints = cons
        self.cover = [0] * self.N
        for idx, s in enumerate(cons):
            for f in _bits(s):
                self.cover[f] |= 1 << idx
        self.all_cover = (1 << len(cons)) - 1
        self.hard.sort(key=lambda t: len(t[2]))

    def _bfs(self, s):
        dist = [-1] * self.N
        dist[s] = 0
        dq = deque([s])
        while dq:
            u = dq.popleft()
            for v in self.neighbours[u]:
                if dist[v] < 0:
                    dist[v] = dist[u] + 1
                    dq.append(v)
        return dist

    def _shortest_internals(self, a, b, d, path, opts):
        u = path[-1]
        if len(path) - 1 == d:
            if u == b:
                mask = 0
                for x in path[1:-1]:
                    mask |= 1 << x
                opts.add(mask)
            return
        for v in self.neighbours[u]:
            if self.dist[v][b] == d - len(path) and v not in path:
                path.append(v)
                self._shortest_internals(a, b, d, path, opts)
                path.pop()

    # -- admissibility -------------------------------------------------
    def admissible(self, holes):
        cov = 0
        for f in _bits(holes):
            cov |= self.cover[f]
        if cov != self.all_cover:
            return False
        for a, b, opts in self.hard:
            if (holes >> a & 1) or (holes >> b & 1):
                continue
            if not any(o & ~holes == 0 for o in opts):
                return False
        return True

    def admissible_bruteforce(self, holes):
        """Directly from the definition; used to cross-check admissible()."""
        occupied = [i for i in range(self.N) if not holes >> i & 1]
        for a, b in itertools.combinations(occupied, 2):
            if self.adj[a] >> b & 1:
                continue
            d = self.dist[a][b]
            seen = {a}
            frontier = [a]
            found = False
            for step in range(1, d + 1):
                nxt = []
                for u in frontier:
                    for v in self.neighbours[u]:
                        if v == b and step == d:
                            found = True
                        elif (holes >> v & 1) and v not in seen:
                            seen.add(v)
                            nxt.append(v)
                frontier = nxt
                if found:
                    break
            if not found:
                return False
        return True

    def enumerate_admissible(self, h):
        """All admissible hole sets of size exactly h, by bounded branching
        on a violated constraint.  Returns (sorted masks, node count)."""
        results = set()
        visited = set()
        nodes = 0
        cons, cover, all_cover = self.constraints, self.cover, self.all_cover

        def rec(holes, size, cov):
            nonlocal nodes
            nodes += 1
            if holes in visited or size > h:
                return
            visited.add(holes)
            unc = all_cover & ~cov
            if unc == 0:
                for a, b, opts in self.hard:
                    if (holes >> a & 1) or (holes >> b & 1):
                        continue
                    if not any(o & ~holes == 0 for o in opts):
                        if size == h:
                            return
                        # Branch: hole at a, at b, or a whole internal set.
                        rec(holes | (1 << a), size + 1, cov | cover[a])
                        rec(holes | (1 << b), size + 1, cov | cover[b])
                        for o in opts:
                            add = o & ~holes
                            sz = size + bin(add).count("1")
                            if sz <= h:
                                c = cov
                                for f in _bits(add):
                                    c |= cover[f]
                                rec(holes | o, sz, c)
                        return
                if size == h:
                    results.add(holes)
                elif size < h:      # pad: supersets of admissible are admissible
                    rest = [i for i in range(self.N) if not holes >> i & 1]
                    for extra in itertools.combinations(rest, h - size):
                        mask = holes
                        for i in extra:
                            mask |= 1 << i
                        results.add(mask)
                return
            if size == h:
                return
            # Lower bound: greedy packing of pairwise disjoint violated
            # constraints, each needs a distinct further hole.
            used = 0
            lb = 0
            u = unc
            while u:
                lsb = u & -u
                idx = lsb.bit_length() - 1
                u ^= lsb
                if cons[idx] & used == 0:
                    lb += 1
                    used |= cons[idx]
                    if size + lb > h:
                        return
            # Branch on the smallest violated constraint.
            first = (unc & -unc).bit_length() - 1
            for f in _bits(cons[first]):
                rec(holes | (1 << f), size + 1, cov | cover[f])

        rec(0, 0, 0)
        return sorted(results), nodes

    # -- moves and classes ----------------------------------------------
    def legal_moves(self, holes):
        """All hole masks reachable by one legal move from this state."""
        out = []
        for f in _bits(holes):
            for g in self.neighbours[f]:
                if not holes >> g & 1:
                    nxt = holes ^ (1 << f) ^ (1 << g)
                    if self.admissible(nxt):
                        out.append(nxt)
        return out

    def class_of(self, holes):
        """The reconfiguration class of a state, by BFS on legal moves."""
        seen = {holes}
        stack = [holes]
        while stack:
            cur = stack.pop()
            for nxt in self.legal_moves(cur):
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return seen

    def classes(self, states):
        """Split a list of states into reconfiguration classes.
        Returns list of (states, common-hole mask)."""
        state_set = set(states)
        seen = set()
        out = []
        for s in states:
            if s in seen:
                continue
            comp = []
            stack = [s]
            seen.add(s)
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for f in _bits(cur):
                    for g in self.neighbours[f]:
                        if not cur >> g & 1:
                            nxt = cur ^ (1 << f) ^ (1 << g)
                            if nxt in state_set and nxt not in seen:
                                seen.add(nxt)
                                stack.append(nxt)
            common = comp[0]
            for cur in comp[1:]:
                common &= cur
            out.append((comp, common))
        return out

    def is_mobile_class(self, comp_and_common):
        return comp_and_common[1] == 0

    def return_lemma_witness(self, holes):
        """Lemma 2.6 certificate: for every hole f, an occupied neighbour
        g of f whose move to f keeps admissibility.  Dict f->g or None."""
        witness = {}
        for f in _bits(holes):
            found = None
            for g in self.neighbours[f]:
                if not holes >> g & 1 and self.admissible(
                        holes ^ (1 << f) ^ (1 << g)):
                    found = g
                    break
            if found is None:
                return None
            witness[f] = found
        return witness

    def mu_mob(self, max_h=None):
        """Exact (mu, Mob_mu, per-h statistics) by increasing hole count."""
        if max_h is None:
            max_h = self.N - 1
        mu = mob = None
        stats = []
        for h in range(0, max_h + 1):
            states, nodes = self.enumerate_admissible(h)
            entry = {"h": h, "admissible": len(states), "nodes": nodes,
                     "classes": 0, "mobile_classes": 0,
                     "largest_class": 0, "frozen": 0}
            if states:
                if mu is None:
                    mu = self.N - h
                comps = self.classes(states)
                entry["classes"] = len(comps)
                entry["mobile_classes"] = sum(1 for c in comps if c[1] == 0)
                entry["largest_class"] = max(len(c[0]) for c in comps)
                entry["frozen"] = sum(1 for c in comps if len(c[0]) == 1)
                if mob is None and entry["mobile_classes"]:
                    mob = self.N - h
            stats.append(entry)
            if mu is not None and mob is not None:
                break
        return mu, mob, stats


class DisjointnessGraph(VisibilityGraph):
    """D(P): vertices are segments of P, adjacent iff disjoint."""

    def __init__(self, points):
        if not general_position(points):
            raise ValueError("points not in general position")
        self.points = list(points)
        self.n = len(points)
        self.segments = list(itertools.combinations(range(self.n), 2))
        self.index = {seg: i for i, seg in enumerate(self.segments)}
        adj = [0] * len(self.segments)
        for i, (a, b) in enumerate(self.segments):
            for j, (c, d) in enumerate(self.segments):
                if i != j and not segments_intersect(
                        points[a], points[b], points[c], points[d]):
                    adj[i] |= 1 << j
        super().__init__(adj)

    def seg_index(self, a, b):
        return self.index[(min(a, b), max(a, b))]

    def mask_of(self, segs):
        mask = 0
        for a, b in segs:
            mask |= 1 << self.seg_index(a, b)
        return mask

    def clean_segments(self):
        """Segments crossed by no other segment."""
        out = []
        for i, (a, b) in enumerate(self.segments):
            if not any(segments_cross(self.points[a], self.points[b],
                                      self.points[c], self.points[d])
                       for c, d in self.segments):
                out.append(i)
        return out

    def transversals(self, holes):
        """All transversals of a hole set: one endpoint from each hole."""
        segs = [self.segments[i] for i in _bits(holes)]
        return [tuple(choice) for choice in
                itertools.product(*segs)] if segs else [()]

    def has_convex_transversal(self, holes):
        return any(in_convex_position(self.points, t)
                   for t in self.transversals(holes))


# ------------------------------------------------------------ graph families
def graph_from_edges(n, edges):
    adj = [0] * n
    for a, b in edges:
        adj[a] |= 1 << b
        adj[b] |= 1 << a
    return VisibilityGraph(adj)


def star(k):
    return graph_from_edges(k + 1, [(0, i) for i in range(1, k + 1)])


def path(n):
    return graph_from_edges(n, [(i, i + 1) for i in range(n - 1)])


def cycle(n):
    return graph_from_edges(n, [(i, (i + 1) % n) for i in range(n)])


def complete(n):
    return graph_from_edges(n, list(itertools.combinations(range(n), 2)))


def petersen():
    edges = [(i, (i + 1) % 5) for i in range(5)]
    edges += [(i, i + 5) for i in range(5)]
    edges += [(5 + i, 5 + (i + 2) % 5) for i in range(5)]
    return graph_from_edges(10, edges)


def random_tree(n, seed):
    rng = random.Random(seed)
    return graph_from_edges(
        n, [(rng.randrange(i), i) for i in range(1, n)])


# --------------------------------------------------------------- certificates
def convex_mobile_certificate(n):
    """Theorem 1.2 strategy for n>=12: five alternate hull sides are the
    holes, the robot on a sixth side visits each hole and returns.
    Returns (graph, hole mask, return-lemma witness)."""
    g = DisjointnessGraph(convex_points(n))
    holes = g.mask_of([(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)])
    return g, holes, g.return_lemma_witness(holes)


def double_chain_upper_certificate(p, q):
    """Theorem 1.3 sufficiency (min>=4, max>=8): holes a1a2, b1b2, b3b4,
    b5b6 (1-based in the paper), visited from a3a4 and b7b8."""
    g = DisjointnessGraph(double_chain_points(p, q))
    holes = g.mask_of([(0, 1), (p, p + 1), (p + 2, p + 3), (p + 4, p + 5)])
    return g, holes, g.return_lemma_witness(holes)


def double_chain_mobile5_certificate(p, q):
    """Lemma 5.5 strategy for n=p+q>=12: five alternate edges of the clean
    Hamiltonian cycle are holes, a sixth edge's robot visits them."""
    g = DisjointnessGraph(double_chain_points(p, q))
    cyc = [(i, i + 1) for i in range(p - 1)]
    cyc.append((p - 1, p + q - 1))
    cyc += [(p + j, p + j - 1) for j in range(q - 1, 0, -1)]
    cyc.append((p, 0))
    holes = g.mask_of([cyc[0], cyc[2], cyc[4], cyc[6], cyc[8]])
    return g, holes, g.return_lemma_witness(holes), cyc
