"""Benchmark tables for mobvis-lab (exact enumeration, stdlib only).

Reference: arXiv:2612.29284.  Run: python3 benchmarks/bench_mobvis.py
"""
import itertools
import random
import sys
import time
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mobvis_lab.core import (  # noqa: E402
    DisjointnessGraph, P11_HOLE_SETS, P11_POINTS, complete,
    convex_mobile_certificate, convex_points, cycle,
    double_chain_mobile5_certificate, double_chain_points,
    double_chain_upper_certificate, hull_size, path, petersen,
    random_points, random_tree, segments_intersect, star,
)

T0 = time.time()


def table(title):
    print(f"\n== {title}  [{time.time() - T0:.1f}s]")


# 1 ---------------------------------------------------------------- convex
table("1. Convex position: mu / Mob_mu vs Table 1 of the paper")
print("n    N  diam   mu  Mob  N-mu N-Mob  adm@mu  classes@mu frozen@mu adm@Mob")
for n in range(5, 12):
    g = DisjointnessGraph(convex_points(n))
    mu, mob, stats = g.mu_mob()
    at_mu = next(s for s in stats if s["h"] == g.N - mu)
    at_mob = next(s for s in stats if s["h"] == g.N - mob)
    print(f"{n:<4} {g.N:<3} {g.diameter:<5} {mu:<4} {mob:<4} {g.N-mu:<5} "
          f"{g.N-mob:<6} {at_mu['admissible']:<8} {at_mu['classes']:<11} "
          f"{at_mu['frozen']:<10} {at_mob['admissible']}")

# 2 ------------------------------------------------------------ double chain
table("2. Double chains: mu / Mob_mu vs Table 2 of the paper")
print("(p,q)   mu  Mob  d_mu d_Mob   seconds")
for n in range(5, 12):
    for p in range(1, n // 2 + 1):
        q = n - p
        t = time.time()
        g = DisjointnessGraph(double_chain_points(p, q))
        mu, mob, _ = g.mu_mob()
        print(f"({p},{q})   {mu:<4} {mob:<4} {g.N-mu:<5} {g.N-mob:<7} "
              f"{time.time()-t:.2f}")

# 3 ------------------------------------------------------- n=12 threshold
table("3. Double chains n=12: Mob = N-4 iff min>=4 and max>=8 (Thm 1.3)")
print("(p,q)   adm4 classes4 mobile4 common-hole sizes      cert5 return-lemma")
for p, q in [(1, 11), (2, 10), (3, 9), (4, 8), (5, 7), (6, 6)]:
    g = DisjointnessGraph(double_chain_points(p, q))
    adm4, _ = g.enumerate_admissible(4)
    comps = g.classes(adm4)
    common = Counter(bin(c[1]).count("1") for c in comps)
    _, _, wit5, _ = double_chain_mobile5_certificate(p, q)
    print(f"({p},{q})   {len(adm4):<5} {len(comps):<9} "
          f"{sum(1 for c in comps if c[1] == 0):<8} {dict(sorted(common.items()))!s:<24} "
          f"{wit5 is not None}")

# 4 ------------------------------------------------------------- convex >=12
table("4. Convex n>=12: Mob = N-5 (Thm 1.2), certificate + no adm 4-set")
for n in (12, 13, 14, 16, 20, 30):
    g, holes, wit = convex_mobile_certificate(n)
    extra = ""
    if n <= 13:
        extra = f"adm4={len(g.enumerate_admissible(4)[0])}"
    print(f"n={n:<3} N={g.N:<4} diam={g.diameter} cert admissible="
          f"{g.admissible(holes)} return-lemma={wit is not None} {extra}")

# 5 ------------------------------------------------------------------- P11
table("5. P11 (Prop 5.9): Mob = 51 = N-4 without being a double chain")
g = DisjointnessGraph(P11_POINTS)
masks = [g.mask_of(s) for s in P11_HOLE_SETS]
adm4, nodes = g.enumerate_admissible(4)
comps = g.classes(adm4)
mobile = [c for c in comps if c[1] == 0]
print(f"hull={hull_size(P11_POINTS)} witness sets admissible="
      f"{all(g.admissible(m) for m in masks)} adm3="
      f"{len(g.enumerate_admissible(3)[0])} adm4={len(adm4)} "
      f"classes4={len(comps)} mobile classes={len(mobile)} "
      f"mobile class size={len(mobile[0][0])}")
print(f"return-lemma states among adm4: "
      f"{sum(1 for m in adm4 if g.return_lemma_witness(m))}/{len(adm4)}; "
      f"max holes fillable in one move: "
      f"{max(sum(1 for f in range(g.N) if m >> f & 1 and any(not m >> x & 1 and g.adj[x] >> f & 1 and g.admissible(m ^ (1 << f) ^ (1 << x)) for x in range(g.N))) for m in adm4)}/4")

# 6 ------------------------------------------------------- admissible-4 shape
table("6. Admissible 4-sets in double chains (Lemma 5.3 structure)")
print("(p,q)   adm4  A/B splits        pairwise-disj convex-transversal clean-hole dist")
for p, q in [(2, 7), (3, 6), (3, 9), (4, 8), (5, 7), (6, 6), (2, 10)]:
    g = DisjointnessGraph(double_chain_points(p, q))
    adm4, _ = g.enumerate_admissible(4)
    clean = set(g.clean_segments())
    splits, pairdisj, convex_tr = Counter(), 0, 0
    clean_dist = Counter()
    for m in adm4:
        segs = [g.segments[i] for i in range(g.N) if m >> i & 1]
        splits[(sum(1 for a, b in segs if b < p),
                sum(1 for a, b in segs if a >= p))] += 1
        if all(not segments_intersect(g.points[a], g.points[b],
                                      g.points[c], g.points[d])
               for (a, b), (c, d) in itertools.combinations(segs, 2)):
            pairdisj += 1
        convex_tr += g.has_convex_transversal(m)
        clean_dist[sum(1 for i in range(g.N) if m >> i & 1 and i in clean)] += 1
    print(f"({p},{q})   {len(adm4):<5} {dict(splits)!s:<18} {pairdisj:<14} "
          f"{convex_tr:<18} {dict(sorted(clean_dist.items()))}")

# 7 ------------------------------------------------------------- Lemma 5.10
table("7. Lemma 5.10: clean vertex-disjoint 4-sets, admissible iff "
      "no convex transversal")
for name, pts in [("convex9", convex_points(9)),
                  ("dc3,6", double_chain_points(3, 6)),
                  ("dc4,8", double_chain_points(4, 8)),
                  ("P11", P11_POINTS), ("rand10", random_points(10, 7))]:
    g = DisjointnessGraph(pts)
    tot = adm = agree = 0
    for comb_ in itertools.combinations(g.clean_segments(), 4):
        if len({x for i in comb_ for x in g.segments[i]}) < 8:
            continue
        tot += 1
        mask = sum(1 << i for i in comb_)
        a = g.admissible(mask)
        adm += a
        agree += a == (not g.has_convex_transversal(mask))
    print(f"{name:<8} clean={len(g.clean_segments()):<3} vd clean 4-sets={tot:<4} "
          f"admissible={adm:<4} agreement={agree}/{tot}")

# 8 ------------------------------------------------- return lemma vs mobile
table("8. Return lemma (one-step fill) vs truly mobile states, by hole count")
print("graph    h  adm   classes mobile-states return-lemma-states frozen")
for name, pts in [("convex8", convex_points(8)), ("convex9", convex_points(9)),
                  ("convex10", convex_points(10)),
                  ("dc4,4", double_chain_points(4, 4)),
                  ("dc3,6", double_chain_points(3, 6)),
                  ("dc4,8", double_chain_points(4, 8)), ("P11", P11_POINTS)]:
    g = DisjointnessGraph(pts)
    for h in range(4, 10):
        states, _ = g.enumerate_admissible(h)
        if not states:
            continue
        comps = g.classes(states)
        mobile_states = sum(len(c[0]) for c in comps if c[1] == 0)
        ret = sum(1 for s in states if g.return_lemma_witness(s))
        print(f"{name:<9} {h:<3} {len(states):<6} {len(comps):<8} "
              f"{mobile_states:<14} {ret:<20} "
              f"{sum(1 for c in comps if len(c[0]) == 1)}")
        if mobile_states:
            break

# 9 ------------------------------------------------------ class anatomy
table("9. Reconfiguration classes at the mobility threshold")
print("graph    h=N-Mob adm   classes mobile largest-class common>0 classes")
for name, pts in [("convex7", convex_points(7)), ("convex10", convex_points(10)),
                  ("dc4,4", double_chain_points(4, 4)),
                  ("dc3,6", double_chain_points(3, 6)),
                  ("dc5,5", double_chain_points(5, 5))]:
    g = DisjointnessGraph(pts)
    mu, mob, stats = g.mu_mob()
    h = g.N - mob
    states, _ = g.enumerate_admissible(h)
    comps = g.classes(states)
    print(f"{name:<9} {h:<8} {len(states):<6} {len(comps):<8} "
          f"{sum(1 for c in comps if c[1] == 0):<7} "
          f"{max(len(c[0]) for c in comps):<14} "
          f"{sum(1 for c in comps if c[1] != 0)}")

# 10 ------------------------------------------------------- random point sets
table("10. Random point sets, exact mu/Mob (deficit <= 9 always)")
for n, seeds in [(7, range(30)), (8, range(20)), (9, range(10))]:
    rows = []
    for s in seeds:
        pts = random_points(n, 1000 + s)
        g = DisjointnessGraph(pts)
        mu, mob, _ = g.mu_mob()
        rows.append((hull_size(pts), g.N - mu, g.N - mob, mu - mob))
    by_hull = defaultdict(list)
    for hull, dmu, dmob, cost in rows:
        by_hull[hull].append(dmob)
    print(f"n={n} hull={dict(sorted(Counter(r[0] for r in rows).items()))} "
          f"d_mu={dict(sorted(Counter(r[1] for r in rows).items()))} "
          f"d_Mob={dict(sorted(Counter(r[2] for r in rows).items()))} "
          f"mu-Mob={dict(sorted(Counter(r[3] for r in rows).items()))}")
    print(f"     mean d_Mob by hull size: "
          f"{ {k: round(sum(v)/len(v), 2) for k, v in sorted(by_hull.items())} }")

# 11 ---------------------------------------------------------- general graphs
table("11. General graphs: star gap, trees, cycle, complete, Petersen")
for name, g in [("star5", star(5)), ("star10", star(10)), ("path10", path(10)),
                ("cycle10", cycle(10)), ("complete8", complete(8)),
                ("petersen", petersen())] + \
               [(f"tree12 seed{s}", random_tree(12, s)) for s in range(3)]:
    mu, mob, _ = g.mu_mob()
    print(f"{name:<14} N={g.N:<3} mu={mu:<3} Mob={mob}")

# 12 --------------------------------------------------------------- Lemma 5.8
table("12. Lemma 5.8: five pairwise disjoint segments, admissible "
      "4-subsets among the five")
for name, pts in [("convex10", convex_points(10)),
                  ("dc4,8", double_chain_points(4, 8)),
                  ("rand12", random_points(12, 3))]:
    g = DisjointnessGraph(pts)
    cnt, dist = [0], Counter()

    def rec(start, chosen, used):
        if len(chosen) == 5:
            cnt[0] += 1
            dist[sum(1 for sub in itertools.combinations(chosen, 4)
                     if g.admissible(sum(1 << i for i in sub)))] += 1
            return
        for i in range(start, g.N):
            a, b = g.segments[i]
            if a in used or b in used:
                continue
            if any(segments_intersect(g.points[a], g.points[b],
                                      g.points[c], g.points[d])
                   for c, d in (g.segments[j] for j in chosen)):
                continue
            rec(i + 1, chosen + [i], used | {a, b})

    rec(0, [], set())
    print(f"{name:<9} 5-disjoint sets={cnt[0]:<6} admissible-4-subset count "
          f"dist={dict(sorted(dist.items()))} (never 5)")

# 13 --------------------------------------------------------------- Lemma 7.1
table("13. Lemma 7.1: ten segments meeting condition (Mob >= N-9)")
for name, pts, esegs in [
        ("convex10 sides", convex_points(10),
         [(i, (i + 1) % 10) for i in range(10)]),
        ("convex14 first-10 sides", convex_points(14),
         [(i, i + 1) for i in range(9)] + [(0, 9)])]:
    g = DisjointnessGraph(pts)
    E = [g.seg_index(a, b) for a, b in esegs]
    meetmax = max(sum(1 for e in E if e != s and not g.adj[s] >> e & 1)
                  for s in range(g.N))
    adm = sum(1 for e in E
              if g.admissible(sum(1 << x for x in E if x != e)))
    print(f"{name:<26} N={g.N} max meets={meetmax} E\\{{e}} admissible {adm}/10")
for seed in range(5):
    pts = random_points(12, 50 + seed)
    g = DisjointnessGraph(pts)
    clean = g.clean_segments()
    rng = random.Random(seed)
    best = None
    if len(clean) >= 10:
        for _ in range(20000):
            E = rng.sample(clean, 10)
            meetmax = max(sum(1 for e in E if e != s and not g.adj[s] >> e & 1)
                          for s in range(g.N))
            best = meetmax if best is None else min(best, meetmax)
    print(f"rand12 seed{seed} hull={hull_size(pts)} clean={len(clean)} "
          f"best max-meets over 20000 clean 10-subsets: {best}")

# 14 ---------------------------------------------------- degree / clean / diam
table("14. D(P) anatomy: diameter, degree, clean segments")
for name, pts in [("convex8", convex_points(8)), ("convex10", convex_points(10)),
                  ("convex12", convex_points(12)),
                  ("convex16", convex_points(16)),
                  ("dc4,8", double_chain_points(4, 8)),
                  ("dc6,6", double_chain_points(6, 6)),
                  ("dc2,10", double_chain_points(2, 10)),
                  ("rand12", random_points(12, 3)), ("P11", P11_POINTS)]:
    g = DisjointnessGraph(pts)
    degs = sorted(bin(a).count("1") for a in g.adj)
    print(f"{name:<9} N={g.N:<4} diam={g.diameter} deg min/med/max="
          f"{degs[0]}/{degs[len(degs)//2]}/{degs[-1]} clean={len(g.clean_segments())}")

# 15 ------------------------------------------- branching vs combinations
table("15. Branching enumeration vs scanning all combinations; "
      "one-robot side threshold")
for name, pts, h in [("convex9", convex_points(9), 7),
                     ("convex10", convex_points(10), 6),
                     ("convex11", convex_points(11), 6),
                     ("dc4,8", double_chain_points(4, 8), 4),
                     ("P11", P11_POINTS, 4)]:
    g = DisjointnessGraph(pts)
    t = time.time()
    states, nodes = g.enumerate_admissible(h)
    print(f"{name:<9} h={h} admissible={len(states):<6} branch nodes={nodes:<7} "
          f"C(N,h)={comb(g.N, h):<9} {time.time()-t:.2f}s")
for n in range(8, 15):
    g = DisjointnessGraph(convex_points(n))
    sides = [g.seg_index(i, (i + 1) % n) for i in range(n)]
    best = max(r for r in range(1, n + 1)
               if any(all(g.adj[a] >> b & 1
                          for a, b in itertools.combinations(c, 2))
                      for c in itertools.combinations(sides, r)))
    print(f"convex{n}: max pairwise disjoint hull sides = {best}")

print(f"\ntotal {time.time() - T0:.1f}s")
