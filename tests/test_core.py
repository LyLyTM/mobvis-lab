import itertools
import random
import unittest

from mobvis_lab.core import (
    DisjointnessGraph, P11_HOLE_SETS, P11_POINTS, complete, convex_mobile_certificate,
    convex_points, cycle, double_chain_mobile5_certificate, double_chain_points,
    double_chain_upper_certificate, general_position, hull_size, is_double_chain,
    path, petersen, random_points, random_tree, segments_cross, star,
)


class TestGeometry(unittest.TestCase):
    def test_convex_points_general_position_and_hull(self):
        for n in range(5, 14):
            pts = convex_points(n)
            self.assertTrue(general_position(pts))
            self.assertEqual(hull_size(pts), n)

    def test_double_chain_realization(self):
        for p, q in [(1, 4), (2, 3), (3, 3), (4, 4), (4, 8), (3, 9),
                      (6, 6), (1, 10), (5, 7), (2, 10)]:
            pts = double_chain_points(p, q)
            self.assertTrue(is_double_chain(pts, p, q), (p, q))
            self.assertEqual(hull_size(pts), 4 if min(p, q) >= 2 else 3)

    def test_p11_hull_is_triangle(self):
        self.assertTrue(general_position(P11_POINTS))
        self.assertEqual(hull_size(P11_POINTS), 3)


class TestOracle(unittest.TestCase):
    def test_admissible_matches_bruteforce(self):
        rng = random.Random(42)
        for pts in [convex_points(6), convex_points(7),
                    double_chain_points(3, 4), random_points(7, 5)]:
            g = DisjointnessGraph(pts)
            for _ in range(300):
                h = rng.randrange(0, 12)
                mask = 0
                for i in rng.sample(range(g.N), h):
                    mask |= 1 << i
                self.assertEqual(g.admissible(mask),
                                 g.admissible_bruteforce(mask))

    def test_branch_enumeration_matches_combinations(self):
        for pts, h in [(convex_points(7), 8), (convex_points(7), 9),
                       (double_chain_points(3, 4), 7)]:
            g = DisjointnessGraph(pts)
            branch, _ = g.enumerate_admissible(h)
            brute = [sum(1 << i for i in comb)
                     for comb in itertools.combinations(range(g.N), h)
                     if g.admissible(sum(1 << i for i in comb))]
            self.assertEqual(branch, sorted(brute))

    def test_diameter(self):
        self.assertEqual(DisjointnessGraph(convex_points(5)).diameter, 4)
        for n in (6, 7, 8):
            self.assertEqual(DisjointnessGraph(convex_points(n)).diameter, 3)
        for n in (9, 10, 12):
            self.assertEqual(DisjointnessGraph(convex_points(n)).diameter, 2)

    def test_clean_segments_convex_are_sides(self):
        g = DisjointnessGraph(convex_points(10))
        clean = {g.segments[i] for i in g.clean_segments()}
        sides = {(i, i + 1) for i in range(9)} | {(0, 9)}
        self.assertEqual(clean, sides)


class TestPaperTables(unittest.TestCase):
    def test_table1_convex(self):
        expected = {5: (5, 4), 6: (9, 8), 7: (14, 12), 8: (20, 19),
                    9: (29, 28), 10: (40, 38), 11: (50, 49)}
        for n, (mu, mob) in expected.items():
            g = DisjointnessGraph(convex_points(n))
            self.assertEqual(g.mu_mob()[:2], (mu, mob), n)

    def test_table2_double_chain_selected(self):
        expected = {(1, 4): (5, 4), (2, 3): (4, 4), (3, 3): (9, 8),
                    (3, 4): (15, 13), (4, 4): (22, 20), (2, 6): (24, 21),
                    (3, 6): (32, 30), (4, 5): (30, 29), (5, 5): (40, 39),
                    (3, 7): (41, 40), (1, 10): (50, 50), (4, 7): (51, 50)}
        for (p, q), want in expected.items():
            g = DisjointnessGraph(double_chain_points(p, q))
            self.assertEqual(g.mu_mob()[:2], want, (p, q))

    def test_convex12_exact_and_certificates(self):
        g, holes, witness = convex_mobile_certificate(12)
        self.assertEqual(g.enumerate_admissible(4)[0], [])
        self.assertTrue(g.admissible(holes))
        self.assertIsNotNone(witness)
        for n in (13, 16, 20):
            g, holes, witness = convex_mobile_certificate(n)
            self.assertTrue(g.admissible(holes))
            self.assertIsNotNone(witness)

    def test_double_chain_threshold_n12(self):
        # Mob = N-4 iff min>=4 and max>=8 (Theorem 1.3); otherwise N-5.
        for p, q in [(1, 11), (2, 10), (3, 9), (5, 7), (6, 6)]:
            g = DisjointnessGraph(double_chain_points(p, q))
            adm4, _ = g.enumerate_admissible(4)
            mobile4 = [c for c in g.classes(adm4) if c[1] == 0]
            self.assertEqual(mobile4, [], (p, q))
            _, holes, witness, _ = double_chain_mobile5_certificate(p, q)
            self.assertIsNotNone(witness, (p, q))
        g, holes, witness = double_chain_upper_certificate(4, 8)
        self.assertTrue(g.admissible(holes))
        self.assertIsNotNone(witness)
        adm4, _ = g.enumerate_admissible(4)
        self.assertEqual(len([c for c in g.classes(adm4) if c[1] == 0]), 4)

    def test_p11_witness(self):
        g = DisjointnessGraph(P11_POINTS)
        masks = [g.mask_of(s) for s in P11_HOLE_SETS]
        self.assertTrue(all(g.admissible(m) for m in masks))
        common = masks[0]
        for m in masks[1:]:
            common &= m
        self.assertEqual(common, 0)
        self.assertEqual(g.enumerate_admissible(3)[0], [])
        adm4, _ = g.enumerate_admissible(4)
        mobile = [c for c in g.classes(adm4) if c[1] == 0]
        self.assertEqual(len(mobile), 1)
        self.assertEqual(len(mobile[0][0]), 8)
        # No admissible 4-set satisfies the return lemma (Prop. 5.11 is
        # not necessary): at most 3 of its 4 holes fill in one move.
        self.assertFalse(any(g.return_lemma_witness(m) for m in adm4))


class TestStructure(unittest.TestCase):
    def test_admissible4_double_chain_structure(self):
        # Lemma 5.3: pairwise disjoint, no AB hole, A/B split 1-3,
        # no transversal in convex position.
        for p, q in [(3, 9), (4, 8), (6, 6)]:
            g = DisjointnessGraph(double_chain_points(p, q))
            adm4, _ = g.enumerate_admissible(4)
            self.assertTrue(adm4)
            for mask in adm4:
                segs = [g.segments[i] for i in range(g.N) if mask >> i & 1]
                a_count = sum(1 for a, b in segs if b < p)
                b_count = sum(1 for a, b in segs if a >= p)
                self.assertIn((a_count, b_count), [(1, 3), (3, 1)])
                self.assertFalse(g.has_convex_transversal(mask))
                for (a, b), (c, d) in itertools.combinations(segs, 2):
                    self.assertFalse(segments_cross(
                        g.points[a], g.points[b], g.points[c], g.points[d]))
                    self.assertFalse({a, b} & {c, d})

    def test_lemma510_clean_characterization(self):
        for pts in [double_chain_points(4, 8), P11_POINTS]:
            g = DisjointnessGraph(pts)
            clean = g.clean_segments()
            for comb in itertools.combinations(clean, 4):
                endpoints = [x for i in comb for x in g.segments[i]]
                if len(set(endpoints)) < 8:
                    continue
                mask = sum(1 << i for i in comb)
                self.assertEqual(g.admissible(mask),
                                 not g.has_convex_transversal(mask))

    def test_frozen_minimal_states_convex(self):
        # At h = N-mu every admissible state of C_8/C_9/C_11 is frozen.
        for n, h in [(8, 8), (9, 7), (11, 5)]:
            g = DisjointnessGraph(convex_points(n))
            states, _ = g.enumerate_admissible(h)
            self.assertTrue(states)
            self.assertTrue(all(g.legal_moves(s) == [] for s in states))


class TestGeneralGraphs(unittest.TestCase):
    def test_star_gap(self):
        for k in (3, 5, 10):
            self.assertEqual(star(k).mu_mob()[:2], (k, 2))

    def test_trees_mobile_two(self):
        self.assertEqual(path(10).mu_mob()[:2], (2, 2))
        for seed in range(5):
            self.assertEqual(random_tree(12, seed).mu_mob()[1], 2)

    def test_cycle_complete_petersen(self):
        self.assertEqual(cycle(10).mu_mob()[:2], (3, 3))
        self.assertEqual(complete(8).mu_mob()[:2], (8, 8))
        self.assertEqual(petersen().mu_mob()[:2], (6, 4))


class TestCertificates(unittest.TestCase):
    def test_return_lemma_exactly_mobile_at_threshold(self):
        g = DisjointnessGraph(double_chain_points(4, 8))
        adm4, _ = g.enumerate_admissible(4)
        mobile = {s for comp, common in g.classes(adm4) if common == 0
                  for s in comp}
        returned = {s for s in adm4 if g.return_lemma_witness(s)}
        self.assertEqual(len(mobile), 32)
        self.assertEqual(mobile, returned)

    def test_lemma71_ten_sides(self):
        # E = 10 sides of a convex 10-subset: every segment meets at
        # most 4 elements of E, and each E\\{e} is admissible.
        g = DisjointnessGraph(convex_points(14))
        E = [g.seg_index(i, i + 1) for i in range(9)] + [g.seg_index(0, 9)]
        for s in range(g.N):
            meets = sum(1 for e in E if e != s and not g.adj[s] >> e & 1)
            self.assertLessEqual(meets, 4)
        for e in E:
            holes = sum(1 << x for x in E if x != e)
            self.assertTrue(g.admissible(holes))

    def test_one_robot_side_threshold(self):
        # Pairwise disjoint hull sides: 5 at n=10,11 (no sixth mover),
        # 6 at n=12 -- the sharp threshold of Theorem 1.2 / Remark 4.1.
        for n, want in [(10, 5), (11, 5), (12, 6)]:
            g = DisjointnessGraph(convex_points(n))
            sides = [g.seg_index(i, (i + 1) % n) for i in range(n)]
            best = max(r for r in range(1, n + 1)
                       if any(all(g.adj[a] >> b & 1
                                  for a, b in itertools.combinations(c, 2))
                              for c in itertools.combinations(sides, r)))
            self.assertEqual(best, want)


class TestRandomPointSets(unittest.TestCase):
    def test_deficit_at_most_nine(self):
        for n in (7, 8):
            for seed in range(6):
                g = DisjointnessGraph(random_points(n, 2000 + seed))
                mu, mob, _ = g.mu_mob()
                self.assertLessEqual(g.N - mob, 9)
                self.assertLessEqual(mob, mu)


if __name__ == "__main__":
    unittest.main()
