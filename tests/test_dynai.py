import unittest
from fractions import Fraction as F

from dynai.core import (B, P, batch_all_hot, comonotonic, config_metric,
                        coupled, covariance, expected_shortfall, factor,
                        independent, joint11, latency, load_variance_inflation,
                        marginals, mean_latency, min_pool, pair_joint,
                        prob_no_tail, quantile, ranking_flips, tail_prob,
                        throughput, uniform_estimate, variance_latency)

IND, COM = independent(), comonotonic()


class TestCouplings(unittest.TestCase):
    def test_marginals_preserved_everywhere(self):
        dists = [IND, COM] + [coupled(rho=r) for r in
                              (F(1, 4), F(1, 2), F(3, 4))]
        dists.append(factor(P, (F(1), F(1, 2), F(0), F(3, 4))))
        dists.append(pair_joint(P, 0, 1, F(0)))
        for d in dists:
            self.assertEqual(marginals(d), P)
            self.assertEqual(sum(d.values()), F(1))

    def test_comonotonic_nested_support(self):
        self.assertLessEqual(len(COM), 5)
        for s in COM:  # nested: x_i = 1 and p_j >= p_i implies x_j = 1
            for i in range(4):
                for j in range(4):
                    if s[i] and P[j] >= P[i]:
                        self.assertEqual(s[j], 1)

    def test_factor_extremes(self):
        self.assertEqual(factor(P, (F(0),) * 4), IND)
        self.assertEqual(factor(P, (F(1),) * 4), COM)

    def test_single_loading_is_independent(self):
        for i in range(4):
            lam = tuple(F(1) if k == i else F(0) for k in range(4))
            self.assertEqual(factor(P, lam), IND)

    def test_pair_joint_frechet_bounds(self):
        with self.assertRaises(ValueError):
            pair_joint(P, 0, 1, F(1, 4))  # > min(p0, p1) = 1/5
        d = pair_joint(P, 0, 1, min(P[0], P[1]))
        self.assertEqual(joint11(d, 0, 1), F(1, 5))

    def test_covariance_signs(self):
        self.assertEqual(covariance(IND, 0, 1), F(0))
        self.assertGreater(covariance(COM, 0, 1), F(0))
        self.assertEqual(covariance(pair_joint(P, 0, 1, F(0)), 0, 1),
                         -P[0] * P[1])


class TestLatency(unittest.TestCase):
    def test_uniform_equals_decoupled_mean(self):
        self.assertEqual(uniform_estimate(), mean_latency(IND))

    def test_mean_invariant_without_interaction(self):
        b0 = {k: F(0) for k in B}
        means = {mean_latency(coupled(rho=r), b=b0)
                 for r in (F(0), F(1, 4), F(1, 2), F(1))}
        self.assertEqual(len(means), 1)

    def test_mean_gap_is_sum_b_cov(self):
        for rho in (F(1, 4), F(1, 2), F(1)):
            d = coupled(rho=rho)
            gap = sum(v * covariance(d, i, j) for (i, j), v in B.items())
            self.assertEqual(mean_latency(d) - mean_latency(IND), gap)

    def test_polarization_median_down_mean_up(self):
        self.assertLess(quantile(COM, F(1, 2)), quantile(IND, F(1, 2)))
        self.assertGreater(mean_latency(COM), mean_latency(IND))
        self.assertGreater(variance_latency(COM),
                           4 * variance_latency(IND))

    def test_p99_atom_threshold(self):
        # all-on atom mass rho * min(p) = rho/5 reaches 1% at rho = 1/20
        self.assertEqual(quantile(coupled(rho=F(1, 20)), F(99, 100)),
                         latency((1, 1, 1, 1)))
        self.assertLess(quantile(IND, F(99, 100)), latency((1, 1, 1, 1)))

    def test_es95_skips_zero_mass_and_orders(self):
        d = pair_joint(P, 0, 1, F(0))
        self.assertEqual(expected_shortfall(d, F(19, 20)), F(122, 5))
        self.assertLess(expected_shortfall(d, F(19, 20)),
                        expected_shortfall(IND, F(19, 20)))
        self.assertLess(expected_shortfall(IND, F(19, 20)),
                        expected_shortfall(COM, F(19, 20)))

    def test_tail_ratio_grows_with_threshold(self):
        ratios = [tail_prob(COM, F(t)) / tail_prob(IND, F(t))
                  for t in (16, 20, 24, 28)]
        self.assertEqual(ratios, sorted(ratios))
        self.assertGreater(ratios[-1], 13)

    def test_pair_coupling_mean_vs_tail_ranking_differ(self):
        d01 = factor(P, (F(1), F(1), F(0), F(0)))
        d02 = factor(P, (F(1), F(0), F(1), F(0)))
        self.assertGreater(mean_latency(d01), mean_latency(d02))
        self.assertLess(expected_shortfall(d01, F(19, 20)),
                        expected_shortfall(d02, F(19, 20)))


class TestConfigsAndPools(unittest.TestCase):
    def test_mean_ranking_flip_example(self):
        a, b = (F(2), F(10)), (F(7), F(0))
        self.assertLess(config_metric(IND, a, "mean"),
                        config_metric(IND, b, "mean"))
        self.assertGreater(config_metric(COM, a, "mean"),
                           config_metric(COM, b, "mean"))

    def test_census_flips_mean_fragile_p99_robust(self):
        configs = [(F(m), F(k)) for m in range(1, 9)
                   for k in range(0, 13, 2)]
        flips_mean, _, total = ranking_flips(configs, COM, IND, "mean")
        flips_p99, ties_p99, _ = ranking_flips(configs, COM, IND, "p99")
        self.assertEqual(total, 1540)
        self.assertEqual(flips_mean, 244)
        self.assertEqual(flips_p99, 0)
        self.assertGreater(ties_p99, 0)

    def test_pool_exact(self):
        self.assertEqual(prob_no_tail(F(1, 100), 100),
                         F(99, 100) ** 100)
        self.assertEqual(min_pool(F(1, 100), F(19, 20)), 299)
        self.assertEqual(min_pool(F(1, 5), F(19, 20)), 14)

    def test_batch_shared_state(self):
        for batch in (4, 8, 16, 32):
            self.assertEqual(batch_all_hot(P[0], batch, F(1)), P[0])
            self.assertEqual(load_variance_inflation(batch, F(1)),
                             F(batch))
        self.assertLess(batch_all_hot(P[0], 32, F(0)), F(1, 10 ** 20))

    def test_throughput_definitions_oppose(self):
        ea0, _, ratio0, er0 = throughput(IND)
        ea1, _, ratio1, er1 = throughput(COM)
        self.assertEqual(ea0, ea1)          # marginals fixed
        self.assertLess(ratio1, ratio0)     # E[acc]/E[L] falls
        self.assertGreater(er1, er0)        # E[acc/L] rises



class TestSensitivityAndRare(unittest.TestCase):
    def test_marginal_shift_asymmetry(self):
        deltas = []
        for i in range(4):
            p2 = list(P)
            p2[i] += F(1, 20)
            deltas.append(mean_latency(comonotonic(tuple(p2)))
                          - mean_latency(COM))
        self.assertEqual(deltas, [F(13, 20), F(1, 4), F(7, 20), F(1, 10)])

    def test_rare_marginals_still_atom(self):
        p = tuple(x / 10 for x in P)  # min marginal 1/50
        d = coupled(p, F(1, 2))       # all-on atom exactly 1%
        self.assertEqual(quantile(d, F(99, 100)), latency((1, 1, 1, 1)))
        self.assertLess(quantile(independent(p), F(99, 100)),
                        latency((1, 1, 1, 1)))

    def test_latency_all_on(self):
        self.assertEqual(latency((1, 1, 1, 1)), F(37))
        self.assertEqual(latency((0, 0, 0, 0)), F(10))

    def test_decoupled_p99_error_value(self):
        err = (quantile(IND, F(99, 100)) - quantile(COM, F(99, 100))) \
            / quantile(COM, F(99, 100))
        self.assertEqual(err, F(-5, 37))


if __name__ == "__main__":
    unittest.main()
