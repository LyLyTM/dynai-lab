"""Eight exact tables for dynai-lab. Run: python3 -m benchmarks.bench"""
from fractions import Fraction as F
from itertools import combinations

from dynai.core import (A, B, P, PAIRS, batch_all_hot, comonotonic,
                        config_metric, coupled, covariance,
                        expected_shortfall, factor, independent,
                        load_variance_inflation, mean_latency, min_pool,
                        pair_joint, prob_no_tail, quantile, ranking_flips,
                        tail_prob, throughput, uniform_estimate,
                        variance_latency)

IND, COM = independent(), comonotonic()


def pct(x):
    return f"{float(x) * 100:.2f}%"


def main():
    print("== 1. Coupling strength rho: same marginals, joint changes ==")
    print("rho  mean  p50  p95  p99  ES95  var   decoupled-p99-err  uniform-p99-err")
    for rho in (F(0), F(1, 4), F(1, 2), F(3, 4), F(1)):
        d = coupled(rho=rho)
        p99 = quantile(d, F(99, 100))
        print(rho, float(mean_latency(d)), float(quantile(d, F(1, 2))),
              float(quantile(d, F(19, 20))), float(p99),
              float(expected_shortfall(d, F(19, 20))),
              round(float(variance_latency(d)), 2),
              pct((quantile(IND, F(99, 100)) - p99) / p99),
              pct((uniform_estimate() - p99) / p99))

    print("\n== 2. Interaction term decides whether the mean itself lies ==")
    b0 = {k: F(0) for k in B}
    for name, b in (("no interaction", b0), ("contention B", B)):
        print(name, [float(mean_latency(coupled(rho=r), b=b))
                     for r in (F(0), F(1, 2), F(1))])
    for name, p11 in (("antithetic moe/kv", F(0)),
                      ("independent", P[0] * P[1]),
                      ("comonotonic pair", min(P[0], P[1]))):
        d = pair_joint(P, 0, 1, p11)
        print(name, "mean", float(mean_latency(d)),
              "p99", float(quantile(d, F(99, 100))),
              "ES95", float(expected_shortfall(d, F(19, 20))),
              "cov", float(covariance(d, 0, 1)))

    print("\n== 3. Which pair's coupling matters (factor loadings) ==")
    print("base independent mean/ES95", float(mean_latency(IND)),
          float(expected_shortfall(IND, F(19, 20))))
    for pair in PAIRS:
        lam = tuple(F(1) if i in pair else F(0) for i in range(4))
        d = factor(P, lam)
        print("pair", pair, "mean", float(mean_latency(d)),
              "p95", float(quantile(d, F(19, 20))),
              "ES95", float(expected_shortfall(d, F(19, 20))))
    print("marginal +1/20 under comonotonic: dmean / dES95")
    for i in range(4):
        p2 = list(P)
        p2[i] += F(1, 20)
        d2 = comonotonic(tuple(p2))
        print(" mech", i, float(mean_latency(d2) - mean_latency(COM)),
              float(expected_shortfall(d2, F(19, 20))
                    - expected_shortfall(COM, F(19, 20))))

    print("\n== 4. Hardware configs: EP strength vs moe/kv contention ==")
    for cfg in ((F(2), F(10)), (F(7), F(0))):
        print("cfg a_moe,b_mkv =", cfg,
              "ind mean/p99", float(config_metric(IND, cfg, "mean")),
              float(config_metric(IND, cfg, "p99")),
              "com mean/p99", float(config_metric(COM, cfg, "mean")),
              float(config_metric(COM, cfg, "p99")))
    configs = [(F(m), F(k)) for m in range(1, 9) for k in range(0, 13, 2)]
    for rho in (F(1, 4), F(1, 2), F(1)):
        d = coupled(rho=rho)
        for metric in ("mean", "p99", "es95"):
            flips, ties, total = ranking_flips(configs, d, IND, metric)
            print("rho", rho, metric, "flips", flips, "ties", ties,
                  "/", total)

    print("\n== 5. Tail probabilities and rarer marginals ==")
    for t in (16, 20, 24, 28):
        row = [tail_prob(coupled(rho=r), F(t)) for r in (F(0), F(1, 2), F(1))]
        print("P(L>", t, ")", [pct(x) for x in row],
              "ratio com/ind", round(float(row[2] / row[0]), 2))
    for scale in (F(1, 2), F(1, 4), F(1, 10)):
        p = tuple(x * scale for x in P)
        print("marginal scale", scale,
              "ES95 rho=0,1/2,1",
              [round(float(expected_shortfall(
                  coupled(p, r), F(19, 20))), 4)
               for r in (F(0), F(1, 2), F(1))],
              "p99", [float(quantile(coupled(p, r), F(99, 100)))
                      for r in (F(0), F(1, 2), F(1))])

    print("\n== 6. Calibration pool: seeing the tail at all ==")
    for q in (F(1, 100), F(1, 20), F(1, 5)):
        print("tail mass", q,
              "P(no tail event) n=50,100,300",
              [round(float(prob_no_tail(q, n)), 6) for n in (50, 100, 300)],
              "min pool 95%", min_pool(q, F(19, 20)))

    print("\n== 7. Batch straggler: shared routing state across tokens ==")
    for batch in (4, 8, 16, 32):
        print("batch", batch,
              "P(all hot) iid", float(batch_all_hot(P[0], batch, F(0))),
              "shared", float(batch_all_hot(P[0], batch, F(1))),
              "var inflation rho_tok=1/2,1",
              float(load_variance_inflation(batch, F(1, 2))),
              float(load_variance_inflation(batch, F(1))))

    print("\n== 8. Throughput: two definitions move oppositely in rho ==")
    for rho in (F(0), F(1, 2), F(1)):
        ea, el, ratio, er = throughput(coupled(rho=rho))
        print("rho", rho, "E[acc]", float(ea), "E[L]", float(el),
              "E[acc]/E[L]", round(float(ratio), 6),
              "E[acc/L]", round(float(er), 6))


if __name__ == "__main__":
    main()
