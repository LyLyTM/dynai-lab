"""Exact rational toy model of coupled dynamic mechanisms in LLM serving.

Four binary per-step mechanisms (MoE hot-expert routing, prefix-KV miss,
sparse-attention page overflow, speculative-decoding draft rejection) share
the same marginals under every coupling studied here; only their joint
distribution changes.  All arithmetic is fractions.Fraction.
"""
from fractions import Fraction as F
from itertools import combinations, product

MECHS = ("moe_hot", "kv_miss", "page_overflow", "draft_reject")
P = (F(1, 5), F(3, 10), F(1, 4), F(2, 5))          # marginals
A = (F(6), F(4), F(3), F(2))                        # additive latency (ms)
BASE = F(10)
B = {(0, 1): F(4), (0, 2): F(2), (0, 3): F(1),
     (1, 2): F(3), (1, 3): F(1), (2, 3): F(1)}     # pairwise contention
PAIRS = tuple(combinations(range(4), 2))
STATES = tuple(product((0, 1), repeat=4))


def _clean(d):
    return {s: pr for s, pr in d.items() if pr != 0}


def independent(p=P):
    """Decoupled per-mechanism histograms: product distribution."""
    d = {}
    for s in STATES:
        pr = F(1)
        for i in range(4):
            pr *= p[i] if s[i] else 1 - p[i]
        d[s] = pr
    return _clean(d)


def comonotonic(p=P):
    """All mechanisms driven by one latent U: x_i = 1{U < p_i}.

    Support is nested (at most 5 states): mechanisms switch on together
    in order of decreasing marginal.
    """
    cuts = sorted(set([F(0)] + list(p) + [F(1)]))
    d = {}
    for lo, hi in zip(cuts, cuts[1:]):
        u = (lo + hi) / 2
        s = tuple(1 if u < p[i] else 0 for i in range(4))
        d[s] = d.get(s, F(0)) + (hi - lo)
    return _clean(d)


def mixture(d1, d2, rho):
    """rho * d1 + (1-rho) * d2; preserves marginals if both do."""
    return _clean({s: rho * d1.get(s, F(0)) + (1 - rho) * d2.get(s, F(0))
                   for s in STATES})


def coupled(p=P, rho=F(1, 2)):
    """Global coupling strength rho: mixture of comonotonic/independent."""
    return mixture(comonotonic(p), independent(p), rho)


def factor(p, lam):
    """Per-mechanism loadings: x_i follows the common latent U with
    probability lam_i, else an independent Bernoulli(p_i) draw.
    lam = 0 gives independent, lam = 1 gives comonotonic."""
    d = {}
    for branch in STATES:  # 1 = follows common latent
        pb = F(1)
        for i in range(4):
            pb *= lam[i] if branch[i] else 1 - lam[i]
        if pb == 0:
            continue
        common = [i for i in range(4) if branch[i]]
        cuts = sorted(set([F(0)] + [p[i] for i in common] + [F(1)]))
        for lo, hi in zip(cuts, cuts[1:]):
            u = (lo + hi) / 2
            fixed = {i: (1 if u < p[i] else 0) for i in common}
            free = [i for i in range(4) if i not in common]
            for vals in product((0, 1), repeat=len(free)):
                s = [0] * 4
                pr = pb * (hi - lo)
                for i, v in fixed.items():
                    s[i] = v
                for i, v in zip(free, vals):
                    s[i] = v
                    pr *= p[i] if v else 1 - p[i]
                d[tuple(s)] = d.get(tuple(s), F(0)) + pr
    return _clean(d)


def pair_joint(p, i, j, p11):
    """Mechanisms i, j with exact joint P(x_i = x_j = 1) = p11
    (Frechet bounds max(0, p_i+p_j-1) <= p11 <= min(p_i, p_j));
    the other two mechanisms independent of everything."""
    lo, hi = max(F(0), p[i] + p[j] - 1), min(p[i], p[j])
    if not lo <= p11 <= hi:
        raise ValueError("p11 outside Frechet bounds")
    pij = {(1, 1): p11, (1, 0): p[i] - p11,
           (0, 1): p[j] - p11, (0, 0): 1 - p[i] - p[j] + p11}
    others = [k for k in range(4) if k not in (i, j)]
    d = {}
    for (vi, vj), pr in pij.items():
        for vals in product((0, 1), repeat=2):
            s = [0] * 4
            s[i], s[j] = vi, vj
            q = pr
            for k, v in zip(others, vals):
                s[k] = v
                q *= p[k] if v else 1 - p[k]
            d[tuple(s)] = d.get(tuple(s), F(0)) + q
    return _clean(d)


def marginals(d):
    return tuple(sum(pr for s, pr in d.items() if s[i]) for i in range(4))


def joint11(d, i, j):
    return sum(pr for s, pr in d.items() if s[i] and s[j])


def covariance(d, i, j):
    m = marginals(d)
    return joint11(d, i, j) - m[i] * m[j]


def latency(state, a=A, b=B, base=BASE):
    L = base + sum(a[i] for i in range(4) if state[i])
    for (i, j), v in b.items():
        if state[i] and state[j]:
            L += v
    return L


def latency_dist(d, a=A, b=B, base=BASE):
    dist = {}
    for s, pr in d.items():
        L = latency(s, a, b, base)
        dist[L] = dist.get(L, F(0)) + pr
    return dist


def mean_latency(d, a=A, b=B, base=BASE):
    return sum(L * pr for L, pr in latency_dist(d, a, b, base).items())


def variance_latency(d, a=A, b=B, base=BASE):
    dist = latency_dist(d, a, b, base)
    mu = sum(L * pr for L, pr in dist.items())
    return sum(pr * (L - mu) ** 2 for L, pr in dist.items())


def quantile(d, prob, a=A, b=B, base=BASE):
    dist = latency_dist(d, a, b, base)
    c = F(0)
    for L in sorted(dist):
        c += dist[L]
        if c >= prob:
            return L
    return max(dist)


def expected_shortfall(d, alpha, a=A, b=B, base=BASE):
    """Mean of the worst (1-alpha) mass, splitting the boundary atom."""
    dist = latency_dist(d, a, b, base)
    need = 1 - alpha
    tot, got = F(0), F(0)
    for L in sorted(dist, reverse=True):
        if got >= need:
            break
        take = min(dist[L], need - got)
        tot += L * take
        got += take
    return tot / need


def tail_prob(d, t, a=A, b=B, base=BASE):
    return sum(pr for s, pr in d.items() if latency(s, a, b, base) > t)


def uniform_estimate(p=P, a=A, b=B, base=BASE):
    """Static/uniform simulator: latency evaluated at the mean vector.
    Equals the decoupled mean exactly, by construction."""
    return (base + sum(a[i] * p[i] for i in range(4))
            + sum(v * p[i] * p[j] for (i, j), v in b.items()))


def config_metric(d, cfg, metric):
    """cfg = (a_moe, b_moe_kv): expert-parallel strength vs the
    contention paid when hot routing coincides with a KV miss."""
    a = (cfg[0], A[1], A[2], A[3])
    b = dict(B)
    b[(0, 1)] = cfg[1]
    if metric == "mean":
        return mean_latency(d, a, b)
    if metric == "p99":
        return quantile(d, F(99, 100), a, b)
    if metric == "es95":
        return expected_shortfall(d, F(19, 20), a, b)
    raise ValueError(metric)


def ranking_flips(configs, d_true, d_est, metric):
    """Pairs whose strict order under d_est disagrees with d_true."""
    true = [config_metric(d_true, c, metric) for c in configs]
    est = [config_metric(d_est, c, metric) for c in configs]
    flips = ties = 0
    for x, y in combinations(range(len(configs)), 2):
        st, se = true[x] - true[y], est[x] - est[y]
        if st == 0 or se == 0:
            ties += 1
        elif (st > 0) != (se > 0):
            flips += 1
    return flips, ties, len(configs) * (len(configs) - 1) // 2


def throughput(d, accepted=(4, 1)):
    """Speculative decoding: accepted tokens per step depend on the
    draft-reject mechanism.  Returns (E[acc], E[L], E[acc]/E[L],
    E[acc/L]) -- the two throughput notions move oppositely in rho."""
    ea = sum(pr * (accepted[1] if s[3] else accepted[0])
             for s, pr in d.items())
    el = mean_latency(d)
    er = sum(pr * (accepted[1] if s[3] else accepted[0]) / latency(s)
             for s, pr in d.items())
    return ea, el, ea / el, er


def prob_no_tail(q, n):
    """Calibration pool of n steps contains no event from a tail of
    mass q: (1-q)^n, exact."""
    return (1 - q) ** n


def min_pool(q, confidence):
    """Smallest pool n with P(at least one tail event) >= confidence."""
    n = 1
    while 1 - prob_no_tail(q, n) < confidence:
        n += 1
    return n


def batch_all_hot(p_hot, batch, rho_tok):
    """P(all tokens in a batch hit the hot expert): with probability
    rho_tok the batch shares one routing state, else iid tokens."""
    return rho_tok * p_hot + (1 - rho_tok) * p_hot ** batch


def load_variance_inflation(batch, rho_tok):
    """Var(hot-token count) relative to iid, pairwise token
    correlation rho_tok: 1 + (batch-1) * rho_tok."""
    return 1 + (batch - 1) * rho_tok
