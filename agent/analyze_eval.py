"""PREREG-10 analysis of the held-out evaluation (and, with --rehearsal, PREREG-10S).
usage: python analyze_eval.py results.jsonl [--out report.json] [--rehearsal] [--seed-major K]
Primary: W-bar = fraction of a series' 5 attempts won; H1 learn>facetank, H2 learn>reflex, H3 learn>generic,
H4 learn>learn_reset on attempts 2-5. One-sided stratified paired sign-flip permutation (1e5), equal boss weights,
Holm over H1-H4; stratified bootstrap 95% CIs. Also every analysis without enraged_guardian."""
from __future__ import annotations

import json
import sys
from collections import defaultdict

import numpy as np

RNG = np.random.default_rng(20261207)
ARMS = ("learn", "learn_reset", "generic", "facetank", "reflex")
HYP = (("H1", "facetank", (0, 5)), ("H2", "reflex", (0, 5)), ("H3", "generic", (0, 5)),
       ("H4", "learn_reset", (1, 5)))


def series_table(R):
    S = defaultdict(dict)                       # (boss, seed, arm) -> {attempt: result}
    for r in R:
        S[(r["boss"], r["series_seed"], r["arm"])][r["attempt"]] = r
    return S


def wbar(S, key, att):
    d = S.get(key)
    if not d or any(a not in d for a in range(att[0], att[1])):
        return None
    return float(np.mean([d[a]["win"] for a in range(att[0], att[1])]))


def complete_k(S, bosses, seeds):
    """Largest prefix of seeds for which every arm and boss has a complete series (seed-major stopping rule)."""
    ok = []
    for s in sorted(seeds):
        if all(wbar(S, (b, s, a), (0, 5)) is not None for b in bosses for a in ARMS):
            ok.append(s)
        else:
            break
    return ok


def paired(S, bosses, seeds, cmp, att):
    """{boss: array of (learn - cmp) W-bar differences over seeds with both present}."""
    out = {}
    for b in bosses:
        d = []
        for s in seeds:
            x, y = wbar(S, (b, s, "learn"), att), wbar(S, (b, s, cmp), att)
            if x is not None and y is not None:
                d.append(x - y)
        out[b] = np.array(d)
    return out


def stat(D):
    return float(np.mean([v.mean() for v in D.values() if len(v)]))


def signflip_p(D, n=100000):
    T = stat(D)
    bos = [v for v in D.values() if len(v)]
    tot = np.zeros(n)
    for v in bos:
        flips = RNG.choice((-1.0, 1.0), size=(n, len(v)))
        tot += (flips * v).mean(axis=1)
    Tn = tot / len(bos)
    return T, float((np.sum(Tn >= T - 1e-12) + 1) / (n + 1))


def boot_ci(D, n=20000):
    bos = [v for v in D.values() if len(v)]
    vals = np.zeros(n)
    for v in bos:
        idx = RNG.integers(0, len(v), size=(n, len(v)))
        vals += v[idx].mean(axis=1)
    vals /= len(bos)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj = [0.0] * len(ps)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def describe(S, bosses, seeds):
    rows = {}
    for a in ARMS + ("perfect",):
        per = {}
        for b in bosses:
            ser = [S[(b, s, a)] for s in seeds if (b, s, a) in S]
            if not ser:
                continue
            curve = [float(np.mean([d[t]["win"] for d in ser if t in d])) if any(t in d for d in ser) else None
                     for t in range(5)]
            wins5 = [any(d[t]["win"] for t in d) for d in ser]
            prog = [float(np.mean([d[t].get("progress", float(d[t]["win"])) for t in d])) for d in ser]
            masks = [float(np.mean([d[t]["masks_lost"] for t in d])) for d in ser]
            per[b] = dict(n=len(ser), win_curve=curve, win_by_5=float(np.mean(wins5)), progress=float(np.mean(prog)),
                          masks_lost=float(np.mean(masks)))
        rows[a] = per
    return rows


def run(R, bosses, label, out):
    S = series_table(R)
    seeds = sorted({r["series_seed"] for r in R if r["boss"] in bosses})
    ks = complete_k(S, bosses, seeds)
    res = dict(label=label, bosses=bosses, seeds_complete=len(ks), seeds_seen=len(seeds), tests={})
    ps = []
    for h, cmp, att in HYP:
        D = paired(S, bosses, ks, cmp, att)
        T, p = signflip_p(D)
        lo, hi = boot_ci(D)
        res["tests"][h] = dict(cmp=cmp, attempts=f"{att[0] + 1}-{att[1]}", diff=T, ci95=[lo, hi], p_one_sided=p,
                               per_boss={b: float(v.mean()) if len(v) else None for b, v in D.items()},
                               n_bosses_positive=int(sum(1 for v in D.values() if len(v) and v.mean() > 0)))
        ps.append(p)
    for (h, _, _), a in zip(HYP, holm(ps)):
        res["tests"][h]["p_holm"] = a
        res["tests"][h]["reject"] = a < 0.05
    res["descriptive"] = describe(S, bosses, ks)
    out.append(res)
    print(f"== {label}: complete seeds {len(ks)}/{len(seeds)}")
    for h, t in res["tests"].items():
        print(f"  {h} learn-{t['cmp']:<11} diff={t['diff']:+.3f} CI[{t['ci95'][0]:+.3f},{t['ci95'][1]:+.3f}] "
              f"p={t['p_one_sided']:.5f} holm={t['p_holm']:.5f} {'REJECT' if t['reject'] else ''} "
              f"bosses+ {t['n_bosses_positive']}/{len(bosses)}")


def main():
    R = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
    out = []
    if "--rehearsal" in sys.argv:
        from math import comb

        def binom_cdf(k, n, p):
            return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))

        def cp(x, n, alpha=0.05):
            """Exact Clopper-Pearson interval by bisection on the binomial CDF."""
            def solve(f):
                lo_, hi_ = 0.0, 1.0
                for _ in range(80):
                    mid = (lo_ + hi_) / 2
                    if f(mid):
                        hi_ = mid
                    else:
                        lo_ = mid
                return (lo_ + hi_) / 2
            lo = 0.0 if x == 0 else solve(lambda p: 1 - binom_cdf(x - 1, n, p) >= alpha / 2)
            hi = 1.0 if x == n else solve(lambda p: binom_cdf(x, n, p) <= alpha / 2)
            return lo, hi
        S = series_table(R)
        for b in sorted({r["boss"] for r in R}):
            seeds = sorted({r["series_seed"] for r in R if r["boss"] == b})
            for a in ("learn", "learn_reset", "generic", "facetank"):
                ser = [S[(b, s, a)] for s in seeds if (b, s, a) in S]
                x = sum(any(d[t]["win"] for t in d) for d in ser)
                n = len(ser)
                lo, hi = cp(x, n)
                curve = [float(np.mean([d[t]["win"] for d in ser if t in d])) for t in range(5)] if ser else []
                wb = float(np.mean([np.mean([d[t]["win"] for t in d]) for d in ser])) if ser else None
                print(f"{b:20s} {a:12s} win-by-5 {x}/{n} CI[{lo:.2f},{hi:.2f}] Wbar {wb} curve {curve}")
                out.append(dict(boss=b, arm=a, win_by_5=x, n=n, ci=[lo, hi], wbar=wb, curve=curve))
    else:
        held = ["broken_vessel", "dung_defender", "traitor_lord", "hive_knight", "enraged_guardian"]
        run(R, held, "all 5 held-out bosses (primary)", out)
        run(R, [b for b in held if b != "enraged_guardian"], "without enraged_guardian", out)
    if "--out" in sys.argv:
        json.dump(out, open(sys.argv[sys.argv.index("--out") + 1], "w"), indent=1)


if __name__ == "__main__":
    main()
