"""Main experiment on the hospital ward network.

Usage:
    python run_experiments.py --data data/<contact file>.dat.gz
    python run_experiments.py --standin        # fake ward, only to test the code

For each infection level (10%, 30%, 60% of the ward infected without
vaccination) we calibrate beta, choose people with every method on R worlds,
and then measure f(S) again on R_EVAL fresh worlds. Results go to
results/results.csv, one row per (level, method, k).
"""
import argparse
import csv
import time
from collections import Counter
from pathlib import Path

import numpy as np

from algorithms import (Counted, betweenness_rule, brute_force, celf,
                        degree_rule, greedy, random_rule, weighted_degree_rule)
from data import load_ward, make_standin_ward, summary
from simulate import Worlds, calibrate_beta

LEVEL_NAMES = ["low", "medium", "high"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", help="SocioPatterns contact file (.dat or .dat.gz)")
    p.add_argument("--standin", action="store_true", help="use the fake test ward")
    p.add_argument("--targets", type=float, nargs="+", default=[0.1, 0.3, 0.6])
    p.add_argument("--kmax", type=int, default=10)
    p.add_argument("--brute-kmax", type=int, default=3)
    # 1000, not 200: with 200 worlds, brute force on a fake ward picked a person
    # who only looked best by luck and scored worse on fresh worlds.
    p.add_argument("--R", type=int, default=1000, help="worlds used while choosing")
    p.add_argument("--R-eval", type=int, default=10_000, help="fresh worlds for the final score")
    p.add_argument("--random-draws", type=int, default=10)
    p.add_argument("--seed", type=int, default=1,
                   help="seed of the worlds used while choosing; fresh worlds use seed + 1")
    p.add_argument("--out", default="results/results.csv")
    args = p.parse_args()
    if not args.standin and not args.data:
        p.error("give --data <file> or --standin")
    return args


def main():
    args = parse_args()
    ward = make_standin_ward() if args.standin else load_ward(args.data)
    print(summary(ward), "\n")
    G, n, kmax = ward.to_networkx(), ward.n, args.kmax

    # The simple rules do not depend on beta, so compute their orders once.
    rules = {}
    for name, rule in [("degree", degree_rule), ("weighted degree", weighted_degree_rule),
                       ("betweenness", betweenness_rule)]:
        t0 = time.perf_counter()
        rules[name] = (rule(G, kmax), time.perf_counter() - t0)
    rng = np.random.default_rng(0)
    random_orders = [random_rule(n, kmax, rng) for _ in range(args.random_draws)]

    rows = []
    for level, target in zip(LEVEL_NAMES, args.targets):
        beta = calibrate_beta(ward, target)
        sel = Worlds(ward, beta, args.R, seed=args.seed)          # worlds used while choosing
        ev = Worlds(ward, beta, args.R_eval, seed=args.seed + 1)  # fresh worlds for the final score
        print(f"[{level}] beta = {beta:.6f}, attack rate without vaccine = {sel.attack_rate():.1%}")
        cache = {}

        def final(S):
            key = frozenset(S)
            if key not in cache:
                cache[key] = ev.averted(S)
            return cache[key]

        def add(method, k, S, seconds, evaluations):
            roles = Counter(ward.roles[v] for v in S)
            rows.append({
                "level": level, "beta": beta, "attack_rate": sel.attack_rate(),
                "method": method, "k": k,
                "averted_sel": sel.averted(S), "averted_eval": final(S),
                "seconds": seconds, "evaluations": evaluations,
                "people": " ".join(str(ward.ids[v]) for v in S),
                "roles": " ".join(f"{r}:{c}" for r, c in sorted(roles.items())),
            })

        # Greedy and CELF on the vaccination objective, and the superspreader control
        for method, algo, objective in [("greedy", greedy, sel.averted),
                                        ("CELF", celf, sel.averted),
                                        ("superspreader (CELF on spread)", celf, sel.spread)]:
            obj = Counted(objective)
            S, history = algo(obj, n, kmax)
            for k in range(1, kmax + 1):
                add(method, k, S[:k], *history[k - 1])

        for name, (order, seconds) in rules.items():
            for k in range(1, kmax + 1):
                add(name, k, order[:k], seconds, 0)

        for k in range(1, kmax + 1):                      # average over random draws
            sets = [order[:k] for order in random_orders]
            rows.append({
                "level": level, "beta": beta, "attack_rate": sel.attack_rate(),
                "method": "random", "k": k,
                "averted_sel": float(np.mean([sel.averted(S) for S in sets])),
                "averted_eval": float(np.mean([final(S) for S in sets])),
                "seconds": 0.0, "evaluations": 0, "people": "", "roles": "",
            })

        for k in range(1, args.brute_kmax + 1):
            obj = Counted(sel.averted)
            t0 = time.perf_counter()
            S, _ = brute_force(obj, n, k)
            add("brute force", k, S, time.perf_counter() - t0, obj.calls)
            print(f"  brute force k={k}: {obj.calls:,} sets in {time.perf_counter() - t0:.1f} s")

    add_ratio_to_optimum(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print_summary(rows, args.brute_kmax)
    print(f"\nsaved {len(rows)} rows to {args.out}")


def add_ratio_to_optimum(rows):
    """ratio = f(S) / f(brute force) on the SAME worlds used for choosing,
    where brute force is exactly optimal. Empty when k is too large for brute force."""
    best = {(r["level"], r["k"]): r["averted_sel"] for r in rows if r["method"] == "brute force"}
    for r in rows:
        opt = best.get((r["level"], r["k"]))
        r["ratio_to_optimum"] = r["averted_sel"] / opt if opt else ""


def print_summary(rows, brute_kmax):
    methods = ["brute force", "greedy", "CELF", "superspreader (CELF on spread)",
               "degree", "weighted degree", "betweenness", "random"]
    for level in LEVEL_NAMES:
        part = [r for r in rows if r["level"] == level]
        if not part:
            continue
        ks = sorted({r["k"] for r in part if r["method"] == "greedy"})
        show = [k for k in (1, 2, 3, 5, 10) if k in ks]
        print(f"\n== {level} infection level: infections prevented (fresh worlds) ==")
        print(f"{'method':32s}" + "".join(f"{'k=' + str(k):>9s}" for k in show))
        for m in methods:
            vals = {r["k"]: r["averted_eval"] for r in part if r["method"] == m}
            print(f"{m:32s}" + "".join(f"{vals[k]:9.2f}" if k in vals else f"{'':9s}" for k in show))
        g = {r["k"]: set(r["people"].split()) for r in part if r["method"] == "greedy"}
        c = {r["k"]: set(r["people"].split()) for r in part if r["method"] == "CELF"}
        same = [k for k in ks if g[k] == c[k]]
        print(f"CELF picked the same people as greedy for {len(same)} of {len(ks)} budgets")
        for m in ("greedy", "CELF"):
            last = [r for r in part if r["method"] == m and r["k"] == max(ks)][0]
            print(f"{m}: {last['evaluations']:,} evaluations, {last['seconds']:.1f} s for k={max(ks)}")
        worst = min((r["ratio_to_optimum"] for r in part
                     if r["method"] == "greedy" and r["ratio_to_optimum"] != ""), default=None)
        if worst is not None:
            print(f"greedy / optimum (k <= {brute_kmax}): worst ratio {worst:.3f}")


if __name__ == "__main__":
    main()
