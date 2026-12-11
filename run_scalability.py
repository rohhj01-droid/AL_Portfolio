"""Speed test on a larger network: greedy vs CELF.

Usage:
    python run_scalability.py --data data/email-Eu-core.txt.gz
    python run_scalability.py --random 1000      # random graph, to test the code

Brute force is impossible here (C(986, 3) is about 159 million sets), so we
only compare how many evaluations and seconds greedy and CELF need, and
whether they pick the same people. Results go to results/scalability.csv.
"""
import argparse
import csv
from pathlib import Path

import networkx as nx
import numpy as np

from algorithms import Counted, celf, greedy
from data import Ward, load_edge_list, summary
from simulate import Worlds, calibrate_beta


def random_ward(n, seed=0):
    G = nx.powerlaw_cluster_graph(n, 8, 0.3, seed=seed)
    edges = np.array(sorted((min(u, v), max(u, v)) for u, v in G.edges()), dtype=np.int64)
    return Ward(list(range(n)), ["NA"] * n, edges, np.ones(len(edges), dtype=np.int64))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", help="SNAP edge list, e.g. email-Eu-core.txt.gz")
    p.add_argument("--random", type=int, help="use a random graph with this many nodes")
    p.add_argument("--target", type=float, default=0.3)
    p.add_argument("--kmax", type=int, default=10)
    p.add_argument("--R", type=int, default=100)
    p.add_argument("--out", default="results/scalability.csv")
    args = p.parse_args()
    ward = load_edge_list(args.data) if args.data else random_ward(args.random)
    print(summary(ward))

    beta = calibrate_beta(ward, args.target, R=args.R)
    w = Worlds(ward, beta, args.R, seed=1)
    print(f"beta = {beta:.5f}, attack rate without vaccine = {w.attack_rate():.1%}\n")

    rows, picks = [], {}
    for objective_name, objective in [("vaccination", w.averted), ("superspreader", w.spread)]:
        for method_name, method in [("greedy", greedy), ("CELF", celf)]:
            obj = Counted(objective)
            S, history = method(obj, ward.n, args.kmax)
            picks[objective_name, method_name] = S
            for k, (seconds, calls) in enumerate(history, start=1):
                rows.append({"objective": objective_name, "method": method_name, "k": k,
                             "seconds": seconds, "evaluations": calls,
                             "value": objective(S[:k])})
            print(f"{objective_name:13s} {method_name:6s}: {calls:7,} evaluations, "
                  f"{seconds:7.1f} s, value at k={args.kmax}: {objective(S):.2f}")

    for objective_name in ("vaccination", "superspreader"):
        g, c = picks[objective_name, "greedy"], picks[objective_name, "CELF"]
        same = sum(set(g[:k]) == set(c[:k]) for k in range(1, args.kmax + 1))
        print(f"{objective_name}: CELF picked the same people as greedy for {same} of {args.kmax} budgets")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nsaved {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
