"""Trace CELF round by round to see WHY it can differ from greedy.

Usage:
    python run_celf_trace.py --data data/hospital_lyon_contacts.dat.gz

For each infection level (same beta and the same worlds as run_experiments.py)
we run CELF and, in every round, also compute the TRUE marginal gain of every
person, which is what greedy would look at. We record the best person by true
gain, the (possibly stale) gain CELF had stored for that person, and who CELF
picked instead. Results go to results/celf_trace.csv, one row per (level, round).
"""
import argparse
import csv
import heapq
from pathlib import Path

from data import load_ward
from simulate import Worlds, calibrate_beta

LEVEL_NAMES = ["low", "medium", "high"]


def celf_trace(obj, n, k, ids=None):
    """Same loop as algorithms.celf, plus bookkeeping. Returns one dict per round."""
    ids = ids or list(range(n))
    S, current, rows = [], 0.0, []
    heap = [(-obj([v]), v, 0) for v in range(n)]    # (minus gain, node, round computed)
    heapq.heapify(heap)
    stored = {v: -minus_gain for minus_gain, v, _ in heap}   # gain CELF currently believes
    for rnd in range(k):
        true = {u: obj(S + [u]) - current for u in range(n) if u not in S}
        best = max(true, key=lambda u: (true[u], -u))         # ties: smaller index, like greedy
        best_stored = stored[best]
        recomputed = went_up = 0
        while True:
            minus_gain, v, computed = heapq.heappop(heap)
            if computed == rnd:
                S.append(v)
                current -= minus_gain
                break
            gain = obj(S + [v]) - current
            recomputed += 1
            went_up += gain > -minus_gain
            stored[v] = gain
            heapq.heappush(heap, (-gain, v, rnd))
        rows.append({"round": rnd + 1, "best_pick": ids[best], "best_gain": true[best],
                     "best_stale": best_stored, "celf_pick": ids[v], "celf_gain": -minus_gain,
                     "recomputed": recomputed, "went_up": went_up,
                     "same": ids[best] == ids[v]})
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="SocioPatterns contact file")
    p.add_argument("--targets", type=float, nargs="+", default=[0.1, 0.3, 0.6])
    p.add_argument("--kmax", type=int, default=10)
    p.add_argument("--R", type=int, default=1000)
    p.add_argument("--out", default="results/celf_trace.csv")
    args = p.parse_args()
    ward = load_ward(args.data)

    rows = []
    for level, target in zip(LEVEL_NAMES, args.targets):
        beta = calibrate_beta(ward, target)
        sel = Worlds(ward, beta, args.R, seed=1)          # same worlds as run_experiments.py
        trace = celf_trace(sel.averted, ward.n, args.kmax, ward.ids)
        rows += [{"level": level, "beta": beta, **r} for r in trace]
        same = sum(r["same"] for r in trace)
        up, total = sum(r["went_up"] for r in trace), sum(r["recomputed"] for r in trace)
        print(f"[{level}] CELF picked the best available person in {same} of {args.kmax} rounds; "
              f"{up} of {total} recomputed gains went UP")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
