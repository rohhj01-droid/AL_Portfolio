"""Methods for choosing who to vaccinate.

Every objective is a function obj(S) of a list of node indices, with
obj([]) = 0. Wrap it in Counted to count how many times it is evaluated.
Greedy, CELF and the simple rules return the chosen nodes IN ORDER, so the
first k nodes are the answer for budget k.
"""
import heapq
import itertools
import time

import networkx as nx
import numpy as np


class Counted:
    """Wraps an objective function and counts its evaluations."""

    def __init__(self, fn):
        self.fn = fn
        self.calls = 0

    def __call__(self, S):
        self.calls += 1
        return self.fn(S)


def brute_force(obj, n, k):
    """Naive and exact: try all C(n, k) sets and keep the best one."""
    best_value, best_set = -np.inf, None
    for S in itertools.combinations(range(n), k):
        value = obj(list(S))
        if value > best_value:
            best_value, best_set = value, list(S)
    return best_set, best_value


def greedy(obj, n, k):
    """Add one person at a time: the one with the largest marginal gain
    Delta(v | S) = obj(S + v) - obj(S). Uses about k*n evaluations.

    Returns the chosen nodes and, after each pick, (seconds, evaluations)."""
    start, S, current, history = time.perf_counter(), [], 0.0, []
    for _ in range(k):
        best_v, best_gain = None, -np.inf
        for v in range(n):
            if v in S:
                continue
            gain = obj(S + [v]) - current
            if gain > best_gain:                     # ties: smaller index wins
                best_v, best_gain = v, gain
        S.append(best_v)
        current += best_gain
        history.append((time.perf_counter() - start, getattr(obj, "calls", None)))
    return S, history


def celf(obj, n, k):
    """Lazy greedy (Leskovec et al. 2007).

    Gains are kept in a max-heap. A stored gain is recomputed only when its
    node reaches the top. With diminishing returns an old gain is an upper
    bound on the current gain, so if the top node is still the best after
    recomputing, we can pick it without looking at anyone else.
    WITHOUT diminishing returns (our vaccination objective) this shortcut
    can miss a node whose gain went UP, which is exactly what we test."""
    start, S, current, history = time.perf_counter(), [], 0.0, []
    heap = [(-obj([v]), v, 0) for v in range(n)]    # (minus gain, node, round computed)
    heapq.heapify(heap)
    for rnd in range(k):
        while True:
            minus_gain, v, computed = heapq.heappop(heap)
            if computed == rnd:                      # gain is up to date: pick it
                S.append(v)
                current -= minus_gain
                break
            gain = obj(S + [v]) - current            # recompute and put it back
            heapq.heappush(heap, (-gain, v, rnd))
        history.append((time.perf_counter() - start, getattr(obj, "calls", None)))
    return S, history


# Simple rules (no simulation needed) ---------------------------------------

def _top(scores, k):
    """Indices of the k largest scores, ties broken by smaller index."""
    return sorted(range(len(scores)), key=lambda v: (-scores[v], v))[:k]


def degree_rule(G, k):
    """People with the most contacts (number of different people met)."""
    return _top([G.degree(v) for v in range(G.number_of_nodes())], k)


def weighted_degree_rule(G, k):
    """People with the longest total contact time."""
    return _top([G.degree(v, weight="weight") for v in range(G.number_of_nodes())], k)


def betweenness_rule(G, k):
    """People who lie on many shortest paths. Distance = 1 / contact time, so
    long contacts count as 'close'."""
    bc = nx.betweenness_centrality(G, weight="distance")
    return _top([bc[v] for v in range(G.number_of_nodes())], k)


def random_rule(n, k, rng):
    """k people chosen uniformly at random."""
    return [int(v) for v in rng.permutation(n)[:k]]
