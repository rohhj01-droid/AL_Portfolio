"""Load contact data and turn it into a weighted, undirected graph.

The SocioPatterns hospital ward file has one line per 20-second contact
interval:  t  i  j  Si  Sj
    t       end of the 20-second interval (seconds)
    i, j    anonymous IDs of the two people in contact
    Si, Sj  roles: NUR (nurse), PAT (patient), MED (doctor), ADM (admin staff)

The weight w_uv of an edge is the number of 20-second intervals in which
u and v were in contact, so the total contact time is 20 * w_uv seconds.
"""
import gzip
from collections import Counter
from dataclasses import dataclass

import networkx as nx
import numpy as np

INTERVAL_SECONDS = 20


@dataclass
class Ward:
    ids: list            # original person ID of node index 0..n-1
    roles: list          # role of each node index
    edges: np.ndarray    # shape (m, 2), node indices with u < v
    weight: np.ndarray   # shape (m,), number of 20-second contact intervals

    @property
    def n(self):
        return len(self.ids)

    @property
    def m(self):
        return len(self.edges)

    def to_networkx(self):
        """NetworkX graph for the simple rules. 'distance' = 1 / weight, because
        NetworkX treats weights as distances in shortest-path computations."""
        G = nx.Graph()
        for v, role in enumerate(self.roles):
            G.add_node(v, role=role)
        for (u, v), w in zip(self.edges, self.weight):
            G.add_edge(int(u), int(v), weight=int(w), distance=1.0 / w)
        return G


def _open(path):
    return gzip.open(path, "rt") if str(path).endswith(".gz") else open(path)


def load_ward(path):
    """Read the SocioPatterns file and merge all intervals of a pair into one edge."""
    pair_count = Counter()
    role = {}
    lines = 0
    with _open(path) as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 5:
                continue
            try:
                i, j = int(parts[1]), int(parts[2])
            except ValueError:          # skip a header line, if any
                continue
            lines += 1
            role[i], role[j] = parts[3], parts[4]
            if i != j:
                pair_count[(min(i, j), max(i, j))] += 1

    ids = sorted(role)
    index = {pid: k for k, pid in enumerate(ids)}
    pairs = sorted(pair_count)
    edges = np.array([[index[a], index[b]] for a, b in pairs], dtype=np.int64)
    weight = np.array([pair_count[p] for p in pairs], dtype=np.int64)
    ward = Ward(ids, [role[p] for p in ids], edges, weight)
    ward.lines = lines
    return ward


def load_edge_list(path):
    """Read a SNAP edge list ('u v' per line, '#' comments) as an undirected
    graph. Every pair gets weight 1, because the file has no contact time."""
    pairs = set()
    with _open(path) as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            a, b = map(int, line.split()[:2])
            if a != b:
                pairs.add((min(a, b), max(a, b)))
    ids = sorted({x for p in pairs for x in p})
    index = {pid: k for k, pid in enumerate(ids)}
    pairs = sorted(pairs)
    edges = np.array([[index[a], index[b]] for a, b in pairs], dtype=np.int64)
    return Ward(ids, ["NA"] * len(ids), edges, np.ones(len(edges), dtype=np.int64))


def summary(ward):
    """Numbers to compare with the paper: 75 people, 32,424 intervals (648,480 s)."""
    roles = Counter(ward.roles)
    total = int(ward.weight.sum())
    text = [
        f"people: {ward.n}  ({', '.join(f'{r} {c}' for r, c in sorted(roles.items()))})",
        f"edges (pairs with contact): {ward.m}",
    ]
    if set(roles) != {"NA"}:                       # contact times exist only for the ward
        text.append(f"contact intervals: {total:,}  = {total * INTERVAL_SECONDS:,} seconds")
    if hasattr(ward, "lines"):
        text.append(f"lines in file: {ward.lines:,}")
    return "\n".join(text)


# Small graphs for testing ---------------------------------------------------

def make_toy_ward():
    """The 4-person example from the proposal: patients s, t are both cared
    for by nurses a, b (a 4-cycle s-a-t-b-s), every edge weight 1."""
    ids = ["s", "a", "t", "b"]
    roles = ["PAT", "NUR", "PAT", "NUR"]
    edges = np.array([[0, 1], [1, 2], [0, 3], [2, 3]], dtype=np.int64)
    return Ward(ids, roles, edges, np.ones(4, dtype=np.int64))


def make_standin_ward(seed=0):
    """A FAKE 75-person ward with the paper's role counts (27 NUR, 11 MED,
    8 ADM, 29 PAT). Only used to test the code before the real file arrives.
    Its results mean nothing."""
    rng = np.random.default_rng(seed)
    roles = ["NUR"] * 27 + ["MED"] * 11 + ["ADM"] * 8 + ["PAT"] * 29
    contact_prob = {
        ("NUR", "NUR"): 0.45, ("NUR", "PAT"): 0.30, ("MED", "MED"): 0.55,
        ("MED", "PAT"): 0.15, ("MED", "NUR"): 0.20, ("ADM", "ADM"): 0.60,
        ("ADM", "NUR"): 0.10, ("ADM", "MED"): 0.10, ("ADM", "PAT"): 0.02,
        ("PAT", "PAT"): 0.03,
    }
    edges, weight = [], []
    for u in range(75):
        for v in range(u + 1, 75):
            key = (roles[u], roles[v])
            p = contact_prob.get(key, contact_prob.get(key[::-1], 0.0))
            if rng.random() < p:
                edges.append([u, v])
                weight.append(int(rng.geometric(1 / 25)))   # mean about 25 intervals
    return Ward(list(range(75)), roles, np.array(edges, dtype=np.int64),
                np.array(weight, dtype=np.int64))
