"""Independent Cascade (IC) simulation with pre-sampled live-edge "worlds".

Idea (Kempe et al. 2003): instead of flipping coins during every simulation,
flip the coin of every contact once in advance. One set of coin flips is one
possible outbreak "world". In a world, a person gets infected exactly when
they are connected to the index case through live edges, so the outbreak size
is the size of the index case's connected component.

All methods are evaluated on the same worlds (common random numbers), so the
differences come from the algorithms and not from luck in the simulation.

Speed trick: the R worlds are stored as one big graph with R*n nodes (world r
uses node ids r*n ... r*n + n - 1). One call to SciPy's connected_components
then handles all worlds at once.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def edge_probability(weight, beta):
    """p_uv = 1 - (1 - beta)^w: the chance that at least one of the w contact
    intervals transmits the infection, if each interval transmits with beta."""
    return 1.0 - (1.0 - beta) ** weight


class Worlds:
    """R pre-sampled live-edge worlds for one transmission level beta.

    Using the same seed for different beta values reuses the same random
    numbers, so a larger beta can only add live edges (handy for calibration).
    """

    def __init__(self, ward, beta, R, seed=0):
        self.n, self.R, self.beta = ward.n, R, beta
        rng = np.random.default_rng(seed)
        uniforms = rng.random((R, ward.m))
        live = uniforms < edge_probability(ward.weight, beta)[None, :]
        world, edge = np.nonzero(live)
        self.u = ward.edges[edge, 0].astype(np.int32)       # endpoint in the ward
        self.v = ward.edges[edge, 1].astype(np.int32)
        offset = (world * self.n).astype(np.int32)
        self.u_all = self.u + offset                         # endpoint in the big graph
        self.v_all = self.v + offset
        self.size = R * self.n
        self.sigma0 = self.outbreak_size([])                 # no one vaccinated
        self._labels0 = None

    def _components(self, vaccinated):
        """Component label of every node in every world, after removing the
        vaccinated people (a removed person becomes an isolated node)."""
        keep = ~(vaccinated[self.u] | vaccinated[self.v])
        A = coo_matrix((np.ones(keep.sum(), dtype=np.int8),
                        (self.u_all[keep], self.v_all[keep])),
                       shape=(self.size, self.size))
        _, labels = connected_components(A, directed=False)
        return labels

    def outbreak_size(self, S):
        """sigma(S): expected number of infected people when S is vaccinated and
        the index case is a random unvaccinated person.

        In one world, the index case lands in component c with probability
        |c| / (n - |S|) and then infects |c| people, so the expected size is
        sum_c |c|^2 / (n - |S|). We average this over the R worlds."""
        vaccinated = np.zeros(self.n, dtype=bool)
        vaccinated[list(S)] = True
        labels = self._components(vaccinated)
        alive = np.tile(~vaccinated, self.R)
        sizes = np.bincount(labels[alive]).astype(np.int64)
        return float((sizes ** 2).sum()) / (self.R * (self.n - len(S)))

    def averted(self, S):
        """f(S) = sigma(empty set) - sigma(S): expected infections prevented."""
        if len(S) == 0:
            return 0.0
        return self.sigma0 - self.outbreak_size(S)

    def attack_rate(self):
        """Expected fraction of the ward infected when no one is vaccinated."""
        return self.sigma0 / self.n

    def spread(self, S):
        """Control objective (superspreader / influence maximization): expected
        number of people infected when everyone in S is an index case and no
        one is vaccinated. This one HAS diminishing returns (submodular)."""
        if len(S) == 0:
            return 0.0
        if self._labels0 is None:
            self._labels0 = self._components(np.zeros(self.n, dtype=bool))
            self._sizes0 = np.bincount(self._labels0)
        nodes = np.asarray(list(S))[None, :] + (np.arange(self.R) * self.n)[:, None]
        labels = np.sort(self._labels0[nodes], axis=1)        # shape (R, |S|)
        first = np.ones(labels.shape, dtype=bool)              # count each component once
        first[:, 1:] = labels[:, 1:] != labels[:, :-1]
        return float(self._sizes0[labels][first].sum()) / self.R


def calibrate_beta(ward, target_rate, R=500, seed=12345, steps=40):
    """Find beta so that, without vaccination, about target_rate of the ward
    gets infected. Bisection works because the attack rate grows with beta."""
    lo, hi = 1e-7, 1.0
    for _ in range(steps):
        mid = (lo * hi) ** 0.5                                 # bisection on a log scale
        if Worlds(ward, mid, R, seed).attack_rate() < target_rate:
            lo = mid
        else:
            hi = mid
    return hi
