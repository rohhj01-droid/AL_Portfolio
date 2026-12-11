"""Correctness checks. Run with:  python -m pytest -q"""
import itertools

import numpy as np

from algorithms import Counted, brute_force, celf, greedy
from data import Ward, load_edge_list, load_ward, make_standin_ward, make_toy_ward
from make_animation import blocked_attempts, infection_steps
from run_celf_trace import celf_trace
from simulate import Worlds, edge_probability

S_, A_, T_, B_ = 0, 1, 2, 3          # node indices in the 4-person example


def exact_averted(ward, beta, S):
    """Exact f(S) by listing all 2^m live-edge worlds (tiny graphs only)."""
    p = edge_probability(ward.weight, beta)

    def sigma(vacc):
        alive = [v for v in range(ward.n) if v not in vacc]
        total = 0.0
        for live in itertools.product([0, 1], repeat=ward.m):
            prob = np.prod([p[e] if live[e] else 1 - p[e] for e in range(ward.m)])
            parent = {v: v for v in alive}

            def find(x):
                while parent[x] != x:
                    x = parent[x]
                return x
            for e, (u, v) in enumerate(ward.edges):
                if live[e] and u in parent and v in parent:
                    parent[find(u)] = find(v)
            sizes = {}
            for v in alive:
                sizes[find(v)] = sizes.get(find(v), 0) + 1
            total += prob * sum(c * c for c in sizes.values()) / len(alive)
        return total

    return sigma(set()) - sigma(set(S))


def test_counterexample_with_certain_transmission():
    w = Worlds(make_toy_ward(), beta=1.0, R=5)        # every contact transmits
    assert w.sigma0 == 4
    assert w.averted([A_]) == 1 and w.averted([B_]) == 1
    assert w.averted([A_, B_]) == 3
    # the second dose helps MORE than the first: no diminishing returns
    assert w.averted([A_, B_]) - w.averted([B_]) > w.averted([A_])


def test_counterexample_matches_exact_values_at_half():
    toy = make_toy_ward()
    first = exact_averted(toy, 0.5, [A_])
    second = exact_averted(toy, 0.5, [A_, B_]) - exact_averted(toy, 0.5, [B_])
    assert round(first, 3) == 0.729 and round(second, 3) == 0.833
    w = Worlds(toy, beta=0.5, R=40_000, seed=1)          # Monte Carlo agrees
    assert abs(w.averted([A_]) - first) < 0.02
    assert abs(w.averted([A_, B_]) - w.averted([B_]) - second) < 0.02


def test_six_ring_breaks_diminishing_returns_for_either_first_case_rule():
    """The 4-person example needs our rule (first case = random unvaccinated
    person). If the first case can be anyone, its two gains tie at p = 1, but
    a ring of two patient pairs joined by nurses a and b still breaks it."""
    def gains(ward, a, b, anyone):
        w = Worlds(ward, beta=1.0, R=3)                  # every contact transmits
        n = ward.n

        def sigma(S):                                    # anyone: a vaccinated first case infects no one
            return w.outbreak_size(S) * ((n - len(S)) / n if anyone else 1)
        return sigma([]) - sigma([b]), sigma([a]) - sigma([a, b])

    assert gains(make_toy_ward(), A_, B_, anyone=False) == (1, 2)
    assert np.allclose(gains(make_toy_ward(), A_, B_, anyone=True), (1.75, 1.75))
    ring = Ward(list(range(6)), ["PAT", "PAT", "NUR", "PAT", "PAT", "NUR"],
                np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [0, 5]]), np.ones(6, int))
    assert gains(ring, 2, 5, anyone=False) == (1, 3)
    assert np.allclose(gains(ring, 2, 5, anyone=True), (11 / 6, 17 / 6))


def test_path_closed_form():
    path = Ward([0, 1, 2], ["PAT"] * 3, np.array([[0, 1], [1, 2]]), np.ones(2, int))
    w = Worlds(path, beta=1.0, R=3)
    assert w.sigma0 == 3
    assert w.outbreak_size([1]) == 1                     # two isolated people left
    assert w.averted([1]) == 2 and w.averted([0]) == 1


def test_spread_on_toy():
    w = Worlds(make_toy_ward(), beta=1.0, R=3)
    assert w.spread([S_]) == 4 and w.spread([S_, T_]) == 4


def test_greedy_equals_brute_force_for_one_dose():
    w = Worlds(make_standin_ward(), beta=0.01, R=50)
    S, _ = greedy(w.averted, w.n, 1)
    best, value = brute_force(w.averted, w.n, 1)
    assert np.isclose(w.averted(S), value)


def test_brute_force_is_at_least_greedy():
    w = Worlds(make_standin_ward(), beta=0.01, R=30)
    S, _ = greedy(w.averted, w.n, 2)
    _, value = brute_force(w.averted, w.n, 2)
    assert value >= w.averted(S) - 1e-12


def test_celf_equals_greedy_when_diminishing_returns_hold():
    w = Worlds(make_standin_ward(), beta=0.005, R=50)
    g_obj, c_obj = Counted(w.spread), Counted(w.spread)
    S_greedy, _ = greedy(g_obj, w.n, 5)
    S_celf, _ = celf(c_obj, w.n, 5)
    assert np.isclose(w.spread(S_greedy), w.spread(S_celf))
    assert c_obj.calls < g_obj.calls


def test_loader(tmp_path):
    f = tmp_path / "contacts.dat"
    f.write_text("20\t5\t9\tNUR\tPAT\n40\t5\t9\tNUR\tPAT\n40\t9\t5\tPAT\tNUR\n"
                 "60\t7\t5\tMED\tNUR\n")
    ward = load_ward(f)
    assert ward.ids == [5, 7, 9] and ward.roles == ["NUR", "MED", "PAT"]
    weights = {tuple(e): int(x) for e, x in zip(ward.edges, ward.weight)}
    assert weights == {(0, 2): 3, (0, 1): 1}             # (5,9) three times, (5,7) once


def test_edge_list_loader(tmp_path):
    f = tmp_path / "edges.txt"
    f.write_text("# comment\n0 1\n1 0\n1 2\n2 2\n")       # duplicate direction and a self-loop
    ward = load_edge_list(f)
    assert ward.n == 3 and ward.m == 2 and set(ward.weight) == {1}


def test_celf_trace_shows_the_person_celf_misses():
    w = Worlds(make_toy_ward(), beta=1.0, R=5)
    rows = celf_trace(w.averted, w.n, 2, ids=["s", "a", "t", "b"])
    second = rows[1]
    # after s is vaccinated, t is the best next pick (gain 2), but CELF trusts
    # a's stored gain (1) and picks a without ever recomputing t
    assert second["best_pick"] == "t" and second["best_gain"] == 2
    assert second["celf_pick"] == "a" and second["celf_gain"] == 1
    assert second["best_stale"] == 1 and not second["same"]


def test_infection_steps_go_around_a_vaccinated_nurse():
    w = Worlds(make_toy_ward(), beta=1.0, R=1)          # every contact transmits
    step, parent = infection_steps(w.n, w.u, w.v, vaccinated=[A_], first=S_)
    # a is vaccinated, so the infection reaches t through the other nurse b
    assert step == {S_: 0, B_: 1, T_: 2}
    assert parent == {B_: S_, T_: B_}


def test_blocked_attempts_show_where_the_vaccine_stopped_it():
    w = Worlds(make_toy_ward(), beta=1.0, R=1)          # every contact transmits
    step, _ = infection_steps(w.n, w.u, w.v, vaccinated=[A_], first=S_)
    # s tries to infect a in round 1, and t tries again in round 3: both stopped by a's vaccine
    assert blocked_attempts(w.u, w.v, [A_], step) == [(1, S_, A_), (3, T_, A_)]
