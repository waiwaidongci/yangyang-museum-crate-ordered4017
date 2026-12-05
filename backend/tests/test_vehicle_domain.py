"""Checks for joint tier conditioning and surplus-pad assignment."""

import itertools

import numpy as np
import pytest

from src.domain import vehicle


def brute_force(priors, counts):
    """Enumerate every realized tier vector, as the conditioning denominator."""
    marginals = [np.zeros(3) for _ in priors]
    total = 0.0
    for combo in itertools.product((0, 1, 2), repeat=len(priors)):
        if [combo.count(tier) for tier in (0, 1, 2)] != list(counts):
            continue
        weight = float(np.prod([priors[i][combo[i]] for i in range(len(priors))]))
        total += weight
        for index, tier in enumerate(combo):
            marginals[index][tier] += weight
    return [row / total for row in marginals], total


@pytest.mark.parametrize("size", range(1, 6))
def test_posterior_matches_enumeration(size):
    rng = np.random.default_rng(2929 + size)
    for _ in range(8):
        priors = [tuple(rng.dirichlet([1, 1, 1])) for _ in range(size)]
        counts = [int(rng.integers(0, size + 1)) for _ in range(3)]
        counts[0] += size - sum(counts)
        if counts[0] < 0:
            continue
        got = np.asarray(vehicle.posterior(priors, counts))
        expected, _ = brute_force(priors, counts)
        assert np.allclose(got, expected, atol=1e-9)
        assert np.allclose(got.sum(axis=0), counts, atol=1e-9)


def test_joint_probability_matches_enumeration():
    priors = [(0.2, 0.3, 0.5), (0.5, 0.4, 0.1), (0.1, 0.2, 0.7)]
    counts = (1, 1, 1)
    _, total = brute_force(priors, counts)
    assert np.isclose(vehicle.joint(priors, counts), total)


def test_counts_must_sum_to_crates():
    with pytest.raises(ValueError):
        vehicle.posterior([(0.3, 0.3, 0.4)], (1, 1, 0))


def test_counts_contradicting_estimates_are_rejected():
    with pytest.raises(ValueError):
        vehicle.posterior([(0.0, 0.5, 0.5), (0.0, 0.5, 0.5)], (1, 1, 0))


def test_allocate_matches_exhaustive_assignment():
    rng = np.random.default_rng(77)
    for _ in range(30):
        size = int(rng.integers(1, 5))
        marginals = [tuple(rng.dirichlet([1, 1, 1])) for _ in range(size)]
        available = [int(rng.integers(0, size + 1)) for _ in range(3)]
        pads = vehicle.allocate(marginals, available)
        slots = [tier + 1 for tier, count in enumerate(available) for _ in range(count)]
        placed = min(size, len(slots))
        best = 0.0
        for chosen in itertools.permutations(slots, placed):
            for crates in itertools.combinations(range(size), placed):
                for assignment in itertools.permutations(crates):
                    best = max(best, sum(
                        marginals[crate][chosen[order] - 1]
                        for order, crate in enumerate(assignment)
                    ))
        assert np.isclose(vehicle.expected_correct(marginals, pads), best)
        assert sum(1 for tier in pads if tier) == placed


def test_allocate_prefers_the_best_surplus_tier():
    marginals = [(0.05, 0.9, 0.05), (0.6, 0.35, 0.05), (0.1, 0.1, 0.8)]
    pads = vehicle.allocate(marginals, [1, 1, 1])
    assert pads == [2, 1, 3]
    assert vehicle.expected_correct(marginals, pads) == pytest.approx(0.9 + 0.6 + 0.8)


def test_unpadded_crates_are_chosen_by_probability():
    marginals = [(0.9, 0.05, 0.05), (0.1, 0.1, 0.8), (0.2, 0.7, 0.1)]
    pads = vehicle.allocate(marginals, [0, 1, 1])
    assert pads[1] == 3
    assert pads[2] == 2
    assert pads[0] == 0
