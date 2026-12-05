"""Joint tier probabilities for one touring vehicle with a lost crate cross-reference.

The vehicle was stocked with pad sets according to the approved three-tier
probabilities: every loaded crate carries one vector.  The crate-number
cross-reference was lost, so a crate is linked to its measured tier only through
that vector.  The vectors are treated as independent estimates and conditioned
on the measured number of crates in each tier across the whole vehicle.

Sealed crates keep the pad that travelled with them and are not tier evidence.
Surplus sets are assigned to unsealed crates so the expected number of crates
wearing the correct thickness is maximal.  A late measurement is truth even
when it differs from the pad already issued; the vehicle probabilities are then
recomputed and the remaining sets reassigned.
"""

import math

import numpy as np
from scipy.optimize import linear_sum_assignment

THICKNESSES = {1: 12, 2: 20, 3: 32}
MAX_CRATES = 300


def _limits(counts, size):
    counts = [int(value) for value in counts]
    if any(value < 0 for value in counts):
        raise ValueError("Vehicle tier counts cannot be negative.")
    if sum(counts) != size:
        raise ValueError("Vehicle tier counts must sum to the number of crates.")
    if size > MAX_CRATES:
        raise ValueError(f"A vehicle accepts at most {MAX_CRATES} crates.")
    return tuple(counts)


def _multiply(grid, probabilities, degree, limits):
    """Multiply a homogeneous polynomial by one crate's tier polynomial.

    ``grid[a, b]`` is the coefficient of x**a * y**b for a polynomial whose x, y
    and z exponents always sum to ``degree - 1``; the z exponent is recovered
    from the other two.  Products outside the vehicle counts are dropped.
    """
    n1, n2, n3 = limits
    out = np.zeros_like(grid)
    p1, p2, p3 = probabilities
    if p1:
        out[1:, :] += p1 * grid[:-1, :]
    if p2:
        out[:, 1:] += p2 * grid[:, :-1]
    if p3:
        out += p3 * grid
    first = np.arange(n1 + 1)[:, None]
    second = np.arange(n2 + 1)[None, :]
    third = degree - first - second
    out *= (third >= 0) & (third <= n3)
    return out


def _coefficient(front, back, target):
    """Coefficient of x**a * y**b in the product of two such polynomials."""
    m1, m2 = target[0], target[1]
    low = max(0, m2 - (back.shape[1] - 1))
    high = min(m2, front.shape[1] - 1)
    if high < low:
        return 0.0
    total = 0.0
    for a1 in range(max(0, m1 - (back.shape[0] - 1)), min(m1, front.shape[0] - 1) + 1):
        total += float(np.dot(front[a1, low:high + 1],
                              back[m1 - a1, m2 - high:m2 - low + 1][::-1]))
    return total


def _identity(limits):
    grid = np.zeros((limits[0] + 1, limits[1] + 1))
    grid[0, 0] = 1.0
    return grid


def _normalized(grid):
    """Rescale a polynomial grid so its largest coefficient is one.

    Prefix and suffix factors are only ever combined inside one crate's weight,
    so a common scale cancels in the per-crate normalization.  Keeping the grids
    near one prevents underflow on long vehicles without changing the answer.
    """
    scale = float(grid.max())
    if scale <= 0.0 or not math.isfinite(scale):
        return grid, 0.0
    return grid / scale, scale


def joint(priors, counts):
    """Probability that the independent estimates realize exactly these counts."""
    limits = _limits(counts, len(priors))
    grid = _identity(limits)
    for index, probabilities in enumerate(priors, start=1):
        grid = _multiply(grid, probabilities, index, limits)
    return float(grid[limits[0], limits[1]])


def posterior(priors, counts):
    """Condition independent tier estimates on the whole-vehicle tier counts.

    ``priors`` holds one three-element probability vector per crate; ``counts``
    is the measured number of crates in tiers 1, 2 and 3.  Returns the posterior
    marginal vector of every crate, in input order.
    """
    limits = _limits(counts, len(priors))
    size = len(priors)
    if size == 0:
        return []
    prefixes = [_identity(limits)]
    for index, probabilities in enumerate(priors, start=1):
        prefixes.append(_normalized(_multiply(prefixes[-1], probabilities, index, limits))[0])
    total = float(prefixes[-1][limits[0], limits[1]])
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("Vehicle tier counts contradict the approved tier estimates.")

    suffix = _identity(limits)
    answer = [None] * size
    for index in range(size - 1, -1, -1):
        weights = []
        for tier in (1, 2, 3):
            target = (limits[0] - (tier == 1), limits[1] - (tier == 2), limits[2] - (tier == 3))
            if min(target) < 0:
                weights.append(0.0)
                continue
            weight = float(priors[index][tier - 1]) * _coefficient(prefixes[index], suffix, target)
            weights.append(max(0.0, weight))
        scale = math.fsum(weights)
        if scale <= 0.0 or not math.isfinite(scale):
            answer[index] = [0.0, 0.0, 0.0]
        else:
            answer[index] = [weight / scale for weight in weights]
        suffix = _normalized(_multiply(suffix, priors[index], size - index, limits))[0]
    return answer


def allocate(marginals, available):
    """Assign pad thicknesses to crates so expected correct fits are maximal.

    ``available`` counts the surplus sets by tier (1, 2, 3).  Every crate gets
    at most one pad and every pad is used at most once; a crate without a pad
    or an unused pad is a zero-cost dummy in the assignment matrix.  Returns a
    tier per crate, or 0 when no surplus set was assigned.
    """
    crates = len(marginals)
    stock = [max(0, int(value)) for value in available]
    slots = [tier for tier, count in zip((1, 2, 3), stock) for _ in range(count)]
    chosen = [0] * crates
    if crates == 0 or not slots:
        return chosen
    size = max(crates, len(slots))
    costs = np.zeros((size, size))
    for row in range(crates):
        probabilities = marginals[row]
        for column in range(len(slots)):
            costs[row, column] = -float(probabilities[slots[column] - 1])
    rows, columns = linear_sum_assignment(costs)
    for row, column in zip(rows, columns):
        if row < crates and column < len(slots):
            chosen[row] = slots[column]
    return chosen


def expected_correct(marginals, pads):
    """Expected number of crates whose assigned pad matches their tier."""
    return math.fsum(
        float(marginals[index][tier - 1])
        for index, tier in enumerate(pads) if tier
    )
