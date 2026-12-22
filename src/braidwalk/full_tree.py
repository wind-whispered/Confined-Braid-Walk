"""Exact spectral reduction of the truncated freely reduced word tree.

The radial birth--death chain in :mod:`braidwalk.model` retains only word
length.  This module keeps the slow non-radial sectors of the complete rooted
tree without constructing its exponentially large transition matrix.

For an alphabet of ``q=2(n-1)`` signed symbols, the root has ``q`` children
and every non-root interior vertex has ``b=q-1`` children.  A Metropolis
proposal traverses a parent edge with probability ``d`` and all child edges
with total probability ``u``.  Automorphisms of the rooted tree split the
spectrum into one radial Jacobi matrix and Dirichlet-at-the-parent angular
Jacobi matrices.  The longest angular sector has depth ``M`` and controls the
full spectral gap by Cauchy interlacing.

This remains a free-word surrogate.  It is not a canonical braid-group or
physical-knot transition operator.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, exp, pi, sqrt
from typing import Iterable

import numpy as np
from scipy.linalg import eigvalsh_tridiagonal

from .model import equilibrium_word_distribution, signed_generator_count


@dataclass(frozen=True)
class TreeRates:
    """Accepted one-step probabilities for a non-root interior vertex."""

    q: int
    branching: int
    up_edge: float
    up_total: float
    down: float
    ratio: float
    laziness: float
    alpha: float


def tree_rates(n_strands: int, alpha: float, laziness: float = 0.5) -> TreeRates:
    """Return exact accepted edge probabilities of the lazy Metropolis walk."""
    if not 0.0 <= laziness < 1.0:
        raise ValueError("laziness must lie in [0, 1)")
    q = signed_generator_count(n_strands)
    branching = q - 1
    up_accept = min(1.0, exp(-alpha))
    down_accept = min(1.0, exp(alpha))
    mobile = 1.0 - laziness
    up_edge = mobile * up_accept / q
    up_total = branching * up_edge
    down = mobile * down_accept / q
    ratio = up_total / down
    return TreeRates(
        q=q,
        branching=branching,
        up_edge=up_edge,
        up_total=up_total,
        down=down,
        ratio=ratio,
        laziness=laziness,
        alpha=alpha,
    )


def angular_sector_tridiagonal(
    n_strands: int,
    depth: int,
    alpha: float,
    laziness: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric Jacobi data for a depth-``depth`` angular sector.

    The sector has a Dirichlet boundary at its parent and a reflecting leaf.
    It is similar to the corresponding non-symmetric Markov restriction, so
    its eigenvalues are unchanged.
    """
    if depth < 1:
        raise ValueError("depth must be positive")
    rates = tree_rates(n_strands, alpha, laziness)
    diagonal = np.full(depth, 1.0 - rates.down - rates.up_total, dtype=float)
    diagonal[-1] = 1.0 - rates.down
    off_diagonal = np.full(
        max(depth - 1, 0), sqrt(rates.down * rates.up_total), dtype=float
    )
    return diagonal, off_diagonal


def angular_sector_matrix(
    n_strands: int,
    depth: int,
    alpha: float,
    laziness: float = 0.5,
) -> np.ndarray:
    """Return the dense symmetric angular-sector Jacobi matrix."""
    diagonal, off_diagonal = angular_sector_tridiagonal(
        n_strands, depth, alpha, laziness
    )
    matrix = np.diag(diagonal)
    if depth > 1:
        matrix += np.diag(off_diagonal, 1) + np.diag(off_diagonal, -1)
    return matrix


def radial_sector_matrix(
    n_strands: int,
    cap: int,
    alpha: float,
    laziness: float = 0.5,
) -> np.ndarray:
    """Symmetric Jacobi matrix similar to the exact radial transition matrix."""
    if cap < 1:
        raise ValueError("cap must be positive")
    rates = tree_rates(n_strands, alpha, laziness)
    diagonal = np.full(cap + 1, 1.0 - rates.down - rates.up_total, dtype=float)
    diagonal[0] = 1.0 - rates.q * rates.up_edge
    diagonal[-1] = 1.0 - rates.down
    off_diagonal = np.full(cap, sqrt(rates.down * rates.up_total), dtype=float)
    off_diagonal[0] = sqrt(rates.down * rates.q * rates.up_edge)
    matrix = np.diag(diagonal)
    matrix += np.diag(off_diagonal, 1) + np.diag(off_diagonal, -1)
    return matrix


def largest_angular_eigenvalue(
    n_strands: int,
    cap: int,
    alpha: float,
    laziness: float = 0.5,
) -> float:
    """Largest eigenvalue of the longest non-radial sector."""
    diagonal, off_diagonal = angular_sector_tridiagonal(
        n_strands, cap, alpha, laziness
    )
    if cap == 1:
        return float(diagonal[0])
    value = eigvalsh_tridiagonal(
        diagonal,
        off_diagonal,
        select="i",
        select_range=(cap - 1, cap - 1),
        check_finite=True,
    )[0]
    return float(value)


def full_tree_gap(
    n_strands: int,
    cap: int,
    alpha: float,
    laziness: float = 0.5,
) -> float:
    """Exact full-tree spectral gap from the slowest angular sector."""
    return float(1.0 - largest_angular_eigenvalue(n_strands, cap, alpha, laziness))


def critical_full_tree_gap(
    n_strands: int,
    cap: int,
    laziness: float = 0.5,
) -> float:
    """Closed-form full gap at ``alpha=log(q-1)``."""
    rates = tree_rates(n_strands, np.log(signed_generator_count(n_strands) - 1), laziness)
    theta = pi / (2 * cap + 1)
    return float(2.0 * rates.down * (1.0 - cos(theta)))


def full_tree_gap_asymptotic(
    n_strands: int,
    cap: int,
    alpha: float,
    laziness: float = 0.5,
    critical_tolerance: float = 1e-12,
) -> float:
    """Leading large-``M`` gap in the inward, critical and outward regimes."""
    rates = tree_rates(n_strands, alpha, laziness)
    if abs(rates.ratio - 1.0) <= critical_tolerance:
        return critical_full_tree_gap(n_strands, cap, laziness)
    if rates.ratio < 1.0:
        return float((sqrt(rates.down) - sqrt(rates.up_total)) ** 2)
    return float(
        rates.down
        * (rates.ratio - 1.0) ** 2
        * rates.ratio ** (-(cap + 1))
    )


def sector_spectrum(
    n_strands: int,
    cap: int,
    alpha: float,
    laziness: float = 0.5,
) -> list[dict[str, float | int | str]]:
    """Return all distinct spectral sectors and their exact multiplicities."""
    if cap < 1:
        raise ValueError("cap must be positive")
    rates = tree_rates(n_strands, alpha, laziness)
    rows: list[dict[str, float | int | str]] = []
    radial_values = np.linalg.eigvalsh(radial_sector_matrix(n_strands, cap, alpha, laziness))
    for rank, value in enumerate(radial_values):
        rows.append(
            {
                "sector": "radial",
                "sector_depth": cap + 1,
                "eigen_rank": rank,
                "eigenvalue": float(value),
                "multiplicity": 1,
            }
        )

    for depth in range(1, cap + 1):
        if depth == cap:
            multiplicity = rates.q - 1
        else:
            parent_depth = cap - depth
            multiplicity = (
                rates.q
                * rates.branching ** (parent_depth - 1)
                * (rates.branching - 1)
            )
        if multiplicity == 0:
            continue
        diagonal, off_diagonal = angular_sector_tridiagonal(
            n_strands, depth, alpha, laziness
        )
        values = eigvalsh_tridiagonal(diagonal, off_diagonal)
        for rank, value in enumerate(values):
            rows.append(
                {
                    "sector": "angular",
                    "sector_depth": depth,
                    "eigen_rank": rank,
                    "eigenvalue": float(value),
                    "multiplicity": int(multiplicity),
                }
            )
    return rows


def full_tree_state_count(n_strands: int, cap: int) -> int:
    """Number of freely reduced words of length at most ``cap``."""
    rates = tree_rates(n_strands, alpha=0.0, laziness=0.5)
    if rates.branching == 1:
        return 1 + rates.q * cap
    return 1 + rates.q * (rates.branching**cap - 1) // (rates.branching - 1)


def explicit_full_tree_transition_matrix(
    n_strands: int,
    cap: int,
    alpha: float,
    laziness: float = 0.5,
) -> np.ndarray:
    """Construct the exponentially large tree matrix for small validation cases."""
    if cap < 1:
        raise ValueError("cap must be positive")
    rates = tree_rates(n_strands, alpha, laziness)
    level_sizes = [1] + [rates.q * rates.branching ** (level - 1) for level in range(1, cap + 1)]
    offsets = np.cumsum([0] + level_sizes[:-1]).tolist()
    size = int(sum(level_sizes))
    matrix = np.zeros((size, size), dtype=float)
    for level in range(1, cap + 1):
        for local_index in range(level_sizes[level]):
            child = offsets[level] + local_index
            if level == 1:
                parent = 0
            else:
                parent = offsets[level - 1] + local_index // rates.branching
            matrix[parent, child] = rates.up_edge
            matrix[child, parent] = rates.down
    np.fill_diagonal(matrix, 1.0 - matrix.sum(axis=1))
    return matrix


def first_branch_transition_matrix(
    n_strands: int,
    cap: int,
    alpha: float,
    laziness: float = 0.5,
) -> np.ndarray:
    """Exact lumped chain retaining length and the first-symbol branch.

    State zero is the root.  The remaining states are ordered by first branch
    and then by depths ``1..cap``.  This quotient retains the slowest angular
    sector and therefore has the same spectral gap as the complete word tree.
    """
    if cap < 1:
        raise ValueError("cap must be positive")
    rates = tree_rates(n_strands, alpha, laziness)
    size = 1 + rates.q * cap
    matrix = np.zeros((size, size), dtype=float)

    def index(branch: int, depth: int) -> int:
        return 1 + branch * cap + (depth - 1)

    for branch in range(rates.q):
        matrix[0, index(branch, 1)] = rates.up_edge
        for depth in range(1, cap + 1):
            here = index(branch, depth)
            parent = 0 if depth == 1 else index(branch, depth - 1)
            matrix[here, parent] = rates.down
            if depth < cap:
                matrix[here, index(branch, depth + 1)] = rates.up_total
    np.fill_diagonal(matrix, 1.0 - matrix.sum(axis=1))
    return matrix


def first_branch_stationary(
    n_strands: int,
    cap: int,
    alpha: float,
) -> np.ndarray:
    """Exact stationary law of the first-branch quotient."""
    q = signed_generator_count(n_strands)
    radial = equilibrium_word_distribution(n_strands, cap, alpha)
    stationary = np.zeros(1 + q * cap, dtype=float)
    stationary[0] = radial[0]
    for branch in range(q):
        stationary[1 + branch * cap : 1 + (branch + 1) * cap] = radial[1:] / q
    return stationary


def stationary_length_branch_biased_initial(
    n_strands: int,
    cap: int,
    alpha: float,
    branch: int = 0,
) -> np.ndarray:
    """An ensemble with stationary length but all positive words in one branch."""
    q = signed_generator_count(n_strands)
    if not 0 <= branch < q:
        raise ValueError("branch index out of range")
    radial = equilibrium_word_distribution(n_strands, cap, alpha)
    initial = np.zeros(1 + q * cap, dtype=float)
    initial[0] = radial[0]
    initial[1 + branch * cap : 1 + (branch + 1) * cap] = radial[1:]
    return initial


def first_branch_length_marginal(
    distribution: np.ndarray,
    n_strands: int,
    cap: int,
) -> np.ndarray:
    """Project a first-branch distribution onto word length."""
    q = signed_generator_count(n_strands)
    distribution = np.asarray(distribution, dtype=float)
    if distribution.shape != (1 + q * cap,):
        raise ValueError("distribution has the wrong shape")
    marginal = np.zeros(cap + 1, dtype=float)
    marginal[0] = distribution[0]
    blocks = distribution[1:].reshape(q, cap)
    marginal[1:] = blocks.sum(axis=0)
    return marginal


def first_branch_contrast(n_strands: int, cap: int, branch: int = 0) -> np.ndarray:
    """Contrast equal to one on one branch and balanced over all others."""
    q = signed_generator_count(n_strands)
    if not 0 <= branch < q:
        raise ValueError("branch index out of range")
    contrast = np.zeros(1 + q * cap, dtype=float)
    for local_branch in range(q):
        value = 1.0 if local_branch == branch else -1.0 / (q - 1)
        contrast[1 + local_branch * cap : 1 + (local_branch + 1) * cap] = value
    return contrast


def evolve_reversible_distribution(
    matrix: np.ndarray,
    stationary: np.ndarray,
    initial: np.ndarray,
    events: Iterable[int],
) -> np.ndarray:
    """Evaluate ``initial @ matrix**N`` spectrally at possibly very large ``N``."""
    matrix = np.asarray(matrix, dtype=float)
    stationary = np.asarray(stationary, dtype=float)
    initial = np.asarray(initial, dtype=float)
    requested = np.asarray(list(events), dtype=np.int64)
    if requested.ndim != 1 or np.any(requested < 0):
        raise ValueError("events must be a one-dimensional non-negative sequence")
    if matrix.shape[0] != matrix.shape[1] or stationary.shape != (matrix.shape[0],):
        raise ValueError("incompatible matrix and stationary law")
    root = np.sqrt(stationary)
    symmetric = root[:, None] * matrix / root[None, :]
    if not np.allclose(symmetric, symmetric.T, atol=2e-12):
        raise ValueError("matrix is not reversible with the supplied stationary law")
    eigenvalues, eigenvectors = np.linalg.eigh((symmetric + symmetric.T) / 2.0)
    left_coefficients = (initial / root) @ eigenvectors
    output = np.empty((len(requested), matrix.shape[0]), dtype=float)
    for row, event in enumerate(requested):
        powered = np.power(np.clip(eigenvalues, -1.0, 1.0), int(event))
        state = ((left_coefficients * powered) @ eigenvectors.T) * root
        state[np.abs(state) < 5e-15] = 0.0
        state = np.maximum(state, 0.0)
        output[row] = state / state.sum()
    return output
