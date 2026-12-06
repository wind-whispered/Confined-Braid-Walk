"""Small canonical-braid prototypes used to audit representation dependence.

Only the classical Garside factor automaton for positive factors of ``B3`` is
implemented.  It establishes shell growth for a bounded Garside ``Delta``
exponent; it does
not yet implement the physical marked-end transition operator or knot closure.
"""

from __future__ import annotations

from math import log

import numpy as np
import pandas as pd
from scipy.special import logsumexp


B3_FACTORS: tuple[str, ...] = ("sigma_1", "sigma_2", "sigma_1 sigma_2", "sigma_2 sigma_1")


def b3_garside_adjacency() -> np.ndarray:
    """Left-weighted adjacency for the four proper classical simple factors."""
    return np.array(
        [
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 1, 0, 1],
            [1, 0, 1, 0],
        ],
        dtype=np.int64,
    )


def b3_growth_rate() -> float:
    """Perron--Frobenius growth rate of the proper-factor automaton."""
    values = np.linalg.eigvals(b3_garside_adjacency())
    return float(np.max(np.real_if_close(values).real))


def b3_canonical_shell_counts(max_length: int, delta_power_cap: int = 0) -> np.ndarray:
    """Count canonical factor strings with ``|Delta exponent| <= cap``.

    Bounding the Garside ``Delta`` exponent is essential: canonical factor
    length alone leaves infinitely many normal forms.  In ``B3``, ``Delta**2``
    generates the centre, but the normal-form exponent of ``Delta`` itself is
    an arbitrary integer.
    """
    if max_length < 0:
        raise ValueError("max_length must be non-negative")
    if delta_power_cap < 0:
        raise ValueError("delta_power_cap must be non-negative")
    delta_choices = 2 * delta_power_cap + 1
    counts = np.zeros(max_length + 1, dtype=object)
    counts[0] = delta_choices
    if max_length == 0:
        return counts
    adjacency = b3_garside_adjacency().astype(object)
    vector = np.ones(len(B3_FACTORS), dtype=object)
    counts[1] = delta_choices * int(vector.sum())
    for length in range(2, max_length + 1):
        vector = vector @ adjacency
        counts[length] = delta_choices * int(vector.sum())
    return counts


def b3_weighted_shell_distribution(
    max_length: int,
    alpha: float,
    delta_power_cap: int = 0,
) -> pd.DataFrame:
    """Normalized entropy--penalty law for bounded ``B3`` canonical shells."""
    counts = b3_canonical_shell_counts(max_length, delta_power_cap)
    lengths = np.arange(max_length + 1, dtype=int)
    log_counts = np.log(np.asarray(counts, dtype=float))
    log_weights = log_counts - alpha * lengths
    probability = np.exp(log_weights - logsumexp(log_weights))
    return pd.DataFrame(
        {
            "canonical_length": lengths,
            "shell_count": [int(value) for value in counts],
            "alpha": alpha,
            "growth_rate": b3_growth_rate(),
            "critical_alpha": log(b3_growth_rate()),
            "delta_power_cap": delta_power_cap,
            "probability": probability,
        }
    )
