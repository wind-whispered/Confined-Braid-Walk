"""Exact and coarse-grained models used in the confined-braid analysis."""

__version__ = "1.0.0"

from .model import (
    equilibrium_word_distribution,
    knot_ensemble,
    spectral_gap,
    word_transition_matrix,
)
from .full_tree import full_tree_gap, first_branch_transition_matrix
from .canonical import b3_growth_rate
from .layered_tree import (
    layered_full_gap,
    layered_hardy_bounds,
    layered_radial_gap,
    layered_sector_spectrum,
)
from .braid_group import (
    check_b3_compact_key,
    braid_spectral_summary,
    enumerate_braid_ball,
)

__all__ = [
    "equilibrium_word_distribution",
    "knot_ensemble",
    "spectral_gap",
    "word_transition_matrix",
    "full_tree_gap",
    "first_branch_transition_matrix",
    "b3_growth_rate",
    "layered_full_gap",
    "layered_hardy_bounds",
    "layered_radial_gap",
    "layered_sector_spectrum",
    "check_b3_compact_key",
    "braid_spectral_summary",
    "enumerate_braid_ball",
]
