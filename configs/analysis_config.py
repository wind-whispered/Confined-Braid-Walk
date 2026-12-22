"""Central configuration for the confined-braid analysis and figures.

Edit this file to change model parameters, colours, typography, dimensions,
resolution, seeds, and output locations.  Widths are specified in millimetres
and converted to inches only at render time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Paths:
    root: Path = ROOT
    processed_data: Path = ROOT / "data" / "processed"
    tables: Path = ROOT / "results" / "tables"
    figure_pdf: Path = ROOT / "results" / "figures" / "pdf"
    figure_png: Path = ROOT / "results" / "figures" / "png"


@dataclass(frozen=True)
class FigureStyle:
    # Requested Nature-portfolio dimensions.
    width_large_mm: float = 190.0
    width_medium_mm: float = 140.0
    width_small_mm: float = 85.0
    height_fig1_mm: float = 145.0
    height_fig2_mm: float = 145.0
    height_fig3_mm: float = 140.0
    height_fig4_mm: float = 125.0
    height_figs1_mm: float = 67.0
    height_figs2_mm: float = 70.0
    height_figs3_mm: float = 95.0
    height_figs4_mm: float = 72.0
    height_figs5_mm: float = 72.0
    height_figs6_mm: float = 82.0
    height_figs7_mm: float = 72.0
    dpi: int = 600
    font_family: str = "Arial"
    font_size: float = 7.5
    label_size: float = 8.0
    title_size: float = 8.5
    panel_label_size: float = 10.0
    line_width: float = 1.25
    axis_line_width: float = 0.65
    tick_width: float = 0.65
    tick_length: float = 3.0
    marker_size: float = 4.2
    cap_size: float = 2.5
    legend_size: float = 7.0
    pdf_fonttype: int = 42
    ps_fonttype: int = 42
    transparent: bool = False
    # Colour-blind-safe, restrained Nature-style palette.
    navy: str = "#355C8A"
    blue: str = "#4C78A8"
    cyan: str = "#5AA6A6"
    teal: str = "#2A9D8F"
    orange: str = "#E07A5F"
    vermillion: str = "#C8553D"
    gold: str = "#D6A83D"
    purple: str = "#7A6FA8"
    charcoal: str = "#333333"
    mid_grey: str = "#777777"
    light_grey: str = "#D9D9D9"
    pale_blue: str = "#DCE8F2"
    pale_orange: str = "#F4DDD5"
    pale_teal: str = "#D9ECE8"


@dataclass(frozen=True)
class WordModel:
    n_strands: int = 4
    cap: int = 24
    laziness: float = 0.5
    alpha_offset: float = 0.65
    evolution_events: int = 450
    evolution_points: int = 180
    gap_caps: tuple[int, ...] = (8, 12, 16, 24, 32, 48)
    gap_strands: tuple[int, ...] = (2, 3, 4, 6, 8)
    heatmap_strands: tuple[int, ...] = tuple(range(2, 11))
    heatmap_alpha_min: float = 0.0
    heatmap_alpha_max: float = 3.2
    heatmap_alpha_points: int = 161


@dataclass(frozen=True)
class FullTreeModel:
    """Parameters for the exact full-tree spectral decomposition."""

    n_strands: int = 4
    laziness: float = 0.5
    alpha_offset: float = 0.65
    caps: tuple[int, ...] = (4, 6, 8, 10, 12, 16, 20, 24, 28, 32)
    memory_caps: tuple[int, ...] = (8, 12, 16, 20)
    memory_points: int = 150
    memory_scaled_time_max: float = 8.0
    validation_spectrum_cap: int = 4


@dataclass(frozen=True)
class CanonicalB3Model:
    """Bounded-Delta-exponent classical Garside prototype for B3."""

    max_length: int = 24
    delta_power_cap: int = 4
    alpha_offset: float = 0.45


@dataclass(frozen=True)
class LayeredTreeModel:
    """Robustness sweep for level-dependent spherically symmetric trees."""

    caps: tuple[int, ...] = (6, 8, 12, 16, 24, 32, 48, 64, 96, 128)
    alpha_offset: float = 0.45
    laziness: float = 0.5
    # Each entry is (label, root degree, repeating interior branching pattern).
    profiles: tuple[tuple[str, int, tuple[int, ...]], ...] = (
        ("regular", 6, (5,)),
        ("alternating", 6, (3, 7)),
        ("period-3", 6, (2, 5, 9)),
        ("period-7 motif", 6, (3, 4, 7, 5, 2, 8, 6)),
    )
    # Fixed-seed non-periodic stress test for the exact finite-M Hardy law.
    disordered_profile_count: int = 32
    disordered_caps: tuple[int, ...] = (16, 32, 64, 96)
    disordered_seed: int = 20260821
    disordered_branch_min: int = 2
    disordered_branch_max: int = 9
    monte_carlo_cap: int = 7
    monte_carlo_trajectories: int = 8000
    monte_carlo_scaled_time_max: float = 3.0
    monte_carlo_points: int = 25
    monte_carlo_seed: int = 20260803
    monte_carlo_seeds: tuple[int, ...] = tuple(range(20260803, 20260811))
    # Profile/case pairs fixed before the expanded validation was run.
    monte_carlo_scenarios: tuple[tuple[str, str], ...] = (
        ("regular", "outward"),
        ("alternating", "critical"),
        ("period-3", "inward"),
        ("period-7 motif", "outward"),
    )


@dataclass(frozen=True)
class BraidGroupModel:
    """Exact Cayley-ball calculations on algebraic B3 and B4."""

    b3_caps: tuple[int, ...] = (4, 6, 8, 10, 12, 14)
    b4_caps: tuple[int, ...] = (3, 4, 5, 6, 7, 8)
    alpha_offset: float = 0.40
    laziness: float = 0.5
    eigenpairs: int = 10
    eig_tolerance: float = 2.0e-10
    # Comparable-state-budget balls for generator/boundary robustness.
    robustness_balls: tuple[tuple[int, str, int], ...] = (
        (3, "artin", 12),
        (3, "bkl", 11),
        (4, "artin", 8),
        (4, "bkl", 6),
    )
    boundary_rules: tuple[str, ...] = (
        "generator-reflecting",
        "induced-neighbour",
    )
    tolerance_sweep: tuple[float, ...] = (1.0e-8, 2.0e-10, 1.0e-11)


@dataclass(frozen=True)
class KnotEnsemble:
    # Number of unoriented prime-knot types, mirror images not distinguished.
    # The unknot is included as the single c=0 state.
    prime_counts: dict[int, int] = field(
        default_factory=lambda: {
            0: 1,
            3: 1,
            4: 1,
            5: 2,
            6: 3,
            7: 7,
            8: 21,
            9: 49,
            10: 165,
            11: 552,
            12: 2176,
        }
    )
    alpha_reference: float = 0.82
    alpha_min: float = 0.35
    alpha_max: float = 1.80
    alpha_points: int = 240
    crossing_caps: tuple[int, ...] = (7, 9, 12)
    laziness: float = 0.5


@dataclass(frozen=True)
class PublishedData:
    # Raymer & Smith, PNAS 104, 16432-16437 (2007), Table 1.
    # Each percentage was reported from 200 independent trials.
    # x is reconstructed as percentage * 200 and therefore inherits the
    # rounding precision of the published table.
    raymer_table: tuple[tuple[float, float, int, int], ...] = (
        (0.10, 10.0, 52, 200),
        (0.10, 30.0, 60, 200),
        (0.15, 10.0, 100, 200),
        (0.15, 30.0, 148, 200),
        (0.30, 10.0, 110, 200),
        (0.30, 30.0, 126, 200),
    )
    profile_points: int = 500
    profile_confidence: float = 0.95


@dataclass(frozen=True)
class Analysis:
    # Legacy global seed retained for backward compatibility.  The Nature
    # Communications Monte Carlo validation has its own explicit seed above.
    seed: int = 20260802
    word: WordModel = field(default_factory=WordModel)
    full_tree: FullTreeModel = field(default_factory=FullTreeModel)
    canonical_b3: CanonicalB3Model = field(default_factory=CanonicalB3Model)
    layered_tree: LayeredTreeModel = field(default_factory=LayeredTreeModel)
    braid_group: BraidGroupModel = field(default_factory=BraidGroupModel)
    knot: KnotEnsemble = field(default_factory=KnotEnsemble)
    published: PublishedData = field(default_factory=PublishedData)


PATHS = Paths()
STYLE = FigureStyle()
ANALYSIS = Analysis()
