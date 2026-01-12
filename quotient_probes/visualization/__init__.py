"""Interactive visualizations for quotient probe analysis."""

from .mdl_boundary import (
    plot_decision_boundary,
    plot_dimension_sweep,
    plot_interactive_boundary,
)
from .symmetry_plots import (
    plot_coherence_histogram,
    plot_decomposition,
    plot_eigenspace_energy,
)
from .shape_morphing import (
    display_shape_morph,
    display_coherence_morph,
    create_shape_morph_html,
)

__all__ = [
    "plot_decision_boundary",
    "plot_interactive_boundary",
    "plot_dimension_sweep",
    "plot_decomposition",
    "plot_eigenspace_energy",
    "plot_coherence_histogram",
    "display_shape_morph",
    "display_coherence_morph",
    "create_shape_morph_html",
]
