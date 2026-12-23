"""Sparse Epi-Cens (v6.2): Strictly convex Boolean-lattice epistasis inference."""

from .solver import (
    SparseEpiCensSolver,
    SparseMultiLayerBooleanSolver,
    build_W_sparse,
    fit_isotonic_pava,
    fit_sparse_epicens_cv,
    predict_isotonic,
)

__version__ = "6.2.0"

__all__ = [
    "__version__",
    "build_W_sparse",
    "SparseMultiLayerBooleanSolver",
    "SparseEpiCensSolver",
    "fit_sparse_epicens_cv",
    "fit_isotonic_pava",
    "predict_isotonic",
]
