"""HierEpi-Tobit / Sparse Epi-Cens (v7.5.0):
Hierarchical mean-centered shrinkage and left-censored Huber-Tobit calibration
for high-order epistasis extrapolation, plus backward-compatible v6.2 Boolean-lattice solvers.
"""

from .solver import (
    SparseEpiCensSolver,
    SparseMultiLayerBooleanSolver,
    build_W_sparse,
    fit_isotonic_pava,
    fit_sparse_epicens_cv,
    predict_isotonic,
)
from .v70_qary_solver import QarySparseEpiCensSolver
from .v75_hier_solver import (
    fit_v75_hier_auto_cv,
    fit_v75_hier_softsat,
    predict_v75,
)

__version__ = "7.5.0"

__all__ = [
    "__version__",
    # v7.5 Hierarchical q-ary Tobit-Huber + AutoTail API
    "QarySparseEpiCensSolver",
    "fit_v75_hier_softsat",
    "fit_v75_hier_auto_cv",
    "predict_v75",
    # Backward-compatible v6.2 Boolean-lattice API
    "build_W_sparse",
    "SparseMultiLayerBooleanSolver",
    "SparseEpiCensSolver",
    "fit_sparse_epicens_cv",
    "fit_isotonic_pava",
    "predict_isotonic",
]
