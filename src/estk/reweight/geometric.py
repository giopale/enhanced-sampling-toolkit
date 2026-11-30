"""Geometric free-energy surfaces (Bal, Fukuhara, Shibuta and Neyts, J. Chem. Phys. 153, 114118
(2020)):

    F^G(s) = F(s) - kT ln( λ^n <sqrt(det G)>_s ),   G_ij = ∇s_i · ∇s_j,

with ``<...>_s`` the reweighted average over the frames at s (the kernel average on the grid,
with the same bandwidths as F) and λ a length (1 Å). Unlike F, F^G at the transition state does
not depend on how the CVs are parametrized, so ``F^G_TS - F_A`` (F_A the free energy of the
starting basin, from the standard F) is a barrier that does not depend on the choice of CVs
(apart from the constant term of Eq. 20, left out here).

The metric comes from ``estk cv metric`` (per dump frame); F from all frames of COLVAR. F^G
keeps the energy offset of F (it is not shifted to a minimum of 0), so that F^G and quantities
from F such as F_A can be subtracted.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from estk.errors import EstError
from estk.logging import get_logger
from estk.reweight.combine import combine as combine_surfaces
from estk.reweight.core import ReweightResult, reweight_table
from estk.surface import Surface

if TYPE_CHECKING:
    from estk.project import Project

log = get_logger(__name__)


def geometric_from(fes: Surface, metric_average: Surface, lam: float = 1.0) -> Surface:
    """F^G from a free-energy surface and the average metric on the same grid."""
    if fes.grid != metric_average.grid:
        raise EstError("the free energy and the metric are not on the same grid")
    kbt = float(fes.metadata["kbt"])
    n = fes.grid.ndim
    average = np.asarray(metric_average.values, dtype=float)
    ok = np.isfinite(average) & (average > 0) & np.isfinite(fes.values)
    values = np.full(fes.grid.shape, np.inf)
    values[ok] = fes.values[ok] - kbt * np.log(lam**n * average[ok])
    metadata = {
        **fes.metadata,
        "geometric": True,
        "lambda_angstrom": lam,
        "metric": metric_average.quantity,
        "metric_frames": metric_average.metadata.get("frames"),
        "offset": "as the standard surface (not shifted to 0)",
    }
    return Surface(fes.grid, values, quantity="fes", units=fes.units, metadata=metadata)


def geometric_surfaces(
    project: Project,
    result: ReweightResult,
    metric: str,
    *,
    lam: float = 1.0,
    combine: str = "equal",
) -> dict[str, Surface]:
    """F^G for each run of ``result`` (standard surfaces) and ``"combined"``.

    The metric average uses each run's frames that have the metric (dump frames), in the same
    time window and selection as ``result``, with the bandwidths of the run's standard surface.
    """
    if any("block_of" in s.metadata for s in result.surfaces.values()):
        raise EstError("geometric surfaces of time blocks are not supported")
    grid = result.grid
    cvs = list(grid.names)
    runs = {run.name: run for run in project.runs}
    averages: dict[str, Surface] = {}
    out: dict[str, Surface] = {}
    for name, fes in result.surfaces.items():
        if not fes.is_fes:
            raise EstError("geometric surfaces need free-energy surfaces, not property averages")
        window = fes.metadata.get("time_window_ns")
        table = runs[name].load_cvs([*cvs, metric], time=tuple(window) if window else None)
        averages[name] = reweight_table(
            table, grid, quantity=metric,
            bandwidth=fes.metadata["bandwidth"],
            bias_factor=fes.metadata.get("bias_factor"),
            metadata={"run": name, "temperature": fes.metadata.get("temperature"),
                      "time_window_ns": window},
        )  # fmt: skip
        out[name] = geometric_from(fes, averages[name], lam)
    if result.combined is not None:
        combined_average = combine_surfaces(averages, mode=combine)
        out["combined"] = geometric_from(result.combined, combined_average, lam)
    return out
