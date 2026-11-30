"""Free-energy barriers from the standard and the geometric surface, side by side.

For the reaction A -> B (and back):

- standard barriers: F_TS - min F(A) (the usual path barrier) and F_TS - F_A, with F_TS the
  lowest pass on F between the two ends of the minimum energy path (the smallest possible
  maximum along any path between them, found on the grid: robust where a string converges
  poorly);
- the geometric barrier F^G_TS - F_A (Bal et al., J. Chem. Phys. 153, 114118 (2020), Eq. 20
  without its constant term), with F^G_TS the lowest pass on F^G between the same two points;
  it does not depend on how the CVs are parametrized;
- F_A = -kT ln ∫_A exp(-F/kT) ds, the free energy of basin A (from the standard F, over the
  basin's grid points: automatic basins or the named regions of estk.yaml), and
  ΔF = F_B - F_A;
- F^G_TS - F_TS, the size of the geometric correction at the transition state.

With per-run surfaces, each quantity is also computed for each run (on the same paths and
basins) and the standard error between runs is given.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from estk.analysis.basins import NO_DATA, define_basins
from estk.errors import EstError
from estk.logging import get_logger
from estk.paths import MinimumEnergyPath, lowest_pass, minimum_energy_path
from estk.surface import Surface

if TYPE_CHECKING:
    from estk.project import Project

log = get_logger(__name__)

QUANTITIES = (
    ("path", "F_TS - min F (standard)"),
    ("standard", "F_TS - F_A (standard)"),
    ("geometric", "F^G_TS - F_A (geometric)"),
    ("correction", "F^G_TS - F_TS"),
)


@dataclass
class BarrierResult:
    names: tuple[str, ...]
    units: str
    kbt: float
    standard_path: MinimumEnergyPath
    geometric_path: MinimumEnergyPath
    basins: tuple[str, str]  # names of the start and end basins
    values: dict[str, float]  # e.g. "forward.geometric", "reverse.standard", "dF"
    errors: dict[str, float] = field(default_factory=dict)
    runs: dict[str, dict[str, float]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


def _basin_free_energy(fes: Surface, labels: np.ndarray, basin: int, kbt: float) -> float:
    """-kT ln ∫_basin exp(-F/kT) ds over the grid points of the basin (cell volume in CV units)."""
    grid = fes.grid
    volume = float(np.prod([(hi - lo) / (n - 1) for lo, hi, n in
                            zip(grid.lower, grid.upper, grid.points, strict=True)]))  # fmt: skip
    values = fes.values[(labels == basin) & np.isfinite(fes.values)]
    if not len(values):
        return math.inf
    low = float(values.min())
    return low - kbt * math.log(float(np.sum(np.exp(-(values - low) / kbt))) * volume)


def _quantities(
    fes: Surface, geometric: Surface, labels: np.ndarray, ends: tuple[int, int],
    points: tuple[np.ndarray, np.ndarray], kbt: float,
) -> dict[str, float]:  # fmt: skip
    try:
        f_ts = lowest_pass(fes, *points)[0]
        g_ts = lowest_pass(geometric, *points)[0]
    except EstError:
        return {"dF": math.nan}
    a, b = ends
    f_a, f_b = (_basin_free_energy(fes, labels, k, kbt) for k in (a, b))
    min_a = float(np.min(fes.values[(labels == a) & np.isfinite(fes.values)]))
    min_b = float(np.min(fes.values[(labels == b) & np.isfinite(fes.values)]))
    return {
        "dF": f_b - f_a,
        "forward.path": f_ts - min_a,
        "forward.standard": f_ts - f_a,
        "forward.geometric": g_ts - f_a,
        "forward.correction": g_ts - f_ts,
        "reverse.path": f_ts - min_b,
        "reverse.standard": f_ts - f_b,
        "reverse.geometric": g_ts - f_b,
        "reverse.correction": g_ts - f_ts,
    }


def free_energy_barriers(
    project: Project,
    fes: Surface,
    geometric: Surface,
    *,
    runs: Mapping[str, tuple[Surface, Surface]] | None = None,
    start: Sequence[float] | None = None,
    end: Sequence[float] | None = None,
    min_depth_kt: float = 2.0,
    automatic: bool = False,
    path_options: Mapping[str, Any] | None = None,
) -> BarrierResult:
    """Standard and geometric barriers between two basins of ``fes``.

    The path on F runs between ``start`` and ``end`` (default: as estk mep, from the minima
    and ``reaction:`` in estk.yaml); the path on F^G between the same two points. The basins
    containing the two ends define A and B (``estk basins``: named regions or automatic).
    ``runs``: per-run (standard, geometric) surfaces for the errors.
    """
    if fes.grid != geometric.grid:
        raise EstError("the standard and geometric surfaces are not on the same grid")
    if not geometric.metadata.get("geometric"):
        raise EstError("the second surface is not a geometric surface (estk reweight --geometric)")
    kbt = float(fes.metadata["kbt"])
    cvs = list(fes.grid.names)
    options = dict(path_options or {})
    reaction = project.config.reaction
    standard_path = minimum_energy_path(
        fes, start=start, end=end, min_depth_kt=min_depth_kt,
        start_near=reaction.start or None, end_near=reaction.end or None, **options,
    )  # fmt: skip
    geometric_path = minimum_energy_path(
        geometric, start=standard_path.points[0], end=standard_path.points[-1], **options
    )
    definition = define_basins(project, cvs, fes, min_depth_kt=min_depth_kt, automatic=automatic)
    labels = definition.labels
    ends = []
    for point in (standard_path.points[0], standard_path.points[-1]):
        index = tuple(
            int(np.clip(round((x - lo) / ((hi - lo) / (n - 1))), 0, n - 1))
            for x, lo, hi, n in zip(point, fes.grid.lower, fes.grid.upper, fes.grid.points,
                                    strict=True)
        )  # fmt: skip
        label = int(labels[index])
        if label == NO_DATA:
            where = tuple(round(float(x), 4) for x in point)
            raise EstError(
                f"the path end {where} is in no basin; give named regions (basins: in "
                "estk.yaml) that contain it"
            )
        ends.append(label)
    if ends[0] == ends[1]:
        raise EstError(f"both ends of the path are in basin {definition.names[ends[0]]}: choose "
                       "ends in two basins (--start/--end or reaction: in estk.yaml)")  # fmt: skip
    pair = (ends[0], ends[1])
    points = (standard_path.points[0], standard_path.points[-1])
    values = _quantities(fes, geometric, labels, pair, points, kbt)

    per_run: dict[str, dict[str, float]] = {}
    for name, (run_fes, run_geometric) in (runs or {}).items():
        got = _quantities(run_fes, run_geometric, labels, pair, points, kbt)
        if len(got) == len(values) and all(np.isfinite(v) for v in got.values()):
            per_run[name] = got
        else:
            log.warning("%s: no data along the path or in a basin; left out of the errors", name)
    errors = {}
    if len(per_run) > 1:
        for key in values:
            column = np.array([r[key] for r in per_run.values()])
            errors[key] = float(np.std(column, ddof=1) / math.sqrt(len(column)))
    return BarrierResult(
        names=tuple(cvs), units=fes.units, kbt=kbt, standard_path=standard_path,
        geometric_path=geometric_path,
        basins=(definition.names[pair[0]], definition.names[pair[1]]),
        values=values, errors=errors, runs=per_run,
        metadata={"basin_mode": definition.mode,
                  "transition_states": {"standard": lowest_pass(fes, *points)[1],
                                        "geometric": lowest_pass(geometric, *points)[1]},
                  "lambda_angstrom": geometric.metadata.get("lambda_angstrom"),
                  "metric": geometric.metadata.get("metric")},
    )  # fmt: skip
