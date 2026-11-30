"""The metric of a set of CVs, for the geometric free-energy surface (Bal et al., J. Chem. Phys.
153, 114118 (2020)).

For CVs s_1..s_n with gradients ∇s_i with respect to all atom positions (Cartesian, in Å, not
mass-weighted), each frame gets ``sqrt(det G)`` with ``G_ij = ∇s_i · ∇s_j``: for one CV, |∇s|.
The geometric surface is then ``F^G(s) = F(s) - kT ln(λ^n <sqrt(det G)>_s)``.

The CVs are recomputed from the dump with their own definitions (e.g. the simulation's PLUMED
input), so the values are written as well (``check-<cv>``) to compare with COLVAR.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from estk.cv.builtin import CVProgram, Print
from estk.errors import EstError
from estk.io.lammpstrj import Frame


def metric_name(cvs: Sequence[str]) -> str:
    return "metric-" + "-".join(cvs)


@dataclass
class Metric:
    """sqrt(det G) of ``cvs`` on each dump frame, with the recomputed CV values."""

    program: CVProgram
    cvs: list[str]
    file: str = "cv_analysis/CV-metric"
    columns: tuple[str, ...] = ()
    atoms: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        missing = [c for c in self.cvs if c not in self.program.values]
        if missing:
            raise EstError(f"{', '.join(missing)}: not defined by the PLUMED input")
        self.atoms = self.program.atoms

    @classmethod
    def from_plumed(cls, path: Path | str, cvs: Sequence[str], file: str) -> Metric:
        return cls(CVProgram.from_plumed(path, names=list(cvs)), list(cvs), file)

    @property
    def values(self) -> list[str]:
        return [metric_name(self.cvs), *(f"check-{c}" for c in self.cvs)]

    @property
    def prints(self) -> list[Print]:
        return [Print(file=self.file, args=self.values)]

    def evaluate_frame(self, frame: Frame) -> dict[str, float]:
        values, grads = self.program.evaluate_with_gradients(frame.positions, frame.box)
        g = np.array([grads[c].reshape(-1) for c in self.cvs])  # (n, 3 atoms)
        det = float(np.linalg.det(g @ g.T))
        out = {metric_name(self.cvs): float(np.sqrt(max(det, 0.0)))}
        out.update({f"check-{c}": values[c] for c in self.cvs})
        return out
