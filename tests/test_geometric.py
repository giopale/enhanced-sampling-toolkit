"""Geometric free-energy surfaces and barriers (Bal et al., J. Chem. Phys. 153, 114118 (2020)).

The same coordinate, a pair distance r, is used as it is and through a steep switching function
s = σ(r). The standard barriers differ between the two (by kT ln|dσ/dr| at the barrier top), the
geometric ones F^G_TS - F_A do not.
"""

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from typer.testing import CliRunner  # noqa: E402

from estk.analysis.barriers import free_energy_barriers  # noqa: E402
from estk.cli.main import app  # noqa: E402
from estk.cv import CVProgram, Metric, compute_cvs  # noqa: E402
from estk.cv.metric import metric_name  # noqa: E402
from estk.io.lammpstrj import Box  # noqa: E402
from estk.project import Project  # noqa: E402
from estk.reweight.geometric import geometric_surfaces  # noqa: E402
from estk.surface import Surface  # noqa: E402

from .conftest import LAMMPS_LOG  # noqa: E402
from .test_reweight import KBT_350 as KT  # noqa: E402
from .test_reweight import fy, sample  # noqa: E402

PLUMED = """UNITS LENGTH=A TIME=ps ENERGY=kj/mol
r: DISTANCE ATOMS=1,2
s: COORDINATION GROUPA=1 GROUPB=2 R_0=2.0 NN=24 MM=0
y: DISTANCE ATOMS=3,4
opes: OPES_METAD ...
  ARG=r,y
  PACE=500 BARRIER=60
  BIASFACTOR=10
...
PRINT FILE=COLVAR ARG=r,s,y,opes.bias STRIDE=100
"""
CONFIG = """runs:
  pattern: 'run*'
cv:
  r: {bandwidth: 0.02}
  s: {bandwidth: 0.01}
  y: {bandwidth: 0.03}
"""
L = 30.0
N = 6000


def barrier_r(x):
    """Double well in r (barrier about 5 kT), the right well 2 kT higher."""
    return 5 * KT * (((x - 2.0) / 0.25) ** 2 - 1) ** 2 + KT * (x - 2.0) / 0.25


def write_run(folder, seed):
    folder.mkdir(parents=True)
    (folder / "log.lammps").write_text(LAMMPS_LOG)
    (folder / "plumed.plumed").write_text(PLUMED)
    rng = np.random.default_rng(seed)
    axis_r, axis_y = np.linspace(1.55, 2.45, 4001), np.linspace(0.0, 3.0, 2001)
    r = sample(barrier_r(axis_r), axis_r, rng, N, 10.0)
    y = sample(fy(axis_y), axis_y, rng, N, 10.0)
    bias = -0.9 * (barrier_r(r) + fy(y))
    directions = rng.normal(size=(2, N, 3))
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    centre1, centre2 = np.array([10.0, 10.0, 10.0]), np.array([20.0, 20.0, 20.0])
    positions = np.empty((N, 4, 3))
    positions[:, 0] = centre1
    positions[:, 1] = centre1 + r[:, None] * directions[0]
    positions[:, 2] = centre2
    positions[:, 3] = centre2 + (0.5 + y[:, None]) * directions[1]  # y is a distance - 0.5
    program = CVProgram.from_plumed(folder / "plumed.plumed", names=["s"])
    box = Box(lo=np.zeros(3), matrix=np.diag([L, L, L]))
    s = np.array([program.evaluate(p[:2], box)["s"] for p in positions])
    t = np.arange(N) * 0.05  # ps: every 100 steps of 0.0005 ps
    np.savetxt(folder / "COLVAR", np.column_stack([t, r, s, y + 0.5, bias]), fmt="%.10f",
               header="FIELDS time r s y opes.bias", comments="#! ")  # fmt: skip
    lines = []
    for k, p in enumerate(positions):
        lines += ["ITEM: TIMESTEP", str(100 * k), "ITEM: NUMBER OF ATOMS", "4"]
        lines += ["ITEM: BOX BOUNDS pp pp pp", *[f"0 {L}"] * 3, "ITEM: ATOMS id type x y z"]
        lines += [f"{i + 1} 1 {x:.10f} {yy:.10f} {z:.10f}" for i, (x, yy, z) in enumerate(p)]
    (folder / "traj.lammpstrj").write_text("\n".join(lines) + "\n")


def exact_barriers():
    """From the potential: F(r, y) = barrier_r(r) + fy(y), and s = σ(r) at the barrier top."""
    r = np.linspace(1.55, 2.45, 200001)
    f = barrier_r(r) / KT
    top = int(np.argmax(np.where((r > 1.9) & (r < 2.1), f, -np.inf)))
    y = np.linspace(0.0, 3.0, 20001)
    log_zy = np.log(np.sum(np.exp(-fy(y) / KT)) * (y[1] - y[0]))  # the y direction of a basin
    dr = r[1] - r[0]
    f_a = -np.log(np.sum(np.exp(-f[:top])) * dr) - log_zy
    f_b = -np.log(np.sum(np.exp(-f[top:])) * dr) - log_zy
    x = r[top] / 2.0
    slope = 24 * x**23 / (1 + x**24) ** 2 / 2.0  # |dσ/dr| at the barrier top
    return {key: value * KT for key, value in {
        "dF": f_b - f_a, "standard r": f[top] - f_a, "standard s": f[top] + np.log(slope) - f_a,
        "geometric": f[top] - np.log(2.0) - f_a,  # the metric of (r, y) is 2
    }.items()}  # fmt: skip


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp("geometric")
    for k in range(3):
        write_run(root / f"run{k}", k)
    (root / "estk.yaml").write_text(CONFIG)
    project = Project(root / "estk.yaml")
    for cvs in (["r", "y"], ["s", "y"]):
        compute_cvs(project.runs, Metric.from_plumed(root / "run0" / "plumed.plumed", cvs,
                                                     file=f"cv/CV-{metric_name(cvs)}"))  # fmt: skip
    files = {name: f"cv/CV-{metric_name(cvs)}" for cvs in (["r", "y"], ["s", "y"])
             for name in (metric_name(cvs), *(f"check-{c}" for c in cvs))}  # fmt: skip
    sources = "".join(f"  {name}:\n    source: {file}\n" for name, file in files.items())
    (root / "estk.yaml").write_text(CONFIG + sources)
    return Project(root / "estk.yaml")


def test_metric_values(project):
    t = project.runs[0].load_cvs(["r", "s", "metric-r-y", "metric-s-y", "check-s"])
    # r and y move different atoms: G is diagonal, |∇r| = |∇y| = √2, so sqrt(det G) = 2
    np.testing.assert_allclose(t["metric-r-y"], 2.0, rtol=1e-9)
    program = CVProgram.from_plumed(project.runs[0].plumed_path, names=["s"])
    slope = np.abs(program.values["s"].switch.derivative(t["r"]))
    np.testing.assert_allclose(t["metric-s-y"], 2.0 * slope, rtol=1e-6)
    np.testing.assert_allclose(t["check-s"], t["s"], atol=1e-8)  # recomputed = COLVAR


def test_geometric_barrier_does_not_depend_on_the_parametrization(project):
    found = {}
    for cvs in (["r", "y"], ["s", "y"]):
        result = project.reweight(cvs, points=(201, 121))
        surfaces = geometric_surfaces(project, result, metric_name(cvs))
        runs = {n: (result.surfaces[n], surfaces[n]) for n in result.surfaces}
        found[cvs[0]] = free_energy_barriers(
            project, result.combined, surfaces["combined"], runs=runs,
            start=(1.75, 2.0) if cvs[0] == "r" else (0.96, 2.0),  # y: minimum at 2.0
            end=(2.25, 2.0) if cvs[0] == "r" else (0.06, 2.0),
            path_options={"images": 41},
        )  # fmt: skip
    r, s = found["r"], found["s"]
    exact = exact_barriers()
    # ΔF does not depend on the CVs, and neither does the geometric barrier: both match the
    # exact value (from the known potential) in either projection ...
    for result in (r, s):
        assert result.values["dF"] == pytest.approx(exact["dF"], abs=0.1 * KT)
        assert result.values["forward.geometric"] == pytest.approx(exact["geometric"],
                                                                   abs=0.15 * KT)  # fmt: skip
    # ... while the standard one does, by kT ln|ds/dr| at the barrier top (about 1.1 kT)
    assert r.values["forward.standard"] == pytest.approx(exact["standard r"], abs=0.15 * KT)
    assert s.values["forward.standard"] == pytest.approx(exact["standard s"], abs=0.15 * KT)
    gap = s.values["forward.standard"] - r.values["forward.standard"]
    assert gap > 0.8 * KT
    # for r the metric is the constant 2: F^G = F - kT ln 2 everywhere
    assert r.values["forward.correction"] == pytest.approx(-KT * np.log(2.0), abs=0.05 * KT)
    assert set(r.runs) == {"run0", "run1", "run2"} and r.errors["forward.geometric"] > 0


def test_commands(project, monkeypatch):
    root = project.config.path.parent
    monkeypatch.chdir(root)
    runner = CliRunner()
    out = runner.invoke(app, ["cv", "metric", "r", "y", "--output-dir", "cv2"])
    assert out.exit_code == 0, out.output
    assert "recomputed CVs match COLVAR" in out.output
    out = runner.invoke(app, ["reweight", "r", "y", "--points", "101,41", "--geometric",
                              "-o", "rw"])  # fmt: skip
    assert out.exit_code == 0, out.output
    geometric = Surface.load(root / "rw" / "combined.geometric.dat")
    assert geometric.metadata["geometric"] is True and geometric.metadata["lambda_angstrom"] == 1
    for name in ("run0", "run1", "run2"):
        assert (root / "rw" / f"{name}.geometric.dat").is_file()
    out = runner.invoke(app, ["barrier", "rw", "--start", "1.75,2", "--end", "2.25,2"])
    assert out.exit_code == 0, out.output
    for text in ("F^G_TS - F_A", "F_TS - min F", "ΔF"):
        assert text in out.output
    assert (root / "rw" / "barriers.dat").is_file()
    out = runner.invoke(app, ["barrier", "."])
    assert out.exit_code == 1 and "--geometric" in out.output


def test_lowest_pass_by_hand():
    from estk.grid import Grid
    from estk.paths import lowest_pass

    grid = Grid(("x", "y"), (0.0, 0.0), (4.0, 2.0), (5, 3))
    # rows: x = 0..4; columns: y = 0, 1, 2. From (0, 0) to (4, 0): straight along y = 0 the
    # way peaks at 7, along y = 2 at 6, through the middle column at 4 (at x = 2).
    values = np.array([[0.0, 1.0, 6.0],
                       [7.0, 2.0, 6.0],
                       [7.0, 4.0, 6.0],
                       [7.0, 3.0, 6.0],
                       [0.5, 1.0, 6.0]])  # fmt: skip
    assert lowest_pass(Surface(grid, values), (0.0, 0.0), (4.0, 0.0)) == (4.0, (2.0, 1.0))
    values[2, 1] = 2.5  # now the highest point of the middle way is at x = 3
    assert lowest_pass(Surface(grid, values), (0.0, 0.0), (4.0, 0.0)) == (3.0, (3.0, 1.0))
    values[:, 1] = 8.0  # the middle column closed: along y = 2
    assert lowest_pass(Surface(grid, values), (0.0, 0.0), (4.0, 0.0))[0] == 7.0


def test_geometric_surface_is_plotted_from_its_minimum():
    from estk.grid import Grid
    from estk.plotting import plot_surface
    from estk.surface import Surface

    grid = Grid(("x", "y"), (0.0, 0.0), (1.0, 1.0), (21, 21))
    x, y = grid.mesh()
    values = 10 * ((x - 0.5) ** 2 + (y - 0.5) ** 2) - 3.0
    surface = Surface(grid, values, metadata={"kbt": 2.5, "geometric": True})
    ax = plot_surface(surface)
    lo, _ = ax.collections[0].get_clim()
    assert lo == 0.0
    assert ax.figure.axes[-1].get_ylabel().startswith("F$^G$")
