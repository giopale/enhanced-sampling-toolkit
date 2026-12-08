import math

import numpy as np
import pytest

from estk import units
from estk.errors import EstError, MissingFileError
from estk.io.lammps import read_log_metadata
from estk.io.plumed import parse_actions, read_input, read_state_bias_factor

from .conftest import LAMMPS_LOG, PLUMED_INPUT

# --- LAMMPS -----------------------------------------------------------------------------------


def write(path, text):
    path.write_text(text)
    return path


def test_lammps_log(tmp_path):
    meta = read_log_metadata(write(tmp_path / "log.lammps", LAMMPS_LOG))
    assert meta.units == "metal"
    assert meta.timestep == 0.0005
    assert meta.temperature == 350.0
    assert meta.warnings == []


@pytest.mark.parametrize(
    ("fix", "expected"),
    [
        ("fix nvt all nvt temp 300 300 0.1", 300.0),
        ("fix 2 mobile npt temp 280.5 280.5 0.1 iso 1 1 1", 280.5),
        ("fix 3 all langevin 310 310 0.1 48279", 310.0),
        ("fix 4 all temp/csvr 290 290 0.1 1234", 290.0),
    ],
)
def test_lammps_thermostat_styles(tmp_path, fix, expected):
    meta = read_log_metadata(write(tmp_path / "log", f"units real\ntimestep 0.5\n{fix}\nrun 10\n"))
    assert meta.temperature == expected


def test_lammps_last_run_wins(tmp_path):
    text = (
        "units metal\ntimestep 0.001\nfix eq all nvt temp 100 300 0.1\nrun 100\n"
        "unfix eq\ntimestep 0.0005\nfix prod all nvt temp 350 350 0.1\nrun 1000\n"
        "fix later all nvt temp 999 999 0.1\n"  # defined after the last run: ignored
    )
    meta = read_log_metadata(write(tmp_path / "log", text))
    assert meta.timestep == 0.0005
    assert meta.temperature == 350.0


def test_lammps_ramp_and_several_thermostats_warn(tmp_path):
    text = "fix a all nvt temp 300 400 0.1\nfix b all langevin 300 300 0.1 1\nrun 1\n"
    meta = read_log_metadata(write(tmp_path / "log", text))
    assert meta.temperature == 300.0
    assert len(meta.warnings) == 2


def test_lammps_unresolved_variable(tmp_path):
    meta = read_log_metadata(write(tmp_path / "log", "fix 1 all nvt temp ${T} ${T} 0.1\nrun 1\n"))
    assert meta.temperature is None


def test_lammps_missing(tmp_path):
    with pytest.raises(MissingFileError):
        read_log_metadata(tmp_path / "nope")


# --- PLUMED -----------------------------------------------------------------------------------


def test_plumed_input(tmp_path):
    p = read_input(write(tmp_path / "plumed.plumed", PLUMED_INPUT))
    assert p.time_units == "ps"
    assert p.energy_units == "kj/mol"
    assert p.bias is not None
    assert p.bias.label == "opes"
    assert p.bias.bias_column == "opes.bias"
    assert p.bias.args == ["d0", "cn"]
    assert p.bias.bias_factor == 10.0
    assert p.bias.state_file == "STATE"
    assert p.walls == {"d0": (1.5, 2.5), "cn": (None, 3.0)}
    assert p.wall_bias_columns == ["uwall.bias", "lwall.bias"]


def test_plumed_several_walls_on_one_side(tmp_path):
    # as in the real input: an inner and an outer upper wall on d0
    text = (
        "UPPER_WALLS ARG=d0 AT=2.2 KAPPA=300 EXP=2\n"
        "LOWER_WALLS ARG=d0 AT=1.5 KAPPA=300 EXP=2\n"
        "UPPER_WALLS ARG=d0 AT=3.0 KAPPA=300 EXP=2\n"
        "LOWER_WALLS ARG=d0 AT=1.2 KAPPA=300\n"
    )
    p = read_input(write(tmp_path / "plumed.dat", text))
    assert p.walls == {"d0": (1.5, 2.2)}  # innermost on each side
    assert [(w.side, w.at) for w in p.wall_terms] == [
        ("upper", 2.2),
        ("lower", 1.5),
        ("upper", 3.0),
        ("lower", 1.2),
    ]
    wall = p.wall_terms[0]
    assert wall.energy(np.array([2.0, 2.3]))[1] == pytest.approx(300 * 0.1**2)


def test_plumed_include_and_braces(tmp_path):
    write(tmp_path / "walls.dat", "UPPER_WALLS ARG=d0 AT=2.0 KAPPA=1 LABEL=w\n")
    write(
        tmp_path / "plumed.dat",
        "UNITS ENERGY=eV TIME=fs\n"
        "INCLUDE FILE=walls.dat\n"
        "m: METAD ARG=d0 SIGMA=0.1 HEIGHT=1 PACE=10 BIASFACTOR=inf "
        "TEMP=300 FMT={%f  %g}\n"
        "ENDPLUMED\n"
        "LOWER_WALLS ARG=d0 AT=0 KAPPA=1\n",
    )
    p = read_input(tmp_path / "plumed.dat")
    assert p.energy_units == "eV"
    assert p.time_units == "fs"
    assert p.walls == {"d0": (None, 2.0)}  # LOWER_WALLS is after ENDPLUMED
    assert p.bias.bias_factor == math.inf
    assert p.bias.temperature == 300.0
    actions = parse_actions(tmp_path / "plumed.dat")
    assert actions[-1].get("FMT") == "%f  %g"


def test_plumed_bias_factor_from_state_file(tmp_path):
    write(tmp_path / "STATE", "#! FIELDS time sigma0_d0\n#! SET biasfactor 12.5\n0 0.1\n")
    write(tmp_path / "plumed.dat", "opes: OPES_METAD ARG=d0 PACE=10 STATE_WFILE=STATE\n")
    assert read_input(tmp_path / "plumed.dat").bias.bias_factor == 12.5
    assert read_state_bias_factor(tmp_path / "missing") is None


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("w: UPPER_WALLS ARG=a,b AT=1\n", "2 ARG but 1 AT"),
        ("o: OPES_METAD ...\n ARG=a\n", "unterminated"),
        ("INCLUDE FILE=plumed.dat\n", "INCLUDE loop"),
        ("o: OPES_METAD ARG=a BIASFACTOR=ten\n", "BIASFACTOR"),
    ],
)
def test_plumed_errors(tmp_path, text, message):
    with pytest.raises(EstError, match=message):
        read_input(write(tmp_path / "plumed.dat", text))


# --- units ------------------------------------------------------------------------------------


def test_units():
    assert units.kbt(300) == pytest.approx(2.494, abs=1e-3)  # kJ/mol
    assert units.kbt(300, "eV") == pytest.approx(0.02585, abs=1e-5)
    assert units.time_factor("ns") == 1000.0
    assert units.time_factor("0.5") == 0.5
    assert units.lammps_time_factor("real") == 1e-3
    with pytest.raises(EstError, match="unknown energy unit"):
        units.energy_factor("hartree/particle")
    with pytest.raises(EstError, match="simulation.timestep"):
        units.lammps_time_factor("fancy")  # an unknown units style


# --- natural units (UNITS NATURAL, LAMMPS units lj) -------------------------------------------

LJ_LOG = """LAMMPS (2 Aug 2023)
units lj
timestep 0.002
fix 1 all nvt temp 1.5 1.5 0.1
run 1000
Step Temp PotEng
0 1.49 -5.1
1000 1.51 -5.0
Loop time of 1.0 on 1 procs
"""
LJ_PLUMED = """UNITS NATURAL
r: DISTANCE ATOMS=1,2
metad: METAD ARG=r SIGMA=0.01 HEIGHT=0.25 PACE=2500 BIASFACTOR=10 TEMP=1.5
PRINT ARG=r,metad.bias FILE=COLVAR STRIDE=2500
"""


def test_natural_units(tmp_path):
    from estk.cv import CVProgram
    from estk.io.lammpstrj import Box
    from estk.plotting.core import energy_scale
    from estk.project import Project

    plumed = read_input(write(tmp_path / "plumed.dat", LJ_PLUMED))
    assert plumed.time_units == plumed.energy_units == "natural"
    assert units.kbt(1.5, "natural") == 1.5  # k_B = 1
    with pytest.raises(EstError, match="natural units"):
        units.energy_factor("natural")
    assert units.lammps_time_factor("lj") == 1.0
    # shown as they are, or in kT; never "converted" to eV
    assert energy_scale("natural", "eV", 1.5) == (1.0, "natural units")
    assert energy_scale("natural", "kT", 1.5) == pytest.approx((1 / 1.5, "kT"))
    # lengths in the MD code's unit: no conversion of the dump's positions
    program = CVProgram.from_plumed(tmp_path / "plumed.dat", names=["r"])
    box = Box(lo=np.zeros(3), matrix=np.eye(3) * 10)
    assert program.evaluate(np.array([[1.0, 1, 1], [2.5, 1, 1]]), box)["r"] == pytest.approx(1.5)

    run = tmp_path / "dimer"
    run.mkdir()
    (run / "log.lammps").write_text(LJ_LOG)
    (run / "plumed.plumed").write_text(LJ_PLUMED)
    rng = np.random.default_rng(0)
    r = rng.uniform(0.9, 3.0, 2000)
    t = np.arange(2000) * 5.0  # τ: every 2500 steps of 0.002
    np.savetxt(run / "COLVAR", np.column_stack([t, r, np.zeros_like(r)]), fmt="%.6f",
               header="FIELDS time r metad.bias", comments="#! ")  # fmt: skip
    (tmp_path / "estk.yaml").write_text("runs:\n  pattern: dimer\ncv:\n  r: {bandwidth: 0.05}\n")
    project = Project(tmp_path / "estk.yaml")
    meta = project.runs[0].metadata
    assert meta.temperature == 1.5 and meta.kbt == 1.5 and meta.timestep == 0.002
    surface = project.reweight(["r"], points=50).combined
    assert surface.units == "natural" and surface.metadata["kbt"] == 1.5


def test_metadynamics_weights_subtract_rct(tmp_path):
    """Well-tempered metadynamics with CALC_RCT: the weights use V - c(t) (b1.bias - b1.rct);
    OPES, or a bias column set by hand, use the column as it is."""
    from estk.project import Project

    plumed = LJ_PLUMED.replace(
        "metad: METAD ARG=r SIGMA=0.01 HEIGHT=0.25 PACE=2500 BIASFACTOR=10 TEMP=1.5",
        "METAD ARG=r SIGMA=0.01 HEIGHT=0.25 PACE=2500 BIASFACTOR=10 TEMP=1.5 CALC_RCT LABEL=b1",
    ).replace("metad.bias", "b1.bias,b1.rct")
    assert read_input(write(tmp_path / "p.dat", plumed)).bias.rct_column == "b1.rct"
    run = tmp_path / "dimer"
    run.mkdir()
    (run / "log.lammps").write_text(LJ_LOG)
    (run / "plumed.plumed").write_text(plumed)
    t = np.arange(10) * 5.0
    bias, rct = np.linspace(0, 9, 10), np.linspace(0, 4.5, 10)
    np.savetxt(run / "COLVAR", np.column_stack([t, np.full(10, 1.5), bias, rct]), fmt="%.6f",
               header="FIELDS time r b1.bias b1.rct", comments="#! ")  # fmt: skip
    (tmp_path / "estk.yaml").write_text("runs:\n  pattern: dimer\n")
    table = Project(tmp_path / "estk.yaml").runs[0].load_cvs(["r"])
    np.testing.assert_allclose(table.bias, bias - rct)
    assert table.report.rct_subtracted == "b1.rct"

    (tmp_path / "estk.yaml").write_text(
        "runs:\n  pattern: dimer\nsimulation:\n  bias_column: b1.rct\n"  # set by hand
    )
    table = Project(tmp_path / "estk.yaml").runs[0].load_cvs(["r"])
    np.testing.assert_allclose(table.bias, rct)

    np.savetxt(run / "COLVAR", np.column_stack([t, np.full(10, 1.5), bias]), fmt="%.6f",
               header="FIELDS time r b1.bias", comments="#! ")  # fmt: skip
    (tmp_path / "estk.yaml").write_text("runs:\n  pattern: dimer\n")
    table = Project(tmp_path / "estk.yaml").runs[0].load_cvs(["r"])  # warns: no c(t)
    np.testing.assert_allclose(table.bias, bias)
    assert read_input(write(tmp_path / "o.dat", PLUMED_INPUT)).bias.rct_column is None  # OPES
