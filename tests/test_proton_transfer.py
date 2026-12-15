"""Proton-transfer CVs: ECToolkits' reference, hand-built geometries, estk cv proton-transfer."""

import numpy as np
import pytest
from typer.testing import CliRunner

from estk.cli.main import app
from estk.config import load_config
from estk.cv import ProtonTransfer
from estk.errors import EstError
from estk.io.lammpstrj import Box, Frame, iter_frames
from estk.project import Project

from .conftest import DATA_DIR
from .test_combine import CONFIG, frames, write_run

REFERENCE = DATA_DIR / "proton_transfer"
TYPES = {1: "H", 2: "O"}
CASES = {
    "direct-sites": dict(kind="direct", type1=[1], type2=[41, 42, 43]),
    "indirect-sites": dict(kind="indirect", type1=[1], type2=[41, 42, 43],
                           water=list(range(2, 41))),
    "direct-liquid": dict(kind="direct", type1=[1], type2=list(range(2, 41))),
    "indirect-liquid": dict(kind="indirect", type1=[1], type2=list(range(2, 41)),
                            water=list(range(2, 41))),
}  # fmt: skip


def evaluate_all(pt):
    return np.array([pt.evaluate(f) for f in iter_frames(REFERENCE / "traj.lammpstrj.gz",
                                                         None, pt.columns)])  # fmt: skip


@pytest.mark.parametrize("case", list(CASES))
def test_matches_ectoolkits(case):
    reference = np.loadtxt(REFERENCE / f"ref-{case}.txt")
    ours = evaluate_all(ProtonTransfer(**CASES[case], type_map=TYPES, ectoolkits_compat=True))
    np.testing.assert_array_equal(np.isnan(ours), np.isnan(reference))
    found = ~np.isnan(reference[:, 0])
    np.testing.assert_allclose(ours[found], reference[found], atol=5e-6)  # MDAnalysis: float32
    if case != "indirect-liquid":  # no bridge can be the donor or acceptor: same either way
        default = evaluate_all(ProtonTransfer(**CASES[case], type_map=TYPES))
        np.testing.assert_allclose(default, ours, equal_nan=True)


def test_bridges_are_never_the_donor_or_acceptor():
    pt = ProtonTransfer(**CASES["indirect-liquid"], type_map=TYPES)
    compat = ProtonTransfer(**CASES["indirect-liquid"], type_map=TYPES, ectoolkits_compat=True)
    degenerate = 0
    for frame in iter_frames(REFERENCE / "traj.lammpstrj.gz", None, pt.columns):
        if not np.isnan(pt.evaluate(frame)[0]):
            donor, _, bridge, _, acceptor = pt.last_chain
            assert bridge not in (donor, acceptor)
        if not np.isnan(compat.evaluate(frame)[0]):
            donor, _, bridge, _, acceptor = compat.last_chain
            degenerate += bridge in (donor, acceptor)
    assert degenerate > 0  # ECToolkits does pick such chains


# --- hand-built geometries --------------------------------------------------------------------

L = 20.0


def frame_of(atoms):
    """``atoms``: list of (element, xyz); ids 1, 2, ... in that order."""
    elements = np.array([e for e, _ in atoms])
    types = np.where(elements == "H", "1", np.where(elements == "O", "2", "3"))
    return Frame(step=0, box=Box(lo=np.zeros(3), matrix=np.eye(3) * L),
                 ids=np.arange(1, len(atoms) + 1), positions=np.array([p for _, p in atoms]),
                 columns={"type": types})  # fmt: skip


def direct(**kw):
    return ProtonTransfer(kind="direct", type1=[1], type2=[3], type_map={1: "H", 2: "O", 3: "Ti"},
                          **kw)  # fmt: skip


def test_direct_geometry_sign_and_cutoffs():
    # O1 - H2 ... O3 on a line: the proton on the type 1 side, delta = 1.0 - 1.6 < 0
    on_type1 = frame_of([("O", (5, 5, 5)), ("H", (6.0, 5, 5)), ("O", (7.6, 5, 5))])
    assert direct().evaluate(on_type1) == pytest.approx((-0.6, 2.6))
    # the H now belongs to O3 (type 2 donates): delta changes sign
    on_type2 = frame_of([("O", (5, 5, 5)), ("H", (6.7, 5, 5)), ("O", (7.6, 5, 5))])
    assert direct().evaluate(on_type2) == pytest.approx((1.7 - 0.9, 2.6))
    # across the periodic boundary
    wrapped = frame_of([("O", (0.5, 5, 5)), ("H", (19.5, 5, 5)), ("O", (17.9, 5, 5))])
    assert direct().evaluate(wrapped) == pytest.approx((-0.6, 2.6))
    # O-O beyond 3.5 Å, or an H 40° off the O-O line: no hydrogen bond
    far = frame_of([("O", (5, 5, 5)), ("H", (6.0, 5, 5)), ("O", (8.6, 5, 5))])
    assert np.isnan(direct().evaluate(far)).all()
    off = np.radians(40)
    bent = frame_of([("O", (5, 5, 5)), ("H", (5 + np.cos(off), 5 + np.sin(off), 5)),
                     ("O", (7.6, 5, 5))])  # fmt: skip
    assert np.isnan(direct().evaluate(bent)).all()
    # Ti is neither O nor H
    with_ti = frame_of([("O", (5, 5, 5)), ("H", (6.0, 5, 5)), ("O", (7.6, 5, 5)),
                        ("Ti", (6.0, 5.5, 5))])  # fmt: skip
    assert direct().evaluate(with_ti) == pytest.approx((-0.6, 2.6))


def test_indirect_geometry():
    # O1 - H2 ... O3 (bridge) - H4 ... O5 on a line
    atoms = [("O", (2, 5, 5)), ("H", (3.0, 5, 5)), ("O", (4.6, 5, 5)), ("H", (5.6, 5, 5)),
             ("O", (7.4, 5, 5))]  # fmt: skip
    pt = ProtonTransfer(kind="indirect", type1=[1], type2=[5], water=[3], type_map=TYPES)
    delta, d = pt.evaluate(frame_of(atoms))
    assert delta == pytest.approx(((1.0 - 1.6) + (1.0 - 1.8)) / 2)
    assert d == pytest.approx((2.6 + 2.8) / 2)
    assert pt.last_chain == (1, 2, 3, 4, 5)


def test_chain_transitions():
    far = (5, 15, 5)

    def frame(h, o3=(7.6, 5, 5), o4=far):
        # O1 (type 1) - H2 ... O3 or O4 (type 2)
        return frame_of([("O", (5, 5, 5)), ("H", (h, 5, 5)), ("O", o3), ("O", o4)])

    pt = ProtonTransfer(kind="direct", type1=[1], type2=[3, 4], type_map=TYPES)
    frames = [
        frame(6.0),  # chain 1-2-3, delta = -0.6
        frame(6.2),  # the same, delta = -0.2
        frame(6.7),  # H past the midpoint: 3-2-1, the same atoms, delta = +0.8 (continuous)
        frame(6.0, o3=(9.0, 5, 5), o4=(7.6, 5.5, 5)),  # O3 out of reach: 1-2-4, delta < 0
        frame(6.0, o3=(9.0, 5, 5)),  # no acceptor in reach: undefined
        frame(6.7),  # 3-2-1 again, delta > 0
        frame(6.2),  # 1-2-3, delta < 0
    ]
    deltas = [pt.evaluate_frame(f)["direct-delta-pt"] for f in frames]
    assert deltas[1] < 0 < deltas[2] and deltas[3] < 0 and np.isnan(deltas[4])
    t = pt.transitions()
    assert (t.frames, t.undefined, t.switches, t.lost, t.found) == (7, 1, 1, 1, 1)
    assert t.across_same_chain == 2  # frames 1 -> 2 and 5 -> 6
    assert t.across_by_switch == 1  # frame 2 -> 3: +0.8 on one chain, < 0 on the other
    assert t.across_through_undefined == 1  # frame 3 -> (4) -> 5
    pt.start_trajectory()
    assert pt.transitions().frames == 0


def bridged(h2=3.0, h4=5.6, own_h=True):
    """O1 (type 1) ... O3 (bridge water) ... O5 (type 2) on a line, H2 between O1 and O3, H4
    between O3 and O5; H6 on O3 points away from the line (so O3 owns 1, 2 or 3 H)."""
    atoms = [("O", (2, 5, 5)), ("H", (h2, 5, 5)), ("O", (4.6, 5, 5)), ("H", (h4, 5, 5)),
             ("O", (7.4, 5, 5))]  # fmt: skip
    if own_h:
        atoms.append(("H", (4.6, 6.0, 5)))
    return frame_of(atoms)


def indirect(**kw):
    return ProtonTransfer(kind="indirect", type1=[1], type2=[5], water=[3], type_map=TYPES, **kw)


def test_hop_asymmetry():
    pt = indirect()
    values = pt.evaluate_frame(bridged())
    assert list(values) == ["indirect-delta-pt", "indirect-d-pt", "indirect-asym-pt",
                            "indirect-delta1-pt", "indirect-delta2-pt"]  # fmt: skip
    assert (values["indirect-delta1-pt"], values["indirect-delta2-pt"]) == pytest.approx(
        (1.0 - 1.6, 1.0 - 1.8)
    )
    assert values["indirect-delta-pt"] == pytest.approx(((1.0 - 1.6) + (1.0 - 1.8)) / 2)
    assert values["indirect-asym-pt"] == pytest.approx(((1.0 - 1.6) - (1.0 - 1.8)) / 2)
    # the same atoms after both protons moved: the reverse chain, the same asymmetry formula
    after = pt.evaluate_frame(bridged(h2=3.6, h4=6.4))
    assert pt.last_chain == (5, 4, 3, 2, 1)
    assert after["indirect-delta-pt"] == pytest.approx(-((1.0 - 1.8) + (1.0 - 1.6)) / 2)
    assert after["indirect-asym-pt"] == pytest.approx((1.6 + 1.0 - 1.0 - 1.8) / 2)
    # the hops read from the type 1 side, as before the transfer: O1-O3 first
    assert (after["indirect-delta1-pt"], after["indirect-delta2-pt"]) == pytest.approx(
        (1.6 - 1.0, 1.8 - 1.0)
    )
    assert "direct-asym-pt" not in direct().evaluate_frame(bridged())


def test_stepwise_transfer_through_hydronium():
    path = [bridged(), bridged(h2=3.6), bridged(h2=3.6, h4=6.4)]  # O3 owns 2, 3, 2 H
    plain = indirect()
    assert np.isnan([plain.evaluate_frame(f)["indirect-delta-pt"] for f in path][1])
    pt = indirect(ionic_bridge=True)
    found = [pt.evaluate_frame(f) for f in path]
    deltas = [v["indirect-delta-pt"] for v in found]
    # the intermediate: H2 on the bridge (1.6 from O1, 1.0 from O3), H4 still on it
    assert deltas[1] == pytest.approx(((1.6 - 1.0) + (1.0 - 1.8)) / 2)
    assert found[1]["indirect-asym-pt"] == pytest.approx(((1.6 - 1.0) - (1.0 - 1.8)) / 2)
    for v in found:  # delta and Delta are the hops rotated by 45 degrees
        first, second = v["indirect-delta1-pt"], v["indirect-delta2-pt"]
        assert v["indirect-delta-pt"] == pytest.approx((first + second) / 2)
        assert v["indirect-asym-pt"] == pytest.approx((first - second) / 2)
    assert found[1]["indirect-delta1-pt"] > 0 > found[1]["indirect-delta2-pt"]  # H3O+
    assert deltas[0] < deltas[1] < deltas[2] and deltas[0] < 0 < deltas[2]
    t = pt.transitions()
    assert (t.undefined, t.switches, t.across_same_chain) == (0, 0, 1)
    # the steps the ionic bridge does not change: the same as without it
    assert deltas[0] == pytest.approx(indirect().evaluate(path[0])[0])
    assert deltas[2] == pytest.approx(indirect().evaluate(path[2])[0])


def test_stepwise_transfer_through_hydroxide():
    # O3 owns only H6; H4 has gone to O5 (1.0 from it) and points back to O3
    frame = bridged(h4=6.4)
    assert np.isnan(indirect().evaluate(frame)).all()
    pt = indirect(ionic_bridge=True)
    values = pt.evaluate_frame(frame)
    assert pt.last_chain == (1, 2, 3, 4, 5)
    assert values["indirect-delta-pt"] == pytest.approx(((1.0 - 1.6) + (1.8 - 1.0)) / 2)
    assert values["indirect-asym-pt"] == pytest.approx(((1.0 - 1.6) - (1.8 - 1.0)) / 2)


def test_ionic_bridge_ignores_a_neutral_double_donor():
    # O3 owns H2 and H4, pointing at O1 and O5; O1's own H points away: no transfer under way
    atoms = [("O", (2, 5, 5)), ("H", (3.6, 5, 5)), ("O", (4.6, 5, 5)), ("H", (5.6, 5, 5)),
             ("O", (7.4, 5, 5)), ("H", (2, 6.0, 5))]  # fmt: skip
    assert np.isnan(indirect(ionic_bridge=True).evaluate(frame_of(atoms))).all()


def test_cutoffs():
    # O1 - H2 ... O3, 2.6 Å apart, with H2 35° off the O-O axis
    h = (5 + np.cos(np.radians(35)), 5 + np.sin(np.radians(35)), 5)
    bent = frame_of([("O", (5, 5, 5)), ("H", h), ("O", (7.6, 5, 5))])
    assert np.isnan(direct().evaluate(bent)).all()  # ECToolkits' 30°
    assert not np.isnan(direct(max_angle=40).evaluate(bent)).any()
    straight = frame_of([("O", (5, 5, 5)), ("H", (6.0, 5, 5)), ("O", (8.6, 5, 5))])  # 3.6 Å
    assert np.isnan(direct().evaluate(straight)).all()
    assert direct(max_oo=3.7).evaluate(straight) == pytest.approx((1.0 - 2.6, 3.6))
    assert np.isnan(direct(max_oo=3.0).evaluate(frame_of(
        [("O", (5, 5, 5)), ("H", (6.0, 5, 5)), ("O", (8.1, 5, 5))]))).all()  # fmt: skip
    for bad in ({"max_oo": 0}, {"max_angle": 0}, {"max_angle": 200}):
        with pytest.raises(EstError, match="cutoff"):
            direct(**bad)


def water_and_sites(h=5.95, h_other=(4.3, 4.3, 5)):
    """O1: a water (H2 towards the free site O3, H4 elsewhere); O5: a protonated site whose
    H6 points at O1. Type 2: O3 and O5."""
    return frame_of([("O", (5, 5, 5)), ("H", (h, 5, 5)), ("O", (7.6, 5, 5)), ("H", h_other),
                     ("O", (5, 7.6, 5)), ("H", (5, 6.55, 5))])  # fmt: skip


def test_donor_hydrogens_gate():
    def pt(**kw):
        return ProtonTransfer(kind="direct", type1=[1], type2=[3, 5], type_map=TYPES, **kw)

    # without the gate the received hydrogen bond (O5-H6 ... O1) wins: delta jumps to > 0
    plain = pt()
    assert plain.evaluate(water_and_sites())[0] == pytest.approx(-(1.05 - 1.55))
    assert plain.last_chain == (5, 6, 1)
    # with it O1 still owns 2 H: only the hydrogen bond it donates counts
    gated = pt(donor_hydrogens=2)
    assert gated.evaluate(water_and_sites())[0] == pytest.approx(0.95 - 1.65)
    assert gated.last_chain == (1, 2, 3)
    # a real transfer: H2 passes the midpoint and O1 owns 1 H; the received bonds count now
    path = [water_and_sites(h) for h in (5.95, 6.25, 6.35, 6.8)]
    deltas = [gated.evaluate_frame(f)["direct-delta-pt"] for f in path]
    assert deltas[0] < deltas[1] < 0 < deltas[2]
    assert gated.transitions().across_same_chain == 1  # 1-2-3 becoming 3-2-1
    assert gated.transitions().across_by_switch == 0
    assert deltas[3] > 0
    with pytest.raises(EstError, match="donor hydrogens"):
        pt(donor_hydrogens=0)


def test_donor_hydrogens_gate_keeps_the_stepwise_path():
    # O1 is a water: H2 (towards the bridge) and H7 (away from the chain)
    path = [bridged(), bridged(h2=3.6), bridged(h2=3.6, h4=6.4)]
    path = [frame_of_with_h(f, (2, 4, 5)) for f in path]
    plain = indirect(ionic_bridge=True)
    gated = indirect(ionic_bridge=True, donor_hydrogens=2)
    for f in path:
        np.testing.assert_allclose(gated.evaluate(f), plain.evaluate(f))
        assert not np.isnan(gated.evaluate(f)).any()


def frame_of_with_h(frame, xyz):
    """``frame`` with one more H at ``xyz`` (the next id)."""
    return Frame(step=0, box=frame.box, ids=np.append(frame.ids, frame.ids.max() + 1),
                 positions=np.vstack([frame.positions, xyz]),
                 columns={"type": np.append(frame.columns["type"], "1")})  # fmt: skip


def test_errors():
    with pytest.raises(EstError, match="kind indirect"):
        ProtonTransfer(kind="direct", type1=[1], type2=[2], ionic_bridge=True)
    with pytest.raises(EstError, match="direct or indirect"):
        ProtonTransfer(kind="both", type1=[1], type2=[2])
    with pytest.raises(EstError, match="bridge water"):
        ProtonTransfer(kind="indirect", type1=[1], type2=[2])
    with pytest.raises(EstError, match="donor and acceptor"):
        ProtonTransfer(kind="direct", type1=[], type2=[2])
    frame = frame_of([("O", (5, 5, 5)), ("H", (6.0, 5, 5)), ("O", (7.6, 5, 5))])
    with pytest.raises(EstError, match="type_map"):
        ProtonTransfer(kind="direct", type1=[1], type2=[3], type_map={2: "O"}).evaluate(frame)
    with pytest.raises(EstError, match="not in the dump"):
        ProtonTransfer(kind="direct", type1=[1], type2=[9], type_map=TYPES).evaluate(frame)


# --- the command ------------------------------------------------------------------------------


def test_command(tmp_path, monkeypatch):
    write_run(tmp_path / "a", *frames(0, n=300))
    # the reference frames as this run's dump, 0.05 ps apart like its COLVAR
    text = (REFERENCE / "traj.lammpstrj.gz").read_bytes()
    (tmp_path / "a" / "traj.lammpstrj.gz").write_bytes(text)
    waters = str(list(range(2, 41)))
    groups = (
        "atoms:\n  type_map: {1: H, 2: O}\n  groups:\n    ads: [1]\n    site_A: [41, 42, 43]\n"
        f"    site_liquid: {waters}\n    water_oxygens: {waters}\n"
    )
    (tmp_path / "estk.yaml").write_text(CONFIG.format(pattern="a") + groups)
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, [
        "cv", "proton-transfer", "--kind", "indirect", "--donor", "ads", "--acceptor", "site_A",
        "--acceptor", "site_liquid", "--water", "water_oxygens", "--dump", "traj.lammpstrj.gz",
        "--save",
    ])  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "chosen chain between consecutive frames" in result.output
    written = tmp_path / "a" / "cv_analysis"
    assert sorted(p.name for p in written.iterdir()) == ["CV-indirect-A", "CV-indirect-liquid"]
    assert (written / "CV-indirect-A").read_text().startswith(
        "#! FIELDS time indirect-delta-A indirect-d-A indirect-asym-A indirect-delta1-A "
        "indirect-delta2-A\n"
    )  # fmt: skip
    config = load_config(tmp_path / "estk.yaml")
    assert config.cv["indirect-delta-liquid"].source == "cv_analysis/CV-indirect-liquid"
    # read back, joined with COLVAR on time
    table = Project(config).runs[0].load_cvs(["d0", "indirect-d-A"], bias=False)
    reference = np.loadtxt(REFERENCE / "ref-indirect-sites.txt")[:, 1]
    keep = ~np.isnan(reference)
    np.testing.assert_allclose(table["indirect-d-A"], reference[keep], atol=5e-6)

    # other cutoffs under their own names, next to the first ones
    result = CliRunner().invoke(app, [
        "cv", "proton-transfer", "--kind", "indirect", "--donor", "ads", "--acceptor", "site_A",
        "--water", "water_oxygens", "--dump", "traj.lammpstrj.gz", "--max-oo", "3.7",
        "--max-angle", "40", "--tag", "wide", "--save",
    ])  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "O-O below 3.7 Å, angle at most 40°" in result.output
    assert (
        (written / "CV-indirect-A-wide")
        .read_text()
        .startswith("#! FIELDS time indirect-delta-A-wide indirect-d-A-wide")
    )
    wide = np.loadtxt(written / "CV-indirect-A-wide", comments="#")[:, 1]
    assert np.isnan(wide).sum() <= np.isnan(reference).sum()  # looser: never fewer chains
    config = load_config(tmp_path / "estk.yaml")
    assert config.cv["indirect-delta-A-wide"].source == "cv_analysis/CV-indirect-A-wide"
    assert config.cv["indirect-delta-A"].source == "cv_analysis/CV-indirect-A"

    bad = CliRunner().invoke(app, ["cv", "proton-transfer", "--kind", "direct", "--donor",
                                   "nowhere", "--acceptor", "site_A"])  # fmt: skip
    assert bad.exit_code == 1 and "not a group" in bad.output
