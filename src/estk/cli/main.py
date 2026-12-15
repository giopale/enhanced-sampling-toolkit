"""Entry point of the ``estk`` command."""

from __future__ import annotations

import functools
import json
import os
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, TypeVar

import numpy as np
import typer
from rich.console import Console
from rich.table import Table

from estk import __version__
from estk.config import (
    CONFIG_FILENAME,
    ProjectConfig,
    config_template,
    find_config,
    is_bias_column,
    load_config,
    read_colvar_fields,
)
from estk.errors import EstError
from estk.logging import get_logger, setup_cli_logging

# Same as estk.paths.mep.DEFAULT_IMAGES; not imported from there to keep scipy out of start-up.
DEFAULT_IMAGES = 25

app = typer.Typer(
    help="Analysis tools for MD + enhanced sampling simulations.",
    no_args_is_help=True,
    pretty_exceptions_enable=False,
)
config_app = typer.Typer(help="Inspect, check and migrate estk.yaml.", no_args_is_help=True)
app.add_typer(config_app, name="config")
plot_app = typer.Typer(help="Figures of surfaces and paths.", no_args_is_help=True)
app.add_typer(plot_app, name="plot")

console = Console()
err_console = Console(stderr=True)
log = get_logger(__name__)

# Options given before the subcommand (estk -v --config x.yaml ...).
_state: dict[str, Any] = {"verbosity": 0, "config": None, "select": None, "show": False}

F = TypeVar("F", bound=Callable[..., Any])


def handle_errors(func: F) -> F:
    """Print estk errors as a short message and exit with code 1."""

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return func(*args, **kwargs)
        except EstError as exc:
            if _state["verbosity"] > 0:
                err_console.print_exception()
            err_console.print(f"[bold red]error:[/bold red] {exc}", highlight=False)
            raise typer.Exit(code=1) from None

    return wrapper  # type: ignore[return-value]


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"estk {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Show debug messages.")] = False,
    quiet: Annotated[bool, typer.Option("--quiet", "-q", help="Show warnings only.")] = False,
    config: Annotated[
        Path | None,
        typer.Option("--config", "-c", help=f"Project file (default: nearest {CONFIG_FILENAME})."),
    ] = None,
    show: Annotated[
        bool,
        typer.Option(
            "--show",
            help="Also show the figures in the terminal (imgcat / iTerm2 inline images); may be "
            "written anywhere on the command line.",
        ),
    ] = False,
    version: Annotated[
        bool,
        typer.Option("--version", callback=_version_callback, is_eager=True, help="Show version."),
    ] = False,
) -> None:
    _state["verbosity"] = 1 if verbose else -1 if quiet else 0
    _state["show"] = show
    _state["config"] = config
    _state["select"] = None  # set by the commands that take --select
    setup_cli_logging(_state["verbosity"])
    from estk.io.textfile import set_command

    # Recorded in the files written (estk.command); not when called from Python (e.g. tests).
    set_command(["estk", *sys.argv[1:]] if Path(sys.argv[0]).name == "estk" else None)


@app.command()
@handle_errors
def init(
    root: Annotated[str, typer.Option(help="Folder containing the run folders.")] = ".",
    pattern: Annotated[str, typer.Option(help="Glob pattern matching the run folders.")] = "*",
    force: Annotated[bool, typer.Option("--force", help="Overwrite an existing file.")] = False,
) -> None:
    """Write a commented estk.yaml in the current folder.

    If a run folder with a COLVAR file is found, a section is added for each of its CVs.
    """
    target = Path.cwd() / CONFIG_FILENAME
    if target.exists() and not force:
        raise EstError(f"{target} already exists (use --force to overwrite)")

    cvs = _discover_cvs(Path(root), pattern)
    target.write_text(config_template(root=root, pattern=pattern, cvs=cvs))
    if cvs:
        log.info("found CVs: %s", ", ".join(cvs))
    else:
        log.info("no COLVAR found in %s/%s; added an example CV section", root, pattern)
    console.print(f"wrote {target}")


def _discover_cvs(root: Path, pattern: str) -> list[str]:
    from estk.io.plumed import find_walkers, walker_file

    colvar = load_config(_state["config"]).files.colvar if _state["config"] else "COLVAR"
    for folder in sorted(p for p in root.glob(pattern) if p.is_dir()):
        walkers = find_walkers(folder, colvar)
        path = walker_file(folder, colvar, walkers[0]) if walkers else folder / colvar
        if path.is_file():
            log.debug("reading CV names from %s", path)
            return [name for name in read_colvar_fields(path) if not is_bias_column(name)]
    return []


@app.command()
@handle_errors
def runs() -> None:
    """List the runs and the simulation settings read for each one."""
    from estk.project import Project

    project = Project(_project_config())
    any_walkers = any(run.walkers is not None for run in project.runs)
    table = Table("run", *(["walkers"] if any_walkers else []), "T (K)", "timestep (ps)", "bias",
                  "bias factor", "walls", "units")  # fmt: skip
    unshared = []
    for run in project.runs:
        meta = run.metadata
        walls = ", ".join(f"{cv} [{_fmt(lo)}, {_fmt(hi)}]" for cv, (lo, hi) in meta.walls.items())
        if run.walkers is None:
            walkers = "-"
        elif len(run.walkers) == 1:
            walkers = f"walker {run.walkers[0]}"
        else:
            walkers = f"{len(run.walkers)} pooled"
            if not meta.walkers_mpi:
                unshared.append(run.name)
        table.add_row(
            run.name,
            *([walkers] if any_walkers else []),
            _fmt(meta.temperature),
            _fmt(meta.timestep),
            (
                f"{meta.bias_column} - {meta.rct_column}"
                if meta.rct_column and meta.bias_column == f"{meta.bias_label}.bias"
                else meta.bias_column or "-"
            ),  # fmt: skip
            _fmt(meta.bias_factor),
            walls or "-",
            f"{meta.time_units}, {meta.energy_units}",
        )
    console.print(table)
    if unshared:
        err_console.print(
            f"[yellow]{', '.join(unshared)}: walkers pooled but the bias has no WALKERS_MPI; "
            "pooling is right only if they share one bias[/yellow]",
            highlight=False,
        )
    overridden = sorted(
        {k for r in project.runs for k, v in r.metadata.sources.items() if v == CONFIG_FILENAME}
    )
    if overridden:
        console.print(f"set in {CONFIG_FILENAME}: {', '.join(overridden)}")


@app.command()
@handle_errors
def cvs(
    names: Annotated[list[str], typer.Argument(help="CVs or other COLVAR columns to load.")],
    time: Annotated[
        tuple[float, float] | None,
        typer.Option(help="Time window in ns, e.g. --time 0 20 (use inf for no end)."),
    ] = None,
) -> None:
    """Load CVs from every run and show how many rows were kept and the range of each CV."""
    from estk.project import Project

    project = Project(_project_config())
    table = Table("run", "rows", "time (ns)", *names, "past walls", "notes")
    for run in project.runs:
        data = run.load_cvs(names, time=time, bias=False)
        ranges = [f"{data[n].min():.4g} – {data[n].max():.4g}" for n in names]
        span = f"{data.time.min() / 1000:.3g} – {data.time.max() / 1000:.3g}"
        notes = data.report.summary().split(", ", 1)
        walls = data.report.wall_summary() or "-"
        table.add_row(
            run.name,
            str(len(data)),
            span,
            *ranges,
            walls,
            notes[1] if len(notes) > 1 else "",
        )
    console.print(table)


@app.command()
@handle_errors
def reweight(
    names: Annotated[list[str], typer.Argument(help="CVs of the grid: one (d0) or more (d0 cn).")],
    prop: Annotated[
        str | None,
        typer.Option("--property", help="Average this quantity instead of the free energy."),
    ] = None,
    source: Annotated[
        str | None,
        typer.Option(help="File holding --property when it is not a CV (e.g. model_devi.out)."),
    ] = None,
    time: Annotated[
        tuple[float, float] | None,
        typer.Option(help="Time window in ns, e.g. --time 0 20 (use inf for no end)."),
    ] = None,
    points: Annotated[
        str | None,
        typer.Option(
            help="Grid points, e.g. 300 or 300,200 (default: analysis.points in "
            "estk.yaml, else 100)."
        ),
    ] = None,
    limits: Annotated[
        list[str] | None,
        typer.Option(help="Grid limits of a CV, e.g. --limits d0=1.5,2.5 or cn=0.75, (repeat)."),
    ] = None,
    bandwidth: Annotated[
        list[str] | None,
        typer.Option(
            help="Kernel bandwidth of a CV, e.g. --bandwidth d0=0.02 (repeat), or a method for "
            "the others: scv (smoothed cross-validation), scv-weighted or silverman."
        ),
    ] = None,
    include_walls: Annotated[
        bool, typer.Option("--include-walls", help="Add the PLUMED wall energies to the bias.")
    ] = False,
    jobs: Annotated[int, typer.Option("--jobs", "-j", help="Runs computed in parallel.")] = 1,
    skip_failed: Annotated[
        bool, typer.Option("--skip-failed", help="Leave out runs that fail instead of stopping.")
    ] = False,
    combine: Annotated[
        str,
        typer.Option(
            help="Combine the runs: equal (default; every run counts the same), probability "
            "(= all frames together; for runs sharing one bias), legacy (as the original "
            "scripts), none."
        ),
    ] = "equal",
    output: Annotated[
        Path | None,
        typer.Option(
            "--output", "-o", help="Output folder (default: reweight-<cvs>[-<property>])."
        ),
    ] = None,
    compress: Annotated[
        bool, typer.Option("--compress", help="Write gzip-compressed files (.dat.gz).")
    ] = False,
    blocks: Annotated[
        int,
        typer.Option(
            help="Split each run into N time blocks (<run>.b1, ...): their spread is the error "
            "bar of one simulation, e.g. of walkers sharing a bias."
        ),
    ] = 1,
    geometric: Annotated[
        bool,
        typer.Option(
            "--geometric",
            help="Also write the geometric free-energy surfaces "
            "<run>.geometric.dat (needs the metric of estk cv metric).",
        ),
    ] = False,
    metric: Annotated[
        str | None, typer.Option(help="Metric column for --geometric (default: metric-<cvs>).")
    ] = None,
    lam: Annotated[
        float, typer.Option("--lambda", help="Length λ of the geometric surface, Å.")
    ] = 1.0,
    select: SelectOption = None,
) -> None:
    """Reweight every run to a free-energy surface (or property average) on a common grid.

    Writes one file per run, <output>/<run>.dat, and the combination of all runs,
    <output>/combined.dat, in PLUMED grid format.
    """
    _state["select"] = select
    from estk.project import Project

    mode = _combine_mode(combine)
    project = Project(_project_config())
    result = project.reweight(
        names,
        quantity=prop,
        source=source,
        time=time,
        points=_parse_points(points),
        limits=_parse_assignments(limits, "limits", pair=True),
        **_parse_bandwidth(bandwidth),
        include_walls=include_walls,
        jobs=jobs,
        skip_failed=skip_failed,
        combine=mode,
        blocks=blocks,
    )
    folder = output or Path("reweight-" + "-".join([*names, *([prop] if prop else [])]))
    paths = result.save(folder, compress=compress)
    if geometric:
        from estk.cv.metric import metric_name
        from estk.reweight.geometric import geometric_surfaces

        if prop:
            raise EstError("--geometric is for free-energy surfaces, not --property")
        suffix = ".geometric.dat.gz" if compress else ".geometric.dat"
        surfaces = geometric_surfaces(project, result, metric or metric_name(names), lam=lam,
                                      combine=mode or "equal")  # fmt: skip
        paths += [s.save(folder / f"{name}{suffix}") for name, s in surfaces.items()]
        frames = sum(s.metadata.get("metric_frames") or 0 for n, s in surfaces.items()
                     if n != "combined")  # fmt: skip
        length = _length_unit(next(iter(surfaces.values())).units)
        console.print(f"geometric surfaces (λ = {lam:g} {length}) from the metric on "
                      f"{frames} frames", style="dim")  # fmt: skip

    grid = result.grid
    for name, lo, hi, n in zip(grid.names, grid.lower, grid.upper, grid.points, strict=True):
        src_lo, src_hi = result.limit_sources[name]
        console.print(f"grid {name}: {lo:g} ({src_lo}) to {hi:g} ({src_hi}), {n} points")
    weights = result.combined.metadata["run_weights"] if result.combined is not None else {}
    # where each CV's bandwidth came from: in the header when the same for every run
    sources = {n: {s.metadata["bandwidth_source"][n] for s in result.surfaces.values()}
               for n in names}  # fmt: skip
    shared = {n: next(iter(v)) for n, v in sources.items() if len(v) == 1}
    headers = [f"h({n})\n{shared[n]}" if n in shared else f"h({n})" for n in names]
    table = Table("run", "frames", "n_eff", *headers, "weight", "past walls")
    for run_name, surface in result.surfaces.items():
        meta = surface.metadata
        report = result.tables[run_name].report
        table.add_row(
            run_name,
            str(meta["frames"]),
            f"{meta['effective_frames']:.0f}",
            *[
                f"{meta['bandwidth'][n]:.4g}"
                + ("" if n in shared else f" ({meta['bandwidth_source'][n]})")
                for n in names
            ],  # fmt: skip
            f"{weights[run_name]:.3f}" if run_name in weights else "-",
            report.wall_summary() or "-",
        )
    console.print(table)
    if mode:
        what = f"{blocks} blocks per run" if blocks > 1 else "runs"
        console.print(f"{what} combined with mode '{mode}' -> combined.dat")
    if blocks > 1:
        console.print(f"the spread between blocks (fes.err) is about √{blocks} times the "
                      "standard error of the combined surface", style="dim")  # fmt: skip
    if include_walls:
        console.print("wall energies are included in the bias")
    for run_name, reason in result.failed.items():
        err_console.print(f"[yellow]skipped {run_name}:[/yellow] {reason}", highlight=False)
    console.print(f"wrote {len(paths)} file(s) to {folder}/")


@app.command("bandwidth")
@handle_errors
def bandwidth_command(
    names: Annotated[list[str], typer.Argument(help="CVs of the grid, e.g. d0 cn.")],
    method: Annotated[
        list[str] | None,
        typer.Option(
            help="silverman, scv or scv-weighted; repeat for several (default: silverman, scv)."
        ),
    ] = None,
    time: Annotated[
        tuple[float, float] | None, typer.Option(help="Time window in ns, e.g. --time 0 20.")
    ] = None,
    include_walls: Annotated[
        bool, typer.Option("--include-walls", help="Add the PLUMED wall energies to the bias.")
    ] = False,
    save: Annotated[
        bool,
        typer.Option(
            "--save", help="Write the all-runs values (of scv, or of the one --method) to the yaml."
        ),
    ] = False,
    select: SelectOption = None,
) -> None:
    """Kernel bandwidths by Silverman's rule and by smoothed cross-validation (SCV).

    One row per run and one for all runs together. scv fits the biased frames, all equal (as
    the original scripts); scv-weighted fits the reweighted frames, i.e. the unbiased density,
    which with few effective frames smooths the barrier regions away. estk reweight uses the
    estk.yaml values, or a method with --bandwidth scv / silverman / scv-weighted.
    """
    _state["select"] = select
    from estk.config import set_cv_bandwidths
    from estk.project import Project
    from estk.reweight import estimate_bandwidths
    from estk.reweight.core import BANDWIDTH_METHODS

    methods = list(dict.fromkeys(method or ["silverman", "scv"]))
    if any(m not in BANDWIDTH_METHODS for m in methods):
        raise EstError(f"--method: choose from {', '.join(BANDWIDTH_METHODS)}")
    config = _project_config()
    if save and config.path is None:
        raise EstError(f"--save: no {CONFIG_FILENAME} found (run estk init first)")
    estimates = estimate_bandwidths(
        Project(config), names, time=time, include_walls=include_walls, methods=methods
    )

    from rich.table import Column

    columns = [Column(f"h({n})\n{m}", overflow="fold") for m in methods for n in names]
    table = Table("run", "frames", "n_eff", *columns)
    for est in estimates:
        if est.run == "all":
            table.add_section()
        table.add_row(
            est.run, str(est.frames), f"{est.effective_frames:.0f}",
            *[f"{est.bandwidths[m][n]:.3g}" for m in methods for n in names],
        )  # fmt: skip
    console.print(table)
    configured = {n: config.cv[n].bandwidth if n in config.cv else None for n in names}
    listed = ", ".join(f"{n}={_fmt(h)}" for n, h in configured.items())
    console.print(f"{CONFIG_FILENAME} (used by estk reweight): {listed}", style="dim")
    if "silverman" in methods:
        console.print("silverman: normal reference, divided by sqrt(bias factor)", style="dim")
    if "scv" in methods:
        console.print("scv: smoothed cross-validation on the biased frames", style="dim")
    if "scv-weighted" in methods:
        console.print("scv-weighted: on the reweighted frames; oversmooths barriers when the "
                      "effective frames are few", style="dim")  # fmt: skip
    if save:
        if len(methods) > 1 and "scv" not in methods:
            raise EstError("--save: give one --method to save")
        chosen = methods[0] if len(methods) == 1 else "scv"
        values = estimates[-1].bandwidths[chosen]
        set_cv_bandwidths(config.path, values)  # type: ignore[arg-type]
        listed = ", ".join(f"{n}={h:.4g}" for n, h in values.items())
        console.print(f"wrote {listed} ({chosen}, {estimates[-1].run}) to {config.path}")


@app.command("combine")
@handle_errors
def combine_files(
    files: Annotated[list[Path], typer.Argument(help="Per-run surfaces written by estk reweight.")],
    mode: Annotated[
        str, typer.Option("--mode", "-m", help="equal (default), probability or legacy.")
    ] = "equal",
    output: Annotated[Path, typer.Option("--output", "-o", help="Output file.")] = Path(
        "combined.dat"
    ),
    force: Annotated[bool, typer.Option("--force", help="Overwrite the output file.")] = False,
) -> None:
    """Combine per-run surfaces (e.g. reweight-d0-cn/0*.dat) into one, with another mode."""
    from estk.io.textfile import base_name
    from estk.reweight import combine
    from estk.surface import Surface

    chosen = _combine_mode(mode)
    if chosen is None:
        raise EstError("--mode none makes no sense here")
    if output.exists() and not force:
        raise EstError(f"{output} already exists (use --force to overwrite)")
    surfaces = {}
    for path in files:
        if base_name(path) == "combined":
            continue
        surface = Surface.load(path)
        surfaces[str(surface.metadata.get("run", base_name(path)))] = surface
    result = combine(surfaces, mode=chosen)
    result.save(output)
    table = Table("run", "weight")
    for run_name, weight in result.metadata["run_weights"].items():
        table.add_row(run_name, f"{weight:.3f}")
    console.print(table)
    console.print(f"wrote {output} (mode '{chosen}')")


@app.command()
@handle_errors
def mep(
    file: Annotated[
        Path, typer.Argument(help="Free-energy surface, e.g. reweight-d0-cn/combined.dat")
    ],
    start: Annotated[str | None, typer.Option(help="Start point, e.g. 2.09,1.98.")] = None,
    end: Annotated[str | None, typer.Option(help="End point, e.g. 1.86,1.0.")] = None,
    via: Annotated[
        list[str] | None, typer.Option(help="Point the initial path goes through (repeat).")
    ] = None,
    method: Annotated[
        str, typer.Option(help="How to find the ends: basins (default) or split (old scripts).")
    ] = "basins",
    minima: Annotated[int, typer.Option(help="Minima to use (3: the middle one is a via).")] = 2,
    split_axis: Annotated[
        str | None, typer.Option(help="CV to split along with --method split (default: first).")
    ] = None,
    min_depth: Annotated[
        float, typer.Option(help="Minimum depth of a basin, in kT (--method basins).")
    ] = 2.0,
    reverse: Annotated[bool, typer.Option("--reverse", help="Swap start and end.")] = False,
    images: Annotated[int, typer.Option(help="Images (points) along the path.")] = DEFAULT_IMAGES,
    dt: Annotated[float, typer.Option(help="String step, in CV units.")] = 0.01,
    max_steps: Annotated[int, typer.Option(help="Maximum string steps.")] = 2000,
    free_ends: Annotated[
        bool, typer.Option("--free-ends", help="Let the ends move (default: fixed on minima).")
    ] = False,
    cap: Annotated[
        float | None,
        typer.Option(help="Cap free energies above this (surface units) for the relaxation."),
    ] = None,
    runs: Annotated[
        bool,
        typer.Option(
            "--runs/--no-runs",
            help="Also evaluate the path on the per-run files next to a combined surface.",
        ),
    ] = True,
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Output file (default: <file>.mep.dat).")
    ] = None,
) -> None:
    """Minimum energy path between two minima of a free-energy surface, and its barriers."""
    from estk.io.textfile import base_name
    from estk.paths import find_minima, minimum_energy_path
    from estk.surface import Surface
    from estk.units import energy_factor, is_natural

    surface = Surface.load(file)
    reaction = load_config(_state["config"]).reaction
    names = surface.grid.names
    profiles = {}
    if runs:
        for run_name in surface.metadata.get("runs", []):
            sibling = file.parent / (run_name + file.name[len(base_name(file)) :])
            if sibling.is_file():
                profiles[run_name] = Surface.load(sibling)
    path = minimum_energy_path(
        surface,
        start=_parse_point(start, "start", len(names)),
        end=_parse_point(end, "end", len(names)),
        via=[_parse_point(v, "via", len(names)) for v in via or []],
        method=method,
        minima=minima,
        split_axis=split_axis if split_axis is not None else 0,
        min_depth_kt=min_depth,
        reverse=reverse,
        start_near=reaction.start or None,
        end_near=reaction.end or None,
        images=images,
        dt=dt,
        max_steps=max_steps,
        fixed_ends=not free_ends,
        cap=cap,
        profiles=profiles,
    )
    target = output or file.with_name(base_name(file) + ".mep.dat")
    path.save(target)

    kbt = surface.metadata.get("kbt")
    natural = is_natural(surface.units)
    to_ev = None if natural else energy_factor(surface.units) / energy_factor("ev")

    def energy(value: float) -> str:
        text = f"{value:.3f} {'natural units' if natural else surface.units}"
        text += f" = {value * to_ev:.4f} eV" if to_ev is not None else ""
        return text + (f" = {value / kbt:.2f} kT" if kbt else "")

    if method == "basins" and start is None and kbt:
        found = find_minima(surface, None, min_depth=min_depth * kbt)
        table = Table("minimum", *names, f"F ({surface.units})", "depth (kT)")
        for i, m in enumerate(found):
            depth = "global" if m.depth == float("inf") else f"{m.depth / kbt:.2f}"
            table.add_row(str(i + 1), *[f"{v:.4g}" for v in m.point], f"{m.value:.3f}", depth)
        console.print(table)
    start_point = ", ".join(f"{n}={v:.4g}" for n, v in zip(names, path.points[0], strict=True))
    end_point = ", ".join(f"{n}={v:.4g}" for n, v in zip(names, path.points[-1], strict=True))
    console.print(f"path from ({start_point}) to ({end_point}), {images} images")
    ends = path.metadata["ends"]
    hint = "; set reaction.start in estk.yaml to choose" if "reaction." not in ends \
        and ends != "given" else ""  # fmt: skip
    console.print(f"ends: {ends}{hint}", style="dim")
    if not path.metadata["converged"]:
        err_console.print(f"[yellow]not converged in {max_steps} steps[/yellow]")
    console.print(f"barrier          {energy(path.barrier)}")
    console.print(f"reverse barrier  {energy(path.reverse_barrier)}")
    console.print(f"reaction         {energy(path.reaction_energy)}")
    if path.profiles:
        barriers = path.profile_barriers()
        values = np.array(list(barriers.values()))
        listed = ", ".join(f"{k}: {v:.2f}" for k, v in barriers.items())
        kind = "block" if all(re.search(r"\.b\d+$", k) for k in barriers) else "run"
        console.print(f"barrier on each {kind} along this path ({surface.units}): {listed}")
        if len(values) > 1:
            console.print(f"  spread between {kind}s: {np.std(values):.2f} {surface.units}")
    console.print(f"wrote {target}")


UnitsOption = Annotated[
    str | None,
    typer.Option(help="Energy units shown: kJ/mol, kcal/mol, eV or kT (default: plot.units, eV)."),
]
StyleOption = Annotated[
    str | None,
    typer.Option(help="Plot style: paper, slides, or a .mplstyle file (default: plot.style)."),
]


def _display(units: str | None = None, style: str | None = None) -> tuple[str, str]:
    """Energy units and plot style: the command's options, else plot.* in estk.yaml."""
    plot = load_config(_state["config"]).plot
    return units or plot.units, style or plot.style


OutputsOption = Annotated[
    list[Path] | None,
    typer.Option("--output", "-o", help="Output file(s); the extension sets the format (repeat)."),
]

SelectOption = Annotated[
    str | None,
    typer.Option(
        "--select",
        help="Only the frames where this holds: a name under selections: in estk.yaml or a "
        "condition, e.g. '1.8 < d0 < 2.3 and cn > 1.5' (- and . in CV names as _).",
    ),
]


def _project_config() -> ProjectConfig:
    """estk.yaml, with the command's --select (if any) applied to every frame load."""
    config = load_config(_state["config"])
    if _state.get("select"):
        selection = config.select(_state["select"])
        console.print(f"selection: {selection.describe()}", style="dim")
    return config


@app.command()
@handle_errors
def info(
    files: Annotated[list[Path], typer.Argument(help="Surface or path files written by estk.")],
) -> None:
    """What a surface or path file holds: grid or images, units, and how it was made."""
    import estk
    from estk.paths import MinimumEnergyPath

    for k, file in enumerate(files):
        if k:
            console.print()
        item = estk.load(file)
        if isinstance(item, MinimumEnergyPath):
            console.print(f"[bold]{file}[/bold]: path on {', '.join(item.names)}, "
                          f"{len(item.energies)} images", highlight=False)  # fmt: skip
            console.print(f"barrier {item.barrier:.3f}, reverse barrier "
                          f"{item.reverse_barrier:.3f}, reaction {item.reaction_energy:.3f} "
                          f"({item.units})")  # fmt: skip
            if item.profiles:
                console.print(f"also along the path: {', '.join(item.profiles)}")
        else:
            kind = "free energy" if item.is_fes else f"average of {item.quantity}"
            console.print(f"[bold]{file}[/bold]: {kind}, {item.grid.ndim}-D grid", highlight=False)
            table = Table("CV", "min", "max", "points", "spacing")
            grid = item.grid
            rows = zip(grid.names, grid.lower, grid.upper, grid.points, strict=True)
            for name, lo, hi, n in rows:
                spacing = (hi - lo) / (n - 1) if n > 1 else 0.0
                table.add_row(name, f"{lo:g}", f"{hi:g}", str(n), f"{spacing:.4g}")
            console.print(table)
            finite = item.values[np.isfinite(item.values)]
            units = f" {item.units}" if item.units else ""
            if finite.size:
                console.print(f"values {finite.min():.4g} to {finite.max():.4g}{units}, "
                              f"{finite.size} of {item.values.size} points with data")  # fmt: skip
            if item.error is not None:
                console.print("with error estimate")
        meta = Table("key", "value", show_header=False, box=None)
        for key, value in item.metadata.items():
            meta.add_row(key, _format_metadata(value))
        console.print(meta)


def _format_metadata(value: Any, width: int = 100) -> str:
    import json

    from estk.io.textfile import jsonable

    if isinstance(value, str):
        return value
    text = json.dumps(jsonable(value))
    return text if len(text) <= width else text[: width - 3] + "..."


@app.command("along-path")
@handle_errors
def along_path(
    file: Annotated[Path, typer.Argument(help="Path file written by estk mep (.mep.dat).")],
    quantities: Annotated[
        list[str], typer.Argument(help="Quantities to average: CVs, or columns of --source files.")
    ],
    source: Annotated[
        list[str] | None,
        typer.Option(
            help="File of a quantity not in COLVAR/CV-<name>, e.g. "
            "max_devi_f=model_devi.out (repeat)."
        ),
    ] = None,
    time: Annotated[
        tuple[float, float] | None, typer.Option(help="Time window in ns, e.g. --time 0 20.")
    ] = None,
    bandwidth: Annotated[
        list[str] | None,
        typer.Option(help="Bandwidth of a path CV, e.g. d0=0.02, or scv / silverman."),
    ] = None,
    include_walls: Annotated[
        bool, typer.Option("--include-walls", help="Add the PLUMED wall energies to the bias.")
    ] = False,
    combine: Annotated[str, typer.Option(help="equal (default) or probability.")] = "equal",
    blocks: Annotated[
        int, typer.Option(help="Time blocks per run, as runs (error bar of one simulation).")
    ] = 1,
    x: Annotated[str, typer.Option(help="x axis: s (path coordinate) or a CV of the path.")] = "s",
    runs: Annotated[
        bool, typer.Option("--runs/--no-runs", help="Draw each run's averages too.")
    ] = True,
    units: UnitsOption = None,
    style: StyleOption = None,
    output: OutputsOption = None,
    select: SelectOption = None,
) -> None:
    """Average other quantities along a minimum energy path: what they are, on average, at
    each point of the path, per run and combined."""
    _state["select"] = select
    import matplotlib.pyplot as plt

    from estk.analysis import averages_along_path
    from estk.io.textfile import base_name
    from estk.paths import MinimumEnergyPath
    from estk.plotting import labels_from_config, plot_along_path, plot_style
    from estk.plotting.core import use_agg
    from estk.project import Project

    config = _project_config()
    path = MinimumEnergyPath.load(file)
    sources = {}
    for item in source or []:
        name, sep, value = item.partition("=")
        if not sep or not name or not value:
            raise EstError(f"--source: expected e.g. max_devi_f=model_devi.out, got {item!r}")
        sources[name] = value
    result = averages_along_path(
        Project(config), path, quantities, sources=sources, time=time,
        include_walls=include_walls, combine=combine, blocks=blocks,
        **_parse_bandwidth(bandwidth),
    )  # fmt: skip
    stem = base_name(file).removesuffix(".mep")
    data_path = result.save(file.with_name(f"{stem}.along.dat"))

    k = result.saddle_index
    table = Table("quantity", "start", "highest point", "end")
    for q in result.quantities:
        cells = []
        for i in (0, k, len(result.s) - 1):  # start, highest point, end
            value, err = result.values[q][i], result.spread[q][i]
            cells.append(f"{value:.4g}" + (f" ± {err:.2g}" if np.isfinite(err) else ""))
        table.add_row(q, *cells)
    ends = (0, k, len(result.s) - 1)
    table.add_row("effective frames", *[f"{result.effective_frames[i]:.0f}" for i in ends],
                  style="dim")  # fmt: skip
    console.print(table)
    console.print("values ± spread between runs (or blocks)", style="dim")

    units, style = _display(units, style)
    use_agg()
    with plot_style(style):
        fig = plot_along_path(result, x=x, units=units, labels=labels_from_config(config),
                              runs=runs)  # fmt: skip
        targets = output or [file.with_name(f"{stem}.along.png")]
        for target in targets:
            fig.savefig(target)
            console.print(f"wrote {target}")
        _shown(fig)
        plt.close(fig)
    console.print(f"wrote {data_path}")


@app.command("basins")
@handle_errors
def basins(
    names: Annotated[list[str], typer.Argument(help="CVs of the free-energy surface, e.g. d0 cn.")],
    surface_file: Annotated[
        Path | None,
        typer.Option(
            "--surface",
            help="Use this free-energy surface (e.g. reweight-d0-cn/combined.dat) for the grid "
            "and the basins instead of reweighting now.",
        ),
    ] = None,
    min_depth: Annotated[
        float, typer.Option(help="Basins shallower than this (kT) are merged into neighbours.")
    ] = 2.0,
    automatic: Annotated[
        bool,
        typer.Option("--automatic", help="Automatic basins even if estk.yaml names regions."),
    ] = False,
    quantity: Annotated[
        list[str] | None,
        typer.Option(help="Quantity to average in each basin, e.g. covO2c (repeat)."),
    ] = None,
    source: Annotated[
        list[str] | None,
        typer.Option(help="File of a quantity not in COLVAR/CV-<name>, e.g. q=file (repeat)."),
    ] = None,
    time: Annotated[
        tuple[float, float] | None,
        typer.Option(help="Time window in ns, e.g. --time 1 inf (skip the first ns)."),
    ] = None,
    blocks: Annotated[
        int, typer.Option(help="Time blocks per run: the error bar when there is one run.")
    ] = 4,
    combine: Annotated[str, typer.Option(help="equal (default) or probability.")] = "equal",
    points: Annotated[
        str | None,
        typer.Option(
            help="Grid points, e.g. 300 or 300,200 (default: analysis.points in "
            "estk.yaml, else 100)."
        ),
    ] = None,
    limits: Annotated[
        list[str] | None, typer.Option(help="Grid limits when reweighting, e.g. d0=1.5,2.5.")
    ] = None,
    bandwidth: Annotated[
        list[str] | None,
        typer.Option(help="Bandwidths when reweighting, e.g. d0=0.02, or scv / silverman."),
    ] = None,
    path: Annotated[
        Path | None, typer.Option(help="Minimum energy path (.mep.dat) to draw on the map.")
    ] = None,
    units: UnitsOption = None,
    style: StyleOption = None,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Output folder (default: basins-<cvs>)."),
    ] = None,
    select: SelectOption = None,
) -> None:
    """Populations of the free-energy basins, counted on the reweighted frames: automatic
    basins of the surface, or the named regions under basins: in estk.yaml. With --quantity,
    also the average of each quantity in each basin and over everything."""
    _state["select"] = select
    import matplotlib.pyplot as plt

    from estk.analysis import basin_populations
    from estk.paths import MinimumEnergyPath
    from estk.plotting import labels_from_config, plot_basins, plot_style
    from estk.plotting.core import energy_scale, use_agg
    from estk.project import Project
    from estk.surface import Surface

    config = _project_config()
    project = Project(config)
    sources = {}
    for item in source or []:
        name, sep, value = item.partition("=")
        if not sep or not name or not value:
            raise EstError(f"--source: expected e.g. covO2c=cv_analysis/CV-cov, got {item!r}")
        sources[name] = value
    mode = combine.lower()
    if surface_file is not None:
        surface = Surface.load(surface_file)
        if any([limits, bandwidth, points is not None]):
            err_console.print("[yellow]--points/--limits/--bandwidth ignored: the grid comes "
                              "from --surface[/yellow]")  # fmt: skip
    else:
        surface = project.reweight(
            names, time=time, combine=mode, points=_parse_points(points),
            limits=_parse_assignments(limits, "limits", pair=True), **_parse_bandwidth(bandwidth),
        ).combined  # fmt: skip
    result = basin_populations(
        project, names, surface=surface, min_depth_kt=min_depth, automatic=automatic,
        quantities=quantity or [],
        sources=sources, time=time, blocks=blocks, combine=mode,
    )  # fmt: skip

    folder = output or Path("basins-" + "-".join(names))
    folder.mkdir(parents=True, exist_ok=True)
    data_path = result.save(folder / "basins.dat")
    map_path = result.label_surface().save(folder / "basins-map.dat")

    units, style = _display(units, style)
    factor, unit_label = energy_scale(result.units, units, result.kbt)
    how = "named regions (estk.yaml)" if result.metadata["mode"] == "regions" \
        else f"automatic, merged below {min_depth:g} kT"  # fmt: skip
    table = Table(
        "basin", *names, f"F ({unit_label})", "in the grid", f"ΔF ({unit_label})", "surface",
        "of all frames", "n_eff", *[f"<{q}>" for q in result.quantities],
        title=f"basins: {how}",
    )  # fmt: skip

    def pm(value: float, error: float, fmt: str = ".4g") -> str:
        """value ± error; errors below rounding show as 0, unknown ones not at all."""
        if not np.isfinite(error):
            return format(value, fmt)
        error = 0.0 if error < 1e-9 * max(abs(value), 1e-300) else error
        return f"{value:{fmt}} ± {error:.2g}"

    for b in result.basins:
        delta, delta_err = result.free_energy_difference(b)
        averages = [pm(b.averages[q], b.average_errors[q]) for q in result.quantities]
        table.add_row(
            b.name, *[f"{v:.4g}" for v in b.point], f"{b.free_energy * factor:.3g}",
            pm(b.population, b.error, ".4f"),
            "0" if delta == 0 else pm(delta * factor, delta_err * factor, ".3g"),
            f"{b.surface_population:.4f}", pm(b.population_of_all, b.error_of_all, ".4f"),
            f"{b.effective_frames:.0f}", *averages,
        )  # fmt: skip
    past, past_err = result.outside_population
    empty = [""] * len(names)
    table.add_row(
        "past the walls", *empty, "", "", "", "", pm(past, past_err, ".4f"), "",
        *["" for _ in result.quantities], style="dim",
    )  # fmt: skip
    if result.undefined_fraction > 0:
        gone, gone_err = result.undefined_population
        table.add_row(
            "CV undefined", *empty, "", "", "", "", pm(gone, gone_err, ".4f"), "",
            *["" for _ in result.quantities], style="dim",
        )  # fmt: skip
    if result.deselected_fraction > 0:
        out, out_err = result.deselected_population
        table.add_row(
            "not selected", *empty, "", "", "", "", pm(out, out_err, ".4f"), "",
            *["" for _ in result.quantities], style="dim",
        )  # fmt: skip
    console.print(table)
    kind = "runs" if len(result.metadata["runs"]) > 1 else "time blocks"
    console.print(
        f"errors: standard error between {kind}; ΔF from the most populated basin; "
        "surface: populations integrated from the surface (a check); of all frames: past the "
        "walls too (the walls kept, OPES reweighted), comparable between surfaces",
        style="dim",
    )
    if result.metadata["mode"] == "regions":
        console.print(f"in no region: {result.unassigned:.4f} in the grid, "
                      f"{result.unassigned_of_all:.4f} of all frames")  # fmt: skip
    console.print(f"frames: {result.metadata['frames']} in the time window, all runs")
    if result.deselected_fraction > 0:
        console.print(
            f"not selected ({result.metadata.get('selection')}): "
            f"{100 * result.deselected_fraction:.1f} % of the frames, "
            f"{100 * result.deselected_population[0]:.1f} % of the reweighted population "
            "(in 'of all frames'; 'in the grid' is within the selection)"
        )
    console.print(f"past the grid limits (walls): {100 * result.outside_fraction:.1f} % of the "
                  f"frames, {100 * past:.1f} % of the reweighted population")  # fmt: skip
    if result.undefined_fraction > 0:
        console.print(f"{', '.join(names)} undefined (NaN, e.g. no proton-transfer chain): "
                      f"{100 * result.undefined_fraction:.1f} % of the frames, "
                      f"{100 * result.undefined_population[0]:.1f} % of the reweighted population "
                      "(in 'of all frames', not in the grid)")  # fmt: skip
    for q, (value, e) in result.totals.items():
        everything = result.totals_of_all.get(q)
        console.print(f"total <{q}> = {pm(value, e)} in the grid"
                      + (f", {pm(*everything)} over all frames" if everything else ""))  # fmt: skip
    gap = max((abs(b.population - b.surface_population) for b in result.basins), default=0.0)
    if gap > 0.05:
        err_console.print(
            f"[yellow]frames and surface disagree by up to {gap:.2f} in a population: "
            "check the bandwidths and the grid limits[/yellow]"
        )

    use_agg()
    with plot_style(style):
        drawn = MinimumEnergyPath.load(path) if path else None
        ax = plot_basins(result, surface, path=drawn, units=units,
                         labels=labels_from_config(config))  # fmt: skip
        target = folder / "basins.png"
        ax.figure.savefig(target)
        _shown(ax.figure)
        plt.close(ax.figure)
    for written in (data_path, map_path, target):
        console.print(f"wrote {written}")


@app.command("average")
@handle_errors
def average(
    quantities: Annotated[
        list[str], typer.Argument(help="Quantities to average, e.g. the cn of each site.")
    ],
    group: Annotated[
        list[str] | None,
        typer.Option(
            help="A group of quantities for the chart, e.g. O2c=cnS1,cnS2 (repeat; "
            "the bars follow the order of the groups)."
        ),
    ] = None,
    label: Annotated[
        list[str] | None, typer.Option(help="Name of a quantity on the chart, e.g. cnS1=S1.")
    ] = None,
    ylabel: Annotated[str, typer.Option(help="y-axis label of the chart.")] = "average",
    total: Annotated[
        bool,
        typer.Option(
            "--total",
            help="Add an 'all' bar: the mean of all the bars (e.g. the protonated fraction of "
            "all the sites together), with its own error bar.",
        ),
    ] = False,
    mean: Annotated[
        list[str] | None,
        typer.Option(
            "--mean",
            help="Add the mean of some quantities as a bar, e.g. B=cnO2cB1,cnO2cB2: the "
            "fraction of those sites together (repeat).",
        ),
    ] = None,
    sum_: Annotated[
        list[str] | None,
        typer.Option(
            "--sum",
            help="Add the sum of some quantities as a bar, e.g. B=cnO2cB1,cnO2cB2 (repeat).",
        ),
    ] = None,
    source: Annotated[
        list[str] | None,
        typer.Option(help="File of a quantity not in COLVAR/CV-<name>, e.g. q=file (repeat)."),
    ] = None,
    time: Annotated[
        tuple[float, float] | None,
        typer.Option(help="Time window in ns, e.g. --time 1 inf (skip the first ns)."),
    ] = None,
    blocks: Annotated[
        int, typer.Option(help="Time blocks per run: the error bar when there is one run.")
    ] = 4,
    combine: Annotated[str, typer.Option(help="equal (default) or probability.")] = "equal",
    runs: Annotated[
        bool, typer.Option("--runs/--no-runs", help="Draw each run's average as a dot.")
    ] = True,
    style: StyleOption = None,
    output: OutputsOption = None,
    select: SelectOption = None,
) -> None:
    """Equilibrium (reweighted) average of each quantity over all frames, with its error, and
    a bar chart; e.g. the occupation of each surface site from its coordination number."""
    _state["select"] = select
    import matplotlib.pyplot as plt

    from estk.analysis import ensemble_averages
    from estk.plotting import labels_from_config, plot_averages, plot_style
    from estk.plotting.core import use_agg
    from estk.project import Project

    config = _project_config()
    sources = {}
    for item in source or []:
        name, sep, value = item.partition("=")
        if not sep or not name or not value:
            raise EstError(f"--source: expected e.g. q=cv_analysis/CV-sites, got {item!r}")
        sources[name] = value
    groups: dict[str, list[str]] = {}
    for item in group or []:
        name, sep, members = item.partition("=")
        listed = [m.strip() for m in members.split(",") if m.strip()]
        if not sep or not name or not listed:
            raise EstError(f"--group: expected e.g. O2c=cnS1,cnS2, got {item!r}")
        groups[name] = listed
    names = {}
    for item in label or []:
        name, sep, text = item.partition("=")
        if not sep or not name:
            raise EstError(f"--label: expected e.g. cnS1=S1, got {item!r}")
        names[name] = text
    wanted = list(dict.fromkeys([*quantities, *(q for m in groups.values() for q in m)]))
    sums: dict[str, list[str]] = {}
    for item in sum_ or []:
        name, sep, members = item.partition("=")
        listed = [m.strip() for m in members.split(",") if m.strip()]
        if not sep or not name or not listed:
            raise EstError(f"--sum: expected e.g. B=cnO2cB1,cnO2cB2, got {item!r}")
        sums[name] = listed
        wanted += [m for m in listed if m not in wanted]
    means: dict[str, list[str]] = {}
    for item in mean or []:
        name, sep, members = item.partition("=")
        listed = [m.strip() for m in members.split(",") if m.strip()]
        if not sep or not name or not listed:
            raise EstError(f"--mean: expected e.g. B=cnO2cB1,cnO2cB2, got {item!r}")
        means[name] = listed
        wanted += [m for m in listed if m not in wanted]
    if total:
        plotted = [q for m in groups.values() for q in m] if groups else list(quantities)
        means["all"] = list(dict.fromkeys(plotted))
    result = ensemble_averages(Project(config), wanted, sources=sources, time=time,
                               blocks=blocks, combine=combine.lower(), sums=sums,
                               means=means)  # fmt: skip

    table = Table("quantity", "group", "average", "error", *result.runs)
    group_of = {q: g for g, members in groups.items() for q in members}
    group_of.update({name: "sum of " + ", ".join(m) for name, m in sums.items()})
    group_of.update({name: "mean of " + ", ".join(m) for name, m in means.items()})
    for q in result.quantities:
        table.add_row(q, group_of.get(q, ""), f"{result.values[q]:.4g}",
                      f"{result.errors[q]:.2g}" if np.isfinite(result.errors[q]) else "-",
                      *[f"{result.runs[r][q]:.4g}" for r in result.runs])  # fmt: skip
    console.print(table)
    if "selected_share" in result.metadata:
        share, share_err = result.metadata["selected_share"]
        console.print(
            f"averages over the selection ({result.metadata['selection']}): "
            f"{100 * result.metadata['selected_frames']:.1f} % of the frames, "
            f"{100 * share:.1f} % ± {100 * share_err:.1g} of the reweighted population"
            if np.isfinite(share_err) else
            f"averages over the selection ({result.metadata['selection']}): "
            f"{100 * result.metadata['selected_frames']:.1f} % of the frames, "
            f"{100 * share:.1f} % of the reweighted population"
        )  # fmt: skip
    how = result.metadata["error"] or "no error bar (one run; use --blocks)"
    console.print(f"reweighted over {result.metadata['frames']} frames; error: standard error "
                  f"{how}", style="dim")  # fmt: skip

    targets = output or [Path("averages.png")]
    data_path = result.save(targets[0].with_suffix(".dat"))
    _, style = _display(None, style)
    use_agg()
    with plot_style(style):
        chart_labels = {**labels_from_config(config), **names}
        ax = plot_averages(result, quantities=quantities, groups=groups or None,
                           labels=chart_labels, ylabel=ylabel, runs=runs)  # fmt: skip
        for target in targets:
            ax.figure.savefig(target)
            console.print(f"wrote {target}")
        _shown(ax.figure)
        plt.close(ax.figure)
    console.print(f"wrote {data_path}")


@app.command("barrier")
@handle_errors
def barrier(
    folder: Annotated[
        Path, typer.Argument(help="Folder of estk reweight --geometric, e.g. reweight-d0-cn.")
    ],
    start: Annotated[str | None, typer.Option(help="Start point, e.g. 2.09,1.98.")] = None,
    end: Annotated[str | None, typer.Option(help="End point, e.g. 1.86,1.0.")] = None,
    min_depth: Annotated[
        float, typer.Option(help="Basins shallower than this (kT) are merged into neighbours.")
    ] = 2.0,
    automatic: Annotated[
        bool,
        typer.Option("--automatic", help="Automatic basins even if estk.yaml names regions."),
    ] = False,
    images: Annotated[int, typer.Option(help="Images (points) along the paths.")] = DEFAULT_IMAGES,
    units: UnitsOption = None,
) -> None:
    """Barriers from the standard and the geometric free-energy surface, side by side:
    F_TS - min F and F_TS - F_A (standard), F^G_TS - F_A (geometric, independent of how the
    CVs are parametrized), with F_A the free energy of the start basin, and ΔF = F_B - F_A."""
    from estk.analysis.barriers import QUANTITIES, free_energy_barriers
    from estk.io.textfile import write_text_atomic
    from estk.plotting.core import energy_scale
    from estk.project import Project
    from estk.surface import Surface

    def load(stem: str) -> Surface | None:
        for suffix in (".dat", ".dat.gz"):
            if (folder / f"{stem}{suffix}").is_file():
                return Surface.load(folder / f"{stem}{suffix}")
        return None

    fes, geometric = load("combined"), load("combined.geometric")
    if fes is None or geometric is None:
        raise EstError(f"{folder}: needs combined.dat and combined.geometric.dat "
                       "(estk reweight ... --geometric)")  # fmt: skip
    runs = {}
    for name in fes.metadata.get("runs", []):
        pair = load(name), load(f"{name}.geometric")
        if pair[0] is not None and pair[1] is not None:
            runs[name] = pair
    names = fes.grid.names
    result = free_energy_barriers(
        Project(_project_config()), fes, geometric, runs=runs,
        start=_parse_point(start, "start", len(names)), end=_parse_point(end, "end", len(names)),
        min_depth_kt=min_depth, automatic=automatic, path_options={"images": images},
    )  # fmt: skip
    result.standard_path.save(folder / "barrier-standard.mep.dat")
    result.geometric_path.save(folder / "barrier-geometric.mep.dat")

    units, _ = _display(units, None)
    factor, label = energy_scale(result.units, units, result.kbt)
    a, b = result.basins

    def cell(key: str) -> str:
        value, error = result.values[key] * factor, result.errors.get(key)
        return f"{value:.3g}" + (f" ± {error * factor:.2g}" if error is not None else "")

    table = Table(f"({label})", f"forward {a} → {b}", f"reverse {b} → {a}",
                  title=f"barriers on {' / '.join(names)}")  # fmt: skip
    for key, text in QUANTITIES:
        table.add_row(text, cell(f"forward.{key}"), cell(f"reverse.{key}"))
    table.add_row("ΔF = F_B - F_A", cell("dF"), "", style="dim")
    console.print(table)
    console.print(
        f"F_A, F_B: -kT ln ∫ exp(-F/kT) ds over the basins ({result.metadata['basin_mode']}); "
        f"λ = {result.metadata['lambda_angstrom']:g} {_length_unit(result.units)}; "
        + (f"errors: standard error between {len(result.runs)} runs" if result.errors
           else "no errors (needs per-run surfaces)"),
        style="dim",
    )  # fmt: skip
    keys = list(result.values)
    lines = ["#! FIELDS quantity value error " + " ".join(f"run.{r}" for r in result.runs)]
    lines.append(f"#! SET estk.units {json.dumps(result.units)}")
    lines.append(f"#! SET estk.basins {json.dumps(list(result.basins))}")
    for key in keys:
        cells = [result.values[key], result.errors.get(key, float("nan")),
                 *[r[key] for r in result.runs.values()]]  # fmt: skip
        lines.append(" ".join([key, *(f"{v:.10g}" for v in cells)]))
    write_text_atomic(folder / "barriers.dat", "\n".join(lines) + "\n")
    console.print(f"wrote {folder / 'barriers.dat'} and the two paths (barrier-*.mep.dat)")


structures_app = typer.Typer(
    help="Atomic configurations picked from the simulations.", no_args_is_help=True
)
app.add_typer(structures_app, name="structures")


@structures_app.command("basins")
@handle_errors
def structures_basins(
    names: Annotated[list[str], typer.Argument(help="CVs of the free-energy surface, e.g. d0 cn.")],
    n: Annotated[int, typer.Option("-n", help="Structures per basin.")] = 10,
    basin: Annotated[
        list[str] | None, typer.Option(help="Basin to sample (repeat; default: all).")
    ] = None,
    surface_file: Annotated[
        Path | None,
        typer.Option(
            "--surface",
            help="Free-energy surface for the grid and the basins (default: reweight now).",
        ),
    ] = None,
    min_depth: Annotated[
        float, typer.Option(help="Basins shallower than this (kT) are merged into neighbours.")
    ] = 2.0,
    automatic: Annotated[
        bool,
        typer.Option("--automatic", help="Automatic basins even if estk.yaml names regions."),
    ] = False,
    mode: Annotated[
        str,
        typer.Option(
            help="boltzmann (default: as the free energy, low F more often) or "
            "uniform (every frame of the basin alike)."
        ),
    ] = "boltzmann",
    quantity: Annotated[
        list[str] | None,
        typer.Option(help="Other quantity to write in the headers, e.g. covO2c (repeat)."),
    ] = None,
    source: Annotated[
        list[str] | None,
        typer.Option(help="File of a quantity not in COLVAR/CV-<name>, e.g. q=file (repeat)."),
    ] = None,
    time: Annotated[
        tuple[float, float] | None,
        typer.Option(help="Time window in ns, e.g. --time 1 inf (skip the first ns)."),
    ] = None,
    combine: Annotated[str, typer.Option(help="equal (default) or probability.")] = "equal",
    dump: Annotated[
        str, typer.Option(help="LAMMPS dump in each run folder (walkers: traj.<i>.lammpstrj).")
    ] = "traj.lammpstrj",
    seed: Annotated[int, typer.Option(help="Random seed (the same seed, the same sample).")] = 0,
    type_map: Annotated[
        str | None,
        typer.Option(
            help="Element of each atom type, e.g. 1=H,2=O,3=Ti (default: atoms.type_map "
            "in estk.yaml, else the dump's element column)."
        ),
    ] = None,
    points: Annotated[
        str | None,
        typer.Option(
            help="Grid points, e.g. 300 or 300,200 (default: analysis.points in "
            "estk.yaml, else 100)."
        ),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="extxyz file (default: structures-<cvs>.extxyz)."),
    ] = None,
    select: SelectOption = None,
) -> None:
    """Sample structures from the free-energy basins (those of estk basins) and write them to
    one extended-XYZ file, with each frame's CVs, basin, run, step and free energy in its
    header."""
    _state["select"] = select
    from estk.analysis.structures import sample_basins
    from estk.project import Project
    from estk.surface import Surface

    config = _project_config()
    project = Project(config)
    sources = {}
    for item in source or []:
        name, sep, value = item.partition("=")
        if not sep or not name or not value:
            raise EstError(f"--source: expected e.g. covO2c=cv_analysis/CV-cov, got {item!r}")
        sources[name] = value
    if surface_file is not None:
        surface = Surface.load(surface_file)
    else:
        surface = project.reweight(names, time=time, combine=combine.lower(),
                                   points=_parse_points(points)).combined  # fmt: skip
    sample = sample_basins(
        project, names, surface, n=n, basins=basin, min_depth_kt=min_depth, automatic=automatic,
        quantities=quantity or [], sources=sources, time=time, mode=mode.lower(),
        combine=combine.lower(), dump=dump, seed=seed,
    )  # fmt: skip
    target = output or Path("structures-" + "-".join(names) + ".extxyz")
    units, _ = _display(None, None)
    types = None
    if type_map:
        try:
            pairs = [item.split("=", 1) for item in type_map.split(",") if item.strip()]
            types = {int(k): v.strip() for k, v in pairs}
        except ValueError:
            raise EstError(f"--type-map: expected e.g. 1=H,2=O,3=Ti, got {type_map!r}") from None
        if not types or not all(types.values()):
            raise EstError(f"--type-map: expected e.g. 1=H,2=O,3=Ti, got {type_map!r}")
    sample.write(project, target, dump=dump, units=units, type_map=types)

    from estk.plotting.core import energy_scale

    kbt = surface.metadata.get("kbt")
    factor, unit_label = energy_scale(surface.units, units, kbt)
    table = Table(
        "basin", "structures", "frames to draw from", "effective frames",
        f"F ({unit_label}) of the structures", *[f"{c} range" for c in names],
    )  # fmt: skip
    for name, count in sample.candidates.items():
        frames = [f for f in sample.frames if f.basin == name]
        if not frames:
            table.add_row(name, "0", str(count), "-", "-", *["-" for _ in names])
            continue
        fes = np.array([f.free_energy for f in frames]) * factor
        ranges = [f"{min(f.values[c] for f in frames):.3g} – {max(f.values[c] for f in frames):.3g}"
                  for c in names]  # fmt: skip
        table.add_row(name, str(len(frames)), str(count), f"{sample.effective[name]:.0f}",
                      f"{np.nanmin(fes):.3g} – {np.nanmax(fes):.3g}", *ranges)  # fmt: skip
    console.print(table)
    console.print(f"wrote {len(sample.frames)} structures to {target} (mode {mode.lower()})")


@plot_app.command("surface")
@handle_errors
def plot_surface_command(
    files: Annotated[
        list[Path], typer.Argument(help="Surface file(s); several = small multiples.")
    ],
    path: Annotated[
        Path | None, typer.Option("--path", help="Path file (.mep.dat) to draw on top.")
    ] = None,
    units: UnitsOption = None,
    vmax: Annotated[
        float | None,
        typer.Option(help="Top of the colour scale, in the units shown (default 20 kT)."),
    ] = None,
    step: Annotated[
        float | None,
        typer.Option(help="Contour lines at fixed intervals from 0, e.g. 0.1 (0: no lines)."),
    ] = None,
    levels: Annotated[
        str | None,
        typer.Option(help="Contour levels, e.g. 0,0.1,0.2,0.4 (also sets the colour range)."),
    ] = None,
    ncols: Annotated[int, typer.Option(help="Columns of small multiples.")] = 3,
    contour_labels: Annotated[
        str,
        typer.Option(
            help="Numbers on the contour lines: all, some (default), none, or the levels to "
            "label, e.g. 2,6,10."
        ),
    ] = "some",
    cmap: Annotated[
        str | None,
        typer.Option(
            help="Colour map: a matplotlib name (viridis) or one colour (#2659D8: that "
            "colour at the lowest value, fading to white)."
        ),
    ] = None,
    style: StyleOption = None,
    output: OutputsOption = None,
) -> None:
    """Free-energy map (or property map / 1D profile), optionally with a path on top."""
    import matplotlib.pyplot as plt

    from estk.paths import MinimumEnergyPath
    from estk.plotting import labels_from_config, plot_style, plot_surface, plot_surfaces
    from estk.plotting.core import use_agg
    from estk.surface import Surface

    units, style = _display(units, style)
    use_agg()
    level_list = None
    if levels is not None:
        try:
            level_list = [float(v) for v in levels.split(",") if v.strip()]
        except ValueError:
            raise EstError(f"--levels: expected numbers like 0,0.1,0.2, got {levels!r}") from None
    which: str | list[float] = contour_labels
    if contour_labels not in ("all", "some", "none"):
        try:
            which = [float(v) for v in contour_labels.split(",") if v.strip()]
        except ValueError:
            raise EstError(
                f"--contour-labels: all, some, none or levels like 2,6,10, not {contour_labels!r}"
            ) from None
    labels = labels_from_config(load_config(_state["config"]))
    mep_path = MinimumEnergyPath.load(path) if path else None
    surfaces = {f.stem: Surface.load(f) for f in files}
    targets = output or [files[0].with_suffix(".png")]
    with plot_style(style):
        if len(surfaces) == 1:
            ax = plot_surface(
                next(iter(surfaces.values())), path=mep_path, units=units, vmax=vmax,
                contour_step=step, levels=level_list, contour_labels=which, labels=labels,
                cmap=cmap,
            )  # fmt: skip
            fig = ax.figure
        else:
            fig = plot_surfaces(
                surfaces, ncols=ncols, path=mep_path, units=units, vmax=vmax, contour_step=step,
                levels=level_list, contour_labels=which, labels=labels, cmap=cmap,
            )  # fmt: skip
        for target in targets:
            fig.savefig(target)
        _shown(fig)
        plt.close(fig)
    console.print(f"wrote {', '.join(str(t) for t in targets)}")


@plot_app.command("path")
@handle_errors
def plot_path_command(
    file: Annotated[Path, typer.Argument(help="Path file written by estk mep (.mep.dat).")],
    units: UnitsOption = None,
    runs: Annotated[
        bool, typer.Option("--runs/--no-runs", help="Draw each run's profile too.")
    ] = True,
    annotate: Annotated[
        bool, typer.Option("--annotate/--no-annotate", help="Write the barriers in the plot.")
    ] = True,
    style: StyleOption = None,
    output: OutputsOption = None,
) -> None:
    """Free energy along a minimum energy path, with each run's profile and the barriers."""
    import matplotlib.pyplot as plt

    from estk.paths import MinimumEnergyPath
    from estk.plotting import plot_path_profile, plot_style
    from estk.plotting.core import use_agg

    units, style = _display(units, style)
    use_agg()
    mep_path = MinimumEnergyPath.load(file)
    name = file.name.removesuffix(".dat")
    targets = output or [file.with_name(name + ".png")]
    with plot_style(style):
        ax = plot_path_profile(mep_path, units=units, runs=runs, annotate=annotate)
        for target in targets:
            ax.figure.savefig(target)
        _shown(ax.figure)
        plt.close(ax.figure)
    console.print(f"wrote {', '.join(str(t) for t in targets)}")


convergence_app = typer.Typer(
    help="How the barrier converges with time or bandwidth.", no_args_is_help=True
)
app.add_typer(convergence_app, name="convergence")


def _convergence(
    names: list[str],
    parameter: str,
    values: list[float],
    *,
    cv: str | None,
    start: float | None,
    time: tuple[float, float] | None,
    path: Path | None,
    relax: bool,
    points: str,
    limits: list[str] | None,
    bandwidth: list[str] | None,
    include_walls: bool,
    combine: str,
    jobs: int,
    method: str,
    split_axis: str | None,
    min_depth: float,
    reverse: bool,
    units: str | None,
    style: str | None,
    save_steps: bool,
    output: Path | None,
) -> None:
    import matplotlib.pyplot as plt

    from estk.analysis import barrier_convergence
    from estk.paths import MinimumEnergyPath
    from estk.plotting import plot_convergence, plot_style
    from estk.plotting.core import use_agg
    from estk.project import Project

    units, style = _display(units, style)
    mode = _combine_mode(combine)
    if mode is None:
        raise EstError("--combine none: the barrier is measured on the combined surface")
    folder = output or Path("convergence-" + "-".join(names) + f"-{parameter}")
    project = Project(_project_config())
    result = barrier_convergence(
        project,
        names,
        parameter,
        values,
        cv=cv,
        start=start,
        time=time,
        path=MinimumEnergyPath.load(path) if path else None,
        relax=relax,
        reweight_options={
            "points": _parse_points(points),
            "limits": _parse_assignments(limits, "limits", pair=True),
            **_parse_bandwidth(bandwidth),
            "include_walls": include_walls,
            "combine": mode,
            "jobs": jobs,
        },
        path_options={
            "method": method,
            "split_axis": split_axis if split_axis is not None else 0,
            "min_depth_kt": min_depth,
            "reverse": reverse,
        },
        save_steps=folder / "steps" if save_steps else None,
    )
    table_path = result.save(folder / "convergence.dat")
    if result.path is not None:
        result.path.save(folder / "reference.mep.dat")
    use_agg()
    with plot_style(style):
        ax = plot_convergence(result, units=units)
        ax.figure.savefig(folder / "convergence.png")
        ax.figure.savefig(folder / "convergence.pdf")
        _shown(ax.figure)
        plt.close(ax.figure)

    from estk.plotting.core import energy_scale

    factor, unit_label = energy_scale(result.units, units, result.metadata.get("kbt"))
    table = Table(result.label, "frames", "barrier", "reverse", "reaction", "spread")
    for row in result.rows:
        table.add_row(
            f"{row.value:g}",
            str(row.frames),
            *[f"{v * factor:.3f}" for v in (row.barrier, row.reverse_barrier,
                                             row.reaction_energy)],
            f"{row.spread * factor:.3f}" if np.isfinite(row.spread) else "-",
        )  # fmt: skip
    console.print(table)
    console.print(f"energies in {unit_label}; wrote {table_path} and convergence.png/.pdf")


_RELAX = Annotated[
    bool, typer.Option("--relax", help="Relax the path on each surface (default: fixed path).")
]
_PATH = Annotated[Path | None, typer.Option("--path", help="Reference path (default: computed).")]


@convergence_app.command("time")
@handle_errors
def convergence_time(
    names: Annotated[list[str], typer.Argument(help="CVs of the grid, e.g. d0 cn.")],
    until: Annotated[
        float | None, typer.Option(help="End of the last time window, in ns (with --step).")
    ] = None,
    step: Annotated[float, typer.Option(help="Spacing of the window ends, in ns.")] = 1.0,
    values: Annotated[
        str | None,
        typer.Option(help="Window ends in ns, e.g. 2,4,8,16 (instead of --until and --step)."),
    ] = None,
    start: Annotated[
        float | None,
        typer.Option(
            help="Start of every window, in ns (drop equilibration; default: the start "
            "of analysis.time in estk.yaml, else 0)."
        ),
    ] = None,
    path: _PATH = None,
    relax: _RELAX = False,
    points: Annotated[
        str | None,
        typer.Option(
            help="Grid points, e.g. 300 or 300,200 (default: analysis.points in "
            "estk.yaml, else 100)."
        ),
    ] = None,
    limits: Annotated[list[str] | None, typer.Option(help="Grid limits, e.g. d0=1.5,2.2.")] = None,
    bandwidth: Annotated[
        list[str] | None, typer.Option(help="Bandwidth, e.g. d0=0.02, or scv / silverman.")
    ] = None,
    include_walls: Annotated[bool, typer.Option("--include-walls")] = False,
    combine: Annotated[str, typer.Option(help="equal (default), probability or legacy.")] = "equal",
    jobs: Annotated[int, typer.Option("--jobs", "-j")] = 1,
    method: Annotated[str, typer.Option(help="Minima for the path: basins or split.")] = "basins",
    split_axis: Annotated[str | None, typer.Option(help="CV to split along.")] = None,
    min_depth: Annotated[float, typer.Option(help="Minimum basin depth, kT.")] = 2.0,
    reverse: Annotated[bool, typer.Option("--reverse", help="Swap the path's ends.")] = False,
    units: UnitsOption = None,
    style: StyleOption = None,
    save_steps: Annotated[
        bool, typer.Option("--save-steps", help="Keep each step's surface and path.")
    ] = False,
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Output folder.")] = None,
    select: SelectOption = None,
) -> None:
    """Barrier against the length of the simulation: windows start..start+step, ...,
    start..until, or start..t for each t in --values."""
    _state["select"] = select
    if start is None:  # the start of analysis.time in estk.yaml, if set
        window = load_config(_state["config"]).analysis.time
        start = window[0] if window is not None else None
    if values is not None:
        if until is not None:
            raise EstError("give either --values or --until (with --step), not both")
        try:
            ends = sorted({float(v) for v in values.split(",") if v.strip()})
        except ValueError:
            raise EstError(f"--values: expected times like 2,4,8, got {values!r}") from None
        if not ends:
            raise EstError("--values: give at least one window end")
        early = [t for t in ends if t <= (start or 0.0)]
        if early:
            raise EstError(
                f"--values: window ends must be after the start ({start or 0.0:g} ns), not "
                f"{', '.join(f'{t:g}' for t in early)}"
            )
    else:
        if until is None:
            raise EstError("give the window ends with --until (and --step) or --values")
        if step <= 0 or until <= 0:
            raise EstError("--until and --step must be positive")
        first = (start or 0.0) + step
        ends = list(np.arange(first, until + step / 2, step))
        if not ends:
            raise EstError("no time windows: --until must be after --start")
    _convergence(
        names, "time", ends, cv=None, start=start, time=None, path=path, relax=relax,
        points=points, limits=limits, bandwidth=bandwidth, include_walls=include_walls,
        combine=combine, jobs=jobs, method=method, split_axis=split_axis, min_depth=min_depth,
        reverse=reverse, units=units, style=style, save_steps=save_steps, output=output,
    )  # fmt: skip


@convergence_app.command("bandwidth")
@handle_errors
def convergence_bandwidth(
    names: Annotated[list[str], typer.Argument(help="CVs of the grid, e.g. d0 cn.")],
    cv: Annotated[str, typer.Option(help="CV whose bandwidth is varied.")],
    values: Annotated[
        str | None, typer.Option(help="Bandwidths, e.g. 0.005,0.01,0.02,0.04.")
    ] = None,
    range_: Annotated[
        tuple[float, float] | None,
        typer.Option("--range", help="Smallest and largest bandwidth (with --num)."),
    ] = None,
    num: Annotated[int, typer.Option(help="Bandwidths in --range (log-spaced).")] = 10,
    time: Annotated[
        tuple[float, float] | None, typer.Option(help="Time window in ns (default: all).")
    ] = None,
    path: _PATH = None,
    relax: _RELAX = False,
    points: Annotated[
        str | None,
        typer.Option(
            help="Grid points, e.g. 300 or 300,200 (default: analysis.points in "
            "estk.yaml, else 100)."
        ),
    ] = None,
    limits: Annotated[list[str] | None, typer.Option(help="Grid limits, e.g. d0=1.5,2.2.")] = None,
    bandwidth: Annotated[
        list[str] | None, typer.Option(help="Bandwidth of the other CVs, e.g. cn=0.03.")
    ] = None,
    include_walls: Annotated[bool, typer.Option("--include-walls")] = False,
    combine: Annotated[str, typer.Option(help="equal (default), probability or legacy.")] = "equal",
    jobs: Annotated[int, typer.Option("--jobs", "-j")] = 1,
    method: Annotated[str, typer.Option(help="Minima for the path: basins or split.")] = "basins",
    split_axis: Annotated[str | None, typer.Option(help="CV to split along.")] = None,
    min_depth: Annotated[float, typer.Option(help="Minimum basin depth, kT.")] = 2.0,
    reverse: Annotated[bool, typer.Option("--reverse", help="Swap the path's ends.")] = False,
    units: UnitsOption = None,
    style: StyleOption = None,
    save_steps: Annotated[
        bool, typer.Option("--save-steps", help="Keep each step's surface and path.")
    ] = False,
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Output folder.")] = None,
    select: SelectOption = None,
) -> None:
    """Barrier against the kernel bandwidth of one CV."""
    _state["select"] = select
    if values is not None:
        try:
            scan = [float(v) for v in values.split(",") if v.strip()]
        except ValueError:
            raise EstError(f"--values: expected numbers like 0.01,0.02, got {values!r}") from None
    elif range_ is not None:
        lo, hi = range_
        if not 0 < lo < hi:
            raise EstError("--range needs 0 < smallest < largest")
        scan = list(np.geomspace(lo, hi, num))
    else:
        raise EstError("give the bandwidths with --values or --range")
    _convergence(
        names, "bandwidth", scan, cv=cv, start=None, time=time, path=path, relax=relax,
        points=points, limits=limits, bandwidth=bandwidth, include_walls=include_walls,
        combine=combine, jobs=jobs, method=method, split_axis=split_axis, min_depth=min_depth,
        reverse=reverse, units=units, style=style, save_steps=save_steps, output=output,
    )  # fmt: skip


cv_app = typer.Typer(help="CVs computed from the trajectories.", no_args_is_help=True)
app.add_typer(cv_app, name="cv")


@cv_app.command("compute")
@handle_errors
def cv_compute(
    plumed_input: Annotated[
        Path, typer.Argument(help="PLUMED input defining the CVs and the PRINT file(s).")
    ],
    dump: Annotated[
        str, typer.Option(help="LAMMPS dump in each run folder (walkers: traj.<i>.lammpstrj).")
    ] = "traj.lammpstrj",
    every: Annotated[int, typer.Option(help="Use every n-th frame of the dump.")] = 1,
    jobs: Annotated[int, typer.Option("--jobs", "-j", help="Dumps read in parallel.")] = 1,
    save: Annotated[
        bool, typer.Option("--save", help="Set cv.<name>.source in estk.yaml to the files written.")
    ] = False,
) -> None:
    """Compute the CVs printed by a PLUMED input on every frame of each run's dump, without
    PLUMED (DISTANCE, DISTANCES with MIN/MAX, COORDINATION, COMBINE, CUSTOM). Times are step x
    timestep, as in COLVAR."""
    from estk.config import set_cv_values
    from estk.cv import CVProgram, compute_cvs
    from estk.project import Project

    config = load_config(_state["config"])
    if save and config.path is None:
        raise EstError(f"--save: no {CONFIG_FILENAME} found (run estk init first)")
    project = Project(config)
    written = compute_cvs(project.runs, plumed_input, dump=dump, every=every, jobs=jobs)
    table = Table("run", "walker", "frames", "steps", "file")
    for item in written:
        steps = f"{item.first_step} – {item.last_step}"
        walker = "-" if item.walker is None else str(item.walker)
        table.add_row(item.run, walker, str(item.frames), steps,
                      os.path.relpath(item.path, config.runs_root))  # fmt: skip
    console.print(table)
    program = CVProgram.from_plumed(plumed_input)
    sources = {arg: p.file for p in program.prints for arg in p.args}
    if save:
        set_cv_values(config.path, "source", sources)  # type: ignore[arg-type]
        console.print(f"set cv.<name>.source in {config.path}: "
                      + ", ".join(f"{n} -> {f}" for n, f in sources.items()))  # fmt: skip
    else:
        listed = ", ".join(sources)
        console.print(f"to use {listed}: --save, or cv.<name>.source in {CONFIG_FILENAME}",
                      style="dim")  # fmt: skip


@cv_app.command("metric")
@handle_errors
def cv_metric(
    names: Annotated[list[str], typer.Argument(help="CVs of the surface, e.g. d0 cn.")],
    plumed_input: Annotated[
        Path | None,
        typer.Option(
            "--plumed",
            help="PLUMED input defining the CVs (default: the first "
            "run's own input, files.plumed_input).",
        ),
    ] = None,
    output_dir: Annotated[
        str, typer.Option(help="Folder in each run for the metric file.")
    ] = "cv_analysis",
    dump: Annotated[str, typer.Option(help="LAMMPS dump in each run folder.")] = "traj.lammpstrj",
    every: Annotated[int, typer.Option(help="Use every n-th frame of the dump.")] = 1,
    jobs: Annotated[int, typer.Option("--jobs", "-j", help="Dumps read in parallel.")] = 1,
    save: Annotated[
        bool, typer.Option("--save", help="Set cv.<name>.source in estk.yaml to the files written.")
    ] = False,
) -> None:
    """The metric sqrt(det G), G_ij = grad s_i . grad s_j over all atoms (Å), of the CVs on
    each dump frame, for the geometric free-energy surface (estk reweight --geometric). The
    CVs are recomputed with their own definitions and compared with COLVAR."""
    from estk.config import set_cv_values
    from estk.cv import Metric, compute_cvs
    from estk.cv.metric import metric_name
    from estk.project import Project

    config = load_config(_state["config"])
    if save and config.path is None:
        raise EstError(f"--save: no {CONFIG_FILENAME} found (run estk init first)")
    project = Project(config)
    if not project.runs:
        raise EstError("no runs found")
    source = plumed_input or project.runs[0].plumed_path
    name = metric_name(names)
    program = Metric.from_plumed(source, names, file=f"{output_dir}/CV-{name}")
    console.print(f"CVs from {source}", style="dim")
    written = compute_cvs(project.runs, program, dump=dump, every=every, jobs=jobs)
    table = Table("run", "walker", "frames", "steps", "file")
    for item in written:
        walker = "-" if item.walker is None else str(item.walker)
        table.add_row(item.run, walker, str(item.frames), f"{item.first_step} – {item.last_step}",
                      os.path.relpath(item.path, config.runs_root))  # fmt: skip
    console.print(table)
    sources = {v: program.file for v in program.values}
    if save:
        set_cv_values(config.path, "source", sources)  # type: ignore[arg-type]
        config = load_config(_state["config"])
    else:  # this command still needs them, for the check below
        from estk.config import CVConfig

        for value, file in sources.items():
            config.cv[value] = CVConfig(source=file)

    # the recomputed CVs against COLVAR, at the same steps
    check = Table("run", *[f"max |Δ{c}|" for c in names], "frames compared")
    worst = 0.0
    for run in Project(config).runs:
        t = run.load_cvs([*names, *(f"check-{c}" for c in names)], time=(None, None),
                         select=False)  # fmt: skip
        diffs = [float(np.max(np.abs(t[c] - t[f"check-{c}"]))) for c in names]
        scales = [max(1e-12, float(np.ptp(t[c]))) for c in names]
        worst = max(worst, *(d / s for d, s in zip(diffs, scales, strict=True)))
        check.add_row(run.name, *[f"{d:.3g}" for d in diffs], str(len(t)))
    console.print(check)
    if worst > 1e-3:
        err_console.print(
            "[yellow]the recomputed CVs differ from COLVAR: check that the PLUMED input "
            "defines them as in the simulation (atoms, switching function, units)[/yellow]"
        )
    else:
        console.print("recomputed CVs match COLVAR", style="dim")
    if save:
        console.print(f"set cv.<name>.source in {config.path}: {', '.join(sources)}")


@cv_app.command("proton-transfer")
@handle_errors
def cv_proton_transfer(
    kind: Annotated[str, typer.Option(help="direct or indirect (one bridge water).")],
    donor: Annotated[
        str, typer.Option(help="Type 1 oxygens: a group of atoms.groups, or ids (262 or 1-5,9).")
    ],
    acceptor: Annotated[
        list[str], typer.Option(help="Type 2 oxygens, e.g. site_A (repeat: one CV pair each).")
    ],
    water: Annotated[
        str | None, typer.Option(help="Bridge water oxygens (indirect), e.g. water_oxygens.")
    ] = None,
    output_dir: Annotated[
        str, typer.Option(help="Folder in each run for the CV files.")
    ] = "cv_analysis",
    dump: Annotated[str, typer.Option(help="LAMMPS dump in each run folder.")] = "traj.lammpstrj",
    every: Annotated[int, typer.Option(help="Use every n-th frame of the dump.")] = 1,
    jobs: Annotated[int, typer.Option("--jobs", "-j", help="Dumps read in parallel.")] = 1,
    save: Annotated[
        bool, typer.Option("--save", help="Set cv.<name>.source in estk.yaml to the files written.")
    ] = False,
    ectoolkits_compat: Annotated[
        bool,
        typer.Option(
            "--ectoolkits-compat",
            help="Also accept bridges equal to the donor or acceptor, as ECToolkits "
            "(to compare with old CV files; see the docs).",
        ),
    ] = False,
    ionic_bridge: Annotated[
        bool,
        typer.Option(
            "--ionic-bridge",
            help="Indirect: also follow a stepwise transfer through an H3O+ or OH- bridge "
            "(delta stays defined in the intermediate).",
        ),
    ] = False,
    max_oo: Annotated[
        float, typer.Option(help="Longest O-O distance of a hop, in Å (ECToolkits: 3.5).")
    ] = 3.5,
    max_angle: Annotated[
        float,
        typer.Option(help="Widest hydrogen-bond angle of a hop, in degrees (ECToolkits: 30)."),
    ] = 30.0,
    donor_hydrogens: Annotated[
        int | None,
        typer.Option(
            help="H of an intact donor, e.g. 2 for water: a chain counts with the proton still "
            "on the donor only while it owns that many, and with the proton moved only while it "
            "owns fewer (removes jumps between donated and received hydrogen bonds)."
        ),
    ] = None,
    tag: Annotated[
        str | None,
        typer.Option(
            help="Appended to the CV names and files, e.g. a40 gives indirect-delta-B-a40: "
            "keeps runs with other cutoffs apart."
        ),
    ] = None,
) -> None:
    """Proton-transfer CVs (delta, d) between donor and acceptor oxygens, as ECToolkits'
    ProtonTransferCV, from each run's dump. Writes <kind>-delta-<site> and <kind>-d-<site>,
    and for indirect also <kind>-asym-<site>, the hop asymmetry (about +0.8 A with both protons
    on the bridge, -0.8 A with neither, 0 for a concerted transfer), and the two hops
    <kind>-delta1-<site> (type 1 side) and <kind>-delta2-<site> (type 2 side)."""
    from estk.config import set_cv_values
    from estk.cv import ProtonTransfer, compute_cvs
    from estk.project import Project

    config = load_config(_state["config"])
    if save and config.path is None:
        raise EstError(f"--save: no {CONFIG_FILENAME} found (run estk init first)")
    groups = config.atoms.groups

    def atoms(spec: str, option: str) -> list[int]:
        if spec in groups:
            return list(groups[spec])
        try:
            ids: list[int] = []
            for part in spec.split(","):
                lo, _, hi = part.partition("-")
                ids += list(range(int(lo), int(hi or lo) + 1))
            return ids
        except ValueError:
            known = ", ".join(groups) or "none in estk.yaml"
            raise EstError(f"--{option} {spec!r}: not a group ({known}) nor atom ids") from None

    programs = []
    for site in acceptor:
        name = site.removeprefix("site_") if site in groups else site.replace(",", "_")
        if tag:
            name = f"{name}-{tag}"
        programs.append(ProtonTransfer(
            kind=kind, type1=atoms(donor, "donor"), type2=atoms(site, "acceptor"),
            water=atoms(water, "water") if water else [], name=name,
            file=f"{output_dir}/CV-{kind}-{name}", type_map=config.atoms.type_map,
            ectoolkits_compat=ectoolkits_compat, ionic_bridge=ionic_bridge, max_oo=max_oo,
            max_angle=max_angle, donor_hydrogens=donor_hydrogens,
        ))  # fmt: skip
    if not config.atoms.type_map:
        log.info("no atoms.type_map in %s: O and H come from the dump's element column",
                 CONFIG_FILENAME)  # fmt: skip
    project = Project(config)
    written = compute_cvs(project.runs, programs, dump=dump, every=every, jobs=jobs)
    table = Table("run", "walker", "frames", "steps", "file")
    for item in written:
        walker = "-" if item.walker is None else str(item.walker)
        table.add_row(item.run, walker, str(item.frames), f"{item.first_step} – {item.last_step}",
                      os.path.relpath(item.path, config.runs_root))  # fmt: skip
    console.print(table)
    _print_chain_transitions(written, every)
    console.print(f"hops: O-O below {max_oo:g} Å, angle at most {max_angle:g}°"
                  + (", ionic bridges" if ionic_bridge else "")
                  + (f", donor with {donor_hydrogens} H" if donor_hydrogens else ""),
                  style="dim")  # fmt: skip
    sources = {v: program.file for program in programs for v in program.values}
    if save:
        set_cv_values(config.path, "source", sources)  # type: ignore[arg-type]
        console.print(f"set cv.<name>.source in {config.path}: {', '.join(sources)}")
    else:
        console.print(f"to use {', '.join(sources)}: --save, or cv.<name>.source in "
                      f"{CONFIG_FILENAME}", style="dim")  # fmt: skip


def _print_chain_transitions(written: list[Any], every: int) -> None:
    """How often the proton-transfer chain changes between consecutive frames, and how
    delta = 0 is crossed: continuously, by a change of chain, or through undefined frames."""
    table = Table("run", "CV", "undefined", "switches", "δ=0 same", "δ=0 switch", "δ=0 gap",
                  title="chosen chain between consecutive frames")  # fmt: skip
    for item in written:
        t = item.transitions
        if t is None or not t.frames:
            continue
        run = item.run if item.walker is None else f"{item.run}.{item.walker}"
        table.add_row(
            run, Path(item.path).name.removeprefix("CV-"), f"{t.undefined / t.frames:.0%}",
            f"{t.switches / max(t.frames - 1, 1):.0%}", str(t.across_same_chain),
            _highlight(t.across_by_switch, t.across_same_chain),
            _highlight(t.across_through_undefined, t.across_same_chain),
        )  # fmt: skip
    if not table.rows:
        return
    console.print(table)
    console.print(
        "undefined: frames without a chain; switches: frame pairs whose chain changed (a chain "
        "is its atoms: D-H-A becoming A-H-D is the same chain). Sign changes of δ: on the same "
        "chain (continuous), by a switch, or across a gap of undefined frames. The last two are "
        "jumps across δ = 0, not flux through it: the geometric FES assumes smooth CVs"
        + (f". With --every {every} the frames are {every} dump frames apart" if every > 1
           else ""),
        style="dim",
    )  # fmt: skip


def _highlight(count: int, reference: int) -> str:
    """The count, in yellow when it is at least a tenth of the continuous crossings."""
    return f"[yellow]{count}[/yellow]" if count and count >= 0.1 * max(reference, 1) else str(count)


check_app = typer.Typer(help="Checks of the simulations.", no_args_is_help=True)
app.add_typer(check_app, name="check")


def _shown(fig: object) -> None:
    """Show the figure in the terminal with --show."""
    if _state.get("show"):
        from estk.cli.show import show_figure

        show_figure(fig)


def _save_figure(fig: object, targets: list[Path]) -> None:
    import matplotlib.pyplot as plt

    for target in targets:
        fig.savefig(target)  # type: ignore[attr-defined]
    _shown(fig)
    plt.close(fig)  # type: ignore[arg-type]
    console.print(f"wrote {', '.join(str(t) for t in targets)}")


@check_app.command("opes")
@handle_errors
def check_opes(
    log_time: Annotated[bool, typer.Option("--log-time", help="Logarithmic time axis.")] = False,
    style: StyleOption = None,
    output: OutputsOption = None,
) -> None:
    """OPES quantities (rct, zed, neff, nker) against time, and whether c(t) has levelled off."""
    from estk.analysis import opes_columns, opes_summary, read_timeseries
    from estk.plotting import plot_style
    from estk.plotting.core import use_agg
    from estk.plotting.diagnostics import plot_timeseries
    from estk.project import Project

    project = Project(_project_config())
    series = {}
    columns: list[str] = []
    for run in project.runs:
        names = opes_columns(run)
        series[run.name] = read_timeseries(run, names)
        columns += [c for c in names if c not in columns]
    units = project.runs[0].metadata.energy_units
    table = Table("run", "time (ns)", *columns, f"rct change, last quarter ({units})")
    for name, ts in series.items():
        summary = opes_summary(ts)
        change = "-" if summary.rct_change is None else f"{summary.rct_change:+.3g}"
        table.add_row(
            name, f"{summary.time:.3g}",
            *[f"{summary.final[c]:.4g}" if c in summary.final else "-" for c in columns], change,
        )  # fmt: skip
    console.print(table)
    console.print("final values; a converged run has an almost constant rct (c(t))")
    _, style = _display(style=style)
    use_agg()
    with plot_style(style):
        fig = plot_timeseries(
            series,
            columns,
            log_time=log_time,
            log_columns=[c for c in columns if c.endswith((".zed", ".neff"))],
        )
        _save_figure(fig, output or [Path("opes.png")])


@check_app.command("model-deviation")
@handle_errors
def check_model_deviation(
    column: Annotated[str, typer.Option(help="Column to check.")] = "max_devi_f",
    file: Annotated[
        str | None, typer.Option(help="File in each run (default: files.model_deviation).")
    ] = None,
    levels: Annotated[
        str, typer.Option(help="Trust levels low,high (e.g. 0.2,0.35 eV/Å).")
    ] = "0.2,0.35",
    time: Annotated[tuple[float, float] | None, typer.Option(help="Time window in ns.")] = None,
    style: StyleOption = None,
    output: OutputsOption = None,
) -> None:
    """Model deviation of the ML potential: fraction of frames below, between and above the
    trust levels, and its time series and distribution."""
    from estk.analysis import deviation_stats, read_timeseries
    from estk.plotting import plot_style
    from estk.plotting.core import use_agg
    from estk.plotting.diagnostics import plot_model_deviation
    from estk.project import Project

    try:
        low, high = (float(v) for v in levels.split(","))
    except ValueError:
        raise EstError(f"--levels: expected two numbers like 0.2,0.35, got {levels!r}") from None
    project = Project(_project_config())
    name = file or project.config.files.model_deviation
    series = {}
    for run in project.runs:
        ts = read_timeseries(run, [column], name)
        if time is not None:
            ts = ts.select((ts.time >= time[0]) & (ts.time <= time[1]))
        series[run.name] = ts
    table = Table("run", "frames", f"< {low:g}", f"{low:g} - {high:g}", f">= {high:g}", "mean",
                  "max")  # fmt: skip

    def add(label: str, part: object, **style: Any) -> None:
        stats = deviation_stats(part, column, low, high)  # type: ignore[arg-type]
        table.add_row(
            label, str(stats.frames), f"{100 * stats.below:.1f} %",
            f"{100 * stats.between:.1f} %", f"{100 * stats.above:.1f} %", f"{stats.mean:.3g}",
            f"{stats.maximum:.3g}", **style,
        )  # fmt: skip

    for run_name, ts in series.items():
        if ts.walker is None:
            add(run_name, ts)
            continue
        for walker, rows in ts.segments():  # each walker, then all of them
            add(f"{run_name}.w{walker}", ts.select(rows), style="dim")
        add(f"{run_name} (all)", ts, end_section=True)
    console.print(table)
    _, style = _display(style=style)
    use_agg()
    with plot_style(style):
        fig = plot_model_deviation(series, column, low=low, high=high)
        _save_figure(fig, output or [Path("model_deviation.png")])


def _length_unit(energy_units: str) -> str:
    """Å, or the MD code's own length unit for natural (LJ) units."""
    from estk.units import is_natural

    return "σ (length unit)" if is_natural(energy_units) else "Å"


def _parse_point(text: str | None, option: str, ndim: int) -> list[float] | None:
    if text is None:
        return None
    try:
        values = [float(v) for v in text.split(",")]
    except ValueError:
        values = []
    if len(values) != ndim:
        raise EstError(f"--{option}: expected {ndim} comma-separated numbers, got {text!r}")
    return values


def _combine_mode(text: str) -> str | None:
    from estk.reweight import COMBINE_MODES

    if text.lower() == "none":
        return None
    if text.lower() not in COMBINE_MODES:
        raise EstError(f"unknown mode '{text}' (choose from {', '.join(COMBINE_MODES)}, none)")
    return text.lower()


def _parse_points(text: str | None) -> int | list[int] | None:
    if text is None:
        return None  # analysis.points in estk.yaml, else 100
    try:
        values = [int(v) for v in text.split(",")]
    except ValueError:
        raise EstError(f"--points: expected integers like 100 or 100,80, got {text!r}") from None
    return values[0] if len(values) == 1 else values


def _parse_assignments(
    items: list[str] | None, option: str, *, pair: bool
) -> dict[str, Any] | None:
    """Parse ``NAME=value`` (or ``NAME=lo,hi`` with ``pair``; either side may be empty)."""
    if not items:
        return None
    parsed: dict[str, Any] = {}
    for item in items:
        name, sep, value = item.partition("=")
        try:
            if not sep or not name:
                raise ValueError
            if pair:
                lo, comma, hi = value.partition(",")
                if not comma:
                    raise ValueError
                parsed[name] = (float(lo) if lo else None, float(hi) if hi else None)
            else:
                parsed[name] = float(value)
        except ValueError:
            example = "d0=1.5,2.5" if pair else "d0=0.02"
            raise EstError(f"--{option}: expected e.g. {example}, got {item!r}") from None
    return parsed


def _parse_bandwidth(items: list[str] | None) -> dict[str, Any]:
    """``--bandwidth`` values: ``NAME=h`` per CV, or one method name (scv, silverman)."""
    from estk.reweight.core import BANDWIDTH_METHODS

    methods = [item for item in items or [] if item in BANDWIDTH_METHODS]
    if len(methods) > 1:
        raise EstError(f"--bandwidth: one method only, got {', '.join(methods)}")
    values = [item for item in items or [] if item not in BANDWIDTH_METHODS]
    return {
        "bandwidth": _parse_assignments(values, "bandwidth", pair=False),
        "bandwidth_method": methods[0] if methods else None,
    }


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:g}"


@config_app.command("show")
@handle_errors
def config_show() -> None:
    """Print the settings in effect and where each one comes from."""
    cfg = load_config(_state["config"])
    if cfg.path is None:
        console.print(f"no {CONFIG_FILENAME} found; using defaults")
    else:
        console.print(f"configuration: {cfg.path}")

    table = Table("setting", "value", "source")
    for key, value, source in cfg.explain():
        style = None if source == "default" else "bold"
        table.add_row(key, _format_value(value), source, style=style)
    table.add_row("(runs root, resolved)", str(cfg.runs_root), "", style="dim")
    console.print(table)


def _format_value(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, dict):
        return ", ".join(f"{k}: {v}" for k, v in value.items()) or "{}"
    return str(value)


@config_app.command("validate")
@handle_errors
def config_validate() -> None:
    """Check estk.yaml; exits with code 1 if it is invalid."""
    path = _state["config"] or find_config()
    if path is None:
        raise EstError(f"no {CONFIG_FILENAME} found in this folder or its parents")
    load_config(path)
    console.print(f"{path}: OK")


@config_app.command("migrate")
@handle_errors
def config_migrate(
    case_file: Annotated[Path, typer.Argument(help="Old Hydra case file (config/case/*.yaml).")],
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Write here instead of printing.")
    ] = None,
    force: Annotated[bool, typer.Option("--force", help="Overwrite the output file.")] = False,
) -> None:
    """Convert an old Hydra case file to estk.yaml."""
    from estk.migrate import migrate_case_yaml

    text, dropped = migrate_case_yaml(case_file)
    if output is None:
        console.print(text, highlight=False, markup=False, soft_wrap=True)
    else:
        if output.exists() and not force:
            raise EstError(f"{output} already exists (use --force to overwrite)")
        output.write_text(text)
        load_config(output)  # make sure the result is valid
        err_console.print(f"wrote {output}")

    if dropped:
        err_console.print(f"\n[yellow]not migrated ({len(dropped)}):[/yellow]")
        for item in dropped:
            err_console.print(f"  {item}", highlight=False, markup=False)


def run() -> None:
    """The ``estk`` command: ``app``, with ``--show`` accepted anywhere on the command line."""
    from estk.cli.show import move_show_first

    sys.argv = move_show_first(sys.argv)
    app()
