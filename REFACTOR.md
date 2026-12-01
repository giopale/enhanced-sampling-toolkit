# Refactor plan

This document tracks the refactor of the code in `to_refactor/` into an installable,
documented toolkit. The refactoring was done with Claude (Anthropic's AI assistant, through
Claude Code), directed and reviewed by Giorgio Palermo. There is one section per functionality,
each with:

- **Current state**: what the code does today and where it lives
- **Problems**: what makes it hard to use, maintain or trust
- **Target design**: where it goes and what the API/CLI looks like
- **Status**: `todo` / `in progress` / `done`

Update the status line of a section when work on it starts or finishes, and the
[status overview](#status-overview) table with it.

**Naming:** the pip package is `enhanced-sampling-toolkit`; the import package, the command and
the project file are `estk` / `estk.yaml`. (`est` is already taken on PyPI.)

---

## Design overview (A + C)

The toolkit becomes a **Python library first** (usable from scripts and notebooks), with a
**thin command-line interface** on top. Hydra is removed.

### Principles

1. **Infer, don't ask.** Anything the simulation files already contain (temperature, timestep,
   bias factor, PLUMED walls, available CVs) is read from them. The config only overrides it.
2. **Explicit data flow.** Every step returns an object (`FreeEnergySurface`, `Path`, ...) and
   writes one self-describing file. The next step takes that object or file as input. No step
   finds its input by globbing for a file-name convention.
3. **Each kind of setting has one home:**

   | Kind of setting | Lives in | Example |
   |---|---|---|
   | Facts about the system | `estk.yaml` (project file) | CV labels, limits, bandwidths, atom types |
   | Choices for this run | CLI flags / function arguments | which CVs, time window, number of minima |
   | Cosmetics | plot styles (`--style paper`, `.mplstyle`) | colours, font sizes, figure size |
   | Defaults | code | grid size 100×100, string method `dt` |

4. **No global state.** Functions take arguments and return values. Nothing reads or rewrites a
   shared config object.
5. **Errors are exceptions with clear messages.** No `sys.exit()` in library code; the CLI turns
   exceptions into a clean error message and a non-zero exit code.

### Package layout

```
pyproject.toml
src/estk/
├── __init__.py          # public API: Project, FreeEnergySurface, Path, ...
├── config.py            # estk.yaml schema (pydantic) + loader
├── errors.py            # EstError and subclasses
├── logging.py           # get_logger, CLI logging set-up
├── migrate.py           # old Hydra case YAML -> estk.yaml
├── project.py           # Project: run discovery + high-level methods
├── io/
│   ├── lammps.py        # log.lammps parsing
│   ├── plumed.py        # PLUMED input / state / COLVAR parsing
│   ├── colvar.py        # time-aligned CV table assembly
│   ├── grids.py         # FES / property grid read/write (native + PLUMED text)
│   └── trajectory.py    # H5MD / lammpstrj / xyz frame access
├── reweight/
│   ├── weights.py       # bias -> frame log-weights
│   ├── kde.py           # KDE FES and KDE-averaged properties (log-space)
│   ├── bandwidth.py     # Silverman, SCV
│   └── average.py       # combining several runs
├── surface.py           # FreeEnergySurface / PropertySurface classes
├── paths/
│   ├── string2d.py      # string method
│   └── mep.py           # minima picking, MEP, barrier
├── analysis/
│   ├── convergence.py   # barrier vs time / vs parameter
│   ├── structures.py    # frame selection near points / in basins
│   ├── along_path.py    # CV averages along a path
│   └── proton_transfer.py
├── plotting/
│   ├── styles/          # bundled .mplstyle files
│   ├── surface.py
│   ├── path.py
│   └── diagnostics.py
├── cli/
│   ├── main.py          # Typer app: `estk ...`
│   └── ...              # one module per command group
└── logging.py
tests/
docs/
```

### User-facing shape

```yaml
# estk.yaml
runs:
  root: .
  pattern: "00*"

files:                  # optional; these are the defaults
  lammps_log: log.lammps
  plumed_input: plumed.plumed
  colvar: COLVAR

cv:
  d0:
    label: "d(Ti–O) (Å)"
    limits: [1.5, 2.5]
    bandwidth: 0.0216
  cn:
    label: "CN(O–H)"
    limits: [0.75, null]   # null: from the PLUMED walls, then the data range

atoms:
  type_map: {1: H, 2: O, 3: Ti}
```

```python
from estk import Project
proj = Project("estk.yaml")
fes = proj.reweight(cvs=("d0", "cn"), time=(0, 20))
path = fes.mep(minima=2, split="vertical")
print(path.barrier)
```

```bash
estk reweight d0 cn --time 0 20                  # -> reweight-d0-cn/{000,...,combined}.dat
estk mep reweight-d0-cn/combined.dat             # -> reweight-d0-cn/combined.mep.dat
```

---

## Status overview

| # | Functionality | Status |
|---|---|---|
| 1 | [Packaging and entry point](#1-packaging-and-entry-point) | in progress |
| 2 | [Configuration](#2-configuration) | done |
| 3 | [Logging and error handling](#3-logging-and-error-handling) | done |
| 4 | [Run discovery and simulation metadata](#4-run-discovery-and-simulation-metadata) | done |
| 5 | [CV data loading](#5-cv-data-loading) | done |
| 6 | [Frame weights and KDE reweighting](#6-frame-weights-and-kde-reweighting) | done |
| 7 | [Combining runs](#7-combining-runs) | done |
| 8 | [Bandwidth selection](#8-bandwidth-selection) | done |
| 9 | [Surface file format](#9-surface-file-format) | done |
| 10 | [Minimum-energy path (string method)](#10-minimum-energy-path-string-method) | done |
| 11 | [Barrier convergence](#11-barrier-convergence) | done |
| 12 | [Surface plotting](#12-surface-plotting) | done |
| 13 | [CVs along the path](#13-cvs-along-the-path) | done |
| 14 | [Structure extraction](#14-structure-extraction) | in progress |
| 15 | [Proton-transfer CVs](#15-proton-transfer-cvs) | done |
| 16 | [Diagnostic plots](#16-diagnostic-plots) | done |
| 17 | [Standalone tools](#17-standalone-tools) | todo |
| 18 | [Tests, CI and docs](#18-tests-ci-and-docs) | in progress |
| 19 | [Basin populations](#19-basin-populations) | done |

---

## 1. Packaging and entry point

**Status:** in progress

**Done:** `pyproject.toml` (setuptools, `src/estk/`, Python ≥ 3.10, `estk` console script, `dev`
extra, ruff and pytest settings), package skeleton with `estk --version`.
**Left:** extras `structures`/`pt` and the scientific dependencies (added with the sections that
need them); delete the dead files and `to_refactor/` once their logic has moved.

### Current state
- `to_refactor/fes.py` is a Hydra app. It reads `cfg._target_` (e.g. `commands.mep.run`),
  imports the module and calls `run(cfg)`.
- Modules import each other as top-level names (`from utils import ...`,
  `from logger_setup import logger`), so the code only works when run from inside `to_refactor/`.
- No `pyproject.toml` or requirements file. Dependencies are implicit: hydra-core, omegaconf,
  rich, numpy, scipy, matplotlib, pandas, h5py, ase, MDAnalysis, tqdm, `ectoolkits`.
- Dead files: `commands/reweight_property_old.py`, `commands/find_structures_bin.py`,
  `commands/plot_cvs_along_mep.py.bak`.

### Problems
- Can't be installed, imported from elsewhere, or tested.
- `parser.py` has the same name as a former standard-library module, and `utils.py` is a
  catch-all.
- Each command module re-implements its own startup (style, job discovery, logging banner).

### Target design
- `pyproject.toml` with `src/estk/` layout and a console script `estk = estk.cli.main:app`.
- Core dependencies: numpy, scipy, matplotlib, pydantic, typer, rich, pyyaml (no h5py: the
  output files are text, section 9).
- Optional extras: `estk[structures]` (ase), `estk[pt]` (MDAnalysis, ectoolkits).
- Code modules arranged as in the [package layout](#package-layout); relative imports inside the
  package.
- Delete the dead files once their remaining useful logic has been moved (see sections 6, 13, 14).
- Keep `to_refactor/` read-only during the migration and delete it at the end.

---

## 2. Configuration

**Status:** done

**Done:** `src/estk/config.py` (schema, `find_config`, `load_config`, `explain`, template),
`src/estk/migrate.py`, and the commands `estk init`, `estk config show|validate|migrate`.
Tested in `tests/test_config.py`, `tests/test_migrate.py`, `tests/test_cli.py`.
**Handled elsewhere:** `config show` lists only `estk.yaml` and default values for now; values
from CLI flags and from the simulation files are added with sections 4 and 6. Plot styles are
part of section 12.

### Current state
- `config/common.yaml` holds defaults. `config/command/*.yaml` only set `_target_` and a dummy
  `param`. `config/case/*.yaml` (up to ~600 lines) hold everything else.
- The case file mixes system facts (`cvs.<name>.limits/sigma`, atom indices), command settings
  (`convergence_barrier.*`, `find_structures*`, `cvs_along_mep.*`), plot cosmetics
  (`surface_data.<prop>.plot.*`) and per-run choices (`time_interval`, `property`,
  `just_average`, `cvs.select`).
- The `mep:` block is repeated 4 times and the `plot:` block 7 times under `surface_data`.
- Hard-coded absolute paths (`mplstyle.dir: /users/pgiorgio/...`, cluster scratch paths).
- `temp: 350` is in the config but the temperature is actually parsed from `log.lammps`.

### Problems
- A new user can't tell which keys matter for which command.
- Global keys change the behaviour of every command, and commands rewrite the config
  (`convergence_barrier_time` sets `cfg.time_interval` then calls `reweight_property`).
- No validation: typos are silently ignored or fail deep inside a run.
- Hydra override syntax (`cvs.select=[d0,cn]`, `???`, `+key=`) is a hurdle for newcomers.

### Target design
- One small, optional `estk.yaml` per project, validated with pydantic models in `estk/config.py`:
  - `runs`: `root`, `pattern`
  - `files`: names of the LAMMPS log, PLUMED input and COLVAR files
  - `cv.<name>`: `label`, `units`, `limits`, `bandwidth`, `scale`, `source` (for CVs stored
    in separate `CV-<name>` files). Either end of `limits` can be `null`; `min:` / `max:` can
    be used instead.
  - `atoms`: `type_map`, named groups of 1-based atom indices (e.g. `water_oxygens`, surface
    sites)
  - `plot`: default `style`
- Every command setting becomes a CLI flag / function argument with a default in code.
- Plot cosmetics move to bundled styles (`estk/plotting/styles/*.mplstyle`) chosen with `--style`.
  A user can pass a path to their own `.mplstyle`.
- Precedence: CLI flag > `estk.yaml` > value read from the simulation files > code default.
- `estk init` writes a commented `estk.yaml` with the CVs found in the first run's COLVAR.
- `estk config show` prints the merged, effective settings and where each value came from.
- Migration: a one-off `estk config migrate case.yaml` that converts the CV block and atom
  groups of an old case file and lists the keys it dropped.
- YAML, because it is what users of the old config already write, and it has `null` and
  anchors (`&name` / `*name`) for values repeated across CVs. Duplicated keys are an error
  (plain PyYAML silently keeps the last one), and pydantic validation catches YAML's type
  guessing (e.g. `no` read as `false`).
- The config file is searched for in the current folder and its parents; `--config` selects
  another file. Relative paths in it are resolved against the file's folder.

---

## 3. Logging and error handling

**Status:** done

**Done:** `src/estk/logging.py`, `src/estk/errors.py`, and error handling in the CLI.
**Handled elsewhere:** `--skip-failed` is added with the multi-run reweighting (section 6).

### Current state
- `logger_setup.py` clears the root logger's handlers at import and configures a logger named
  `"opes-metad-fes"`.
- Output mixes `logger`, `rich.print` and bare `print`.
- Errors are handled with `sys.exit()` (often with no message) and `assert`.
- `ProcessPoolExecutor` failures in `reweight_property` are logged and the run continues, so a
  failed run silently drops out of the average.

### Problems
- Importing the package changes global logging for anyone who uses it as a library.
- Library code that calls `sys.exit()` can't be used from a notebook.

### Target design
- `estk/logging.py`: library modules use `logging.getLogger(__name__)` and never configure
  handlers. The CLI installs a `rich` handler and maps `-v/-q` to log levels.
- Custom exceptions (`EstError`, `ConfigError`, `MissingFileError`, `MissingLimitsError`) with
  clear messages. The CLI catches `EstError` and prints it without a traceback (unless `-v`).
- A failure in a run stops the combined calculation unless `--skip-failed` is given, and
  skipped runs are listed in the summary and the output metadata.

---

## 4. Run discovery and simulation metadata

**Status:** done

**Done:** `src/estk/io/lammps.py`, `src/estk/io/plumed.py`, `src/estk/units.py`,
`src/estk/project.py` (`Project`, `Run`, `RunMetadata`), the `simulation:` overrides in
estk.yaml, and `estk runs`. Tested in `tests/test_io_lammps_plumed.py` and
`tests/test_project.py`.

Notes on what was built:
- LAMMPS: units, timestep and thermostat temperature are those in effect at the **last** `run`
  command (equilibration settings before it are ignored). Supported thermostats: `nvt`/`npt`
  (`temp` keyword) and `langevin`, `temp/csvr`, `temp/csld`, `temp/berendsen`, `temp/rescale`.
  A temperature ramp or several thermostats give a warning.
- PLUMED: `INCLUDE`, multi-line `...` blocks, `{...}` values, `LABEL=`, `ENDPLUMED`, `UNITS`.
  Walls with several `ARG`/`AT` values are read per CV. The bias factor comes from `BIASFACTOR`,
  else from `#! SET biasfactor` in the state file. If there are several biases the first is used
  (warning). If the log has no temperature, the bias's `TEMP=` is used.
- Runs are folders matching the pattern **that contain a COLVAR file** (others are skipped and
  listed), in natural order (`run-2` before `run-10`). The folder name identifies the run.
- **Multiple walkers** (LAMMPS partitions): a folder with `COLVAR.<i>`, `log.lammps.<i>`,
  `model_devi.<i>.out`, ... holds the walkers of one simulation. A walker's file is
  `name.<i>` (LAMMPS) or `stem.<i>.ext` (PLUMED); `plumed.plumed` and the state file are
  shared. With `WALKERS_MPI` on the bias the walkers share it, so the folder is **one run**
  whose frames are those of all walkers pooled. That is exact: every frame is weighted with
  the same bias, so the pooled surface equals the `probability` combination of the walkers
  (tested to 1e-9). Without `WALKERS_MPI` each walker is a run (`<folder>.w<i>`);
  `runs.walkers: pool|separate` overrides. Settings come from the first walker's log (the
  plain `log.lammps` of a partitioned run only has the partition summary). `CVTable.walker`
  and `TimeSeries.walker` give each row's walker; `estk runs` shows the walkers, `estk check
  model-deviation` has a row per walker, and the diagnostic plots draw each walker in its
  run's colour.
- **Blocks** (`estk reweight --blocks N`): walkers that share a bias are not independent, so
  their spread is no error bar. Each run is cut into N equal spans of time (`<run>.b<k>`, all
  walkers together); the blocks are reweighted and combined like runs, so their spread
  (`fes.err`, the barrier on each block in `estk mep`) estimates the error. Their
  `probability` combination (`--combine probability`) is exactly the whole run's surface; the
  default `equal` averages the blocks, which is close to it.
- k_B T uses CODATA R = 8.314462618e-3 kJ/(mol K) (the old code used 8.3144621e-3; the relative
  difference is 1e-8) and is given in the energy units of the bias.

### Current state
- `utils.find_job_dirs(dir_md, dir_job)` globs run folders.
- `parser.py` reads:
  - temperature from the `fix ... nvt temp` line of `log.lammps` (fixed column `parts[5]`)
  - timestep and units
  - `STATE_WFILE` from the PLUMED input, then the bias factor from that state file
  - `LOWER_WALLS`/`UPPER_WALLS` `AT=` values for a CV
  - COLVAR header fields
- Only the first 1000 (or 200) lines are scanned.
- The run index comes from the folder name if it contains `job-00`, otherwise from the position
  in the glob list.
- Each command repeats the same sequence: parse temperature, state file, bias factor, then
  compute `kbT = T*0.0083144621`.

### Problems
- Fixed column positions break on any variation of the LAMMPS input (`fix 1 all nvt temp ...`
  vs `fix nvt all nvt temp ...`, variables like `${T}`).
- The run index depends on glob order, so outputs can be renamed silently when folders change.
- Units are assumed (kJ/mol for energies, ps for PLUMED time) and not recorded.

### Target design
- `estk.io.lammps.read_log_metadata(path) -> LammpsMetadata(temperature, timestep, units)`,
  parsing by keyword (`temp` followed by values) rather than column number, resolving simple
  `variable` definitions, and scanning the whole file.
- `estk.io.plumed.read_input(path) -> PlumedInput` with `state_file`, `walls: dict[cv, (lo, hi)]`,
  `bias_factor`, `energy_units`, `time_units`.
- `Run` dataclass: `path`, `name` (the folder name, used as the stable identifier),
  `metadata` (temperature, kbT, timestep, bias factor, walls, units).
- `Project.runs` discovers runs from `runs` and builds `Run` objects once.
  The CLI shows a table with `estk runs`.
- Physical constants and unit conversions live in one place (`estk/units.py`).

---

## 5. CV data loading

**Status:** done

**Done:** `src/estk/io/colvar.py` (`read_table`, `load_cv_table`, `CVTable`, `LoadReport`),
`Run.load_cvs` / `Project.load_cvs`, and `estk cvs NAME... [--time START END]`, which shows the
rows kept and the range of each CV per run. Tested in `tests/test_project.py`.

Notes on what was built:
- Files are joined on time rounded to 1e-6 ps, so `0.0050` and `0.005000` match. Times are
  converted to ps first (PLUMED `UNITS TIME`, or `step × timestep` for files whose first
  column is `step`).
- In each file, repeated times (restarts) keep the **last** occurrence, as the old code did.
- Lines with the wrong number of columns (a cut-off last line) are skipped with a warning; extra
  `#! FIELDS` lines in the middle of a file are ignored.
- A file holding one CV can name its column anything; with several data columns the column
  must have the CV's name.
- `CVTable.report` counts duplicated times, rows missing per file, rows outside the time window,
  NaN rows per column and filtered rows.
- `CVTable.bias` is the main bias only (e.g. `opes.bias`), as in the old code. Wall biases
  (`uwall.bias`, ...) are listed in `RunMetadata.wall_bias_columns`; whether to include them in
  the weights is decided in section 6.

### Current state
- `utils.read_colvar_in_time_interval` reads COLVAR rows in a time window (config in ns,
  PLUMED time assumed to be ps).
- CVs missing from COLVAR are read from `CV-<name>` files (computed afterwards with the PLUMED
  driver) and merged with `safe_stack_colvar`.
- Optional property files (e.g. `model_devi.out`, indexed by step) are merged by converting
  steps to time.
- NaN masking and `cvs.filter` range filtering.
- `cvs.<name>.scale` (e.g. radians to degrees) is only applied in `plot_cvs_along_mep`.
- The whole block (≈100 lines) is copied in `reweight_property`, `find_structures`,
  `find_structures_level_set` and `plot_cvs_along_mep`.

### Problems
- Four copies that have already diverged (scaling exists in one, NaN warnings differ).
- `masks[0] & masks[1]` assumes exactly two CVs.
- `safe_stack_colvar` requires the time columns of COLVAR and each `CV-*` file to be identical:
  one missing or extra row in a `CV-*` file makes the whole run fail (with "Time columns do not
  match!" or a shape error), even though the other rows could be used.
  (`estimation_bandwidth/minimize_scv_approx.py` already has time alignment that could be
  reused.)
- The time-unit assumption (ns in config, ps in COLVAR) is implicit.

### Target design
- `estk.io.colvar.load_cv_table(run, cvs, *, time=None, extra=None) -> CVTable`.
  - `CVTable` holds `time`, `bias`, and a column per CV (numpy arrays; no pandas dependency).
  - Columns come from COLVAR, `CV-<name>` files (from `cv.<name>.source` or the default naming
    rule), or property files (`extra={"max_devi_f": "model_devi.out"}`).
  - Rows are joined **on time**, with duplicate times removed (keep last, as the SCV script
    does) and a warning if the files don't overlap.
  - `scale` from the config is applied at load time for every command.
  - NaN rows and rows outside `filter` ranges are dropped, with the counts logged and stored.
- Works for any number of CVs.
- Time windows are given in ns at the interface. Conversion uses the units read from PLUMED.

---

## 6. Frame weights and KDE reweighting

**Status:** done

**Done:** `src/estk/grid.py` (`Grid`, `resolve_limits`), `src/estk/reweight/` (`kde_on_grid`,
`reweight_table`, `reweight`, `silverman`), `src/estk/surface.py`, `Project.reweight`, and
`estk reweight CV... [--property Q [--source FILE]] [--time A B] [--points N[,M]]
[--limits CV=LO,HI] [--bandwidth CV=H] [--include-walls] [-j N] [--skip-failed] [-o DIR]`,
which writes `<DIR>/<run>.dat` per run. Tested in `tests/test_reweight.py`;
`tests/test_regression_old_code.py` compares with the old `pot*-rew-fes.dat` files.

**Decided: wall biases.** Frames are weighted by the main bias only (`opes.bias`), as in the
old code: the walls confine the system, so the result is the free energy within the allowed
region. `include_walls=True` / `--include-walls` adds the wall energies to the bias. They are
computed from the wall definitions in the PLUMED input (`AT`, `KAPPA`, `EXP`, `EPS`, `OFFSET`)
and the CV values, so COLVAR does not need to print `uwall.bias`. `estk cvs` and
`estk reweight` report, per run and wall, the frames past the wall and the largest wall energy in
k_BT.

Notes on what was built:
- **Checked against the old code on real runs.** `tests/data/runs` holds 4 trimmed real runs
  and the old `reweight_property` output for them. The new per-run surfaces agree with the old
  `pot*-rew-fes.dat` files at every grid point, with the same grid: to 2e-5 kJ/mol (the files
  have 6 decimals) plus a relative 6e-8 from the more precise gas constant
  (8.314462618e-3 instead of 8.3144621e-3 kJ/(mol K)). The kernel sum is also tested against a
  verbatim copy of the old `fes_kde_2d_logsum` and against a brute-force sum.
- **Known answer.** Frames sampled from a well-tempered distribution of a known F(x, y)
  (double well, barrier 5 kT) give back F within the sampling noise (0.15 kT rms).
- **Speed.** For a diagonal bandwidth on a 2D grid the Gaussian kernel factorises, so the sums
  are matrix products: about 30x faster than the old code (0.4 s instead of 11 s for 20 000
  frames on 100x100). Grid points so far from all frames that the factorised sums underflow are
  recomputed with the direct log-space sums, so the results match there too. Other cases (full
  bandwidth matrix, 1 or 3+ CVs) use the direct sums.
- **Many frames** (above 200 000, e.g. 16 walkers): the frames are first binned on a grid an
  eighth of a bandwidth fine (linear binning) and the sums run over the occupied bins. On 2
  million frames with bandwidths like those of the reference system (0.026, 0.019) a whole
  `estk reweight` takes 10 s instead of about 30 s. The error is second order in the bin
  width: 0.002 kT where F < 5 kT, 0.009 kT where F < 10 kT, 0.04 kT where F < 20 kT (sparse
  tails of a 2D Gaussian). Surfaces say which was used (`kde: binned|exact`);
  `kde_on_grid(..., binned=False)` forces the direct sums.
- **Output values.** Free energies are shifted so the minimum is 0; the removed constant is
  `fes_offset` in the file header (values + offset = -kT log p with weights normalised to 1, as
  in the old per-run files). `log_weight_total` is now log Σ exp(V/kT) **without** subtracting the
  run's maximum (see section 7). Units are those of the bias (kJ/mol by default).
- Far from the data, log p is very negative but finite (log space never underflows), as in the
  old code; only points with no frame in reach at all are `inf`.
- **Any number of CVs.** 1D works both for runs biased along one CV and for 1D profiles of
  2D-biased runs; the latter is the exact marginal of the 2D surface (tested). 1D and 3D+ use
  the direct sums (fast enough in 1D).
- **Several walls on one side of a CV** (the real input has upper walls on d0 at 2.2 and 3.0):
  the innermost sets the grid limit; each wall is reported separately.
- The grid is shared by all runs (needed to combine them). If the PLUMED walls differ between
  runs, the outermost positions are used, with a warning.
- Runs are computed in parallel with `-j N` (processes). `--skip-failed` leaves out runs that
  fail and lists them.
- `calc_c_of_t` and the rest of `ectoolkits_reweight.py` were not ported (not used by the
  current commands).

### Current state
- Two implementations exist:
  - `ectoolkits_reweight.py` (≈1100 lines): grid-point-by-grid-point `calc_FES`,
    `calc_property_surface`, `calc_c_of_t`, parallelised with `concurrent.futures`; plus file I/O.
  - `utils_reweighting.py` (≈490 lines): newer, vectorised, log-space versions:
    `compute_frame_weights`, `make_grid_2d`, `fes_kde_2d(_logsum)`, `kde_avg_2d_logsum_signed`,
    `point_kernel_weights`.
- `commands/reweight_property.py` uses the new functions for the FES and properties, and still
  imports the old ones.
- Weights are `exp(+V/kbT)` from the `opes.bias` column, which is correct for OPES.
- The kernel is a diagonal 2×2 Gaussian; the grid is fixed to 2D.
- The output name is `potNNN-<cv0>-<cv1>-rew-<prop>.dat` in each run folder.

### Problems
- Two code paths for the same thing, and it's unclear which is authoritative.
- The bias column name `opes.bias` is hard-coded, so metadynamics or other OPES labels don't work.
- 2D only.
- `fes_shift_to_zero` default is `False` per run, but `read_fes` shifts the minimum to zero
  anyway when reading.

### Target design
- `estk.reweight.weights.log_weights(bias, kbT) -> np.ndarray` (log-space only, no `exp` until
  needed).
- `estk.reweight.kde`:
  - `fes(cvs: CVTable, grid: Grid, bandwidth, *, kbT) -> FreeEnergySurface`
  - `average_property(cvs, quantity, grid, bandwidth) -> PropertySurface`
  - Built on the log-sum-exp kernels from `utils_reweighting.py`, generalised to N dimensions
    with a full or diagonal bandwidth matrix. Memory is controlled by chunking over frames.
- `Grid` object (limits + number of points per CV). Limits are resolved in this order:
  CLI > `estk.yaml` > PLUMED walls > data range.
- Bias column is detected from the PLUMED input (`*.bias` of the biasing action) or set with
  `--bias-column`.
- `Project.reweight(cvs, *, property=None, time=None, grid=None, bandwidth=None)` runs each
  run in parallel and returns per-run surfaces plus the combined one (section 7).
- CLI: `estk reweight --cvs d0 cn [--property max_devi_f --source model_devi.out] [--time 0 20]
  [--grid 100 100] [--bandwidth 0.02 0.03] [-o folder]`.
- Port `calc_c_of_t` only if it's still needed; otherwise drop `ectoolkits_reweight.py`.
- Validate the new code against the current outputs on one real dataset before deleting the old
  modules (regression test, section 18).

---

## 7. Combining runs

**Status:** done

**Done:** `src/estk/reweight/combine.py` (`combine(surfaces, mode=...)`),
`ReweightResult.combined`, `estk reweight ... [--combine probability|equal|legacy|none]` (writes
`<DIR>/combined.dat` next to the per-run files) and `estk combine FILES... [-m MODE] [-o FILE]` to
recombine saved per-run files without reweighting again. Tested in `tests/test_combine.py` and
`tests/test_regression_old_code.py`.

**Decided:** `equal` is the default (it was `probability` at first). Independent OPES
simulations, even with identical inputs, have biases shifted by different constants (OPES's
normalisation Z, visible as different `rct`), and `probability` weights each simulation's
frames by e^(V/kT) including that shift. `equal` is insensitive to it. `probability` remains
right for runs that share one bias (time blocks of one simulation).

Notes on what was built:
- `probability`: runs are summed as densities, each with weight sum exp(V/kT) computed without
  subtracting the run's maximum. Tested to give exactly the surface of reweighting all frames
  of all runs together (for free energies and property averages), including runs whose biases
  differ by a constant. Kernels are normalised per run, so runs with different bandwidths
  (e.g. Silverman per run) combine correctly (tested against a brute-force sum).
- `equal`: the runs' normalised densities are averaged; bias offsets between runs don't matter.
- `legacy`: reproduces the old `-AVG.dat` exactly (values, run weights, error column; tested
  on the real reference data). Its values are not shifted to minimum 0, as in the old files.
- The error column (`fes.err`, `<q>.err`) is the spread of the runs around the combined value,
  weighted like the combination; NaN where fewer than two runs have data. (The old reader's
  shift of the error column is not reproduced.)
- Property surfaces carry their free energy (`fes` column), so that runs can be weighted by
  their density at each grid point, also when combining saved files.
- On the 4 real test runs, `probability` and `legacy` give run weights 0.26/0.20/0.05/0.49 vs
  0.26/0.27/0.06/0.41 and surfaces that differ by 0.5 kT rms in the region below 5 kT; the
  spread between the runs themselves is 0.6 kT there.
- Caveat that made `equal` the default: `probability` trusts that the bias offsets of
  independent runs are comparable. On four identical multi-walker simulations `rct` differed
  by up to 1.2 kJ/mol after 4 ns, a factor 1.5 in the weight of every frame. A correction by
  c(t) (weights e^((V - c(t))/kT)) would make `probability` usable across simulations.

### Current state
- `reweight_property.run` reads all per-run files back from disk, weights each run by
  `exp(log_weight_total)` and writes `<cv0>-<cv1>-rew-<prop>-AVG.dat` with a standard deviation
  column.

### Problems
- **Probable correctness bug:** `compute_frame_weights` subtracts each run's own maximum
  log-weight before `log_weight_total` is computed. The totals are therefore not on a common
  scale, and the weight given to each run in the average is not what was intended.
- Free energies are averaged directly. Averaging probabilities (then taking `-kT log`) is the
  standard choice and is consistent with weighting by total bias weight.
- The standard deviation column is unweighted while the mean is weighted.
- `read_fes` also shifts the standard deviation column so that its minimum is 0, which distorts
  the error bars of the `-AVG` file when it is read back.
- The comment says the factor `0.0103636` converts "to J/mol"; dividing by it converts eV to
  kJ/mol.
- Results go through text files and are read back instead of being kept in memory.

### Target design
- `estk.reweight.average.combine(surfaces, *, mode="probability") -> FreeEnergySurface`.
  - `mode="probability"`: sum unnormalised log-densities across runs (log-sum-exp), then
    convert to free energy. This is equivalent to reweighting all frames together and needs
    each run's absolute log-weight total.
  - `mode="equal"`: each run counts equally (useful as a check).
  - Spread between runs stored as a separate `error` field, weighted consistently with the mean.
- Per-run log-weight totals are computed **before** any shift, and stored in each surface's
  metadata.
- Write a unit test on synthetic data: two runs with known bias offsets must give the same
  result as reweighting the concatenated frames.
- Document the convention in `docs/`.

---

## 8. Bandwidth selection

**Status:** done

**Done:** `estk.reweight.silverman` (same formula as the old code, which is checked in a test;
`ndim` is the number of CVs instead of a hard-coded 2; `weighted_std=True` is available),
`effective_sample_size`, `estk.reweight.scv` (smoothed cross-validation, diagonal bandwidth,
any number of CVs), `estimate_bandwidths`, `config.set_cv_bandwidths`, and
`estk bandwidth CV... [--method silverman|scv|scv-weighted ...] [--time A B] [--include-walls]
[--save]`. Reweighting takes `--bandwidth scv` (or `silverman`, `scv-weighted`) next to
`--bandwidth d0=0.02`. Tested in `tests/test_bandwidth.py`.

Notes on what was built:
- **Order:** `--bandwidth d0=h` > a method given with `--bandwidth scv|silverman|scv-weighted`
  > `cv.<name>.bandwidth` in estk.yaml > Silverman. Each surface records the values and where
  each came from (`bandwidth`, `bandwidth_source`). Methods are applied to each run.
- **SCV** (Duong & Hazelton 2005) with Gaussian kernels and a normal-scale pilot
  `g = sigma (2/(d+4))^{1/(d+6)} n^{-1/(d+6)}`, optimised over log h with L-BFGS-B in
  standardised units. The two old scripts are replaced by one function with two ways to
  evaluate the pair sums: `binned` (default: linear binning on a grid, the pair sum becomes a
  sum over grid offsets of the bin-weight autocorrelation, computed once by FFT; each
  evaluation then costs the same for any number of frames, ~0.3 s per 2-D fit) and `exact`
  (all pairs, for checks; agrees with `binned` to 1e-4). Tested: equals Silverman's rule on
  normal data (where that rule is optimal), much narrower than it on bimodal data.
- **Weighted or not.** SCV can use the frame weights (Σw² in place of 1/n, w_i w_j on the
  pairs): the criterion of the unbiased density. On the reference runs that is a bad choice
  for free energies: with 30–190 effective frames per run it picks h(cn) up to 0.32 and the
  barrier drops from 47 to 22 kJ/mol, because the density error it minimises ignores the
  barrier regions (no probability there) while −kT log p is all about them. SCV on the
  biased frames, all equal (as the original scripts), keeps the barrier: `scv` means that;
  `scv-weighted` is available with that warning. Barrier on the reference runs, all-runs
  bandwidths: estk.yaml (0.0216, 0.033) 46.7, Silverman 45.4, `scv` (0.042, 0.077) 43.2,
  `scv-weighted` pooled (0.031, 0.092) 41.4 kJ/mol.
- **Silverman's σ** stays the unweighted standard deviation of the biased frames divided by
  √γ (the original choice, documented in `silverman`): the biased distribution is broader
  by about √γ for a well-tempered bias.
- `estk bandwidth` prints each run and all runs pooled (each frame with its weight, as the
  `probability` combination), and the values in estk.yaml. `--save` writes the pooled values
  (of `scv`, or of the one `--method`) into estk.yaml by editing only the `bandwidth:` lines
  (or adding them): comments, anchors and layout are kept, and the file is restored if the
  result does not load.

### Current state
- `compute_bw_silverman` (in `ectoolkits_reweight.py`) uses Silverman's rule with the effective
  sample size from weights, divided by `sqrt(bias_factor)`. Called with `dim=2` hard-coded.
- Bandwidths can be set per CV with `cvs.<name>.sigma`.
- `estimation_bandwidth/minimize_scv_exact.py` and `minimize_scv_approx.py` are separate
  scripts implementing smoothed cross-validation (SCV) for a diagonal bandwidth matrix; the
  approximate one uses Monte Carlo pairs and has its own argparse CLI.

### Problems
- Silverman uses the **unweighted** standard deviation of the biased data (`cv_array.std()`),
  while the sample size is weighted. Whether that is intended (OPES heuristic) should be
  written down.
- The SCV scripts aren't connected to the reweighting, so their output is copied by hand into
  the config.

### Target design
- `estk.reweight.bandwidth`:
  - `silverman(cvs, log_weights, *, bias_factor=1.0, weighted_std=False)`
  - `scv(cvs, log_weights, *, method="approx"|"exact", ...)`
- `bandwidth=` accepts a number or list per CV, `"silverman"` (default) or `"scv"`.
- `estk bandwidth d0 cn [--method scv]` prints the values and can write them into
  `estk.yaml` (`--save`).
- The chosen bandwidths are stored in the output surface's metadata.

---

## 9. Surface file format

**Status:** done

**Done:** `Surface` (one class for free energies and property averages, with `quantity`,
`units`, `error`, `metadata`, and `fes` for a property surface), `src/estk/io/grids.py`,
`src/estk/io/textfile.py` (shared by surface and path files), `MinimumEnergyPath.save/load`,
`estk.load(path)` (a surface or a path, from the header) and `estk info FILE...`. Tested in
`tests/test_files.py` and `tests/test_reweight.py`.

Notes on what was built:
- **Text, not HDF5.** Surfaces are PLUMED-style text grids (first CV fastest, blank line
  between sweeps), paths are columns `s <cvs> fes [fes.err] [fes.<run>...]`; the metadata are
  `#! SET estk.<key> <JSON>` header lines. Readable with `less`, diff-able, loadable with
  `np.loadtxt` or any plotting tool, no extra dependency. Values keep 10 significant digits.
  For size, a name ending in `.gz` is gzip-compressed text (`estk reweight --compress`, or any
  `-o x.dat.gz`): a 100×100 grid goes from 352 kB to about 96 kB. Everything that reads these
  files reads `.gz` too.
- **Metadata written:** every file records `version` and, when written by the CLI, the
  `command`; a file loaded and saved again gets the provenance of the new save, never the old
  one. Per-run surfaces: run, frames, effective frames, temperature, kT, bias factor, bandwidths
  and where each came from, the time window asked for and the time range of the frames used
  (`time_range_ns`), whether walls are in the bias, the log of the total weight and the offset
  removed from the free energy. Combined surfaces: mode, runs and their weights, and each run's
  bandwidths, effective frames and time range (`run_*`). Paths: barrier, reverse barrier,
  reaction energy, the minima, the string settings and whether it converged.
- **Units:** energies stay in the units of the bias (kJ/mol for these runs) in every file and
  are converted only for display (`--units eV/kT/...` of the plot and convergence commands;
  `estk mep` prints kJ/mol, eV and kT).
- **Old files:** the reader loads the original scripts' `pot*`/`-AVG` grids (`# FIELDS` header,
  any row order); their `SET log_weight_total` ends up in the metadata. The old MEP files have
  no header and are only read by the regression test.
- `estk info` prints the grid (limits, points, spacing), the range of values and all metadata,
  or for a path its images, barriers and the runs along it.
- The planned `estk export --plumed` is not needed: the native format is already the PLUMED
  grid layout.

### Current state
- `write_fes` writes a PLUMED-like text grid: a `FIELDS` line, `SET min_/max_/num_grid_points_`
  lines, `SET log_weight_total`, then `x y value [extra]` columns.
- `read_fes` / `read_property` read it back; `read_fes` converts kJ/mol to eV and shifts the
  minimum to zero. There are also commented-out and `_old` readers.
- The CV order is assumed from the order of the `SET` lines.
- `write_fes` defaults `max_cv_y` to `-1` (looks like a typo for `1`).
- MEP files (`*-MEP.dat`) store extra columns whose meaning is encoded in the header
  (`job-0...`), and `plot_cvs_along_mep` takes the last 4 columns.

### Problems
- Metadata needed downstream (temperature, units, bandwidths, time window, runs used) isn't
  stored, so later commands must re-derive it or re-parse the runs.
- Units change between writing (kJ/mol) and reading (eV).

### Target design
- `FreeEnergySurface` / `PropertySurface` (in `estk/surface.py`) hold: `grid`, `values`,
  `error`, `units`, `cvs` (names + labels), and `metadata` (temperature, bandwidths, time window,
  runs and their weights, estk version, the command that produced it).
- Native format: one self-describing file per surface or path, with its metadata.
  `Surface.save(path)` / `estk.load(path)`.
- Export / import of the PLUMED text grid (`estk export --plumed`, `estk.load("fes.dat")`) so
  existing files and PLUMED tools keep working.
- Energies stored in one unit (kJ/mol), converted only for display (`--units eV`).

---

## 10. Minimum-energy path (string method)

**Status:** done

**Done:** `src/estk/paths/` (`find_minima`, `evolve_string`, `minimum_energy_path`,
`MinimumEnergyPath` with `barrier`, `reverse_barrier`, `reaction_energy`, `saddle_index`,
`profiles`, save/load) and `estk mep FILE [--start/--end/--via] [--method basins|split]
[--minima N] [--split-axis CV] [--min-depth KT] [--reverse] [--images N] [--dt] [--max-steps]
[--free-ends] [--cap E] [--runs/--no-runs] [-o OUT]`, which writes `<file>.mep.dat` and prints
the barriers in kJ/mol, eV and kT. Tested in `tests/test_paths.py`.

Notes on what was built:
- **Same algorithm as the old code**, generalised to any number of CVs (1D gives the profile
  between two minima): finite-difference gradients interpolated with quadratic splines, Euler
  steps of `dt` (CV units) normalised by the largest gradient, equal-arc-length
  redistribution, same convergence threshold. With `--method split` it reproduces the old MEPs
  on the reference runs to 1e-4 in the CVs (average and runs 000-002; tested against
  `tests/data/runs/old-mep/`, written by the old `mep` command). Energies along the path agree
  to 2e-3 eV: they are interpolated bilinearly instead of on a Delaunay triangulation.
- **Minima (`--method basins`, default):** persistence on the grid (union-find over the
  sublevel sets): a minimum counts if its basin is at least `--min-depth` kT deep (default 2),
  which ignores noise; the lowest pass to a lower basin is reported too. The two lowest minima
  are the ends; a third (`--minima 3`) is used as a via point.
- **Direction:** which states the reaction connects is a fact about the system, so it lives in
  estk.yaml: `reaction: {start: {cn: 2.0}}` makes the path start at the minimum nearest that
  point among all those deeper than `--min-depth` (only the CVs named count, distances in
  units of each CV's grid range); the end is the minimum nearest `reaction.end`, or else the
  lowest other one. The barrier is measured from the start. `estk mep` and the convergence
  commands follow it; `--reverse` swaps the ends on top, `--start/--end` override. Without it
  the ends are the two lowest minima, the one with the smaller first CV first, and `estk mep`
  says so and points to `reaction.start`. How the ends were chosen is saved with the path
  (`ends`). On the reference runs the old scripts started at cn ≈ 2 (water), the geometric
  default at cn ≈ 1, so the "barrier" of the two differed (35.5 vs 46.7 kJ/mol);
  `reaction.start: {cn: 2.0}` restores the old direction. Choosing among all minima matters
  when the grid includes a spurious deep minimum (cn = 0 when cn has no lower limit): the
  two lowest minima are then the wrong pair. Tested on the Müller-Brown potential (minima,
  saddle levels, barrier, ends from hints).
- `--method split --split-axis cv` is the old method (cut the grid into equal parts along a CV).
- Instead of clipping at the plot's `vmax`, free energies are capped at the highest finite value
  for the relaxation (`--cap` to choose; the old behaviour is `--cap` = vmax).
- **Barriers are explicit:** `barrier` = highest point minus start, `reverse_barrier` = highest
  point minus end, `reaction_energy` = end minus start. The old plot's "ΔF‡" was the highest
  point measured from the surface's global minimum, which is the reverse barrier when the path
  ends in the global minimum (as for the reference data: 0.68 eV vs 0.54 eV from the start).
- With a combined surface, the path is also evaluated on each run's surface (the `<run>.dat`
  files next to it): their barriers along the same path and the spread are printed and saved as
  `fes.<run>` columns.
- Old bug not reproduced: the old `mep` command wrote the average's path into the last run's
  folder, overwriting that run's own path (`003/d0-cn-fes-MEP.dat` in the reference data).

### Current state
- `stringmethod_custom.py`: `String2D` class (zero-temperature string method on a 2D grid,
  gradients by finite differences, Euler steps, reparameterisation, optional fixed or flexible
  endpoints, convergence history).
- `utils.compute_mep` picks 2 or 3 minima by splitting the grid into halves/thirds
  (`split: horizontal|vertical`), with an "ugly fix" to reverse the path order, then runs the
  string method. `save_mep`/`load_mep` write text files.
- `commands/mep.py` (≈400 lines) globs the per-run and average FES files, runs the MEP for each,
  and draws a multi-panel figure with the paths and energy profiles.

### Problems
- Minima are found by splitting the map in fixed parts, which fails when two basins are in the
  same half.
- Computation, file discovery and plotting are mixed in one function.
- The barrier isn't returned as a value; it's read off plots or files.

### Target design
- `estk.paths.string`: keep the algorithm, clean up the API, add tests on analytic
  surfaces (e.g. Müller–Brown).
- `estk.paths.mep`:
  - `find_minima(fes, n=2, *, method="basins"|"split", split=None)`. The default uses the basin
    labelling already written for `find_structures_level_set` (section 14), with the current
    split method as an option.
  - `mep(fes, *, start=None, end=None, via=None, npts=15, ...) -> Path`
  - `Path` holds the points, the arc length, the energy profile, and `barrier`,
    `reverse_barrier`, `saddle`.
- `FreeEnergySurface.mep(...)` as a shortcut.
- CLI: `estk mep combined.dat [--minima 2] [--start x y] [--end x y] [--via x y] [--plot]`
  prints the barrier and writes `combined.mep.dat`.

---

## 11. Barrier convergence

**Status:** done

**Done:** `src/estk/analysis/convergence.py` (`barrier_convergence`, `ConvergenceResult` with
save/load), `src/estk/plotting/convergence.py` (`plot_convergence`), and
`estk convergence time CV... --until T [--step S] [--start T0]` and
`estk convergence bandwidth CV... --cv CV (--values a,b,c | --range LO HI [--num N])`, both with
the reweighting options (`--points`, `--limits`, `--bandwidth`, `--include-walls`, `--combine`,
`-j`), the path options (`--path`, `--relax`, `--method`, `--split-axis`, `--min-depth`,
`--reverse`), `--units`, `--style`, `--save-steps` and `-o DIR`. They write
`DIR/convergence.dat`, `DIR/convergence.png/.pdf` and `DIR/reference.mep.dat`. Tested in
`tests/test_convergence.py`.

Notes on what was built:
- Each step reweights all runs on the **same grid** (that of the reference surface: the full
  window, or the usual bandwidths) and combines them; no files are moved around and no folder
  has to exist beforehand.
- **Path:** by default, as the old code, the energies are read along one fixed path: the MEP of
  the reference surface, or `--path FILE`. `--relax` relaxes the path again on each surface,
  with the ends fixed at the reference path's ends.
- **Reported:** barrier (highest point minus start), reverse barrier and reaction free energy
  (as in section 10; the old code reported max minus min), each run's barrier along the path
  and their spread, and the number of frames used. A warning appears if a longer window adds no
  frames (runs shorter than the window).
- `--start` drops the beginning of every window (e.g. equilibration). Bandwidth scans keep the
  other CVs' bandwidths (estk.yaml / `--bandwidth` / Silverman) and use a log x axis for scans
  spanning a factor 8 or more.
- The plot: barrier, reverse barrier and ΔF in fixed series colours with their final values at
  the line ends, the spread between runs as a band around the barrier.
- `convergence_barrier.py` (the older time scan) is superseded.

### Current state
- `convergence_barrier_time.py`: for growing time windows, rewrites `cfg.time_interval`, calls
  `reweight_property(cfg)` and `mep(cfg)`, copies files into
  `convergence_barrier/<time>/` (which the user must create first), then plots barrier vs time.
- `convergence_barrier_parameter.py`: the same over a sweep of a CV bandwidth
  (`sigma_d0`/`sigma_cn` with a `geomspace` mesh).
- `convergence_barrier.py`: an older version of the time scan.

### Problems
- Works by mutating the global config and moving files around.
- In the per-run mode, the expected file name is built as `pot{jj}-...` from the folder path,
  which doesn't match the `potNNN-...` names that `reweight_property` writes.
- Requires a precomputed MEP file in a fixed location.
- The output directory must be created by hand.

### Target design
- `estk.analysis.convergence`:
  - `barrier_vs_time(project, cvs, times, **mep_kwargs) -> pandas.DataFrame`
  - `barrier_vs_bandwidth(project, cvs, cv, values, **mep_kwargs) -> pandas.DataFrame`
  - Each step is a plain call to `project.reweight(...)` and `fes.mep(...)`. Intermediate
    surfaces are kept in memory, or cached on disk with `--save-steps DIR`.
- CLI: `estk convergence time --cvs d0 cn --until 20 --step 0.5` and
  `estk convergence bandwidth --cvs d0 cn --cv d0 --range 0.001 0.5 --num 20 --log`.
  Both write a CSV and a plot.
- Delete the old `convergence_barrier.py`.

---

## 12. Surface plotting

**Status:** done

**Done:** `src/estk/plotting/` (`plot_surface`, `plot_surfaces`, `draw_path`,
`plot_path_profile`, `plot_style`, bundled `paper` and `slides` styles) and
`estk plot surface FILE... [--path P] [--units eV|kT|...] [--vmax] [--step] [--ncols]
[--style] [-o OUT]...` and `estk plot path FILE.mep.dat [--units] [--runs/--no-runs]
[--annotate/--no-annotate] [--style] [-o OUT]...`. Tested in `tests/test_plotting.py`.

Notes on what was built:
- **Defaults from estk.yaml:** `plot.units` (default eV) and `plot.style` (default `paper`)
  set the energy units and the style of every figure and of the convergence table;
  `--units` / `--style` override them for one command. The files keep the units of the bias.
  The Python plotting functions take `units=` explicitly (default: the surface's units).
- `paper` style: the original JCP style (3.37 in, 6-7 pt text, inward ticks) with editable
  text in PDFs (fonttype 42), tight saving and frameless legends. Any `.mplstyle` file can be
  given instead.
- **Free-energy maps:** one-hue blue scale for the depth of the basins (lowest F darkest), in
  discrete bands between black contour lines: about 8 at round values by default, every
  `--step` (e.g. 0.1), or at explicit `--levels 0,0.05,0.1,0.2` (`--step 0`: smooth, no lines),
  with the values written on every other line (`--contour-labels all|some|none`; black text
  with a thin white outline, readable on dark bands and over a path),
  white above the colour range and where there is no data; contour lines at a round spacing
  (about 8 by default); colour bar ticks at round values inside the range. Default range 20 kT.
  Property maps use a second one-hue scale (orange).
- **Paths on maps:** orange line, start open circle, end filled circle, highest point ×.
- **Small multiples** (several files): one shared colour scale, titles = run names.
- **Profiles along a path:** the combined profile in black with the spread between runs as a
  grey band, each run in a fixed categorical colour (colour-vision-safe order) with a legend
  above the plot and direct labels at the line ends (spread apart so they don't overlap);
  forward and reverse barriers and the reaction free energy written in the corner.
- Energies can be shown in kJ/mol, kcal/mol, eV or kT; axis labels come from
  `cv.<name>.label` / `units` in estk.yaml.
- matplotlib becomes a dependency.

### Current state
- `commands/plot_surface_data.py` (≈400 lines) draws multi-panel contour plots of the FES or of
  property maps, with optional MEP overlay, marked points and special points.
- Every visual setting comes from `surface_data.<prop>.plot` (size, row/col, scale, fontsize,
  vmin/vmax, levels, colour maps per panel, labels, `subplots_adjust`, save formats).
- `utils.apply_mpl_style` loads a style from a hard-coded absolute path.

### Problems
- Most of the config file is plot cosmetics, repeated per property.
- The layout (rows/columns) is guessed from the number of files.

### Target design
- `estk.plotting.surface.plot_surface(surface, ax=None, *, path=None, levels=None, cmap=None,
  vmin=None, vmax=None, points=None) -> Axes`. One surface, one axes; returns the axes so
  users can compose their own figures.
- `plot_surfaces(surfaces, ncols=2)` for the per-run + average grid.
- Labels come from `cv.<name>.label` in `estk.yaml`; the colour-bar label from the surface units.
- Bundled styles (`paper`, `slides`, `notebook`), plus any user `.mplstyle` path.
- CLI: `estk plot surface combined.dat [--path combined.mep.dat] [--levels 0 0.8 0.1]
  [--style paper] [-o fes.png]`.

---

## 13. CVs along the path

**Status:** done

**Done:** `src/estk/analysis/along_path.py` (`averages_along_path`, `AlongPathResult` with
save/load), `estk.reweight.kde_at_points`, `estk.plotting.plot_along_path`, and
`estk along-path PATH.mep.dat QUANTITY... [--source Q=FILE] [--time] [--bandwidth]
[--include-walls] [--combine probability|equal] [--blocks N] [--x s|CV] [--runs/--no-runs]
[--units] [--style] [-o FIG]`. It writes `<path>.along.dat` and `<path>.along.png` and prints
each quantity at the start, the highest point and the end. Tested in `tests/test_along_path.py`.

Notes on what was built:
- **What is computed:** at each image g of the path, for each run, the kernel-weighted
  average sum_i w_i K(g - x_i) q_i / sum_i w_i K(g - x_i) (the old `point_kernel_weights`),
  with the reweighting weights and bandwidths (`--bandwidth` > method > estk.yaml >
  Silverman). Checked against a direct sum to 1e-10.
- **Runs combined like surfaces**, not by a plain mean as the old code did: each run counts by
  its share of the density at that image (`probability`: total weight times normalised kernel
  density; `equal`: normalised density only). The spread is the spread of the run averages
  around that, weighted the same way. `--blocks` gives a spread for one multi-walker run.
- **Effective frames** at each image (Kish's number of the kernel weights, summed over runs)
  say how many frames an average rests on. Fewer than 10 gives a warning and open markers.
- **Quantities** are loaded like CVs (COLVAR, `CV-<name>`, `cv.<name>.source`, walker files),
  or from `--source` files (e.g. `model_devi.out`, by step); `cv.<name>.scale` applies.
- **Figure:** F along the path on top, one panel per quantity with the combined average in
  ink, the spread as a grey band and each run in a series colour; a dotted line at the highest
  point in every panel. Axis labels from `cv.<name>.label`/`units`; energies in `plot.units`.
- Not ported: the `localization.csv` panel, the per-CV axis settings in the old config (plot
  cosmetics), and marking chosen images (`points`): the `.along.dat` table has the values.

### Current state
- `commands/plot_cvs_along_mep.py` (≈700 lines) reloads all CV data (copy of section 5), then
  for each point of the average MEP computes kernel-weighted averages of extra CVs
  (`cvs.add`), and plots them along the path with per-CV colours and axis limits from
  `cvs_along_mep.cvs.<name>.plot`.
- A `.bak` copy of an earlier version is committed.

### Problems
- Finds the MEP by file name (`<cv0>-<cv1>-fes-AVG-MEP.dat`) and reads the per-run paths from
  "the last 4 columns".
- Most of the file is data loading and plotting configuration.

### Target design
- `estk.analysis.along_path.average_along_path(project, path, quantities) -> pandas.DataFrame`
  using `point_kernel_weights` from section 6 at each path point, with the error between runs.
- `estk.plotting.path.plot_along_path(df, quantities, ...)`.
- CLI: `estk along-path combined.mep.dat --quantities dOOliq_min theta1 theta2 [-o cvs.png]`.
- Delete `plot_cvs_along_mep.py.bak`.

---

## 14. Structure extraction

**Status:** in progress.

Done: `estk structures basins`, which samples structures from the basins of `estk basins`
(`estk.analysis.structures.sample_basins` -> `BasinSample.write`):
- Frames are drawn with probability exp(V/kT) (`boltzmann`) or uniformly, among those that are
  in the LAMMPS dumps.
- They are written to one extxyz file, with the CVs, quantities, basin, run, walker, step, time
  and F in each header.
- The dump reader gained `scan_steps` and `iter_frames(steps=)`, which skips unwanted frames
  without parsing them.
- The basin definition is shared with `estk basins` (`define_basins`), which replaces the
  isovalue flood fill.

To do:
- `structures near` (frames near a point);
- H5MD and XYZ trajectories;
- removing the old `find_structures*` modules.

### Current state
- `commands/find_structures.py`: for each chosen point on the FES, computes per-frame kernel
  weights, takes the highest-weight frames up to a cumulative probability threshold
  (`probability_thr`), and optionally writes the matching atomic structures.
- `commands/find_structures_level_set.py`: labels basins below an isovalue of the FES
  (`label_basins`, flood fill) and selects frames inside the chosen basin; supports random
  sub-sampling.
- `commands/find_structures_bin.py`: older binning version (no config file).
- Both active modules contain copies of: H5MD readers (`build_step_index`,
  `h5md_to_ase_atoms`), a LAMMPS dump indexer (`build_lammpstrj_index`,
  `read_atoms_at_timestep_sorted`), and the CV-loading block.
- `find_structures.py` reads `cfg.find_structures.probability_thr` even when called through
  another config section.

### Problems
- Duplicated I/O code; atom type map hard-coded or in each config section.
- The FES grid is found by globbing `*<cv0>-<cv1>-rew-fes.dat` in each run folder.

### Target design
- `estk.io.trajectory`: one `Trajectory` interface over H5MD, LAMMPS dump (with a cached step
  index) and XYZ, returning `ase.Atoms` for given steps. Type map from `atoms.type_map`.
- `estk.analysis.structures`:
  - `frames_near(project, point, *, probability=0.9, max_frames=None) -> FrameSelection`
  - `frames_in_basin(project, fes, *, isovalue, point=None, sample=None, seed=None)
    -> FrameSelection`
  - `FrameSelection` lists `(run, step, time, weight)` and can `.write(path)` the structures
    (xyz/extxyz/lammps-data via ase) or `.to_csv()`.
- Basin labelling (`label_basins`) moves to `estk.paths.mep` / a shared module so the MEP minima
  search can use it.
- CLI: `estk structures near combined.dat --point 1.99 1.33 [--probability 0.9] [--save out.xyz]`
  and `estk structures basin combined.dat --isovalue 0.1 --point 2.0 1.0 [--sample 400]`.
- Delete `find_structures_bin.py`.

---

## 15. Proton-transfer CVs

**Status:** done

**Proton-transfer CVs:** `src/estk/cv/proton_transfer.py` (`ProtonTransfer`) and
`estk cv proton-transfer --kind direct|indirect --donor GROUP --acceptor GROUP [--acceptor ...]
[--water GROUP] [--output-dir cv_analysis] [--dump] [--every] [-j] [--save]
[--ectoolkits-compat]`. Groups are names in `atoms.groups` (as `config migrate` writes them
from the old case file: `pt_type1`, `water_oxygens`, `site_A`, ...) or atom ids. Each acceptor
gives `<kind>-delta-<site>` and `<kind>-d-<site>` (`site_A` -> `A`, the old names) in
`cv_analysis/CV-<kind>-<site>[.<walker>]`; all sites are computed in one pass over the dump.
O and H come from `atoms.type_map` and the dump's `type` column (else its `element` column).
No MDAnalysis or ECToolkits needed. Tested in `tests/test_proton_transfer.py`.
- **Same definition as ECToolkits' `ProtonTransferCV`** (H to nearest O; chains donor-H-
  acceptor or with one bridge water, both directions; H bond: O-O < 3.5 Å and angle at the
  donor <= 30°; delta = mean of d(donor, H) - d(acceptor, H), d = mean O-O; the chain with the
  smallest |delta|, delta negated for type 2 donors). Checked against ECToolkits 0.4.4 run on
  the same frames (`tests/data/proton_transfer/`, with the scripts that made it): equal to
  float32 precision (MDAnalysis) for direct and indirect, to sites and to the liquid.
- **One deliberate difference.** When the bridge waters include the acceptors or donors
  (indirect to the liquid: acceptors and bridges are both all waters), ECToolkits also builds
  chains whose bridge is the donor or the acceptor. Their zero-length hop gets an angle of 0°
  or 180° from MDAnalysis depending on the sign of a floating-point zero (180° when the
  donor-H vector has three negative components), so they pass the H-bond test by accident,
  with delta and d half those of a direct transfer. On the test frames that changes 67 of
  234 frames of indirect-liquid. estk never takes the donor or acceptor as bridge;
  `--ectoolkits-compat` reproduces ECToolkits, accident included, to compare with old
  `CV-indirect-*-liquid` files. Sites A–D (surface O, not in the bridge list) are unaffected.
- Prefiltering bridges and acceptors by the 3.5 Å cut-off (from one O-O distance matrix per
  frame) gives the same chains in ECToolkits' order: about 0.6 ms per frame for direct and
  1.7 ms for indirect to 39 waters.

**Also: CVs computed from the trajectory.** `src/estk/io/lammpstrj.py` (`iter_frames`:
any `dump custom` with `id` and `x y z`/`xu yu zu`/`xs ys zs`/`xsu ysu zsu`, atoms in any
order, orthogonal or triclinic boxes, `.gz`), `src/estk/cv/` (`CVProgram`, `compute_cvs`) and
`estk cv compute PLUMED_INPUT [--dump traj.lammpstrj] [--every N] [-j N] [--save]`. Tested in
`tests/test_cv.py`.
- The CVs are defined by a PLUMED input. The same file works with `plumed driver`, which
  needs PLUMED built with the molfile plugins to read LAMMPS dumps. Built in, without
  PLUMED: `UNITS`, `GROUP`, `DISTANCE`, `DISTANCES` with `MIN={BETA}`/`MAX={BETA}` (PLUMED's
  smooth minimum b / log sum exp(b / r_i)), `COORDINATION` with the rational switching
  function (`R_0/NN/MM/D_0` or `SWITCH={RATIONAL ...}`, GROUPB, within GROUPA, or PAIR; cut at
  d_max and stretched as in PLUMED's `SwitchingFunction.cpp`, 2.5 to 2.9), `COMBINE` and
  `CUSTOM` (Lepton-style expressions, parsed with a whitelist; no eval), minimum image
  unless `NOPBC`. Other actions are ignored unless a printed value needs them. Checked
  against direct sums written from PLUMED's formulas.
- **Times from the dump's step numbers** (step x timestep, in COLVAR's time units). `plumed
  driver --trajectory-stride` counts frames instead, so after a restart that wrote steps
  twice its times no longer match COLVAR, and the join on time pairs the wrong frames.
- Walkers: each walker's dump (`traj.<i>.lammpstrj`) gives `FILE.<i>`, found by the usual
  walker lookup; `--save` sets `cv.<name>.source`. About 1 ms per frame (408 atoms, unsorted).
- Left: a PLUMED backend through its Python wrapper, for any CV, where PLUMED's kernel is
  available.

### Current state
- `commands/proton_transfer_cv.py` computes direct/indirect proton-transfer CVs (`d`, `delta`)
  with `ectoolkits.analysis.proton_transfer_cv.ProtonTransferCV` and MDAnalysis, per run in
  parallel, and writes `CV-<name>` files.
- Atom indices (1-based) and surface sites A–D/liquid are listed in the case YAML; the CV names
  must follow `direct-d-<site>` etc.

### Problems
- System-specific indices live in a generic config section.
- Timestep is inferred from the first two COLVAR rows.

### Target design
- `estk.analysis.proton_transfer.compute(run, donor, acceptors, water, kind) -> CVTable`, with
  index groups referenced by name from `atoms.groups` in `estk.yaml`
  (e.g. `site_A: [311]` under `atoms.groups`).
- Output written in the `CV-<name>` format so it's picked up by section 5 automatically.
- CLI: `estk cv proton-transfer --kind direct --donor ads_O --acceptor site_A --water water_O`.
- Optional extra (`estk[pt]`), since it depends on MDAnalysis and ectoolkits.

---

## 16. Diagnostic plots

**Status:** done

**Done:** `src/estk/analysis/diagnostics.py` (`read_timeseries`, `opes_columns`,
`opes_summary`, `deviation_stats`), `src/estk/plotting/diagnostics.py` (`plot_timeseries`,
`plot_model_deviation`), the config entry `files.model_deviation` (default `model_devi.out`,
migrated from `file_model_devi`), and the commands
`estk check opes [--log-time] [--style] [-o FILE]` and
`estk check model-deviation [--column max_devi_f] [--file F] [--levels 0.2,0.35]
[--time A B] [--style] [-o FILE]`. Tested in `tests/test_diagnostics.py`.

Notes on what was built:
- **Time:** files indexed by `step` (model_devi.out) are converted with each run's timestep
  read from log.lammps, instead of a hard-coded timestep; restarts (repeated times) keep the
  last occurrence, as everywhere else (section 5).
- **OPES:** every component that COLVAR contains under the bias label found in the PLUMED input
  (`<label>.rct/zed/neff/nker`) is shown, one panel each, with log axes for zed and neff. The
  table gives the final values and how much c(t) (`rct`) still changed over the last quarter of
  each run: a converged run has an almost constant c(t). When a short start-up transient
  dominates a linear panel, the y range is set from the data after the first 5% of each run.
- **Model deviation:** time series (raw values faint, running median on top so that several
  runs stay readable) next to the distribution of each run on log bins, with the two trust
  levels as dashed lines. The table gives, per run, the fraction of frames below, between and
  above the levels (accurate / candidates for retraining / unreliable), the mean and the max.
- Both figures use the run colours of the other plots and the `paper`/`slides` styles; the
  default outputs are `opes.png` and `model_deviation.png`.

### Current state
- `commands/plot_opes_c.py`: time series and histograms of `opes.rct`, `opes.neff`, `opes.zed`
  from each run's COLVAR.
- `commands/plot_model_deviation.py`: time series of the ML model deviation from
  `model_devi.out`.
- Both re-implement figure layout (2×2 when more than one file).

### Problems
- Fixed layouts; the OPES column names are hard-coded.

### Target design
- `estk.plotting.diagnostics.plot_timeseries(project, columns, source="COLVAR")` as the shared
  implementation, with `opes_summary(project)` and `model_deviation(project)` as presets.
- CLI: `estk check opes` and `estk check model-deviation [--threshold 0.2 0.35]`; the second also
  prints the fraction of frames above the thresholds.

---

## 17. Standalone tools

**Status:** todo

### Current state
- `toolkit/h5md_to_xyz.py`: writes one H5MD frame to XYZ with a hard-coded type map and an
  orthorhombic cell.
- `estimation_bandwidth/*.py`: see section 8.

### Target design
- `estk convert h5md-to-xyz TRAJ.h5 --frame N -o out.xyz` built on `estk.io.trajectory`
  (section 14), using the `atoms.type_map` and handling general cells.
- The SCV scripts become `estk bandwidth --method scv` (section 8).

---

## 18. Tests, CI and docs

**Status:** in progress

**Done so far:** unit tests for every module and the regression test on the reference runs
(`tests/`, 280 tests); CI on GitHub Actions (`.github/workflows/ci.yml`): ruff lint and format
check (ruff pinned in `[dev]`), and the tests on Python 3.10 to 3.13, on every push and pull
request; `docs/quickstart.md`, a walk through one analysis with real output and
figures (`docs/images/`, made from `tests/data/runs`), linked from the README.
**Left:** CI, a page on the reweighting conventions (sections 6–8), per-command pages.

### Current state
- No tests, no CI, one-line README.

### Target design
- **Unit tests** (pytest) for each module, on synthetic data:
  - parsers on small fixture files (several LAMMPS/PLUMED input variants)
  - reweighting: a 2D double-well sampled with a known bias must give back the unbiased FES
    within tolerance; the multi-run combination test from section 7
  - string method on the Müller–Brown surface (known saddle)
  - config validation errors
- **Regression test:** a small, trimmed copy of a real run set (a few thousand frames) in
  `tests/data/`. Compare the new `estk reweight` + `estk mep` with the outputs of the current code
  (saved once before the old code is removed).
- **CI:** GitHub Actions with ruff (lint + format) and pytest on supported Python versions.
- **Docs:** README with install + a 5-minute tutorial (`estk init`, `estk reweight`, `estk mep`,
  `estk plot surface`); `docs/` for the reweighting conventions (sections 6–8) and a page per
  command; docstrings on the public API.


## 19. Basin populations

**Status: done** (new; not in the original scripts).

`estk basins CV... [--surface FILE] [--min-depth KT] [--quantity Q] [--time] [--blocks]`.
`estk.analysis.basin_populations` returns a `BasinResult` (save/load), and `plot_basins` draws
the map.
- **Basins.** A watershed of the free-energy surface: grid points are added from the lowest up,
  each joins the basin of its lowest neighbour, and basins shallower than `min_depth` are merged
  where they spill (the same persistence `find_minima` uses). Alternatively, named regions under
  `basins:` in `estk.yaml`.
- **Populations** are counted on the frames, without kernels, using the frames inside the grid
  limits. The runs are combined like the surfaces. The error is the standard error between
  runs, or between time blocks of one run. The surface integral is a check.
- **Basin averages** ⟨q⟩_A of any CV or file column; the total is Σ P_A ⟨q⟩_A.
- **Tested** on a tilted double well with exact populations: frames and surface agree with the
  exact value, and ΔF and ⟨q⟩ match.

---

## Suggested order of work

1. Packaging skeleton, logging, exceptions, config schema (sections 1–3).
2. Metadata parsing and CV loading (4–5) with their tests.
3. Save reference outputs from the current code on the regression dataset.
4. Reweighting, combining runs and bandwidths (6–8), checked against the reference and the
   synthetic tests; settle the run-weighting question in section 7.
5. Surface objects and file format (9).
6. MEP and convergence (10–11).
7. Plotting (12), then the remaining analyses (13–17).
8. Remove `to_refactor/`, finish docs and CI (18).
