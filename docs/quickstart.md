# Quick start

`estk` analyses LAMMPS + PLUMED/OPES simulations. It reweights the biased runs to free-energy
surfaces, finds the minimum energy path between two states and its barrier, checks how that
barrier converges, and draws the figures. It works from the command line (`estk ...`) and
from Python (`import estk`).

This guide follows one analysis from start to end, on four OPES runs of a water molecule on
TiO₂ with two CVs: `d0`, a Ti–O distance, and `cn`, an O–H coordination number. The output
shown is from the test runs in `tests/data/runs/`.

Contents:

1. [Install](#1-install)
2. [What estk expects](#2-what-estk-expects)
3. [Set up the project](#3-set-up-the-project)
4. [Check the runs](#4-check-the-runs)
5. [Free-energy surfaces](#5-free-energy-surfaces)
6. [Path and barrier](#6-path-and-barrier)
7. [Figures](#7-figures)
8. [Convergence](#8-convergence)
9. [From Python](#9-from-python)
10. [Files](#10-files)
11. [Common situations](#11-common-situations)

## 1. Install

```bash
git clone https://github.com/giopale/enhanced-sampling-toolkit
cd enhanced-sampling-toolkit
pip install -e '.[dev]'
estk --version
```

Python 3.10 or newer. `estk --help` lists the commands and `estk <command> --help` their
options.

## 2. What estk expects

One folder per simulation run, all under one folder:

```
my-system/
├── 000/
│   ├── log.lammps        temperature, timestep
│   ├── plumed.plumed     bias, bias factor, walls, units
│   ├── COLVAR            time, CVs, bias (e.g. opes.bias)
│   ├── CV-dOOliq_min     optional: a CV in its own file (time + value)
│   └── model_devi.out    optional: model deviation of an ML potential
├── 001/
└── ...
```

The temperature, timestep, bias factor, PLUMED walls and units are read from these files;
you don't type them anywhere. Restarted runs are fine: when a time appears twice in a file, the
last occurrence is kept.

**Multiple walkers.** A folder can also hold the walkers of one simulation, as LAMMPS
partitions (`-partition 16x...`) leave them:

```
A.mpi/
└── 000/
    ├── plumed.plumed     one input, OPES with WALKERS_MPI
    ├── State.data        one state file: the bias is shared
    ├── COLVAR.0 ... COLVAR.15
    ├── log.lammps.0 ... log.lammps.15
    └── model_devi.0.out ... model_devi.15.out
```

Each walker's files are found by its number, both `name.<i>` and `name.<i>.ext`. With
`WALKERS_MPI` the walkers share one bias, so their frames are pooled into one run: `000` gives
one surface, and every command below works on it as on a single run. Without `WALKERS_MPI`,
each walker is a run of its own (`000.w0`, `000.w1`, ...). `runs.walkers: pool` or `separate`
in `estk.yaml` sets this by hand. `estk runs` shows what was found.

## 3. Set up the project

In `my-system/`:

```bash
estk init --pattern '00*'
```

This writes `estk.yaml`, a commented project file with an entry for each CV found in COLVAR.
The file is optional and holds only facts about the system. Choices for one analysis (time
window, grid size, which CVs) are command options instead. After editing, the CV part of the
example looks like this:

```yaml
runs:
  root: "."
  pattern: "00*"

cv:
  d0:
    label: d(Ti–O)        # axis label
    units: Å
    limits: [1.5, 2.5]    # grid range
  cn:
    label: CN(O–H)
    limits: [0.75, null]  # null: from the PLUMED wall, else from the data

reaction:
  start: {cn: 2.0}        # paths start at the minimum nearest cn = 2 (molecular water)
```

The other keys are:

- `cv.<name>.bandwidth`: the kernel bandwidth.
- `cv.<name>.scale`: a factor applied when loading, e.g. radians to degrees.
- `cv.<name>.source`: the file holding the CV.
- `simulation.*`: values that can't be read from the run files.
- `atoms`: type map and atom groups.
- `plot.style` and `plot.units`: the figure style and the energy units shown in figures
  and tables (default `paper` and eV).

`estk init` writes all of these, commented.

To check the file:

```bash
estk config validate     # OK, or what is wrong and where
estk config show         # every setting in effect and where it comes from
```

Coming from the old Hydra scripts:

```bash
estk config migrate to_refactor/config/case/atio2-h2o.yaml -o estk.yaml
```

The migration keeps the facts about the system and lists the settings it left out, with
where each now lives.

**Defaults for every analysis.** The time window and the grid can be set once:

```yaml
analysis:
  time: [2, null]      # ns: skip the OPES start-up transient; null = to the end
  points: 300          # grid points per CV, or one per CV: [300, 200]
```

- **Where they apply:** `reweight`, `bandwidth`, `mep` surfaces, `along-path`, `basins`,
  `average`, `structures` and `convergence`.
- **`convergence time`** starts its windows at the configured start.
- **A command's own `--time` or `--points`** overrides them for that command.
- **Each output records the window it used** in its header (`estk.time_window_ns`).

## 4. Check the runs

What was read from the simulation files:

```console
$ estk runs
 run   T (K)   timestep (ps)   bias        bias factor   walls                        units
 000   350     0.0005          opes.bias   22.3363       cn [-, 2.2], d0 [1.5, 2.2]   1, kj/mol
 001   350     0.0005          opes.bias   22.3363       cn [-, 2.2], d0 [1.5, 2.2]   1, kj/mol
 ...
```

The data, per run:

```console
$ estk cvs d0 cn
 run   rows   time (ns)   d0              cn          past walls
 000   2121   0 – 1.06    1.514 – 2.57    0 – 1.999   d0 upper 2.2: 457 frames, max 14.1 kT
 ...
```

"Past walls" counts the frames beyond a PLUMED wall and the largest wall energy among them.
These frames are reweighted with the OPES bias only, because the wall energy is not in
`opes.bias`. See [Common situations](#11-common-situations).

How the OPES bias evolved:

```console
$ estk check opes
 run   time (ns)   opes.rct   opes.zed   opes.neff   opes.nker   rct change, last quarter (kj/mol)
 000   1.06        2.277      0.006335   912.7       1633        -0.554
 001   1.08        1.943      0.007604   995.9       1779        -0.0187
 ...
wrote opes.png
```

A converged OPES run has an almost constant c(t) (`rct`). The figure shows `rct`, `zed`,
`neff` and `nker` against time for every run.

For simulations with an ML potential, `estk check model-deviation --levels 0.2,0.35` gives the
fraction of frames below, between and above the two trust levels, and plots the deviation
against time with its distribution.

## 5. Free-energy surfaces

```console
$ estk reweight d0 cn -j 4
grid d0: 1.5 (estk.yaml) to 2.5 (estk.yaml), 100 points
grid cn: 0.75 (estk.yaml) to 2.2 (PLUMED walls), 100 points
 run   frames   n_eff   h(d0)       h(cn)       weight   past walls
                        silverman   silverman
 000   2121     81      0.02018     0.05799     0.250    d0 upper 2.2: 457 frames, max 14.1 kT
 001   2152     92      0.01794     0.04884     0.250    ...
 002   2122     30      0.0207      0.04843     0.250
 003   2102     186     0.01644     0.04333     0.250
runs combined with mode 'equal' -> combined.dat
wrote 5 file(s) to reweight-d0-cn/
```

This writes one surface per run, `reweight-d0-cn/000.dat` ..., and all runs combined,
`reweight-d0-cn/combined.dat`. `n_eff` is the effective number of frames after reweighting and
`weight` each run's share of the combined surface. Options:

| Option | What it does |
|---|---|
| `estk reweight d0` | a 1D profile (from 1D or 2D biased runs) |
| `--time 0 0.5` | only frames in this window (ns) |
| `--points 100,80` | grid points per CV |
| `--limits d0=1.5,2.2` | grid range, instead of estk.yaml / walls / data |
| `--bandwidth d0=0.02` | kernel bandwidth of one CV |
| `--bandwidth scv` | bandwidths by smoothed cross-validation (or `silverman`) |
| `--include-walls` | add the PLUMED wall energies to the bias |
| `--combine probability` | weight each run by its frames' total weight, as if all frames were one run (default `equal`: each run counts the same; `legacy`: as the old scripts). Only for runs sharing one bias: independent simulations have bias offsets (different `rct`) that tilt it |
| `--property max_devi_f --source model_devi.out` | average of a quantity instead of the free energy |
| `--blocks 4` | split each run into 4 time blocks (`000.b1`, ...): their spread is an error bar for one simulation |
| `--compress` | write `.dat.gz` files |
| `-o folder` | output folder |

**Bandwidths.** `estk.yaml` values are used when present, otherwise Silverman's rule. To
compare the choices:

```console
$ estk bandwidth d0 cn
 run   frames   n_eff   h(d0)       h(cn)       h(d0)    h(cn)
                        silverman   silverman   scv      scv
 000   2121     81      0.0202      0.058       0.0497   0.109
 ...
 all   8497     379     0.0159      0.0454      0.0421   0.077
estk.yaml (used by estk reweight): d0=-, cn=-
```

`estk bandwidth d0 cn --save` writes the all-runs SCV values into `estk.yaml`. Only the
`bandwidth:` lines are changed; comments and layout are kept.

**Recombining** the per-run surfaces in another mode needs no new reweighting:

```bash
estk combine reweight-d0-cn/0*.dat -m equal -o equal.dat
```

**What is in a file:**

```bash
estk info reweight-d0-cn/combined.dat
```

This prints the grid, the range of values and how the file was made: the command, temperature,
bandwidths, runs and their weights, and time ranges.

## 6. Path and barrier

```console
$ estk mep reweight-d0-cn/combined.dat
 minimum   d0      cn      F (kj/mol)   depth (kT)
 1         1.874   0.984   0.000        global
 2         2.106   1.98    8.046        11.24
path from (d0=2.106, cn=1.98) to (d0=1.874, cn=0.9843), 25 images
ends: start nearest cn=2 (reaction.start); end the lowest other minimum
barrier          32.687 kj/mol = 0.3388 eV = 11.23 kT
reverse barrier  40.733 kj/mol = 0.4222 eV = 14.00 kT
reaction         -8.046 kj/mol = -0.0834 eV = -2.77 kT
barrier on each run along this path (kj/mol): 000: 42.48, 001: 43.27, 002: 31.91, 003: 62.23
  spread between runs: 10.93 kj/mol
wrote reweight-d0-cn/combined.mep.dat
```

- **Minima.** These are minima whose basin is at least 2 kT deep (`--min-depth`), so noise
  doesn't count.
- **Direction.** The path starts at the minimum nearest `reaction.start` in `estk.yaml`, and
  `barrier` is measured from that start. Set `reaction.end` too if the end isn't the lowest
  other minimum. Without `reaction.start`, the path joins the two lowest minima, the one with
  the smaller first CV first.
- **Run profiles.** The path is also evaluated on each run's surface; the spread between the
  runs is a quick error estimate.
- **Other options:**
  - `--reverse` swaps the ends.
  - `--start 2.1,1.98 --end 1.86,1.0` gives the ends by hand.
  - `--via` adds a point the initial path goes through, and `--minima 3` goes through the
    third minimum.
  - `--images` sets the number of points along the path.
  - `--method split` reproduces the old scripts' choice of ends.

**Other quantities along the path.** What does a third CV do while the reaction happens?

```console
$ estk along-path reweight-d0-cn/combined.mep.dat dOOliq_min dOO2c_min
 quantity           start           highest point   end
 dOOliq_min         2.591 ± 0.015   2.629 ± 0.023   2.666 ± 0.03
 dOO2c_min          2.716 ± 0.063   2.688 ± 0.055   2.692 ± 0.06
 effective frames   216             308             268
wrote reweight-d0-cn/combined.along.png
wrote reweight-d0-cn/combined.along.dat
```

At each image of the path, each quantity is averaged over the frames with the reweighting
weights times a kernel centred on that image: its average at that point of the surface. This
is done for each run, then combined like the surfaces, with the spread between runs. "Effective
frames" is how many frames an average rests on. Images with fewer than 10 are drawn with open
markers.

- Quantities are read like CVs: from COLVAR, `CV-<name>` or `cv.<name>.source`. Other files go
  in `--source`, e.g. `--source max_devi_f=model_devi.out` for the model deviation along the
  path.
- `--time`, `--bandwidth`, `--include-walls`, `--combine` and `--blocks` work as in `reweight`.
  Use the same values as for the surface the path came from.
- `--x cn` plots against a CV of the path instead of the path coordinate.

**CVs that weren't printed during the run** can be computed from the trajectory. Write them as
a PLUMED input:

```
UNITS LENGTH=A TIME=1
targetO: GROUP ATOMS=262
Oliq: GROUP ATOMS=153-216,252-261,263
O2cup: GROUP ATOMS=310,311,312,313,218,220
dOOliq: DISTANCES GROUPA=targetO GROUPB=Oliq MIN={BETA=500.}
dOO2c: DISTANCES GROUPA=targetO GROUPB=O2cup MIN={BETA=500.}
PRINT STRIDE=1 ARG=dOOliq.min,dOO2c.min FILE=cv_analysis/CV
```

```bash
estk cv compute driver.plumed -j 16 --save    # reads traj.<i>.lammpstrj of every walker
estk along-path reweight-d0-cn/combined.mep.dat dOOliq.min dOO2c.min
```

- **What it does.** estk reads each run's LAMMPS dump (`--dump`, default `traj.lammpstrj`;
  for walkers `traj.<i>.lammpstrj`) and evaluates the printed values. It writes
  `cv_analysis/CV`, or `cv_analysis/CV.<i>` per walker, in the run folder.
- **Using the files.** `--save` points `cv.<name>.source` in `estk.yaml` at them, so every
  command can use the new CVs.
- **What's supported, without PLUMED:** `GROUP`, `DISTANCE`, `DISTANCES` with
  `MIN={BETA=...}` or `MAX={BETA=...}`, and `COORDINATION` with the rational switching
  function (`R_0= NN= MM= D_0=` or `SWITCH={RATIONAL ...}`, with `GROUPB`, without it for the
  pairs within `GROUPA`, or with `PAIR`). For example:
  `cnO2c: COORDINATION GROUPA=O2c GROUPB=hydrogens R_0=1.2 NN=24 MM=0`. These use PLUMED's
  formulas, including its cut-off and stretching of the switching function, and the minimum
  image. `COMBINE` (`COEFFICIENTS`, `PARAMETERS`, `POWERS`, `NORMALIZE`) and `CUSTOM`
  (`FUNC=` with `+ - * / ^`, the usual functions, `VAR=`) build values from these. Other
  actions in the file are ignored unless a printed value needs them.
- **Example: the fraction of O2c sites protonated** (surface hydroxyls per site, a measure of
  water dissociation). The coordination counts each O2c–H bond as about 1:

  ```
  hydrogens: GROUP ATOMS=1-152
  O2cup: GROUP ATOMS=310,311,312,313,218,220
  O2cdw: GROUP ATOMS=264,265,266,267,268,269
  nHup: COORDINATION GROUPA=O2cup GROUPB=hydrogens R_0=1.2 NN=24 MM=0
  nHdw: COORDINATION GROUPA=O2cdw GROUPB=hydrogens R_0=1.2 NN=24 MM=0
  nHads: COMBINE ARG=nHup,nHdw PERIODIC=NO
  covO2c: CUSTOM ARG=nHads FUNC=x/12 PERIODIC=NO
  PRINT ARG=nHads,covO2c FILE=cv_analysis/CV-cov
  ```
- **Times.** The time of a frame is its step number from the dump times the timestep, so the
  values line up with COLVAR, even where a restart wrote some steps twice.
- **Which dumps work.** Any `dump custom` with an `id` column and coordinates (`x y z`,
  `xu yu zu`, `xs ys zs` or `xsu ysu zsu`), orthogonal or triclinic, plain or `.gz`.
  `dump_modify sort id` makes reading faster. `--every 10` uses every 10th frame.

**Proton-transfer CVs** (δ and d, as ECToolkits' `ProtonTransferCV`) for donor and acceptor
oxygens named in `estk.yaml`:

```yaml
atoms:
  type_map: {1: H, 2: O, 3: Ti}     # LAMMPS types; tells O and H apart
  groups:
    pt_type1: [262]
    water_oxygens: [153, 154, 155, 156, 157]   # every atom number, no ranges
    site_A: [311]
    site_B: [313, 218]
```

```bash
estk cv proton-transfer --kind direct --donor pt_type1 --acceptor site_A --acceptor site_B --save
estk cv proton-transfer --kind indirect --donor pt_type1 --acceptor site_A \
    --water water_oxygens --save -j 16
```

- **Output.** Each acceptor gives `<kind>-delta-<site>` and `<kind>-d-<site>`, e.g.
  `direct-delta-A`, in `cv_analysis/CV-<kind>-<site>` (per walker `.<i>`). Indirect also
  gives `indirect-asym-<site>`, described below.
- **Hop asymmetry Δ (indirect).** Δ = (δ₁ − δ₂)/2 over the two hops of the chosen chain
  tells apart chains with the same δ:
  - about 0 for a concerted transfer, at its transition state as well as at its ends;
  - about +0.8 Å when both protons sit on the bridge (H₃O⁺);
  - about −0.8 Å when neither does (OH⁻).

  It doesn't depend on which way the chain is read. F(δ, Δ) shows which mechanism the
  transfer takes.
- **The hops δ₁ and δ₂ (indirect).** `indirect-delta1-<site>` is the hop between the donor
  (type 1) and the bridge, `indirect-delta2-<site>` the hop between the bridge and the
  acceptor. Both are read from the type 1 side whichever way the chain runs, so δ = (δ₁ + δ₂)/2
  and Δ = (δ₁ − δ₂)/2. In F(δ₁, δ₂):

  | Corner | State |
  |---|---|
  | (−0.8, −0.8) Å | reactant |
  | (+0.8, +0.8) Å | product |
  | (+0.8, −0.8) Å | H₃O⁺ on the bridge |
  | (−0.8, +0.8) Å | OH⁻ bridge |

  A concerted transfer crosses along the diagonal; a stepwise one goes round a corner.
- **Stepwise transfers: `--ionic-bridge`.** Without it, the intermediate of a stepwise
  transfer has no chain, so δ is NaN there. With it, two more kinds of chain count:
  - H₃O⁺: the bridge owns 3 H, one of them H-bonded back to the donor;
  - OH⁻: the bridge owns 1 H, and the acceptor's H is H-bonded back to the bridge.

  δ then passes through the intermediate at about 0 on the same atoms, with Δ ≈ ±0.8 Å.
  - The H counts assume the bridges are waters.
  - A hydronium or hydroxide already next to the sites also looks like an intermediate.
  - More chains per frame can mean more switches; check the table below.
- **Sign of δ.** δ < 0 when the proton sits on the donor (type 1) side, δ > 0 on the
  acceptor side.
- **Frames without a chain** are NaN. estk drops those frames when it loads the CV, so use
  δ where a hydrogen bond exists.
- **Jumps between donated and received hydrogen bonds: `--donor-hydrogens`.** A water
  that donates a hydrogen bond to one site (δ < 0) while a protonated site donates one to it
  (δ > 0 once read from the donor side) gives two chains of opposite sign. The smallest |δ|
  then jumps between them across δ = 0, with no proton moving; this is most of the
  `δ=0 switch` count of a direct transfer to the surface. `--donor-hydrogens 2` (for a water
  donor) ties each chain's direction to the donor's proton count:
  - a chain with the proton still on the donor counts only while the donor owns 2 H;
  - a chain with the proton already moved, or coming from elsewhere, only while it owns 1.

  In a real transfer the donor loses the H exactly as it passes the midpoint, so δ stays
  continuous. It is the condition (CN − 1.5)·δ < 0 applied when choosing the chain, not
  afterwards to the frames. It also works with `--ionic-bridge`.
- **Cutoffs: `--max-oo` and `--max-angle`.** A hop counts with an O–O distance below 3.5 Å
  and an angle of at most 30°, as in ECToolkits. To check that a result doesn't depend on
  them, compute the CVs again with other cutoffs and a `--tag`, which keeps the new CVs under
  their own names (`indirect-delta-B-a40`, file `CV-indirect-B-a40`):

  ```bash
  estk cv proton-transfer --kind indirect --donor pt_type1 --acceptor site_B \
      --water water_oxygens --ionic-bridge --max-angle 40 --tag a40 --save -j 16
  estk reweight indirect-delta-B-a40 indirect-d-B-a40
  ```

  Looser cutoffs only add chains, so fewer frames are undefined. If the barrier moves by
  less than the spread between runs, the cutoffs don't matter for it.
- **The liquid site differs from the old code.** For indirect transfer to the liquid,
  ECToolkits sometimes uses the donor itself as the "bridge", by a numerical accident.
  `--ectoolkits-compat` reproduces that, to compare with old files.
- **How δ = 0 is crossed.** After the files, a table shows what the chosen chain does
  between consecutive frames:
  - `undefined`: frames without a chain.
  - `switches`: frame pairs whose chain changed. A chain is its set of atoms, so D–H–A
    becoming A–H–D as the proton passes the midpoint is the same chain.
  - `δ=0 same`: sign changes of δ on the same chain, which are continuous, real crossings.
  - `δ=0 switch`: sign changes from switching to another chain.
  - `δ=0 gap`: sign changes across undefined frames. For indirect transfer that is typically
    a stepwise transfer, whose H₃O⁺ or OH⁻ intermediate has no chain without
    `--ionic-bridge`.

  The last two are jumps across δ = 0, not crossings through it. Counts of at least a tenth
  of the continuous crossings are shown in yellow. When they are common, the barrier at
  δ = 0, standard or geometric, doesn't describe the transfer well. `--every n` skips frames,
  which makes all changes more frequent.

### Barriers that don't depend on the choice of CVs (geometric free energy)

A barrier read off a free-energy surface depends on how the CVs are parametrized. For example,
a distance and a switching function of that distance give different barriers for the same
reaction. The geometric surface of Bal et al. (*J. Chem. Phys.* **153**, 114118 (2020)) removes
this:

  F^G(s) = F(s) − kT ln(λⁿ ⟨√det G⟩_s),   G_ij = ∇s_i · ∇s_j,

where ∇s_i is the gradient of CV i with respect to all atom positions (Å) and λ = 1 Å.
`F^G_TS − F_A` is then the same in any parametrization.

```bash
estk cv metric d0 cn -j 16 --save              # √det G on every dump frame
estk reweight d0 cn --geometric                # also writes <run>.geometric.dat, combined.geometric.dat
estk barrier reweight-d0-cn                    # standard and geometric barriers side by side
estk plot surface reweight-d0-cn/combined.geometric.dat        # the geometric map
estk plot surface reweight-d0-cn/combined.dat reweight-d0-cn/combined.geometric.dat   # side by side
```

The plot shows F^G from its minimum. Its zero depends on λ and has no meaning; only
differences such as the barrier do.

- **`cv metric`.**
  - It recomputes d0 and cn from the dumps, using the definitions in the simulation's own
    PLUMED input (the first run's `files.plumed_input`, or `--plumed`), with analytic
    gradients.
  - It compares the recomputed values with COLVAR. If they differ, the input doesn't define
    the CVs as the simulation did, and the metric would be wrong.
  - Supported CVs: `DISTANCE`, `DISTANCES` with `MIN`/`MAX`, `COORDINATION`, `COMBINE` and
    `CUSTOM`.
- **`reweight --geometric`.** It averages the metric on the grid, using the same kernels and
  bandwidths as F. The metric exists only at dump frames, so check the effective frames near
  the transition state.
- **`barrier`** gives, forward and reverse:

  | quantity | meaning |
  |---|---|
  | F_TS − min F | the usual barrier, from the bottom of the start basin |
  | F_TS − F_A | the barrier from the free energy of the start basin |
  | F^G_TS − F_A | the geometric barrier: independent of the parametrization |
  | F^G_TS − F_TS | the size of the correction |

  - **Basin free energies:** F_A = −kT ln ∫_A e^(−F/kT) ds over the start basin's grid points,
    using `estk basins` basins (automatic or named regions). ΔF = F_B − F_A.
  - **Transition states:** F_TS and F^G_TS are the lowest passes between the two ends of the
    minimum energy path, on F and on F^G. The lowest pass is the smallest possible maximum
    along any path between them, found on the grid, so it doesn't depend on a string
    converging.
  - **Errors** are the standard error between runs.
  - **Rates and the mass-dependent constant of Eq. 20 are left out.**
- **The correction matters most for sharp CVs.** A coordination number with a steep switching
  function (NN = 24) has large, quickly varying gradients near the transition state.

### Basin populations

How much of the equilibrium ensemble is in each basin, and the average of any quantity there:

```bash
estk basins d0 cn --time 1 inf --quantity covO2c
estk basins d0 cn --surface reweight-d0-cn/combined.dat --quantity covO2c   # reuse a surface
```

```
basin   d0     cn     F (eV)   population        ΔF (eV)          surface   n_eff   <covO2c>
1       2.21   1.95   0        0.83 ± 0.04       0                0.83      41200   0.012 ± 0.002
2       1.86   1.02   0.041    0.17 ± 0.04       0.041 ± 0.007    0.18      3900    0.094 ± 0.01
outside the grid limits (walls): 6.8 % of frames (not in the populations)
total <covO2c> = 0.026 ± 0.003
```

- **Basins.**
  - By default, every grid point belongs to the minimum it descends to on the free-energy
    surface.
  - Minima less than `--min-depth` (2 kT) deep are merged into a neighbour, as `estk mep`
    does when it picks its ends.
  - To set them yourself, name regions in `estk.yaml`; a CV left out is not restricted,
    `null` is an open end:

    ```yaml
    basins:
      molecular:   {d0: [1.9, 2.5], cn: [1.6, 2.2]}
      dissociated: {cn: [null, 1.3]}
    ```

    Frames in no region are reported as "in no region".

    - **Overlapping regions.** For populations, a frame inside several regions counts for the
      first one listed, so each frame is counted once. estk warns when a region lies
      (partly) inside one listed before it. `estk structures basins --basin NAME` takes every
      frame inside NAME, whatever the order. So a small transition-state region inside a
      larger basin region works for sampling structures.

    - **Several surfaces in one file.** You can list basins for different surfaces together.
      Each surface uses only the regions whose CVs are all its own: `d0 cn` ignores a region
      in `indirect-delta-B`, and vice versa.
    - **No matching region** means the basins are automatic.
    - `--automatic` forces automatic basins even when regions match.
- **Populations are counted on the frames.** P_A = Σ_{i∈A} wᵢ / Σᵢ wᵢ with wᵢ = exp(Vᵢ/kT).
  No kernel is involved, so the bandwidth doesn't matter. ΔF = −kT ln(P_A/P_ref), relative to
  the most populated basin.
  - **surface:** the same populations integrated from the surface, as a check. estk warns if
    they differ by more than 0.05.
- **Two normalisations.**
  - **in the grid:** shares of the frames inside the grid limits, which default to the PLUMED
    walls. These are the populations within the region the walls allow, and they match the
    surface.
  - **of all frames:** shares of every frame, including those past the walls, which get their
    own row, "past the walls".
    - This is the ensemble of the simulation *with* its walls: frames are reweighted for the
      OPES bias only.
    - Removing the walls too isn't reliable. Frames deep in a wall would get enormous weights,
      e.g. the cn = 0 frames at 84 kT.
    - The basins plus "past the walls" add up to 1.
  - **Raw vs reweighted past the walls.** The share of *frames* past the walls is usually much
    larger than their reweighted share. OPES spends time at high free energy, so the raw
    percentage isn't the probability you're missing.
  - **Comparing surfaces.** Use "of all frames" to compare populations between surfaces in
    different CVs, e.g. d0/cn and the proton-transfer CVs. Every surface's grid excludes
    different frames, but "of all frames" always has the same denominator: every frame in the
    time window. No common mask is needed.
  - **Frames where a CV is undefined.** Proton-transfer CVs are NaN when there is no
    hydrogen-bond chain. Such frames can't be in the grid, but they are part of all frames,
    so they get their own row, "CV undefined", with their reweighted share.
    - Within the grid, the populations of a proton-transfer surface are conditional on a
      chain existing.
    - The "of all frames" column is not conditional, and can be compared with d0/cn.
  - **Frame counts differ between surfaces.** CVs computed from the dumps exist only at dump
    frames, so those analyses use fewer frames than d0/cn, which uses every COLVAR row. A
    regular subsample in time estimates the same populations. The line `frames:` gives the
    number used.
- **Errors.**
  - With several runs: the standard error between runs, combined like the surfaces
    (`--combine`).
  - With one run: the standard error between `--blocks` time blocks.
  - Walkers sharing one bias are not independent, so their spread understates the error.
- **`--quantity`** gives ⟨q⟩ within each basin and over everything:
  ⟨q⟩ = Σ_A P_A ⟨q⟩_A (plus the part in no region).
- **Files** in `basins-<cvs>/`:
  - `basins.dat`: the table, with its settings in the header;
  - `basins-map.dat`: the basin of each grid point;
  - `basins.png`: the surface with the basin boundaries and populations; draw a path on it
    with `--path`.

### Selecting frames (`--select`)

Any analysis can be restricted to the frames where a condition on the CVs holds. For example,
to keep one proton-transfer channel, or only some region of d0/cn. Name the conditions in
`estk.yaml`:

```yaml
selections:
  channel: "(cn - 1.5) * indirect_delta_B < 0.05"   # cn and δ_B of opposite signs
  bound: "1.8 < d0 < 2.3 and cn > 1.5"
```

or write them on the command line:

```bash
estk reweight indirect-delta-B indirect-d-B --select channel
estk average cnO2cA cnO2cB1 ... --select "d0 < 2.0"
```

- **Where it works.** `reweight`, `bandwidth`, `along-path`, `convergence`, `basins`,
  `average` and `structures basins` all take `--select`.
- **What you can write.**
  - Numbers, CV names, `+ - * / ^`, comparisons (also chained: `1.8 < d0 < 2.3`),
    `and`/`or`/`not`, and `abs sqrt exp log sin cos tan min max`.
  - A CV name with `-` or `.` is written with `_` (`indirect_delta_B`, `dOOliq_min`), or
    `dOOliq.min` as is, or in braces (`{indirect-delta-B}`).
  - A frame where a CV of the condition is undefined (NaN) is not selected, not even through
    `not`.
  - To ask for undefined values, use `isnan(x)` or `defined(x)`. For example,
    `--select "isnan(indirect_delta_B)"` keeps exactly the frames without a proton-transfer
    chain.
- **What the results mean.** Results are *conditional* on the selection: F_sel(x) =
  F(x) − kT ln P(selected | x), and averages over the selected frames. The selection is written
  into the files' headers (`estk.selection`).
- **How much is left out.**
  - `basins` gives the frames left out a row of their own, "not selected", in "of all frames".
  - `average` prints the reweighted share of the population that was selected.
- **Check a cut near a transition region.** If a condition cuts close to where two basins
  meet, try a few margins (e.g. 0.02, 0.05, 0.1) and check that the result doesn't depend on
  them.

### Equilibrium averages, e.g. site occupations

`estk average` gives the reweighted average of any quantity over all frames: Σ wᵢ qᵢ / Σ wᵢ,
with wᵢ = exp(Vᵢ/kT). For a site's coordination number, that's its equilibrium occupation.
Compute one CV per site (e.g. a `COORDINATION` from each site's oxygen to the hydrogens, with
`estk cv compute ... --save`), then:

```bash
estk average cnS1 cnS2 cnS3 cnS4 cnS5 cnS6 --time 1 inf \
    --group O2c-up=cnS1,cnS2 --group O2c-down=cnS3,cnS4 --group O3c=cnS5 --group Obr=cnS6 \
    --label cnS1=S1 --label cnS2=S2 --ylabel "protonated fraction" -o sites.png
```

- **Table.** The average and its error for each quantity, plus each run's own average.
  - The error is the standard error between runs, or between `--blocks` time blocks with one
    run.
  - Frames where a quantity is NaN are skipped for that quantity only.
- **Chart (`sites.png`).** One bar per quantity, with its error bar.
  - The bars are coloured by `--group`, in the order given, with a gap between groups.
  - Each run's value is drawn as a dot; `--no-runs` hides them.
  - `--label` renames the bars.
- **Combined bars** come last, after a gap, in grey.
  - `--total` adds `all`, the mean of all the bars: the protonated fraction of all the sites
    together.
  - `--mean B=cnO2cB1,cnO2cB2` adds the combined fraction of some sites, e.g. per type.
  - `--sum NAME=...` adds a sum instead, e.g. the number of protonated sites.
  - They are combined run by run, so their error bars include the correlations between the
    sites; they are not the individual errors added up.
- **Data (`sites.dat`)** is reloaded with `estk.analysis.AverageResult.load`. To restyle the
  chart, call `estk.plotting.plot_averages` on it.
- **The ensemble** is the simulation with its walls: the OPES bias is reweighted away, the
  walls are kept. All frames in the time window count, as in the "of all frames" column of
  `estk basins`.

### Structures from the basins

```bash
estk structures basins d0 cn --surface reweight-d0-cn/combined.dat -n 20 --time 1 inf \
    --quantity covO2c --quantity dOOliq.min
```

This writes `structures-d0-cn.extxyz`: 20 structures from each basin, in one file.

- **Which frames.**
  - The basins are those of `estk basins`: automatic, or the named regions in `estk.yaml`.
    `--basin 2` samples only that basin.
  - Frames come only from the CV files and the dumps (each walker's `traj.<i>.lammpstrj`).
    Only frames that are also in the dump can be picked, so the dump stride limits the choice.
- **How they are drawn (`--mode`).** Frames are drawn without repeats.
  - **`boltzmann` (default):** with probability exp(V/kT), the reweighting factor. The
    structures then follow the equilibrium distribution within the basin: low free energy
    more often than high. Runs are combined as for the surfaces.
  - **`uniform`:** every frame of the basin is equally likely. The biased ensemble also
    reaches the higher-F parts of the basin, e.g. for training sets.
  - **Warning:** estk warns when you ask for more structures than about half the basin's
    effective frames. The extra structures then come from rare, high-F frames.
  - `--seed` fixes the draw.
- **Header of each structure.**
  - Read by ASE (`ase.io.read(file, index=":")`, then `atoms.info`):
    - the CVs, and every `--quantity`; dots become underscores, so `dOOliq.min` is
      `dOOliq_min`;
    - `basin`, `run`, `walker`, `step`, `time_ps`;
    - `fes`: the free energy of the surface at the structure's CVs, in `plot.units`;
    - `sampling`: the mode used.
  - Also `Lattice` and `pbc`.
- **Atoms.**
  - Atoms are written in id order, at the dump's positions, shifted so that the cell starts at
    the origin.
  - **Species** come from the atom types, mapped by `atoms.type_map` in `estk.yaml` or by
    `--type-map 1=H,2=O,3=Ti`. The order of the elements on your `pair_coeff * * model H O Ti`
    line gives types 1, 2, 3.
  - Without a map, the dump's `element` column is used, but only if LAMMPS wrote real
    elements there (`dump_modify <dump-id> element H O Ti`). Without that line LAMMPS writes C
    for every atom, and estk stops and asks for the map.

## 7. Figures

```bash
estk plot surface reweight-d0-cn/combined.dat --path reweight-d0-cn/combined.mep.dat
estk plot path reweight-d0-cn/combined.mep.dat
estk plot surface reweight-d0-cn/0*.dat -o runs.png    # all runs side by side
```

**`--show`** also shows the figures in the terminal, for any command that draws one (`plot`,
`along-path`, `basins`, `average`, `convergence`, `check`). It can go anywhere on the command
line: `estk plot surface combined.dat --show`.
- **How it's shown.** estk runs `imgcat` if one is on your PATH. Otherwise it writes the
  inline-image escape sequence itself, which iTerm2, WezTerm and others display.
- **Another viewer:** set `ESTK_IMGCAT`, e.g. `export ESTK_IMGCAT="kitten icat"` for kitty.
- **Inside tmux** the image passes through only with `set -g allow-passthrough on`.
- **When the output isn't a terminal,** e.g. redirected to a file, nothing is shown.

![Free-energy surface with the minimum energy path](images/surface.png)

On the path, the open circle is the start, the filled one the end and the cross the highest
point.

![Free energy along the path, all runs and each run](images/profile.png)

Options:

- `--units` sets the energy units: kJ/mol, kcal/mol, eV or kT. The default is eV, or
  `plot.units` in `estk.yaml`.
- `--step 0.1` puts contours at fixed intervals, and `--levels 0,0.1,0.2,0.4` at given ones.
- `--vmax` sets the top of the colour scale.
- `--contour-labels all|some|none` controls the numbers on the contour lines; give levels
  (`--contour-labels 2,6,10`) to label only those lines. Each must be one of the contour levels.
- `--cmap '#2659D8'` colours the bands from that colour (lowest F) to white; any matplotlib
  colour-map name works too (`--cmap viridis`).
- `-o fes.pdf` sets the output; the extension sets the format, and the option can be repeated.
- `--style` chooses the look: `paper` (single-column journal figure, the default), `slides`,
  or your own `.mplstyle` file. Axis labels come from `cv.<name>.label` and `units` in
  `estk.yaml`.

## 8. Convergence

How the barrier changes as more simulation time is used:

```bash
estk convergence time d0 cn --until 1.0 --step 0.1 -j 4
```

![Barrier against simulation time](images/convergence.png)

Each step reweights the first 0.1, 0.2, ... ns of every run and measures the barrier along
the path of the full data. `--relax` computes a new path at each step instead, `--start 0.2`
drops equilibration, and the band is the spread between runs. The table and the figure go to
`convergence-d0-cn-time/`. To choose the window ends yourself (e.g. denser at short times),
give them in ns instead of `--until` and `--step`:

```bash
estk convergence time d0 cn --values 0.05,0.1,0.2,0.5,1.0 -j 4
```

Against the bandwidth of one CV:

```bash
estk convergence bandwidth d0 cn --cv d0 --range 0.005 0.08 --num 10
```

The grid stays the same for every step. Bandwidths smaller than the grid spacing undersample the
surface, so the barrier there depends on the grid rather than the data. estk warns about them,
and the plot marks the spacing with a dashed vertical line. To trust the small-bandwidth end,
raise `--points` until the spacing is at most half the smallest bandwidth (the warning gives the
number of points).

## 9. From Python

Everything the commands do is available as functions returning objects:

```python
import estk
from estk import Project

project = Project()                                   # the nearest estk.yaml
for run in project.runs:
    print(run.name, run.metadata.temperature, run.metadata.bias_factor)

tables = project.load_cvs(["d0", "cn"], time=(0, 0.5))
tables[0]["d0"], tables[0].bias, tables[0].kbt       # arrays per run

result = project.reweight(["d0", "cn"])               # same options as estk reweight
fes = result.combined                                 # .grid, .values (kJ/mol), .error, .metadata
result.save("reweight-d0-cn")

from estk.paths import minimum_energy_path
path = minimum_energy_path(fes, start_near=project.config.reaction.start)
path.barrier, path.reverse_barrier, path.points
path.save("reweight-d0-cn/combined.mep.dat")

fes = estk.load("reweight-d0-cn/combined.dat")        # a Surface, or a path for a .mep.dat

from estk.plotting import plot_style, plot_surface, plot_path_profile
with plot_style("paper"):
    ax = plot_surface(fes, path=path, units="eV")     # a matplotlib Axes, to adjust or save
    ax.figure.savefig("fes.pdf")

from estk.analysis import barrier_convergence
conv = barrier_convergence(project, ["d0", "cn"], "time", [0.25, 0.5, 1.0])
[row.barrier for row in conv.rows]
```

## 10. Files

All output files are text: PLUMED-style grids and columns, with a header that records how
they were made, including the estk version and the command. A name ending in `.gz` is
gzip-compressed.

| File | Written by | Contents |
|---|---|---|
| `reweight-<cvs>/<run>.dat` | `estk reweight` | one run's free energy (or property) on the grid |
| `reweight-<cvs>/combined.dat` | `estk reweight`, `estk combine` | all runs combined, with the spread between runs |
| `<surface>.mep.dat` | `estk mep` | path points, free energy along them, each run's profile |
| `<surface>.png`, `<path>.mep.png` | `estk plot` | figures |
| `convergence-<cvs>-<parameter>/` | `estk convergence` | table, figure, reference path |
| `opes.png`, `model_deviation.png` | `estk check` | diagnostic figures |

Energies are stored in the units of the bias (kJ/mol here) and converted only for display.
Grids written by the old scripts (`pot*-rew-fes.dat`, `*-AVG.dat`) can be read by every command.

## 11. Common situations

**Natural units** (PLUMED `UNITS NATURAL`, LAMMPS `units lj`, e.g. a Lennard-Jones test system).
- **Energies:** k_B = 1, so kT is the temperature, and energies stay in the MD code's unit.
  They are shown in natural units or in kT (`--units kT`), never converted to eV.
- **Lengths:** in the MD code's unit (σ), so the geometric surface's λ is 1 σ.
- **Times:** in τ, handled like ps, so time windows given "in ns" mean units of 1000 τ.

**Frames past a PLUMED wall.** The walls confine the system, and the frames beyond them carry
the wall energy, which is not in the OPES bias. Either keep the grid inside the wall
(`--limits d0=1.5,2.2`) or add the wall energies to the bias with `--include-walls`. They are
computed from the wall definitions in the PLUMED input and the CV values.

**A minimum at the edge of the grid.** Sparse frames at the edge of the sampled range can form
a deep spurious minimum. In the example, without `cn: limits: [0.75, null]` a minimum appears
at cn = 0. Set the limits, or use `reaction.start`/`reaction.end`, which pick the right states
among all the minima.

**Few effective frames.** `n_eff` in the `reweight` table is the number of frames that
effectively count after reweighting. When it is small (tens), surfaces and barriers are noisy;
the spread between runs and `estk convergence time` show how much.

**Error bars for one simulation of walkers.** Walkers that share a bias are not independent,
so the spread between them is no error bar. Use time blocks instead:

```bash
estk reweight d0 cn --blocks 4
estk mep reweight-d0-cn/combined.dat     # barrier on each block, and their spread
```

The combined surface is the average of the blocks (`--combine probability` gives exactly the
whole simulation's surface instead). The spread between blocks is about √4 times the standard error of that surface. Drop the start-up period
first (`--time <start> inf`, see `estk check opes`), so the blocks don't include it. Two
independent multi-walker simulations (`000/`, `001/`) give an error bar that doesn't depend on
the bias having settled.

**Choosing bandwidths.** Results should not depend much on them. Check with
`estk convergence bandwidth`. `--bandwidth scv` fits them to the data by smoothed
cross-validation on the biased frames. `scv-weighted` fits the reweighted frames instead, but
with few effective frames it smooths the barrier away.

**A setting is read wrongly** (temperature, timestep, bias column or units): `estk runs` shows
what was read. Set the right value under `simulation:` in `estk.yaml`.

**More detail:** `estk -v <command>` prints debug messages and full tracebacks.

---

Not there yet: CVs averaged along the path, structure extraction near a point or in a basin,
proton-transfer CVs and the standalone conversion tools. See [REFACTOR.md](../REFACTOR.md) for
their status.
