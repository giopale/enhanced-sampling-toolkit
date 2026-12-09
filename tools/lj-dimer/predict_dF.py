"""Expected dF = F_D - F_B of the Morse dimer in the LJ solvent, from the solvent's g(r).

The dimer atoms interact with the solvent exactly like solvent atoms, so the solvent's effect
on their distance is the cavity function of the pure fluid, y(r) = g(r) exp(u_LJ(r)/kT):

    P(r) dV  ~  y(r) exp(-U_Morse(r)/kT) dV

Integrating this over the bound (r < r_TS) and dissociated (r_TS < r < wall) states, with the
volume of the periodic cube, gives dF without any enhanced sampling. Compare with the reweighted
dF; y = 1 (no solvent) is printed as a reference.

g(r) from LAMMPS, solvent-solvent:
    compute rdf all rdf 300 1 1 cutoff 3.0
    fix     rdf all ave/time 100 100 10000 c_rdf[*] file rdf.dat mode vector

Usage: python predict_dF.py rdf.dat [--kt 1.5 --box 10.5983984 --ts 1.6 --wall 7]
"""

import argparse

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("rdf", help="LAMMPS fix ave/time output of compute rdf (the last block is used)")
p.add_argument("--kt", type=float, default=1.5)
p.add_argument("--box", type=float, default=2 * 5.2991992, help="cube edge")
p.add_argument("--ts", type=float, default=1.6, help="dividing surface between the states")
p.add_argument("--wall", type=float, default=7.0, help="largest r of the dissociated state")
p.add_argument("--rc", type=float, default=2.5, help="LJ cutoff (the potential is shifted)")
p.add_argument("--gmin", type=float, default=0.05, help="below this g, y(r) is extrapolated")
a = p.parse_args()
kT = a.kt

# ---- last block of the rdf file: "step nrows" then rows "i r g coord"
blocks, current = [], None
with open(a.rdf) as f:
    for line in f:
        if line.startswith("#") or not line.strip():
            continue
        cols = line.split()
        if len(cols) == 2:
            current = []
            blocks.append(current)
        elif current is not None:
            current.append([float(c) for c in cols[1:3]])
r_g, g = np.array(blocks[-1]).T


def u_lj(r):
    shift = 4 * (a.rc**-12 - a.rc**-6)
    return np.where(r < a.rc, 4 * (r**-12 - r**-6) - shift, 0.0)


def u_morse(r):
    return 10.0 * (1 - np.exp(-5.0 * (r - 1.0))) ** 2


# cavity function where g is measured well; constant below (inside the core), 1 beyond the rdf
ok = g > a.gmin
y_known = g[ok] * np.exp(u_lj(r_g[ok]) / kT)
r_known = r_g[ok]


def y(r):
    return np.interp(r, r_known, y_known, left=y_known[0], right=1.0)


# ---- integrals: bound state is a sphere shell; dissociated state uses the cube's geometry
r_b = np.linspace(0.6, a.ts, 20001)
rng = np.random.default_rng(0)
d = rng.uniform(-a.box / 2, a.box / 2, (4_000_000, 3))
rr = np.linalg.norm(d, axis=1)
rr = rr[(rr > a.ts) & (rr < a.wall)]
volume_d = a.box**3 * len(rr) / 4_000_000


def dF(cavity):
    z_b = np.trapezoid(4 * np.pi * r_b**2 * cavity(r_b) * np.exp(-u_morse(r_b) / kT), r_b)
    z_d = volume_d * np.mean(cavity(rr) * np.exp(-u_morse(rr) / kT))
    return -kT * np.log(z_d / z_b)


print(f"y(r) at r = 0.95, 1.00, 1.05: {y(0.95):.2f} {y(1.0):.2f} {y(1.05):.2f}")
print(f"dF = F_D - F_B without solvent (y = 1): {dF(lambda r: np.ones_like(r)):.3f}")
print(f"dF = F_D - F_B with the solvent's y(r): {dF(y):.3f}")
