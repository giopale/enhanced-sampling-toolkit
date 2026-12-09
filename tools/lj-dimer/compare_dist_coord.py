"""Pointwise check of F^G's invariance: dist vs coord = sigma(r) = 1/(r + r0' ), mapped back to r.

sigma(r) = (1 - x)/(1 - x^2) = 1/(1 + x), x = (r - D0)/R0  (PLUMED NN=1 MM=2)
Both curves are put on the same zero with the bound basin, F_B = -kT ln int_B e^{-F/kT} ds,
which is the same whatever the CV. If F^G is right, the two F^G curves coincide;
the standard F curves don't (they differ by kT ln|dsigma/dr|).

Usage: python compare_dist_coord.py rw-dist rw-coord [--d0 0.75 --r0 1.0 --bound 1.4]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from estk.plotting import SERIES, plot_style
from estk.surface import Surface

p = argparse.ArgumentParser()
p.add_argument("dist", type=Path)
p.add_argument("coord", type=Path)
p.add_argument("--d0", type=float, default=0.75)
p.add_argument("--r0", type=float, default=1.0)
p.add_argument("--bound", type=float, default=1.4, help="bound basin: r below this")
p.add_argument("-o", "--output", default="fesG-dist-vs-coord.png")
p.add_argument("--style", default="paper")
a = p.parse_args()


def r_of_sigma(s):
    return a.d0 + a.r0 * (1.0 / s - 1.0)


def load(folder):
    F, G = (Surface.load(folder / n) for n in ("combined.dat", "combined.geometric.dat"))
    (x,) = F.grid.axes()
    return x, F.values, G.values, F.metadata["kbt"]


xd, Fd, Gd, kT = load(a.dist)
xc, Fc, Gc, _ = load(a.coord)
rc = r_of_sigma(xc)


def basin_free_energy(s, F, inside):
    ok = inside & np.isfinite(F)
    w = np.exp(-(F[ok] - np.nanmin(F)) / kT)
    return np.nanmin(F) - kT * np.log(
        np.trapezoid(w, s[ok]) if hasattr(np, "trapezoid") else np.trapz(w, s[ok])
    )


Bd = basin_free_energy(xd, Fd, xd < a.bound)
Bc = basin_free_energy(xc, Fc, rc < a.bound)
curves = [
    ("F, dist", xd, Fd - Bd, SERIES[0], "-"),
    ("F, coord", rc, Fc - Bc, SERIES[1], "-"),
    (r"F$^G$, dist", xd, Gd - Bd, SERIES[0], "--"),
    (r"F$^G$, coord", rc, Gc - Bc, SERIES[1], "--"),
]

with plot_style(a.style):
    fig, ax = plt.subplots(layout="constrained")
    for label, x, y, c, ls in curves:
        order = np.argsort(x)
        ax.plot(x[order], y[order], color=c, ls=ls, label=label)
    ax.set_xlim(xd.min(), xd.max())
    ax.set_xlabel("r")
    ax.set_ylabel("F - F$_B$")
    ax.legend(frameon=False, ncols=2)
    fig.savefig(a.output)
print("wrote", a.output)

# transition state: highest F^G between the bound basin and the plateau, on each curve
for name, x, G, B in (("dist", xd, Gd, Bd), ("coord", rc, Gc, Bc)):
    m = (x > 1.2) & (x < 2.5) & np.isfinite(G)
    i = np.argmax(np.where(m, G, -np.inf))
    print(f"{name:6s} F^G_TS - F_B = {G[i] - B:6.3f}  at r = {x[i]:.3f}")
# pointwise difference of F^G where both exist
G_c_on_r = np.interp(xd, rc[::-1], (Gc - Bc)[::-1], left=np.nan, right=np.nan)
diff = G_c_on_r - (Gd - Bd)
for lo, hi in ((0.85, 1.2), (1.2, 1.5), (1.5, 2.0), (2.0, 4.0), (4.0, 6.5)):
    m = (xd >= lo) & (xd < hi)
    print(f"F^G(coord) - F^G(dist), r in [{lo}, {hi}): mean {np.nanmean(diff[m]):+.3f}")
