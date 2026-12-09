"""Standard and geometric free energy on one axis, with the CV axis reversed.

Usage: python plot_geometric.py rw-coord [-o fes_coord.pdf] [--style paper] [--kt] [--align min]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from estk.plotting import SERIES, plot_style
from estk.plotting.core import energy_scale
from estk.surface import Surface

parser = argparse.ArgumentParser()
parser.add_argument("folder", type=Path, help="reweight folder, e.g. rw-coord")
parser.add_argument("-o", "--output", default=None, help="file to save (default: <folder>.png)")
parser.add_argument("--style", default="paper", help="paper, slides or an .mplstyle file")
parser.add_argument("--units", default=None, help="energy units, e.g. kT (default: the file's)")
parser.add_argument("--xlabel", default=None)
parser.add_argument("--no-reverse", action="store_true", help="keep the CV axis increasing")
args = parser.parse_args()

curves = {
    "F": Surface.load(args.folder / "combined.dat"),
    r"F$^G$": Surface.load(args.folder / "combined.geometric.dat"),
}

with plot_style(args.style):
    fig, ax = plt.subplots(layout="constrained")
    for (label, surface), color in zip(curves.items(), SERIES, strict=False):
        kbt = surface.metadata.get("kbt")
        factor, unit = energy_scale(surface.units, args.units, kbt)
        (x,) = surface.grid.axes()
        y = surface.values * factor
        y = y - np.nanmin(y)  # each from its own minimum: F^G's zero means nothing
        ax.plot(x, y, color=color, label=label)
        if surface.error is not None:
            e = surface.error * factor
            ax.fill_between(x, y - e, y + e, color=color, alpha=0.15, lw=0)
    ax.set_xlim(x[0], x[-1])
    if not args.no_reverse:
        ax.invert_xaxis()
    ax.set_xlabel(args.xlabel or surface.grid.names[0])
    ax.set_ylabel(f"F ({unit})" if unit else "F")
    ax.legend(frameon=False)
    out = args.output or f"{args.folder.name}.png"
    fig.savefig(out)
    print("wrote", out)
