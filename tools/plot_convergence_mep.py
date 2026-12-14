"""Redraw an estk convergence plot with the barrier and ΔF only, labelled as MEP values.

Usage:
    python plot_convergence_mep.py convergence-d0-cn-time/convergence.dat \
        [-o convergence_mep.pdf] [--style paper] [--units eV] [--no-spread]

The table is the one written by ``estk convergence time`` or ``estk convergence bandwidth``.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects

from estk.analysis.convergence import ConvergenceResult
from estk.plotting import SERIES, plot_style
from estk.plotting.convergence import _spread_labels
from estk.plotting.core import INK_MUTED, INK_SECONDARY, energy_scale

parser = argparse.ArgumentParser()
parser.add_argument("table", type=Path, help="convergence.dat")
parser.add_argument(
    "-o", "--output", default=None, help="file to save (default: next to the table)"
)
parser.add_argument("--style", default="paper", help="paper, slides or an .mplstyle file")
parser.add_argument("--units", default=None, help="energy units, e.g. eV, kJ/mol, kT")
parser.add_argument("--no-spread", action="store_true", help="leave out the band between runs")
parser.add_argument("--no-values", action="store_true", help="leave out the end values")
parser.add_argument("--xlabel", default=None, help="x axis label (default: the table's)")
args = parser.parse_args()

result = ConvergenceResult.load(args.table)
factor, unit = energy_scale(result.units, args.units, result.metadata.get("kbt"))
x = result.column("value")
series = [  # (column, label, colour): the reverse barrier is left out
    ("barrier", r"$\Delta F^\ddagger_{\rm MEP}$", SERIES[0]),
    ("reaction_energy", r"$\Delta F_{\rm MEP}$", SERIES[2]),
]

with plot_style(args.style):
    fig, ax = plt.subplots(layout="constrained")
    barrier = result.column("barrier") * factor
    spread = result.column("spread") * factor
    if not args.no_spread and np.isfinite(spread).any():
        ax.fill_between(x, barrier - spread, barrier + spread, color=SERIES[0], alpha=0.15,
                        lw=0, label="spread between runs")  # fmt: skip
    ends = []
    for name, label, color in series:
        y = result.column(name) * factor
        ax.plot(x, y, color=color, marker="o", ms=2.0, label=label)
        ends.append(float(y[-1]))
    if not args.no_values:
        for value, at in zip(ends, _spread_labels(ends, ax), strict=True):
            text = ax.annotate(
                f"{value:.3g}", (x[-1], at), xytext=(5, 0), textcoords="offset points",
                va="center", fontsize="x-small", color=INK_SECONDARY, annotation_clip=False,
            )  # fmt: skip
            text.set_path_effects([patheffects.withStroke(linewidth=1.2, foreground="white")])
        left, right = ax.get_xlim()  # room for the end values
        ax.set_xlim(left, right + 0.12 * (right - left))
    ax.axhline(0.0, color=INK_MUTED, lw=0.4, zorder=0)
    ax.set_xlabel(args.xlabel or result.label)
    ax.set_ylabel(f"energy ({unit})")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncols=len(labels),
              borderaxespad=0.0, columnspacing=1.0, handlelength=1.2)  # fmt: skip
    output = Path(args.output) if args.output else args.table.with_name("convergence_mep.png")
    fig.savefig(output, dpi=300)
    print(f"saved {output}")
