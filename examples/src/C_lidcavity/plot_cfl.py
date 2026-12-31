#!/usr/bin/env python3
# /******************************************************************************
# * Copyright (c) 2024 Lawrence Livermore National Security, LLC and other
# * HYPRE Project Developers. See the top-level COPYRIGHT file for details.
# *
# * SPDX-License-Identifier: MIT
# ******************************************************************************/
"""Plot the lid-driven cavity CFL study produced by ``reproduce.sh --cfl-study``.

Reads a CSV with columns ``label,cfl,iters,time`` (one row per
preconditioner/CFL point) and writes two figures: average linear iterations per
solve versus CFL, and average solver time per solve versus CFL. Non-converged
points (empty iters/time) are dropped so a stalling solver simply ends early.
"""

import argparse
import csv
from collections import OrderedDict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _read(csv_path):
    series = OrderedDict()  # label -> (cfls, iters, times)
    with open(csv_path, newline="") as fh:
        for row in csv.DictReader(fh):
            label = row["label"]
            try:
                cfl = float(row["cfl"])
                iters = float(row["iters"])
                time = float(row["time"])
            except (ValueError, KeyError):
                continue  # skip non-numeric / failed points
            series.setdefault(label, ([], [], []))
            series[label][0].append(cfl)
            series[label][1].append(iters)
            series[label][2].append(time)
    return series


def _plot(series, idx, ylabel, title, outfile):
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    for label, (cfls, *cols) in series.items():
        pts = sorted(zip(cfls, cols[idx]))
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, marker="o", markersize=5, linewidth=1.8, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("CFL number")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, which="both", ls=":", alpha=0.5)
    ax.legend(fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(outfile, dpi=150)
    plt.close(fig)
    print(f"wrote {outfile}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv", help="CSV with columns label,cfl,iters,time")
    ap.add_argument("--prefix", default="lidcavity_cfl",
                    help="output filename prefix (default: lidcavity_cfl)")
    ap.add_argument("--re", default="", help="Reynolds number, for the plot titles")
    args = ap.parse_args()

    series = _read(args.csv)
    if not series:
        raise SystemExit(f"No usable data in {args.csv}")

    suffix = f" (Re = {args.re})" if args.re else ""
    _plot(series, 0, "Avg FGMRES iterations / solve",
          f"Linear iterations vs CFL{suffix}", f"{args.prefix}_iters.png")
    _plot(series, 1, "Avg solver time / solve [s]",
          f"Solver time vs CFL{suffix}", f"{args.prefix}_time.png")


if __name__ == "__main__":
    main()
