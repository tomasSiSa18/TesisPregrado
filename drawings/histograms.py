"""Poster version of the collateral histograms: same data as Experiment/tests/DequantCollateral.py, panels side by side.
Run from the repo root: .venv/bin/python drawings/histograms.py"""
import math
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

sys.path.insert(0, ".")
_save, Figure.savefig = Figure.savefig, lambda *a, **k: None  # don't overwrite the paper's PNG while importing
import Experiment.tests.DequantCollateral as dq  # runs the experiment (seed 8) and exposes its results
Figure.savefig = _save

plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                     "axes.unicode_minus": False, "axes.formatter.use_mathtext": True})
NAVY, GREY, NOISE = "#1b2a5e", "#8f98ab", "#CC79A7"  # noise pink = Noise boxes in the pipelines

fig, axes = plt.subplots(1, 3, sharex=True, sharey=True, figsize=(13, 4.2))
for ax, (mech, FH) in zip(axes, dq.correctedByNoise.items()):
    s = dq.getStretchNoise(mech, dq.noises[mech])
    eps = math.log((1 + s) / (1 - s))
    ax.hist(FH, bins=1 / 2 + (dq.edgesF - 1 / 2) / s, density=True, color=NOISE, label=r"$\hat{F}$ (noisy, corrected)")
    ax.hist(dq.FB, bins=dq.edgesF, density=True, histtype="step", color=GREY, lw=2, label=r"$F_B$ (no noise)")
    ax.axvline(dq.probsNormal.mean(), color=NAVY, ls="--", lw=1.2, label=r"$E[F_B]$")
    ax.set_title(rf"{dq.names[mech]}" "\n" rf"$s = {s:.3f}$,  $\epsilon = {eps:.2f}$", fontsize=14, color=NAVY)
    ax.text(0.97, 0.95, rf"std $\times {FH.std() / dq.FB.std():.2f}$", transform=ax.transAxes,
            ha="right", va="top", fontsize=13, color=NAVY)
    ax.tick_params(colors=NAVY, labelsize=12)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(NAVY)
axes[0].set_xlim(dq.allValues.min(), dq.allValues.max())
axes[0].set_ylabel("Density of repetitions", fontsize=13, color=NAVY)
fig.supxlabel("Fraction of + outcomes per repetition", fontsize=13, color=NAVY)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=13, labelcolor=NAVY, bbox_to_anchor=(0.5, 1.07))
fig.tight_layout()
for ext, kw in (("png", {"dpi": 600}), ("svg", {})):
    fig.savefig(f"drawings/histograms.{ext}", facecolor="white", bbox_inches="tight", pad_inches=0.15, **kw)
