"""Slides: superposition |+> vs maximally mixed I/2, seen from the Z, X and Y measurement axes."""
import numpy as np
import matplotlib.pyplot as plt
from bloch import NAVY, RHO, SIG, proj, arrow, sphere

# measurement axis -> (outcome kets top/bottom, in-plane horizontal axis used to draw the view)
VIEWS = {"Z": (r"$|0\rangle$", r"$|1\rangle$", 0), "X": (r"$|{+}\rangle$", r"$|{-}\rangle$", 1),
         "Y": (r"$|{+}i\rangle$", r"$|{-}i\rangle$", 0)}
AXIS = {"X": 0, "Y": 1, "Z": 2}
P = {1.0: "$P=1$", 0.5: r"$P=\frac{1}{2}$", 0.0: "$P=0$"}
STATES = [(np.array([1.0, 0, 0]), RHO, r"$\mathrm{Superposition}$" "\n" r"$|{+}\rangle=\frac{|0\rangle+|1\rangle}{\sqrt{2}}$"),
          (np.zeros(3), SIG, r"$\mathrm{Maximally\ mixed}$" "\n" r"$\rho=\frac{I}{2}$")]


def view(ax, r, axis, color):
    """Sphere seen with the measurement axis vertical: point, its projection and P(+n) = (1 + r.n)/2."""
    top, bot, h = VIEWS[axis]
    v, hz = r[AXIS[axis]], r[h]
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color=NAVY, lw=2))
    ax.plot([-1, 1], [0, 0], color=NAVY, lw=0.8, alpha=0.3)
    ax.text(1.17, 0, "$" + "xyz"[h] + "$", fontsize=15, color=NAVY, alpha=0.5, ha="left", va="center")
    ax.plot([0, 0], [-1, 1], color=NAVY, lw=1.6)
    ax.plot([0, 0], [-1, 1], "o", color=NAVY, ms=5)
    ax.text(-0.12, 1.16, top, fontsize=19, color=NAVY, ha="right", va="bottom")
    ax.text(-0.12, -1.16, bot, fontsize=19, color=NAVY, ha="right", va="top")
    p = (1 + v) / 2
    ax.text(0.14, 1.16, P[p], fontsize=19, color=color, ha="left", va="bottom")
    ax.text(0.14, -1.16, P[1 - p], fontsize=19, color=color, ha="left", va="top")
    if np.any(r):
        ax.annotate("", (hz, v), (0, 0), arrowprops=dict(arrowstyle="-|>", color=color, lw=2.6, mutation_scale=22,
                                                       shrinkA=0, shrinkB=0))
        if hz:
            ax.plot([hz, 0], [v, v], color=color, lw=1.6, ls=(0, (4, 3)))
    ax.plot(hz, v, "o", color=color, ms=12, zorder=5)
    ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.55, 1.55)
    ax.set_aspect("equal"); ax.axis("off")


if __name__ == "__main__":
    plt.rcParams["mathtext.fontset"] = "cm"
    fig, axes = plt.subplots(2, 4, figsize=(14, 7), gridspec_kw=dict(wspace=0.05, hspace=0.12))
    for row, (r, color, title) in zip(axes, STATES):
        sphere(row[0])
        if np.any(r):
            arrow(row[0], [0, 0, 0], r, color)
        x, y, _ = proj(r)
        row[0].plot(x, y, "o", color=color, ms=12, zorder=5)
        row[0].text(-1.75, 0, title, fontsize=20, color=color, ha="right", va="center", linespacing=1.8)
        for ax, axis in zip(row[1:], "ZXY"):
            view(ax, r, axis, color)
    for ax, axis in zip(axes[0, 1:], "ZXY"):
        ax.set_title(rf"$\mathrm{{Measure\ in}}\ {axis}$", fontsize=21, color=NAVY, pad=18)
    fig.text(0.6, 0.0, r"$P(\pm\hat{n})=\frac{1\pm\vec{r}\cdot\hat{n}}{2}$", fontsize=26, color=NAVY, ha="center")
    out = "drawings/measure_views"
    fig.savefig(out + ".png", dpi=300, transparent=True, bbox_inches="tight")
    fig.savefig(out + ".svg", transparent=True, bbox_inches="tight")
