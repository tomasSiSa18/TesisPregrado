"""Slides: the Bloch sphere before (outline) and after (pink) each noise channel, with its Bloch-vector map.
Parameters as in the paper (Table "Selection of parameters"): p = 0.5; eta = gamma = 0.5; lambda = 0.25.
With eta = 1/2 every channel keeps the centre and only shrinks: x, y by `a`, z by `b`."""
import numpy as np
import matplotlib.pyplot as plt
from bloch import NAVY, AZ, EL, curve, bloch, sphere, proj

NOISE = "#CC79A7"  # same pink as the noise steps in the pipeline diagrams
p, g, lam = 0.5, 0.5, 0.25
a_gad, a_pad, b = np.sqrt(1 - g), np.sqrt((1 - g) * (1 - lam)), 1 - g
CHANNELS = [  # (title, a = shrink of x and y, b = shrink of z, Bloch-vector map)
    (r"$\mathrm{Depolarizing}$" "\n" rf"$p={p}$", 1 - p, 1 - p,
     r"$\vec{r}\,'=(1-p)\,\vec{r}$" "\n" rf"$x,y,z:\ \times{1 - p:.2f}$"),
    (r"$\mathrm{Generalized\ amplitude\ damping}$" "\n" rf"$\eta=\gamma={g}$", a_gad, b,
     r"$x',y'=\sqrt{1-\gamma}\;x,y$" "\n" r"$z'=(1-\gamma)\,z$" "\n"
     rf"$x,y:\ \times{a_gad:.2f}\qquad z:\ \times{b:.2f}$"),
    (r"$\mathrm{Phase" "\u2010" r"amplitude\ damping}$" "\n" rf"$\eta=\gamma={g},\ \lambda={lam}$", a_pad, b,
     r"$x',y'=\sqrt{1-\gamma}\sqrt{1-\lambda}\;x,y$" "\n" r"$z'=(1-\gamma)\,z$" "\n"
     rf"$x,y:\ \times{a_pad:.2f}\qquad z:\ \times{b:.2f}$"),
]
P = np.array([[-np.sin(AZ), np.cos(AZ), 0],
              [-np.cos(AZ) * np.sin(EL), -np.sin(AZ) * np.sin(EL), np.cos(EL)]])  # screen projection used by proj()


def ellipsoid(ax, a, b):
    """Filled outline of the image of the unit sphere (an ellipsoid centred at 0), plus its equator and x-z meridian."""
    L = np.linalg.cholesky(P @ np.diag([a * a, a * a, b * b]) @ P.T)
    t = np.linspace(0, 2 * np.pi, 400)
    X, Y = L @ np.vstack([np.cos(t), np.sin(t)])
    ax.fill(X, Y, color=NOISE, alpha=0.35, lw=0, zorder=1)
    ax.plot(X, Y, color=NOISE, lw=2.2, zorder=2)
    curve(ax, np.c_[a * np.cos(t), a * np.sin(t), 0 * t], color=NOISE, lw=1.4)
    curve(ax, np.c_[a * np.cos(t), 0 * t, b * np.sin(t)], color=NOISE, lw=0.9, alpha=0.7)


def move(ax, u, v):
    """Example state: hollow marker before, filled pink marker after, arrow between."""
    (x0, y0, _), (x1, y1, _) = proj(u), proj(v)
    ax.plot(x0, y0, "o", ms=11, mfc="none", mec=NAVY, mew=2, zorder=6)
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.8, mutation_scale=18,
                                                      shrinkA=7, shrinkB=6), zorder=6)
    ax.plot(x1, y1, "o", ms=11, color=NOISE, mec=NAVY, mew=1, zorder=7)


if __name__ == "__main__":
    plt.rcParams["mathtext.fontset"] = "cm"
    fig, axes = plt.subplots(1, 3, figsize=(16, 7.4), gridspec_kw=dict(wspace=0.22))
    u = bloch(np.radians(50), np.radians(100))  # same example state as the poster's Bloch sphere
    for ax, (title, a, b, eq) in zip(axes, CHANNELS):
        sphere(ax)
        ellipsoid(ax, a, b)
        move(ax, u, u * np.array([a, a, b]))
        ax.set_title(title, fontsize=19, color=NAVY, pad=10, linespacing=1.6)
        ax.text(0, -1.62, eq, fontsize=18, color=NAVY, ha="center", va="top", linespacing=1.9)
    out = "drawings/noise_spheres"
    fig.savefig(out + ".png", dpi=300, transparent=True, bbox_inches="tight")
    fig.savefig(out + ".svg", transparent=True, bbox_inches="tight")
