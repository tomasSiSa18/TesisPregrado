"""Bloch sphere for the poster: a pure state rho, a mixed state sigma, and tau = 1/2 ||u - v||."""
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["mathtext.fontset"] = "cm"

NAVY, RHO, SIG, TAU = "#1b2a5e", "#1f5fbf", "#0f8a7e", "#e0661b"
AZ, EL = np.radians(37), np.radians(22)  # camera azimuth / elevation


def proj(p):
    """Orthographic projection -> (screen x, screen y, depth toward viewer)."""
    x, y, z = np.asarray(p, float)
    a = x * np.cos(AZ) + y * np.sin(AZ)
    return -x * np.sin(AZ) + y * np.cos(AZ), -a * np.sin(EL) + z * np.cos(EL), a * np.cos(EL) + z * np.sin(EL)


def curve(ax, pts, ls=None, **kw):
    """Draw a 3D curve: front half solid, back half dashed."""
    X, Y, D = proj(pts.T)
    for front in (True, False):
        m = D >= 0 if front else D < 0
        Xm, Ym = np.where(m, X, np.nan), np.where(m, Y, np.nan)
        ax.plot(Xm, Ym, ls=ls or ("-" if front else (0, (4, 3))), **kw)


def arrow(ax, a, b, color, lw=2.6):
    (x0, y0, _), (x1, y1, _) = proj(a), proj(b)
    ax.annotate("", (x1, y1), (x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=22, shrinkA=0, shrinkB=0))


def label(ax, p, s, **kw):
    x, y, _ = proj(p)
    ax.text(x, y, s, ha="center", va="center", **kw)


def bloch(theta, phi, r=1.0):
    return r * np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])


def sphere(ax):
    """Outline, equator, x-z meridian, axes and |0>, |1> poles."""
    t = np.linspace(0, 2 * np.pi, 400)
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color=NAVY, lw=2))
    curve(ax, np.c_[np.cos(t), np.sin(t), 0 * t], color=NAVY, lw=1.2, alpha=0.6)
    curve(ax, np.c_[np.cos(t), 0 * t, np.sin(t)], color=NAVY, lw=0.8, alpha=0.3)
    for v, name, off in (([1.35, 0, 0], "$x$", 1.12), ([0, 1.3, 0], "$y$", 1.1), ([0, 0, 1.3], "$z$", 1.1)):
        arrow(ax, [0, 0, 0], v, NAVY, lw=1.2)
        label(ax, np.array(v) * off, name, fontsize=17, color=NAVY)
    x0, y0, _ = proj([0, 0, 1]); ax.text(x0 - 0.12, y0 + 0.08, r"$|0\rangle$", fontsize=18, color=NAVY, ha="right")
    x1, y1, _ = proj([0, 0, -1]); ax.text(x1, y1 - 0.13, r"$|1\rangle$", fontsize=18, color=NAVY, ha="center", va="top")
    ax.plot([x0, x1], [y0, y1], "o", color=NAVY, ms=4)
    ax.set_xlim(-1.45, 1.45); ax.set_ylim(-1.45, 1.45)
    ax.set_aspect("equal"); ax.axis("off")


if __name__ == "__main__":
    fig, ax = plt.subplots(figsize=(6, 6))
    sphere(ax)

    # pure state rho (surface) with theta / phi
    th, ph = np.radians(50), np.radians(100)
    u = bloch(th, ph)
    foot = np.array([u[0], u[1], 0])
    curve(ax, np.linspace([0, 0, 0], foot, 2), ls=":", color=RHO, lw=1.2, alpha=0.8)
    curve(ax, np.linspace(foot, u, 2), ls=":", color=RHO, lw=1.2, alpha=0.8)
    s = np.linspace(0, 1, 50)
    curve(ax, np.array([bloch(th * k, ph, 0.32) for k in s]), color=RHO, lw=1.4)
    curve(ax, np.array([bloch(np.pi / 2, ph * k, 0.4) for k in s]), color=RHO, lw=1.4)
    label(ax, bloch(th / 2, ph, 0.44), r"$\theta$", fontsize=17, color=RHO)
    label(ax, bloch(np.pi / 2, ph / 2, 0.55), r"$\phi$", fontsize=17, color=RHO)
    arrow(ax, [0, 0, 0], u, RHO)
    xu, yu, _ = proj(u); ax.text(xu + 0.06, yu + 0.07, r"$\rho\ (\mathrm{pure})$", fontsize=19, color=RHO, ha="left")

    # mixed state sigma (inside)
    v = bloch(np.radians(140), np.radians(7), 0.7)
    arrow(ax, [0, 0, 0], v, SIG)
    xv, yv, _ = proj(v); ax.text(xv - 0.06, yv - 0.06, r"$\sigma\ (\mathrm{mixed})$", fontsize=19, color=SIG, ha="right", va="top")

    # trace distance
    ax.plot([xu, xv], [yu, yv], color=TAU, lw=2.6, ls=(0, (5, 3)))
    mx, my = (xu + xv) / 2, (yu + yv) / 2
    ax.text(0.03, -0.40, r"$\tau(\rho,\sigma)$" "\n" r"$=\frac{1}{2}\Vert\vec{u}-\vec{v}\Vert$", fontsize=18, color=TAU, ha="left", va="top", linespacing=1.5)
    ax.text(0.6 * xu - 0.1, 0.6 * yu + 0.1, r"$\vec{u}$", fontsize=19, color=RHO, ha="center")
    ax.text(0.55 * xv - 0.12, 0.55 * yv, r"$\vec{v}$", fontsize=19, color=SIG, ha="center")

    out = "drawings/bloch_sphere"
    fig.savefig(out + ".png", dpi=600, transparent=True, bbox_inches="tight")
    fig.savefig(out + ".svg", transparent=True, bbox_inches="tight")
