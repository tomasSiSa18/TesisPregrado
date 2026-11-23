"""Encoding figure for the poster: (a) categorical on the equator, (b) dense angle encoding."""
import numpy as np
import matplotlib.pyplot as plt
from bloch import NAVY, RHO, SIG, proj, curve, arrow, label, bloch, sphere

K = 4
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 6.6))
for ax in (a, b):
    sphere(ax)

# (a) categorical: |psi> = RZ(2 pi c / K) H|0>, K points equally spaced on the equator
pts = [bloch(np.pi / 2, 2 * np.pi * c / K) for c in range(K)]
for c, p in enumerate(pts):
    curve(a, np.linspace([0, 0, 0], p, 2), ls=":", color=SIG, lw=1.4)
    x, y, _ = proj(p)
    a.plot(x, y, "o", color=SIG, ms=11, zorder=5)
    dx, dy, ha, va = [(-0.06, 0.06, "right", "bottom"), (0, 0.08, "center", "bottom"),
                      (0.06, 0.06, "left", "bottom"), (-0.06, 0.04, "right", "bottom")][c]
    a.text(x + dx, y + dy, f"$c={c}$", fontsize=17, color=SIG, ha=ha, va=va, zorder=6)
s = np.linspace(0, 1, 50)
curve(a, np.array([bloch(np.pi / 2, 2 * np.pi / K * k, 0.35) for k in s]), color=SIG, lw=1.6)
label(a, bloch(np.pi / 2, np.pi / K, 0.64), r"$\frac{2\pi}{K}$", fontsize=19, color=SIG)
a.set_title(r"$\mathrm{Categorical:}\ \ R_Z\left(\frac{2\pi c}{K}\right)H|0\rangle$", fontsize=20, color=NAVY, pad=4)

# (b) dense angle: |psi> = RZ(phi) RY(theta)|0>, theta from ordinal label c, phi from numerical value in [0, pi]
half = np.linspace(0, np.pi, 200)
shades = plt.cm.Blues(np.linspace(0.45, 0.95, K))
for c in range(K):
    th = np.pi * (c + 0.5) / K
    curve(b, np.array([bloch(th, f) for f in half]), color=shades[c], lw=3)
    x, y, _ = proj(bloch(th, 0))
    b.text(x - 0.06, y, f"$c={c}$", fontsize=16, color=shades[c], ha="right", va="center")
th, ph = np.pi * 1.5 / K, np.radians(100)  # example: ordinal c = 1, numerical value -> phi = 100 deg
u = bloch(th, ph)
foot = np.array([u[0], u[1], 0])
curve(b, np.linspace([0, 0, 0], foot, 2), ls=":", color=RHO, lw=1.2, alpha=0.8)
curve(b, np.linspace(foot, u, 2), ls=":", color=RHO, lw=1.2, alpha=0.8)
curve(b, np.array([bloch(th * k, ph, 0.3) for k in s]), color=RHO, lw=1.6)
curve(b, np.array([bloch(np.pi / 2, ph * k, 0.38) for k in s]), color=RHO, lw=1.6)
label(b, bloch(th / 2, ph, 0.42), r"$\theta$", fontsize=18, color=RHO)
label(b, bloch(np.pi / 2, ph / 2, 0.53), r"$\phi$", fontsize=18, color=RHO)
arrow(b, [0, 0, 0], u, RHO)
b.text(-1.45, -1.42, r"$\theta:\ \mathrm{ordinal\ label}\ c$" "\n" r"$\phi:\ \mathrm{numerical\ value} \in [0,\pi]$",
       fontsize=16, color=NAVY, ha="left", va="bottom", linespacing=1.5)
b.set_title(r"$\mathrm{Dense\ angle:}\ \ R_Z(\phi)\,R_Y(\theta)|0\rangle$", fontsize=20, color=NAVY, pad=4)

fig.tight_layout()
out = "drawings/encoding_bloch"
fig.savefig(out + ".png", dpi=600, transparent=True, bbox_inches="tight")
fig.savefig(out + ".svg", transparent=True, bbox_inches="tight")
