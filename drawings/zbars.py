"""PhiK significance Z per variable (Table "phi_K correlation..." in PaperQDP.tex), cutoff Z > 2.81, coloured by type."""
import matplotlib.pyplot as plt

plt.rcParams.update({"mathtext.fontset": "cm", "axes.formatter.use_mathtext": True})
NAVY, GRID = "#1b2a5e", "#d5dbe8"
TYPE = {"Categorical": "#009680", "Ordinal": "#1f5fbf", "Numerical": "#c77800", None: "#a7afbf"}  # validated palette
CUT = 2.81

rows = [  # (variable, Z, type if selected)
    ("status_account", 10.965, "Ordinal"), ("credit_history", 6.912, "Categorical"),
    ("month_duration", 5.648, "Numerical"), ("status_savings", 5.283, "Ordinal"),
    ("credit_amount", 4.388, "Numerical"), ("collateral", 4.009, "Categorical"),
    ("purpose", 3.715, "Categorical"), ("housing", 3.601, "Categorical"),
    ("years_employment", 3.053, "Ordinal"), ("other_installment_plans", 2.891, "Categorical"),
    ("is_foreign_worker", 2.545, None), ("age", 2.177, None), ("status_and_sex", 1.953, None),
    ("secondary_obligor", 1.835, None), ("payment_to_income_ratio", 1.045, None),
    ("telephone", 0.689, None), ("n_credits", 0.043, None), ("job", -0.390, None),
    ("residence_since", -1.070, None), ("n_guarantors", float("-inf"), None),
]
XMIN, XMAX = -1.6, 11.6

fig, ax = plt.subplots(figsize=(7.2, 6.6))
for i, (name, z, t) in enumerate(rows):
    ax.barh(i, max(z, XMIN) , height=0.72, color=TYPE[t], zorder=3)
    if z == float("-inf"):
        ax.text(0.12, i, r"$-\infty$", va="center", ha="left", fontsize=13, color=NAVY)
ax.set_yticks(range(len(rows)), [r"$\mathtt{%s}$" % n.replace("_", r"\_") for n, _, _ in rows], fontsize=12.5, color=NAVY)
ax.set_xlim(XMIN, XMAX)
ax.axvline(0, color=NAVY, lw=1, zorder=4)
ax.axvline(CUT, color=NAVY, lw=1.6, ls=(0, (5, 3)), zorder=5)
ax.set_ylim(len(rows) - 0.4, -1.5)
ax.text(CUT + 0.15, -0.95, r"$\mathrm{Bonferroni\ cutoff}\ Z = 2.81$", fontsize=13, color=NAVY, va="center")
ax.set_xlabel(r"$\mathrm{Significance}\ Z\ \mathrm{(standard\ deviations)}$", fontsize=13.5, color=NAVY)
ax.set_title(r"$\phi_K\ \mathrm{significance\ of\ each\ variable\ with\ the\ target}$", fontsize=15, color=NAVY, pad=10)
ax.set_xticks(range(0, 11, 2), [f"${v}$" for v in range(0, 11, 2)])
ax.tick_params(axis="x", colors=NAVY, labelsize=13)
ax.tick_params(axis="y", length=0)
ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(NAVY)
handles = [plt.Rectangle((0, 0), 1, 1, color=TYPE[t]) for t in ("Categorical", "Ordinal", "Numerical", None)]
ax.legend(handles, [r"$\mathrm{Categorical}$", r"$\mathrm{Ordinal}$", r"$\mathrm{Numerical}$", r"$\mathrm{Not\ selected}$"],
          loc="lower right", fontsize=12.5, frameon=False, labelcolor=NAVY)

fig.tight_layout()
for ext, kw in (("png", {"dpi": 600}), ("svg", {})):
    fig.savefig(f"drawings/zbars.{ext}", facecolor="white", bbox_inches="tight", pad_inches=0.15, **kw)
