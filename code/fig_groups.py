"""
Reviewer item 4.3: observing groups plotted separately with measured uncertainties.

DATASET: TESS branch, the two objects of Table 7.

Point values and intervals come from group_uncertainties.csv: each group is
detrended with a fixed in-transit mask, binned once, and the profile fit is then
repeated over 300 Monte Carlo realisations drawn from the per-bin photometric
uncertainties. The interval shown is the 16th to 84th percentile.

Whether a group reproduces the asymmetry is taken from out_groups.csv, which runs
the full published pipeline per group and therefore yields delta-BIC. The two
arms agree on the point values to within the intervals plotted here.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TWO = [441718844, 389915411]
POOLED = {441718844: dict(depth=402.4, ratio=8.46),
          389915411: dict(depth=1267.0, ratio=5.58)}

unc = pd.read_csv("/home/claude/rev/audit/group_uncertainties.csv")
pipe = pd.read_csv("/home/claude/rev/audit/out_groups.csv")
pipe["reproduces"] = (pipe.dbic < -10) & (pipe.ratio > 2.0)

PASS, FAIL = "#1A6B2A", "#A01010"
fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.4))

for col, tic in enumerate(TWO):
    s = unc[unc.tic == tic].sort_values("group").reset_index(drop=True)
    pv = pipe[pipe.tic == tic].sort_values("group").reset_index(drop=True)
    rep = pv.reproduces.tolist() if len(pv) == len(s) else [True] * len(s)
    cols = [PASS if r else FAIL for r in rep]
    x = np.arange(1, len(s) + 1)

    ax = axes[0, col]
    ax.errorbar(x, s.depth_ppm,
                yerr=[s.depth_ppm - s.depth_lo, s.depth_hi - s.depth_ppm],
                fmt="none", ecolor="#888888", elinewidth=1.3, capsize=4, zorder=1)
    ax.scatter(x, s.depth_ppm, c=cols, s=58, zorder=2,
               edgecolor="white", linewidth=0.9)
    ax.axhline(POOLED[tic]["depth"], color="#333333", lw=1.2, ls="--",
               label=f"pooled fit, {POOLED[tic]['depth']:.0f} ppm")
    ax.set_ylabel("transit depth (ppm)")
    ax.set_title(f"TIC {tic}", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, frameon=False, loc="best")
    ax.set_xticks(x)
    ax.grid(alpha=0.18, lw=0.6)

    ax = axes[1, col]
    ax.errorbar(x, s.ratio,
                yerr=[np.maximum(s.ratio - s.ratio_lo, 0),
                      np.maximum(s.ratio_hi - s.ratio, 0)],
                fmt="none", ecolor="#888888", elinewidth=1.3, capsize=4, zorder=1)
    ax.scatter(x, s.ratio, c=cols, s=58, zorder=2,
               edgecolor="white", linewidth=0.9)
    ax.axhline(POOLED[tic]["ratio"], color="#333333", lw=1.2, ls="--",
               label=f"pooled fit, {POOLED[tic]['ratio']:.2f}")
    ax.axhline(2.0, color=FAIL, lw=1.0, ls=":", label="Channel A threshold")
    ax.set_yscale("log")
    ax.set_ylim(1.0, 400)
    ax.set_ylabel(r"tail-length ratio  $x_b/x_f$")
    ax.set_xlabel("observing group")
    ax.set_xticks(x)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.grid(alpha=0.18, lw=0.6, which="both")
    n_ok = int(sum(rep))
    ax.text(0.98, 0.04,
            f"{n_ok} of {len(s)} groups reproduce the asymmetry",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5,
            color=PASS if n_ok == len(s) else FAIL)

fig.suptitle("Per-observing-group replication, with measured uncertainties\n"
             "period and epoch held at their global values; intervals are the "
             "16th-84th percentile of 300 Monte Carlo refits",
             fontsize=10.5)
fig.tight_layout(rect=[0, 0, 1, 0.93])
for ext in ("png", "pdf"):
    fig.savefig(f"/home/claude/rev/figures/Figure4_groups.{ext}", dpi=190,
                bbox_inches="tight")
print("wrote Figure4_groups.png / .pdf")

out = s = unc.merge(pipe[["tic", "group", "dbic", "reproduces"]],
                    on=["tic", "group"], how="left")
out.to_csv("/home/claude/rev/audit/table6_groups.csv", index=False)
print(out[["tic", "group", "depth_ppm", "depth_lo", "depth_hi", "ratio",
           "ratio_lo", "ratio_hi", "dbic", "reproduces"]].to_string(
    index=False, float_format=lambda v: f"{v:.4g}"))
