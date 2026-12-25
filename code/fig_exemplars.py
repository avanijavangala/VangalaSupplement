"""
Reviewer item 4.4: show representative stars classified as symmetric or rejected,
matched to the candidates in period, brightness and signal strength, plotted
identically.

DATASET: TESS branch. The two objects of Table 7, each beside matched comparison
stars drawn from the same measured sample and processed through the identical
chain with identical plotting.
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/claude/rev/code")
os.environ.setdefault("VALIDATED_ROOT", "/home/claude/rev/vp")
import dusttail_rescue as R  # noqa: E402

WS = "/mnt/user-data/uploads/restart_scratch_exoplanet_anomaly_pipeline/workspace"
CACHES = ["/home/claude/rev/vp/cache", "/home/claude/rev/code/cache_all",
          "/home/claude/rev/code/cache"]
TWO = [441718844, 389915411]


def cached_tics():
    out = set()
    for c in CACHES:
        if not os.path.isdir(c):
            continue
        for f in os.listdir(c):
            if f.startswith("T") and f.endswith(".npz"):
                try:
                    out.add(int(f[1:-4]))
                except ValueError:
                    pass
    return out


r = pd.read_csv(f"{WS}/output/tess_measure/tables/rescued_statistics.csv", low_memory=False)
for c in ["delta_bic", "tail_ratio", "depth_var_sigma", "secondary_sigma",
          "odd_even_sigma", "alias_2p_sigma", "oot_excess_ratio", "period_days",
          "depth_ppm", "mean_depth_snr"]:
    r[c] = pd.to_numeric(r[c], errors="coerce")
r["TIC_ID"] = pd.to_numeric(r.TIC_ID, errors="coerce")
valid = r["shape_claim_valid"].astype(str).str.lower().isin(["true", "1", "1.0"])
eb = ((r.secondary_sigma.fillna(0) > 5) | (r.odd_even_sigma.fillna(0) > 4)
      | (r.alias_2p_sigma.fillna(0) > 4) | (r.oot_excess_ratio.fillna(0) > 3))
cA = valid & (r.delta_bic.fillna(0) < -10) & (r.tail_ratio.fillna(0) > 2.0) \
     & (r.depth_var_sigma.fillna(0) > 3.0)
r["chanA"] = cA & ~eb & (r.status == "ok")

avail = cached_tics()
print(f"cached light curves available: {len(avail)}")

pool = r[r.TIC_ID.isin(avail) & (~r.chanA) & (r.status == "ok")].copy()
print(f"non-Channel-A cached targets available as comparisons: {len(pool)}")


USED = set()

def match_for(tic, n=2):
    q = r[r.TIC_ID == tic].iloc[0]
    p = pool[~pool.TIC_ID.isin(USED)].copy()
    # match in depth, period and signal strength, all on a log scale so that a
    # factor-of-two mismatch costs the same in each
    p = p[p.mean_depth_snr > 0]
    p["dD"] = np.abs(np.log10(p.depth_ppm / q.depth_ppm))
    p["dP"] = np.abs(np.log10(p.period_days / q.period_days))
    p["dS"] = np.abs(np.log10(p.mean_depth_snr / q.mean_depth_snr))
    p["score"] = 2.0 * p["dD"] + p["dP"] + p["dS"]
    p = p[p.TIC_ID != tic].sort_values("score")
    sel = p.head(n)
    USED.update(int(x) for x in sel.TIC_ID)
    return sel


def folded(tic):
    rec = R.load_cached_target(tic)
    P, E = R.period_epoch_for(tic, rec["summary"])
    t = np.asarray(rec["time"], float)
    f = np.asarray(rec["raw_flux"], float)
    e = rec.get("flux_err_time")
    ok = np.isfinite(t) & np.isfinite(f)
    t, f = t[ok], f[ok]
    e = np.asarray(e, float)[ok] if e is not None else None
    o = np.argsort(t)
    t, f = t[o], f[o]
    e = e[o] if e is not None else None
    E = R.refine_epoch(t, f, P, E)
    ph = R.fold_phase(t, P, E)
    detr, _ = R.pchip_detrend_masked(t, f, np.abs(ph) <= 0.10, window_days=0.5)
    c, m, u, nb = R.bin_folded(ph, detr)
    k = np.isfinite(m) & (nb > 0)
    return c[k], m[k], u[k], float(P)


panels = []
for i, tic in enumerate(TWO):
    panels.append((tic, "selected on Channel A"))
    for _, mrow in match_for(tic, 2).iterrows():
        panels.append((int(mrow.TIC_ID), "not selected"))
panels_row0 = {t for t, _ in panels[:3]}

fig, axes = plt.subplots(2, 3, figsize=(12.6, 6.6), sharex=True)
ROW_YLIM = {}
for i, tic in enumerate(TWO):
    dq = float(r[r.TIC_ID == tic].iloc[0].depth_ppm)
    ROW_YLIM[i] = (-2.2 * dq, 1.4 * dq)
axes = axes.ravel()
for ax, (tic, lab) in zip(axes, panels):
    try:
        c, m, u, P = folded(tic)
    except Exception as exc:
        ax.text(0.5, 0.5, f"TIC {tic}\n{exc}", transform=ax.transAxes,
                ha="center", va="center", fontsize=8)
        continue
    q = r[r.TIC_ID == tic].iloc[0]
    ppm = (m - np.nanmedian(m[np.abs(c) > 0.3])) * 1e6
    ax.errorbar(c, ppm, yerr=u * 1e6, fmt="o", ms=2.0, lw=0,
                elinewidth=0.5, color="#1f3b63", ecolor="#bbbbbb", alpha=0.9)
    ax.axhline(0, color="#999999", lw=0.8)
    ax.axvline(0, color="#cccccc", lw=0.8, ls=":")
    sel = lab == "selected on Channel A"
    ax.set_title(f"TIC {tic}   {lab}", fontsize=9,
                 color="#A01010" if sel else "#333333",
                 fontweight="bold" if sel else "normal")
    ax.text(0.02, 0.04,
            f"P = {q.period_days:.4f} d\nS/N = {q.mean_depth_snr:.1f}\n"
            f"ratio = {q.tail_ratio:.2f}\nΔBIC = {q.delta_bic:.0f}",
            transform=ax.transAxes, fontsize=7.5, va="bottom")
    ax.set_xlim(-0.35, 0.35)
    ax.set_ylim(*ROW_YLIM[0 if tic in panels_row0 else 1])
    ax.grid(alpha=0.15, lw=0.5)

for ax in axes[3:]:
    ax.set_xlabel("orbital phase")
for ax in (axes[0], axes[3]):
    ax.set_ylabel("relative flux (ppm)")

fig.suptitle("Selected objects beside matched comparison stars, processed and "
             "plotted identically", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.95])
os.makedirs("/home/claude/rev/figures", exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(f"/home/claude/rev/figures/Figure5_exemplars.{ext}", dpi=190,
                bbox_inches="tight")
print("wrote Figure5_exemplars.png / .pdf")
print(pd.DataFrame(panels, columns=["TIC", "class"]).to_string(index=False))
