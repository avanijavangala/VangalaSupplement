#!/usr/bin/env python3
"""
plot_gallery.py

Plot the top anomaly candidates so you can look at them.

This is the step no algorithm replaces. Every one of the four known
disintegrating planets was recognised by a person looking at a folded light
curve and noticing the shape was wrong. Hon et al. (2025) say so directly about
BD+05 4868 Ab: the automated search found the signal, and visual vetting
identified the asymmetric morphology.

Each panel shows three views of one object:
    left    folded curve over the full baseline, with the fitted profile
    middle  first half vs second half, overplotted  (is the shape changing?)
    right   per-transit depth against time          (is the depth changing?)

    python3 plot_gallery.py --source outliers --top 24
    python3 plot_gallery.py --source shape --top 24
    python3 plot_gallery.py --ids 9048032 5881893 4136285
"""

from __future__ import annotations

import os
import sys
import argparse

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dusttail_rescue as R

UNSUP = os.environ.get("UNSUP_OUT", "unsupervised_output")
OUT = os.path.join(UNSUP, "gallery")
os.makedirs(OUT, exist_ok=True)


def load_ids(args):
    if args.ids:
        return [int(x) for x in args.ids]
    if args.source == "outliers":
        p = os.path.join(UNSUP, "outliers.csv")
        col = "outlier_score"
    else:
        p = os.path.join(UNSUP, "shape_evolution_ranked.csv")
        col = "shape_drift"
    if not os.path.exists(p):
        print(f"[FATAL] {p} not found. Run unsupervised_anomaly.py first.")
        return []
    d = pd.read_csv(p)
    if args.unknown_only and "in_koi_catalog" in d.columns:
        d = d[~d["in_koi_catalog"].fillna(False)]
    d = d.sort_values(col, ascending=False)
    return d["TIC_ID"].astype(int).tolist()[: args.top]


def panel(tic_id):
    """Return everything needed to draw one object, or None."""
    rec = R.load_cached_target(tic_id)
    if rec is None or rec["time"].size < 500:
        return None
    period, epoch = R.period_epoch_for(tic_id, rec["summary"])
    if not np.isfinite(period) or period <= 0:
        return None
    epoch = R.refine_epoch(rec["time"], rec["raw_flux"], period, epoch)
    res = R.iterative_detrend_and_fit(rec["time"], rec["raw_flux"],
                                      rec["flux_err_time"], period, epoch, n_iter=2)
    if res is None or res["fit"] is None:
        return None
    depths, sig = R.per_transit_depths(res["time"], res["detrended"],
                                       period, epoch, res["fit"])

    t = res["time"]
    tmid = 0.5 * (np.nanmin(t) + np.nanmax(t))
    halves = []
    for sel in (t < tmid, t >= tmid):
        if sel.sum() < 200:
            halves.append(None)
            continue
        ph = R.fold_phase(t[sel], period, epoch)
        c, m, u, n = R.bin_folded(ph, res["detrended"][sel], nbins=128)
        halves.append((c, m))
    return dict(tic=tic_id, period=period, res=res, depths=depths, halves=halves)


def draw(ax_row, d):
    tic, period, res = d["tic"], d["period"], d["res"]
    fit = res["fit"]

    a0, a1, a2 = ax_row
    c, m = res["centres"], res["binned"]
    good = np.isfinite(m)
    a0.plot(c[good], m[good], ".", ms=2, color="0.35")
    if fit.get("fit_ok") and np.isfinite(fit.get("centre", np.nan)):
        xs = np.linspace(-0.5, 0.5, 600)
        a0.plot(xs, R.model_asym(xs, 1.0, fit["depth_ppm"] / 1e6,
                                 fit["depth_ppm"] / 1e6, fit["centre"],
                                 fit["width_l"], fit["width_r"], fit["g"]),
                "r-", lw=1.0)
    a0.set_title(f"KIC {tic}  P={period:.4f} d  "
                 f"depth={fit.get('depth_ppm', float('nan')):.0f} ppm\n"
                 f"tail ratio={fit.get('tail_ratio', float('nan')):.2f}",
                 fontsize=7)
    a0.tick_params(labelsize=6)
    a0.set_xlabel("phase", fontsize=6)

    for h, col, lab in zip(d["halves"], ("tab:blue", "tab:orange"),
                           ("first half", "second half")):
        if h is None:
            continue
        cc, mm = h
        g = np.isfinite(mm)
        a1.plot(cc[g], mm[g], "-", lw=0.9, color=col, label=lab, alpha=0.85)
    a1.legend(fontsize=5.5)
    a1.set_title("shape: first vs second half", fontsize=7)
    a1.tick_params(labelsize=6)
    a1.set_xlabel("phase", fontsize=6)

    dp = d["depths"]
    if dp is not None and not dp.empty:
        a2.plot(dp["t_mid"], dp["depth_ppm"], ".", ms=2.5, color="0.25")
        a2.axhline(float(np.median(dp["depth_ppm"])), color="r", lw=0.8, ls="--")
        a2.set_title(f"per-transit depth  (n={len(dp)})", fontsize=7)
    else:
        a2.text(0.5, 0.5, "no per-transit depths", ha="center", fontsize=6)
    a2.tick_params(labelsize=6)
    a2.set_xlabel("time (BKJD)", fontsize=6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="outliers", choices=["outliers", "shape"])
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--top", type=int, default=24)
    ap.add_argument("--per-page", dest="per_page", type=int, default=6)
    ap.add_argument("--unknown-only", dest="unknown_only", action="store_true",
                    help="only objects absent from the KOI catalogue")
    args = ap.parse_args()

    ids = load_ids(args)
    if not ids:
        return 1
    print(f"[INFO] plotting {len(ids)} objects from '{args.source}'")

    page, drawn = [], 0
    for i, t in enumerate(ids, 1):
        d = panel(t)
        if d is None:
            print(f"       KIC {t}: skipped (no usable data)")
            continue
        page.append(d)
        if len(page) == args.per_page or i == len(ids):
            fig, axes = plt.subplots(len(page), 3,
                                     figsize=(12, 2.4 * len(page)), squeeze=False)
            for r, dd in enumerate(page):
                draw(axes[r], dd)
            fig.tight_layout()
            n = drawn // args.per_page + 1
            p = os.path.join(OUT, f"{args.source}_page{n:02d}.png")
            fig.savefig(p, dpi=115)
            plt.close(fig)
            print(f"[OK] {p}")
            drawn += len(page)
            page = []

    print(f"\n{drawn} objects plotted into {OUT}/")
    print("""
WHAT TO LOOK FOR
----------------
  A disintegrating planet   sharp ingress, long slow egress, depth visibly
                            varying transit to transit in the right panel.
  An eclipsing binary       V-shaped rather than U-shaped, often a second dip
                            elsewhere in phase, very deep.
  A systematic              the "transit" does not repeat, or the two halves
                            in the middle panel disagree wildly while the
                            right panel scatters with no structure.
  Something new             none of the above. Those are the ones to keep.

Trust the middle panel most. If a feature is real, both halves of a four-year
baseline should show it.
""")
    return 0


if __name__ == "__main__":
    sys.exit(main())
