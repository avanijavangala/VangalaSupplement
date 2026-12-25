#!/usr/bin/env python3
"""
================================================================================
plot_lightcurves.py
Light curves for the candidates, Kepler or TESS
================================================================================

Handles both projects, because they need different plots:

  TIC targets (disintegrating planets) are PERIODIC. The individual transits
  are invisible - 342 ppm against 3010 ppm per-point scatter - so the only
  useful view is the phase fold, which averages hundreds of transits together.

  KIC targets (exocomets) are APERIODIC. Folding would destroy the signal, so
  the useful view is a zoom on the single event in plain time order. These
  events ARE visible in one cadence, at 11-31 sigma.

For each target it writes a three-panel figure: the full light curve, the
relevant view (fold or zoom), and a close-up. It also writes the light curve
to CSV so you can plot it yourself.

USAGE
    python3 plot_lightcurves.py                  # all four
    python3 plot_lightcurves.py --only KIC       # exocomet candidates
    python3 plot_lightcurves.py --only TIC       # disintegrating planets
    python3 plot_lightcurves.py --id 6294042     # one target

OUTPUT
    $XC_ROOT/output/plots/lc_<ID>.png
    $XC_ROOT/output/lc_<ID>.csv

Runtime is a few minutes: TESS targets have many sectors to stitch. Downloads
are cached under $XC_ROOT/lc_cache, so re-runs are quick.
================================================================================
"""

import argparse
import os
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

ROOT = os.environ.get("XC_ROOT", "xc_run")
OUT = os.path.join(ROOT, "output")
PLOTS = os.path.join(OUT, "plots")
LC_CACHE = os.path.join(ROOT, "lc_cache")

TARGETS = [
    # exocomets: aperiodic, zoom on the event
    dict(id="KIC 5607728",  mode="event", t0=630.4,  tau=0.25,
         label="rejected on pixel-level vetting", depth_ppm=825),
    dict(id="KIC 6294042",  mode="event", t0=877.1,  tau=0.25,
         label="exocomet candidate", depth_ppm=605),
    # disintegrating planets: periodic, phase fold
    dict(id="TIC 441718844", mode="fold", period=0.5758,
         label="disintegrating planet candidate", depth_ppm=342),
    dict(id="TIC 389915411", mode="fold", period=0.5465,
         label="disintegrating planet candidate", depth_ppm=1267),
]


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def fetch(target):
    """Download and stitch every available light curve for one target."""
    import lightkurve as lk
    os.makedirs(LC_CACHE, exist_ok=True)
    tid = target["id"]
    kw = dict(mission="Kepler", exptime=1800) if tid.startswith("KIC") \
        else dict(mission="TESS", author="SPOC")
    t_s = time.time()
    log(f"    searching MAST ...")
    sr = lk.search_lightcurve(tid, **kw)
    log(f"    {time.time()-t_s:.1f}s  {len(sr)} products")
    if len(sr) == 0:
        return None
    log(f"    downloading and stitching (this is the slow part) ...")
    lcc = sr.download_all(download_dir=LC_CACHE)
    if lcc is None or len(lcc) == 0:
        return None
    lc = lcc.stitch().remove_nans().remove_outliers(sigma_upper=5, sigma_lower=20)
    log(f"    {len(lc)} cadences, "
        f"{float(lc.time.value.min()):.1f}-{float(lc.time.value.max()):.1f}")
    return lc


def plot_event(lc, target, ax):
    """Aperiodic: plain time order, zoomed on the single event."""
    t = np.asarray(lc.time.value, float)
    f = np.asarray(lc.flux.value, float)
    f = f / np.nanmedian(f)
    t0, tau = target["t0"], target["tau"]

    for a, span, ttl in [(ax[1], 3.0, "3 days either side"),
                         (ax[2], 0.6, "the event")]:
        m = (t > t0 - span) & (t < t0 + span)
        a.plot(t[m], f[m], ".", ms=3, color="0.3")
        a.axvspan(t0 - 0.5 * tau, t0 + 2 * tau, color="tab:red", alpha=0.15)
        a.axvline(t0, color="tab:red", ls="--", lw=1)
        a.set_xlabel("BKJD")
        a.set_title(ttl, fontsize=9)
    ax[2].set_ylabel("normalised flux")


def plot_fold(lc, target, ax):
    """Periodic: phase fold, because single transits are invisible."""
    t = np.asarray(lc.time.value, float)
    f = np.asarray(lc.flux.value, float)
    f = f / np.nanmedian(f)
    P = target["period"]
    ph = ((t - t[0]) / P) % 1.0
    ph[ph > 0.5] -= 1.0

    ax[1].plot(ph, f, ".", ms=1, color="0.75", rasterized=True)
    nb = 200
    edges = np.linspace(-0.5, 0.5, nb + 1)
    idx = np.digitize(ph, edges) - 1
    bx = 0.5 * (edges[1:] + edges[:-1])
    by = np.array([np.nanmedian(f[idx == i]) if (idx == i).sum() > 3 else np.nan
                   for i in range(nb)])
    ax[1].plot(bx, by, "-", color="tab:red", lw=1.4)
    ax[1].set_xlabel("orbital phase")
    ax[1].set_title(f"folded at {P} d", fontsize=9)
    lo, hi = np.nanpercentile(by, [1, 99])
    pad = (hi - lo) * 4
    ax[1].set_ylim(lo - pad, hi + pad)

    m = np.abs(bx) < 0.12
    ax[2].plot(bx[m], by[m], "o-", ms=3, color="tab:red", lw=1)
    ax[2].axvline(0, color="0.5", ls="--", lw=0.8)
    ax[2].set_xlabel("orbital phase")
    ax[2].set_ylabel("binned flux")
    ax[2].set_title(f"transit, ~{target['depth_ppm']} ppm deep", fontsize=9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["KIC", "TIC"], default=None)
    ap.add_argument("--id", default=None)
    args = ap.parse_args()

    for d in (ROOT, OUT, PLOTS, LC_CACHE):
        os.makedirs(d, exist_ok=True)

    todo = TARGETS
    if args.only:
        todo = [x for x in todo if x["id"].startswith(args.only)]
    if args.id:
        todo = [x for x in todo if args.id in x["id"]]

    for n, target in enumerate(todo, 1):
        log(f"=== [{n}/{len(todo)}] {target['id']} - {target['label']} ===")
        try:
            lc = fetch(target)
        except Exception as e:
            log(f"    failed: {e}")
            continue
        if lc is None:
            log("    no light curve returned")
            continue

        t = np.asarray(lc.time.value, float)
        f = np.asarray(lc.flux.value, float)
        f = f / np.nanmedian(f)

        fig, ax = plt.subplots(3, 1, figsize=(10, 9))
        fig.suptitle(f"{target['id']}  -  {target['label']}", fontsize=12)
        ax[0].plot(t, f, ".", ms=1, color="0.5", rasterized=True)
        ax[0].set_title("full light curve", fontsize=9)
        ax[0].set_ylabel("normalised flux")
        ax[0].set_xlabel("time (BKJD or BTJD)")

        if target["mode"] == "event":
            plot_event(lc, target, ax)
        else:
            plot_fold(lc, target, ax)

        fig.tight_layout()
        stem = target["id"].replace(" ", "")
        p = os.path.join(PLOTS, f"lc_{stem}.png")
        fig.savefig(p, dpi=140)
        plt.close(fig)
        log(f"    wrote {p}")

        q = os.path.join(OUT, f"lc_{stem}.csv")
        pd.DataFrame({"time": t, "norm_flux": f}).to_csv(q, index=False)
        log(f"    wrote {q}  ({len(t)} rows)")

    log("done")


if __name__ == "__main__":
    main()
