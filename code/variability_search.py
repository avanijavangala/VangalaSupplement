#!/usr/bin/env python3
"""
================================================================================
variability_search.py
Find periodic signals whose SHAPE does not repeat
================================================================================

THE IDEA
    A disintegrating planet is not defined by asymmetry. It is defined by
    producing a transit that looks DIFFERENT EVERY ORBIT. Depths vary by
    factors of several, tails lengthen and shorten, activity switches on and
    off. Asymmetry is a consequence; non-repetition is the phenomenon.

    Every search in this project so far, and every standard transit pipeline,
    assumes the opposite. Box least squares finds signals by folding and
    averaging, which is optimal when every transit is identical and
    increasingly lossy as they differ. A Threshold Crossing Event exists
    BECAUSE a periodic constant-depth search succeeded. Starting from a TCE
    list therefore means searching a catalogue assembled by an algorithm whose
    core assumption the target phenomenon violates.

    This module inverts that. It searches for periods at which a signal exists
    AND the folded morphology fails to repeat.

THE STATISTIC
    For each trial period P:
      1. fold, and split the data into two halves by epoch
      2. bin each half independently
      3. measure D = RMS difference between the two folded profiles,
         normalised by the noise expected from the scatter within each bin

    An ordinary planet gives D near 1: the two halves agree within noise.
    An eclipsing binary gives D near 1.
    A pulsating star gives D near 1 at its own period.
    A disintegrating planet gives D much greater than 1, by construction.

    This requires no transit template, no assumption about which tail
    dominates, and no prior detection. It works on raw light curves.

WHAT IT WILL ALSO FIND
    Instrumental discontinuities, spot evolution on rotating stars, and any
    astrophysical variability that changes over the baseline. Those are handled
    by requiring a coherent period, by comparing against the same statistic at
    neighbouring periods, and ultimately by looking at the light curves.

USAGE
    python3 variability_search.py --cache dps_cache/cache --workers 8
    python3 variability_search.py --cache dps_cache/cache --validate

The --validate mode runs on the known objects, which must score highly.
================================================================================
"""

from __future__ import annotations

import os
import sys
import math
import time
import argparse
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

OUT = os.environ.get("VS_OUT", "variability_search_output")
os.makedirs(OUT, exist_ok=True)

# Period search range. All known disintegrating planets are ultra-short-period,
# but the range is deliberately wider so the search is not restricted to them.
PERIOD_MIN_D = 0.40
PERIOD_MAX_D = 3.0   # all four knowns are 0.38-1.27 d
N_PERIODS = 8000
N_BINS = 64
MIN_POINTS = 2000
MIN_TRANSITS_PER_HALF = 5

KNOWN = {12557548: "Kepler-1520 b", 8639908: "KOI-2700 b"}


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def load_lc(path):
    with np.load(path) as z:
        keys = set(z.files)
        t = np.asarray(z["time"], float)
        f = np.asarray(z["flux" if "flux" in keys else "raw_flux"], float)
    ok = np.isfinite(t) & np.isfinite(f)
    return t[ok], f[ok]


def detrend(t, f, window_d=0.75):
    """
    Running-median detrend on a window short enough to remove stellar
    variability but long enough to preserve a transit of a few hours.
    """
    if len(t) < 200:
        return None, None
    cad = float(np.median(np.diff(t)))
    if not np.isfinite(cad) or cad <= 0:
        return None, None
    w = max(int(window_d / cad), 21)
    if w % 2 == 0:
        w += 1
    tr = pd.Series(f).rolling(w, center=True, min_periods=w // 4).median().to_numpy()
    good = np.isfinite(tr) & (tr != 0)
    if good.sum() < 500:
        return None, None
    return t[good], f[good] / tr[good]


def fold_bin(phase, y, nbins=N_BINS):
    """Median-bin a folded series. Returns per-bin median, scatter and count."""
    idx = np.clip(((phase + 0.5) * nbins).astype(int), 0, nbins - 1)
    med = np.full(nbins, np.nan)
    sem = np.full(nbins, np.nan)
    cnt = np.zeros(nbins, int)
    order = np.argsort(idx)
    idx_s, y_s = idx[order], y[order]
    edges = np.searchsorted(idx_s, np.arange(nbins + 1))
    for i in range(nbins):
        seg = y_s[edges[i]:edges[i + 1]]
        cnt[i] = len(seg)
        if len(seg) < 3:
            continue
        m = float(np.median(seg))
        med[i] = m
        sem[i] = 1.4826 * float(np.median(np.abs(seg - m))) / math.sqrt(len(seg))
    return med, sem, cnt


def nonrepeat_statistic(t, y, period, min_epochs=12):
    """
    Chi-square of INDIVIDUAL transits against the mean folded profile.

    WHY NOT A TIME SPLIT: an earlier version compared the folded profile of the
    first half of the baseline against the second half. That fails completely.
    Each half contains hundreds of transits, so random transit-to-transit
    variation averages out within each half and the two halves agree. Measured
    on synthetic data, a constant-depth transit scored 1.39 and one with
    factor-of-four depth variation scored 1.38: no discrimination at all.

    The variation is per-transit, so the comparison must be per-transit. For
    each epoch, fit a single amplitude scale factor against the mean profile
    shape, then test whether those scale factors are consistent with a constant.

    D ~ 1   every transit matches the mean profile within noise
    D >> 1  transits differ from each other: the target signature
    """
    span = t[-1] - t[0]
    if span / period < min_epochs:
        return np.nan, np.nan, np.nan

    ph = ((t - t[0]) / period) % 1.0 - 0.5
    ep = np.floor((t - t[0]) / period).astype(int)

    med, sem, cnt = fold_bin(ph, y)
    ok = np.isfinite(med) & (cnt >= 3)
    if ok.sum() < N_BINS // 2:
        return np.nan, np.nan, np.nan

    base = float(np.nanmedian(med[ok]))
    prof = base - med                       # positive where the star dims
    depth = float(np.nanmax(prof[ok]))
    # WHY: at very short trial periods a long baseline folds into thousands of
    # sparse epochs. The per-epoch denominator collapses, scales = num/den
    # explodes, and D becomes enormous while the actual folded depth is zero.
    # Observed directly: D = 21.9 with depth_frac = 0.000 on quiet stars.
    # A detection must have a folded depth well above the binned noise.
    bin_noise = float(np.nanmedian(sem[ok])) if np.isfinite(sem[ok]).any() else np.nan
    if not np.isfinite(bin_noise) or bin_noise <= 0:
        return np.nan, np.nan, np.nan
    if depth < 2.0 * bin_noise:
        return np.nan, np.nan, np.nan
    amp = float(np.nanmax(med[ok]) - np.nanmin(med[ok]))
    if not np.isfinite(depth) or depth <= 0:
        return np.nan, np.nan, np.nan

    # unit-amplitude template from the mean folded profile
    templ_bins = np.where(ok, prof / depth, 0.0)
    templ_bins = np.nan_to_num(templ_bins, nan=0.0)
    bin_idx = np.clip(((ph + 0.5) * N_BINS).astype(int), 0, N_BINS - 1)
    templ = templ_bins[bin_idx]

    # in-transit points only, so out-of-transit noise does not dilute the fit
    in_tr = templ > 0.15
    if in_tr.sum() < 50:
        return np.nan, np.nan, np.nan

    noise = float(1.4826 * np.median(np.abs(np.diff(y))) / math.sqrt(2))
    if not np.isfinite(noise) or noise <= 0:
        return np.nan, np.nan, np.nan

    scales, errs = [], []
    for k in np.unique(ep[in_tr]):
        s = in_tr & (ep == k)
        if s.sum() < 5:
            continue
        x = templ[s]
        yy = base - y[s]
        den = float(np.sum(x * x))
        if den <= 0:
            continue
        scales.append(float(np.sum(x * yy) / den) / depth)
        errs.append(noise / math.sqrt(den) / depth)
    if len(scales) < min_epochs:
        return np.nan, np.nan, np.nan

    scales = np.asarray(scales, float)
    errs = np.asarray(errs, float)
    good = np.isfinite(scales) & np.isfinite(errs) & (errs > 0)
    scales, errs = scales[good], errs[good]
    if len(scales) < min_epochs:
        return np.nan, np.nan, np.nan

    w = 1.0 / errs ** 2
    mean_s = float(np.sum(w * scales) / np.sum(w))
    chi2 = float(np.sum(((scales - mean_s) / errs) ** 2))
    dof = len(scales) - 1
    D = math.sqrt(chi2 / dof) if dof > 0 else np.nan
    return D, amp, depth


def search_one(path, n_periods=N_PERIODS, bin_minutes=60.0):
    t, f = load_lc(path)
    if len(t) < MIN_POINTS:
        return None
    t, y = detrend(t, f)
    if t is None:
        return None
    # WHY bin first: nonrepeat_statistic reduces everything to 64 phase bins,
    # so sub-hour sampling contributes nothing and costs linearly. Binning to
    # one hour halves the point count for Kepler long cadence.
    if bin_minutes and len(t) > 5000:
        bw = bin_minutes / 60.0 / 24.0
        idx = np.floor((t - t[0]) / bw).astype(np.int64)
        uniq, inv = np.unique(idx, return_inverse=True)
        cnt = np.bincount(inv)
        ts = np.bincount(inv, weights=t) / cnt
        ys = np.bincount(inv, weights=y) / cnt
        keep = cnt >= 1
        t, y = ts[keep], ys[keep]
    span = t[-1] - t[0]
    if span < 20:
        return None

    # frequency grid, uniform in frequency as periodograms should be
    fmin, fmax = 1.0 / PERIOD_MAX_D, 1.0 / PERIOD_MIN_D
    freqs = np.linspace(fmin, fmax, n_periods)
    noise = float(1.4826 * np.median(np.abs(np.diff(y))) / math.sqrt(2))

    best = dict(D=0.0, period=np.nan, amp=np.nan, depth=np.nan)
    Ds = np.full(len(freqs), np.nan)
    for i, fr in enumerate(freqs):
        P = 1.0 / fr
        D, amp, depth = nonrepeat_statistic(t, y, P)
        Ds[i] = D
        # WHY the sqrt: `depth` is measured on the BINNED folded profile, but
        # `noise` is the point-to-point scatter of the unbinned series. With N
        # points in N_BINS bins the binned noise is smaller by sqrt(N/N_BINS).
        # Comparing binned depth against unbinned noise made this threshold
        # about 30x too strict and rejected every trial period, including the
        # true period of both known objects.
        n_per_bin = max(len(y) / N_BINS, 1.0)
        bin_noise = noise / math.sqrt(n_per_bin)
        if (np.isfinite(D) and D > best["D"] and np.isfinite(depth)
                and depth > 3 * bin_noise):
            best = dict(D=float(D), period=float(P), amp=float(amp),
                        depth=float(depth))

    # Record the pre-correction values. Validation shows the harmonic is 3-4x
    # MORE sensitive than the true period (z of 12.8 and 3.2, against 3.7 and
    # 0.9), because folding at N times the period sorts different transits into
    # different bins and so amplifies the non-repetition signature. Detect on
    # the harmonic, report the corrected period.
    fin0 = np.isfinite(Ds)
    m0 = float(np.median(Ds[fin0])) if fin0.sum() else np.nan
    s0 = float(1.4826 * np.median(np.abs(Ds[fin0] - m0))) if fin0.sum() else np.nan
    harm_D = float(best["D"])
    harm_P = float(best["period"]) if np.isfinite(best["period"]) else np.nan
    harm_z = float((harm_D - m0) / s0) if (np.isfinite(s0) and s0 > 0) else np.nan

    # HARMONIC CORRECTION. Validation on both known objects returned exactly
    # 8x the true period (5.228 vs 0.6536, and 7.280 vs 0.9100). At an integer
    # multiple of the true period each phase bin samples a DIFFERENT subset of
    # transits, so transit-to-transit depth variation shows up as bin-to-bin
    # disagreement and D is inflated. The true period is the shortest submultiple
    # that still shows a coherent transit, so test P/n and prefer the shortest
    # one whose folded depth is comparable.
    if np.isfinite(best["period"]) and best["depth"] > 0:
        P0 = best["period"]
        for n in (8, 7, 6, 5, 4, 3, 2):
            Pc = P0 / n
            if Pc < PERIOD_MIN_D:
                continue
            Dc, ampc, depthc = nonrepeat_statistic(t, y, Pc)
            if not np.isfinite(depthc):
                continue
            # accept the submultiple if it recovers most of the folded depth
            if np.isfinite(depthc) and depthc > 0.4 * best["depth"]:
                best = dict(D=float(Dc) if np.isfinite(Dc) else best["D"],
                            period=float(Pc), amp=float(ampc),
                            depth=float(depthc))
                break

    fin = np.isfinite(Ds)
    if fin.sum() < 100:
        return None
    med_D = float(np.median(Ds[fin]))
    mad_D = float(1.4826 * np.median(np.abs(Ds[fin] - med_D)))
    # significance of the best period against the periodogram's own background
    z = (best["D"] - med_D) / mad_D if mad_D > 0 else np.nan

    return dict(path=os.path.basename(path),
                best_D=best["D"], best_period=best["period"],
                harmonic_D=harm_D, harmonic_period=harm_P, harmonic_z=harm_z,
                amp=best["amp"], depth_frac=best["depth"],
                median_D=med_D, D_zscore=float(z),
                noise_ppm=noise * 1e6, n_points=len(t), baseline_d=span)


def _worker(path):
    try:
        return search_one(path)
    except Exception:
        return None


def _id_from_path(p):
    b = os.path.basename(p)
    for pre in ("TIC_", "KIC_", "EPIC_", "K", "T", "G"):
        if b.startswith(pre):
            b = b[len(pre):]
            break
    for suf in ("_validated.npz", ".npz"):
        if b.endswith(suf):
            b = b[: -len(suf)]
    try:
        return int(b)
    except Exception:
        return -1


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--validate", action="store_true",
                    help="run only on the known objects; they must score highly")
    ap.add_argument("--n-periods", dest="n_periods", type=int, default=N_PERIODS)
    args = ap.parse_args()

    files = [os.path.join(args.cache, f) for f in sorted(os.listdir(args.cache))
             if f.endswith(".npz")]
    if args.validate:
        files = [f for f in files if _id_from_path(f) in KNOWN]
        if not files:
            log(f"FATAL: none of {list(KNOWN)} found in {args.cache}")
            return 1
    if args.limit:
        files = files[: args.limit]
    log(f"searching {len(files)} light curves, {args.workers} workers")
    log(f"period range {PERIOD_MIN_D}-{PERIOD_MAX_D} d, "
        f"{args.n_periods} trial periods")

    rows, t0 = [], time.time()
    with Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_worker, files, chunksize=2), 1):
            if r:
                rows.append(r)
            if i % 25 == 0 or i == len(files):
                el = max((time.time() - t0) / 3600, 1e-9)
                log(f"  {i}/{len(files)}  {i/el:.0f}/hr  "
                    f"eta {(len(files)-i)/max(i/el,1e-9):.1f} h")

    if not rows:
        log("no results")
        return 1
    d = pd.DataFrame(rows)
    d["target_id"] = d.path.map(lambda p: _id_from_path(p))
    d["known"] = d.target_id.isin(KNOWN)
    d = d.sort_values("D_zscore", ascending=False)
    p = os.path.join(OUT, "variability_search.csv")
    d.to_csv(p, index=False)
    log(f"[OK] {p}")

    cols = ["target_id", "known", "best_period", "best_D", "median_D",
            "D_zscore", "depth_frac", "noise_ppm"]
    print("\nTOP 30 BY NON-REPETITION SIGNIFICANCE")
    print(d[cols].head(30).round(3).to_string(index=False))

    if d.known.any():
        print("\nKNOWN OBJECTS")
        for _, r in d[d.known].iterrows():
            rank = int(d.reset_index(drop=True).index[
                d.reset_index(drop=True).target_id == r.target_id][0]) + 1
            print(f"  {KNOWN[int(r.target_id)]:<16} D={r.best_D:.2f} "
                  f"z={r.D_zscore:.1f} P={r.best_period:.4f} d  "
                  f"rank {rank} of {len(d)}")
        print("\nIf a known object does not rank highly, this statistic is not")
        print("working on real data and no candidate list from it is meaningful.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
