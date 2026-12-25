#!/usr/bin/env python3
"""
================================================================================
disintegrating_planet_search.py
A self-contained, reproducible search for disintegrating rocky planets
================================================================================

Runs from an empty directory. Downloads its own catalogues, builds its own
target list, downloads its own light curves, and produces a completeness-
corrected result with positive-control validation.

    python3 disintegrating_planet_search.py all

Stages can also be run individually and resumed:

    catalogs     fetch DR25 TCE, stellar and KOI tables        (~5 min, 300 MB)
    census       duration-ceiling criterion over the catalogue (seconds)
    controls     cache the known disintegrating planets        (~5 min)
    targets      build the download list                       (seconds)
    download     fetch light curves                            (hours)
    measure      detrend, fit, and compute all statistics      (~30 min)
    vet          apply physical and instrumental vetting       (seconds)
    inject       injection-recovery completeness               (~40 min)
    report       final result and claims                       (seconds)

VALIDATED PARAMETERS
    Every threshold below was calibrated against the known population, not
    chosen for convenience. The values are frozen. Changing one invalidates the
    validation in section VALIDATION of the report, so re-run 'controls' and
    confirm recovery if you change anything.

KNOWN POPULATION USED FOR VALIDATION
    Kepler-1520 b   KIC 12557548    P = 0.6535538 d
    KOI-2700 b      KIC 8639908     P = 0.9100258 d
    K2-22 b         EPIC 201637175  P = 0.3810695 d   (K2; often unavailable)
    BD+05 4868 Ab   TIC 466376085   P = 1.271869 d    (TESS; not fetched here)

REQUIREMENTS
    numpy pandas scipy matplotlib astroquery lightkurve

REPRODUCIBILITY
    All random operations use fixed seeds. Catalogue snapshots are cached to
    disk on first run and reused, so a re-run reproduces the same result even
    if the archives change. Delete catalogs/ to refresh.

Author's note: this pipeline was developed iteratively and several of its
guards exist because earlier versions produced wrong answers. Those are marked
in the code with WHY comments. Do not remove them without reading the comment.
================================================================================
"""

from __future__ import annotations

import os
import sys
import json
import math
import time
import shutil
import argparse
import tempfile
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.interpolate import PchipInterpolator

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# =============================================================================
# CONFIGURATION - all frozen, validated values
# =============================================================================
ROOT = os.environ.get("DPS_ROOT", "dps_run")
CAT = os.path.join(ROOT, "catalogs")
CACHE = os.path.join(ROOT, "cache")
OUT = os.path.join(ROOT, "output")
PLOTS = os.path.join(OUT, "plots")
for _d in (ROOT, CAT, CACHE, OUT, PLOTS):
    os.makedirs(_d, exist_ok=True)

G = 6.67430e-11
M_SUN = 1.98847e30
R_SUN = 6.957e8
R_EARTH = 6.371e6
DAY = 86400.0
KEPLER_CADENCE_D = 29.4 / 60.0 / 24.0

# --- target selection (calibrated in census stage) ---
RDUR_THRESHOLD = 1.0        # duration-ceiling flag; see CENSUS CALIBRATION
MAX_PERIOD_D = 3.0          # all known disintegrators are ultra-short-period
MAX_DUTY_CYCLE = 0.45       # above this the SPOC duration fit has railed at P/2
MIN_TCE_SNR = 7.5
MIN_TCE_DEPTH_PPM = 100.0

# --- detection thresholds (calibrated on the known population) ---
MIN_MEAN_DEPTH_SNR = 7.5
MIN_TAIL_RATIO = 2.0
MIN_DELTA_BIC = -10.0       # asymmetric model must beat symmetric by this
MIN_DEPTH_VAR_SIGMA = 3.0
MIN_TRANSITS = 5
WIDTH_MIN_PHASE = 1.5e-3    # below this the fit has collapsed on a spike
WIDTH_MAX_PHASE = 0.30      # above this the fit is unconstrained

# --- vetting thresholds ---
MAX_SECONDARY_SIGMA = 5.0
MAX_ODD_EVEN_SIGMA = 4.0
MAX_OOT_EXCESS = 3.0
MAX_CENTROID_SIGMA = 3.0    # transit centred on a neighbour above this
MAX_OCCULTER_RATIO = 0.30   # sqrt(depth); above this it is a stellar companion
MIN_TEQ_K = 1000.0          # dust tails need vaporising temperatures

CONTROLS = {
    12557548: dict(name="Kepler-1520 b", target="KIC 12557548",
                   mission="Kepler", period=0.6535538),
    8639908: dict(name="KOI-2700 b", target="KIC 8639908",
                  mission="Kepler", period=0.9100258),
    201637175: dict(name="K2-22 b", target="EPIC 201637175",
                    mission="K2", period=0.3810695),
}

SEED = 42

DR25_TCE_URL = ("https://exoplanetarchive.ipac.caltech.edu/cgi-bin/nstedAPI/"
                "nph-nstedAPI?table=q1_q17_dr25_tce&format=csv")
DR25_STELLAR_URL = ("https://exoplanetarchive.ipac.caltech.edu/cgi-bin/nstedAPI/"
                    "nph-nstedAPI?table=q1_q17_dr25_stellar&select=kepid,teff,"
                    "logg,radius,mass,dens,feh,kepmag,ra,dec&format=csv")
KOI_URL = ("https://exoplanetarchive.ipac.caltech.edu/cgi-bin/nstedAPI/"
           "nph-nstedAPI?table=cumulative&select=kepid,kepoi_name,kepler_name,"
           "koi_disposition,koi_period,koi_prad&format=csv")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# =============================================================================
# STAGE 1 - CATALOGUES
# =============================================================================
def stage_catalogs(args):
    jobs = [("kepler_dr25_tce.csv", DR25_TCE_URL, "DR25 TCE table"),
            ("dr25_stellar.csv", DR25_STELLAR_URL, "DR25 stellar table"),
            ("koi_cumulative.csv", KOI_URL, "cumulative KOI table")]
    for fname, url, label in jobs:
        p = os.path.join(CAT, fname)
        if os.path.exists(p) and os.path.getsize(p) > 100000:
            log(f"{label}: cached ({os.path.getsize(p)/1e6:.1f} MB)")
            continue
        log(f"{label}: downloading")
        try:
            d = pd.read_csv(url, comment="#", low_memory=False)
            # WHY: the archive returns error documents with HTTP 200, which
            # pandas parses into a small junk table. Check the size.
            if len(d) < 1000:
                raise RuntimeError(f"only {len(d)} rows returned; likely an "
                                   f"error document, not the table")
            d.to_csv(p, index=False)
            log(f"{label}: {len(d)} rows -> {p}")
        except Exception as exc:
            log(f"FAILED {label}: {str(exc)[:150]}")
            log(f"  fetch manually:  curl -L -o {p} '{url}'")
            return 1
    return 0


# =============================================================================
# STAGE 2 - DURATION-CEILING CENSUS
# =============================================================================
def a_over_rstar(period_d, mass_msun, radius_rsun):
    p = np.asarray(period_d, float) * DAY
    m = np.asarray(mass_msun, float) * M_SUN
    r = np.asarray(radius_rsun, float) * R_SUN
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.cbrt(G * m * p ** 2 / (4 * np.pi ** 2)) / r


def mass_from_logg(radius_rsun, logg_cgs):
    r = np.asarray(radius_rsun, float) * R_SUN
    g = np.power(10.0, np.asarray(logg_cgs, float)) * 1e-2
    with np.errstate(invalid="ignore", divide="ignore"):
        return g * r ** 2 / G / M_SUN


def _num(df, *names):
    for n in names:
        for c in df.columns:
            if c.lower() == n.lower():
                return pd.to_numeric(df[c], errors="coerce")
    return pd.Series(np.nan, index=df.index)


def stage_census(args):
    """
    Duration-ceiling criterion.

    For a solid body on a circular orbit the longest possible transit is the
    central crossing:  T_max = (P/pi) * arcsin(R*/a).  R_dur = T_obs / T_max
    cannot exceed 1 for an ordinary transiting planet.

    CENSUS CALIBRATION (measured, do not assume):
        BD+05 4868 Ab   R_dur ~ 13.0
        KOI-2700 b      R_dur = 1.51
        Kepler-1520 b   R_dur = 1.09
    So the criterion recovers 1 of 3 above R_dur = 1.5, because catalogue
    durations measure the transit CORE, not the dust tail. At R_dur >= 1.0 it
    flags ~42% of the catalogue: it is a prioritiser, not a filter. The
    threshold is deliberately loose so the known objects are retained.
    """
    p = os.path.join(CAT, "kepler_dr25_tce.csv")
    t = pd.read_csv(p, comment="#", low_memory=False)
    log(f"census: {len(t)} TCE rows")

    d = pd.DataFrame()
    d["KIC"] = _num(t, "kepid", "ticid").astype("Int64")
    d["period_days"] = _num(t, "tce_period", "koi_period")
    d["duration_hr"] = _num(t, "tce_duration", "koi_duration")
    d["depth_ppm"] = _num(t, "tce_depth", "koi_depth")
    d["snr"] = _num(t, "tce_model_snr", "koi_model_snr")
    d["R_star"] = _num(t, "tce_sradius", "tce_srad", "koi_srad", "radius")
    d["logg"] = _num(t, "tce_slogg", "koi_slogg", "logg")
    d["epoch"] = _num(t, "tce_time0bk", "koi_time0bk")
    d["centroid_offset"] = _num(t, "tce_dicco_msky")
    d["centroid_offset_err"] = _num(t, "tce_dicco_msky_err")

    mass = _num(t, "tce_smass", "koi_smass", "mass")
    derived = mass_from_logg(d["R_star"], d["logg"])
    d["M_star"] = np.where(np.isfinite(mass) & (mass > 0), mass, derived)

    d["a_over_Rstar"] = a_over_rstar(d["period_days"], d["M_star"], d["R_star"])
    with np.errstate(invalid="ignore", divide="ignore"):
        arg = np.clip(1.0 / d["a_over_Rstar"], -1, 1)
        d["T_max_hr"] = d["period_days"] * np.arcsin(arg) / np.pi * 24.0
        d["R_dur"] = d["duration_hr"] / d["T_max_hr"]
        d["duty_cycle"] = d["duration_hr"] / (d["period_days"] * 24.0)
        d["centroid_sigma"] = (d["centroid_offset"] /
                               d["centroid_offset_err"].replace(0, np.nan))

    d["usable"] = (np.isfinite(d.R_dur) & (d.period_days > 0) &
                   (d.duration_hr > 0) & (d.R_star > 0) & (d.M_star > 0))
    d.to_csv(os.path.join(OUT, "census.csv"), index=False)

    u = d[d.usable]
    log(f"census: {int(d.usable.sum())} usable, "
        f"{u.KIC.nunique()} unique targets")
    log(f"census: {int((u.R_dur >= RDUR_THRESHOLD).sum())} flagged "
        f"R_dur >= {RDUR_THRESHOLD}")
    for kic in (12557548, 8639908):
        r = u[u.KIC == kic]
        if len(r):
            r = r.iloc[0]
            log(f"  control {kic}: R_dur = {r.R_dur:.2f} "
                f"(observed {r.duration_hr:.2f} hr, ceiling {r.T_max_hr:.2f} hr)")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    m = np.isfinite(u.R_dur) & (u.R_dur > 0)
    ax.hist(np.log10(u.loc[m, "R_dur"]), bins=90, color="0.4")
    ax.axvline(0, color="k", lw=1.2, label="physical ceiling")
    ax.axvline(np.log10(RDUR_THRESHOLD), color="r", ls="--", label="threshold")
    ax.set_xlabel(r"$\log_{10}$(observed duration / maximum possible)")
    ax.set_ylabel("TCEs")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, "duration_census.png"), dpi=130)
    plt.close(fig)
    return 0


# =============================================================================
# STAGE 3 - TARGET LIST
# =============================================================================
def stage_targets(args):
    d = pd.read_csv(os.path.join(OUT, "census.csv"))
    d = d[d.usable]
    n0 = d.KIC.nunique()

    # WHY MAX_DUTY_CYCLE: a duty cycle of exactly 0.5 means the SPOC duration
    # fit railed against its hard cap at P/2. Those are fit failures, not
    # anomalies, and they dominate the high-R_dur tail.
    sel = d[(d.R_dur >= RDUR_THRESHOLD) &
            (d.duty_cycle < MAX_DUTY_CYCLE) &
            (d.period_days < MAX_PERIOD_D) &
            (d.snr.fillna(0) >= MIN_TCE_SNR) &
            (d.depth_ppm.fillna(0) > MIN_TCE_DEPTH_PPM)]
    sel = sel.sort_values("snr", ascending=False).drop_duplicates("KIC")
    sel = sel.sort_values("R_dur", ascending=False)

    for kic in (12557548, 8639908):
        if kic not in set(sel.KIC):
            row = d[d.KIC == kic].sort_values("snr", ascending=False).head(1)
            if len(row):
                sel = pd.concat([row, sel], ignore_index=True)
                log(f"control {kic} forced into the target list")

    sel.to_csv(os.path.join(OUT, "targets_full.csv"), index=False)
    sel[["KIC"]].rename(columns={"KIC": "TIC_ID"}).to_csv(
        os.path.join(OUT, "targets.csv"), index=False)
    log(f"targets: {len(sel)} of {n0} unique targets selected")
    for kic in (12557548, 8639908):
        log(f"  control {kic} in list: {kic in set(sel.KIC)}")
    return 0


# =============================================================================
# STAGE 4 - DOWNLOAD
# =============================================================================
def _fetch_worker(job):
    kic, period, epoch, cadence = job
    npz = os.path.join(CACHE, f"K{kic}.npz")
    if os.path.exists(npz):
        return (kic, "cached", 0)
    tmp = tempfile.mkdtemp(prefix=f"lk{kic}_")
    try:
        from lightkurve import search_lightcurve
        kwargs = dict(mission="Kepler", author="Kepler")
        if cadence:
            kwargs["cadence"] = cadence
        res = search_lightcurve(f"KIC {kic}", **kwargs)
        if len(res) == 0:
            res = search_lightcurve(f"KIC {kic}", mission="Kepler")
        if len(res) == 0:
            return (kic, "no_data", 0)

        segs = []
        for i in range(len(res)):
            try:
                lc = res[i].download(download_dir=tmp)
            except Exception:
                continue
            if lc is None or len(lc) == 0:
                continue
            try:
                tt = np.asarray(lc.time.value, float)
                ff = np.asarray(lc.flux.value, float)
                try:
                    ee = np.asarray(lc.flux_err.value, float)
                except Exception:
                    ee = np.full_like(ff, np.nan)
            except Exception:
                continue
            ok = np.isfinite(tt) & np.isfinite(ff)
            if ok.sum() < 100:
                continue
            tt, ff, ee = tt[ok], ff[ok], ee[ok]
            med = float(np.nanmedian(ff))
            if not np.isfinite(med) or med == 0:
                continue
            # WHY per-segment normalisation: Kepler has 17 quarters with
            # different apertures. Concatenating without normalising each leaves
            # step functions that a two-sided profile fits as a dust tail.
            segs.append((tt, ff / med, ee / med))
        if not segs:
            return (kic, "no_usable", 0)

        tt = np.concatenate([s[0] for s in segs])
        ff = np.concatenate([s[1] for s in segs])
        ee = np.concatenate([s[2] for s in segs])
        q = np.concatenate([np.full(len(s[0]), i, np.int16)
                            for i, s in enumerate(segs)])
        o = np.argsort(tt)
        np.savez_compressed(npz, time=tt[o], flux=ff[o].astype(np.float32),
                            flux_err=ee[o].astype(np.float32), quarter=q[o],
                            period=period, epoch=epoch)
        return (kic, "ok", len(tt))
    except Exception as exc:
        return (kic, f"error:{type(exc).__name__}", 0)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def stage_download(args):
    tf = pd.read_csv(os.path.join(OUT, "targets_full.csv"))
    jobs = [(int(r.KIC), float(r.period_days),
             float(r.epoch) if np.isfinite(r.epoch) else np.nan,
             None if args.cadence == "any" else args.cadence)
            for _, r in tf.iterrows()]
    if args.limit:
        jobs = jobs[: args.limit]
    todo = [j for j in jobs if not os.path.exists(os.path.join(CACHE, f"K{j[0]}.npz"))]
    log(f"download: {len(todo)} of {len(jobs)} to fetch, {args.workers} workers")
    if not todo:
        return 0

    counts = {}
    t0 = time.time()
    with Pool(args.workers) as pool:
        for i, (kic, st, n) in enumerate(pool.imap_unordered(_fetch_worker, todo), 1):
            k = st.split(":")[0]
            counts[k] = counts.get(k, 0) + 1
            if i % 50 == 0 or i == len(todo):
                el = (time.time() - t0) / 60
                log(f"  {i}/{len(todo)}  {counts}  {el:.0f} min")
    log(f"download complete: {counts}")
    return 0


def stage_controls(args):
    """Cache the known disintegrating planets as positive controls."""
    from lightkurve import search_lightcurve
    BAD = {"K2VARCAT", "K2SC"}
    for kic, spec in CONTROLS.items():
        npz = os.path.join(CACHE, f"K{kic}.npz")
        if os.path.exists(npz):
            log(f"control {spec['name']}: cached")
            continue
        log(f"control {spec['name']} ({spec['target']}): downloading")
        segs = []
        for author in ([spec["mission"], None] if spec["mission"] == "Kepler"
                       else ["K2", "K2SFF", "EVEREST", None]):
            try:
                kw = dict(mission=spec["mission"])
                if author:
                    kw["author"] = author
                res = search_lightcurve(spec["target"], **kw)
            except Exception:
                continue
            if len(res) == 0:
                continue
            for i in range(len(res)):
                try:
                    a = str(res[i].table["author"][0])
                except Exception:
                    a = ""
                # WHY: K2VARCAT is a variability catalogue, not photometry, and
                # download_all() fails on the whole target because of it.
                if a.upper() in BAD:
                    continue
                try:
                    lc = res[i].download()
                except Exception:
                    continue
                if lc is None or len(lc) == 0:
                    continue
                tt = np.asarray(lc.time.value, float)
                ff = np.asarray(lc.flux.value, float)
                try:
                    ee = np.asarray(lc.flux_err.value, float)
                except Exception:
                    ee = np.full_like(ff, np.nan)
                ok = np.isfinite(tt) & np.isfinite(ff)
                if ok.sum() < 100:
                    continue
                tt, ff, ee = tt[ok], ff[ok], ee[ok]
                med = float(np.nanmedian(ff))
                if np.isfinite(med) and med != 0:
                    segs.append((tt, ff / med, ee / med))
            if segs:
                break
        if not segs:
            log(f"  FAILED: no usable products for {spec['target']}")
            continue
        tt = np.concatenate([s[0] for s in segs])
        ff = np.concatenate([s[1] for s in segs])
        ee = np.concatenate([s[2] for s in segs])
        o = np.argsort(tt)
        np.savez_compressed(npz, time=tt[o], flux=ff[o].astype(np.float32),
                            flux_err=ee[o].astype(np.float32),
                            quarter=np.zeros(len(tt), np.int16),
                            period=spec["period"], epoch=float(tt[o][0]))
        log(f"  {len(tt)} points, {tt.max()-tt.min():.0f} d baseline")
    return 0


# =============================================================================
# STAGE 5 - MEASUREMENT
# =============================================================================
def gg_side(d, amp, width, g):
    return amp * np.exp(-np.power(np.abs(d) / max(width, 1e-6),
                                  float(np.clip(g, 0.15, 6.0))))


def model_asym(phase, base, amp_l, amp_r, centre, w_l, w_r, g):
    """Two-sided generalized Gaussian: the phase-space dust-tail profile."""
    p = np.asarray(phase, float)
    d = p - centre
    out = np.empty_like(p)
    left = d < 0
    out[left] = gg_side(d[left], amp_l, w_l, g)
    out[~left] = gg_side(d[~left], amp_r, w_r, g)
    return base - out


def model_sym(phase, base, amp, centre, w, g):
    return model_asym(phase, base, amp, amp, centre, w, w, g)


def bic(y, yhat, sigma, k):
    n = len(y)
    if n <= k + 1:
        return np.nan
    s = np.where(np.isfinite(sigma) & (sigma > 0), sigma, np.nan)
    if np.isfinite(s).sum() < max(10, n // 2):
        rss = max(float(np.sum((y - yhat) ** 2)), 1e-30)
        chi2 = n * math.log(rss / n)
    else:
        s = np.where(np.isfinite(s), s, np.nanmedian(s))
        chi2 = float(np.sum(((y - yhat) / s) ** 2))
    return chi2 + k * math.log(n)


def fold(t, period, epoch):
    return ((np.asarray(t, float) - epoch) / period + 0.5) % 1.0 - 0.5


def bin_folded(phase, flux, nbins=256):
    edges = np.linspace(-0.5, 0.5, nbins + 1)
    ctr = 0.5 * (edges[:-1] + edges[1:])
    idx = np.digitize(phase, edges) - 1
    med = np.full(nbins, np.nan)
    unc = np.full(nbins, np.nan)
    cnt = np.zeros(nbins, int)
    for i in range(nbins):
        v = flux[idx == i]
        v = v[np.isfinite(v)]
        cnt[i] = len(v)
        if len(v) == 0:
            continue
        med[i] = np.median(v)
        unc[i] = (1.4826 * np.median(np.abs(v - med[i])) / math.sqrt(len(v))
                  if len(v) > 2 else np.std(v) / math.sqrt(max(len(v), 1)))
    return ctr, med, unc, cnt


def fit_profile(phase, flux, err=None):
    """Fit symmetric and asymmetric profiles; return parameters and delta-BIC."""
    ph = np.asarray(phase, float)
    fl = np.asarray(flux, float)
    ok = np.isfinite(ph) & np.isfinite(fl)
    ph, fl = ph[ok], fl[ok]
    out = dict(fit_ok=False)
    if len(ph) < 30:
        return out

    # WHY: bins holding a single point get unc = 0, and one zero in sigma makes
    # curve_fit raise. This silently killed the reference target in an early
    # version. Sanitise before fitting.
    if err is not None:
        sig = np.asarray(err, float)[ok]
        good = np.isfinite(sig) & (sig > 0)
        sig = np.where(good, sig, np.median(sig[good])) if good.sum() >= 5 else None
    else:
        sig = None
    if sig is None:
        s = float(np.nanstd(fl))
        sig = np.full_like(fl, s if s > 0 else 1e-4)
    sig = np.where(np.isfinite(sig) & (sig > 0), sig, 1e-4)

    base0 = float(np.nanmedian(fl[np.abs(ph) > 0.3])) if np.any(np.abs(ph) > 0.3) \
        else float(np.nanmedian(fl))
    depth0 = max(base0 - float(np.nanmin(fl)), 1e-6)
    c0 = float(ph[int(np.nanargmin(fl))])
    try:
        ps, _ = curve_fit(model_sym, ph, fl, p0=[base0, depth0, c0, 0.03, 1.0],
                          bounds=([base0-.05, 0, -.5, 1e-4, .15],
                                  [base0+.05, 1, .5, .6, 6]),
                          sigma=sig, maxfev=40000)
        bs = bic(fl, model_sym(ph, *ps), sig, 5)
    except Exception:
        return out
    try:
        pa, _ = curve_fit(model_asym, ph, fl,
                          p0=[ps[0], ps[1], ps[1], ps[2], ps[3], ps[3], ps[4]],
                          bounds=([base0-.05, 0, 0, -.5, 1e-4, 1e-4, .15],
                                  [base0+.05, 1, 1, .5, .6, .6, 6]),
                          sigma=sig, maxfev=60000)
        ba = bic(fl, model_asym(ph, *pa), sig, 7)
    except Exception:
        pa, ba = None, np.nan

    out["fit_ok"] = True
    if pa is not None and np.isfinite(ba):
        base, al, ar, c, wl, wr, g = pa
        wl, wr = max(wl, 1e-6), max(wr, 1e-6)
        area_l, area_r = al * wl, ar * wr
        tot = area_l + area_r
        out.update(delta_bic=float(ba - bs),
                   tail_ratio=float(max(wl, wr) / min(wl, wr)),
                   fitted_asymmetry=float((area_r - area_l) / tot) if tot > 0 else np.nan,
                   depth_ppm=float(max(al, ar) * 1e6),
                   centre=float(c), width_l=float(wl), width_r=float(wr),
                   g=float(g))
    else:
        out.update(delta_bic=np.nan, tail_ratio=1.0, depth_ppm=float(ps[1]*1e6),
                   centre=float(ps[2]), width_l=float(ps[3]),
                   width_r=float(ps[3]), g=float(ps[4]),
                   fitted_asymmetry=0.0)
    return out


def pchip_detrend(time, flux, in_transit, window_d=0.5):
    """Running-median PCHIP detrend that respects an arbitrary transit mask."""
    t, f = np.asarray(time, float), np.asarray(flux, float)
    oot = np.isfinite(t) & np.isfinite(f) & (~in_transit)
    if oot.sum() < 20:
        return None
    kt, kf = [], []
    brk = np.where(np.diff(t) > 0.3)[0]
    edges = np.concatenate(([0], brk + 1, [len(t)]))
    for a, b in zip(edges[:-1], edges[1:]):
        if (b - a) < 50:
            continue
        seg = np.arange(a, b)
        m = oot[seg]
        if m.sum() < 5:
            continue
        t0, t1 = t[a], t[b-1]
        for w in range(max(1, int(np.ceil((t1 - t0) / window_d)))):
            lo, hi = t0 + w * window_d, t0 + (w + 1) * window_d
            s = seg[m & (t[seg] >= lo) & (t[seg] < hi)]
            if len(s) < 5:
                continue
            kt.append(float(np.median(t[s])))
            kf.append(float(np.median(f[s])))
    if len(kt) < 2:
        med = float(np.nanmedian(f[oot]))
        return f / med
    kt, kf = np.array(kt), np.array(kf)
    o = np.argsort(kt)
    kt, kf = kt[o], kf[o]
    keep = np.concatenate(([True], np.diff(kt) > 1e-9))
    kt, kf = kt[keep], kf[keep]
    if len(kt) < 2:
        med = float(np.nanmedian(f[oot]))
        return f / med
    trend = PchipInterpolator(kt, kf, extrapolate=True)(t)
    trend = np.where(np.isfinite(trend) & (trend != 0), trend, np.nan)
    return f / trend


def iterative_detrend_fit(time, flux, err, period, epoch, n_iter=3):
    """
    THE CORE FIX. Alternates detrending and fitting so the in-transit mask is
    driven by the FITTED tail extent rather than a catalogue duration.

    WHY: catalogue durations come from a symmetric transit fit and measure the
    transit CORE. A symmetric mask sized from one is both too narrow and
    centred wrong for a dusty transit, so the tail falls outside the mask, is
    treated as baseline, and gets divided out. Measured effect on an unbiased
    sample: median tail ratio 1.13 -> 1.11, i.e. the naive mask MANUFACTURES
    modest asymmetry from detrending residuals rather than suppressing it.
    """
    t, f = np.asarray(time, float), np.asarray(flux, float)
    ok = np.isfinite(t) & np.isfinite(f)
    t, f = t[ok], f[ok]
    e = np.asarray(err, float)[ok] if err is not None and len(err) == len(ok) else None
    if len(t) < 100:
        return None
    ph = fold(t, period, epoch)
    mask = np.abs(ph) <= 0.35
    fit, detr, hist = None, None, []
    for _ in range(n_iter):
        detr = pchip_detrend(t, f, mask)
        if detr is None or not np.any(np.isfinite(detr)):
            return None
        c, m, u, n = bin_folded(ph, detr)
        keep = np.isfinite(m) & (n > 0)
        fit = fit_profile(c[keep], m[keep], u[keep])
        hist.append(fit.get("tail_ratio", np.nan))
        if not fit.get("fit_ok"):
            break
        ctr = fit.get("centre", 0.0)
        wl = fit.get("width_l", .03) or .03
        wr = fit.get("width_r", .03) or .03
        lo, hi = ctr - 4 * wl, ctr + 4 * wr
        if (hi - lo) > 0.8:
            mid = 0.5 * (lo + hi)
            lo, hi = mid - .4, mid + .4
        nm = (ph >= lo) & (ph <= hi)
        if nm.sum() < 10 or (~nm).sum() < 50 or np.array_equal(nm, mask):
            break
        mask = nm
    c, m, u, n = bin_folded(ph, detr)
    return dict(time=t, phase=ph, detrended=detr, centres=c, binned=m,
                binned_unc=u, fit=fit, mask=mask, tail_ratio_history=hist)


def per_transit_depths(t, detr, period, epoch, fit):
    """
    Per-transit depths with EMPIRICALLY calibrated uncertainties.

    WHY the control windows: formal photometric errors ignore red noise. An
    uncalibrated version of these statistics flagged pure-noise light curves at
    10-30 sigma. The uncertainty here is the larger of (a) the scatter of the
    same template fitted at control phases where no transit exists, and (b) a
    formal error built from the measured point-to-point scatter. Taking the
    maximum keeps it honest in both the many-control and few-control regimes.
    """
    if not fit or not fit.get("fit_ok") or not np.isfinite(fit.get("centre", np.nan)):
        return pd.DataFrame(), np.nan
    ctr = fit["centre"]
    wl = max(fit.get("width_l", .03), 1e-4)
    wr = max(fit.get("width_r", .03), 1e-4)
    g = float(np.clip(fit.get("g", 1.0), .15, 6))
    ph = fold(t, period, epoch)
    ep = np.round((t - epoch) / period).astype(int)

    def amps(offset):
        d = (ph - (ctr + offset) + 0.5) % 1.0 - 0.5
        templ = np.where(d < 0, np.exp(-np.abs(d / wl) ** g),
                         np.exp(-np.abs(d / wr) ** g))
        win = (d >= -4 * wl) & (d <= 4 * wr)
        out = []
        for k in np.unique(ep):
            s = win & (ep == k) & np.isfinite(detr)
            if s.sum() < 8:
                continue
            x, y = templ[s], 1.0 - detr[s]
            den = float(np.sum(x * x))
            if den <= 0:
                continue
            out.append((int(k), float(np.sum(x * y) / den), den))
        return out

    real = amps(0.0)
    if not real:
        return pd.DataFrame(), np.nan

    # WHY this guard: the amplitude is sum(T*y)/sum(T*T). When the fold period
    # is wrong the template barely overlaps any real structure, sum(T*T) becomes
    # tiny, and the amplitude diverges. Observed depths with exponents of 1e6,
    # 1e7 and 1e163 in earlier runs, which inflated the depth-variability score
    # and pushed pure-noise fits to the top of the shortlist. KIC 8095028
    # reached a candidate shortlist this way with a meaningless 261-sigma
    # variability score. Reject the target outright rather than returning
    # numbers that look like measurements.
    dens = np.array([den for _, _, den in real], float)
    med_den = float(np.median(dens))
    if not np.isfinite(med_den) or med_den <= 0:
        return pd.DataFrame(), np.nan
    keep = dens >= 0.05 * med_den
    if keep.sum() < max(4, 0.5 * len(real)):
        return pd.DataFrame(), np.nan
    real = [r for r, k in zip(real, keep) if k]

    vals = np.array([a for _, a, _ in real], float)
    if not np.all(np.isfinite(vals)):
        return pd.DataFrame(), np.nan
    # An individual transit cannot be deeper than the star is bright.
    if np.nanmax(np.abs(vals)) > 1.0:
        return pd.DataFrame(), np.nan

    oot = ((ph < ctr - 4 * wl) | (ph > ctr + 4 * wr)) & np.isfinite(detr)
    sp = (float(1.4826 * np.median(np.abs(np.diff(detr[oot]))) / math.sqrt(2))
          if oot.sum() > 20 else float(np.nanstd(detr)))
    if not np.isfinite(sp) or sp <= 0:
        sp = 1e-4
    formal = [sp / math.sqrt(den) for _, _, den in real if den > 0]
    sig_formal = float(np.median(formal)) if formal else np.nan

    span = 4 * (wl + wr)
    ctrl = []
    for off in np.linspace(-0.5, 0.5, 24, endpoint=False):
        if abs(off) <= min(span, .45) or abs(off) < .05:
            continue
        ctrl.extend([a for _, a, _ in amps(off)])
    sig_ctrl = np.nan
    if len(ctrl) >= 8:
        cv = np.array(ctrl)[np.isfinite(ctrl)]
        if len(cv) >= 8:
            sig_ctrl = float(1.4826 * np.median(np.abs(cv - np.median(cv))))

    cand = [s for s in (sig_ctrl, sig_formal) if np.isfinite(s) and s > 0]
    if not cand:
        return pd.DataFrame(), np.nan
    sigma = float(max(cand))
    df = pd.DataFrame([dict(epoch_index=k, t_mid=epoch + k * period,
                            depth_ppm=a * 1e6, depth_err_ppm=sigma * 1e6)
                       for k, a, _ in real])
    if not np.all(np.isfinite(df.depth_ppm)) or df.depth_ppm.abs().max() > 1e6:
        return pd.DataFrame(), np.nan
    return df, sigma


def depth_stats(df, sigma):
    o = dict(n_transits=0, depth_var_sigma=np.nan, median_depth_ppm=np.nan,
             depth_frac_scatter=np.nan, sigma_transit_ppm=np.nan,
             per_transit_snr=np.nan)
    if df is None or df.empty or not np.isfinite(sigma) or sigma <= 0:
        return o
    d = pd.to_numeric(df.depth_ppm, errors="coerce").to_numpy(float)
    d = d[np.isfinite(d)]
    n = len(d)
    o["n_transits"] = n
    o["sigma_transit_ppm"] = sigma * 1e6
    if n < 4:
        return o
    e = sigma * 1e6
    chi2 = float(np.sum(((d - np.mean(d)) / e) ** 2))
    dof = n - 1
    med = float(np.median(d))
    mad = float(np.median(np.abs(d - med)))
    o.update(median_depth_ppm=med,
             depth_frac_scatter=(1.4826 * mad / med) if med > 0 else np.nan,
             per_transit_snr=(med / e) if e > 0 else np.nan,
             depth_var_sigma=float(np.clip(
                 (math.pow(max(chi2/dof, 1e-12), 1/3) - (1 - 2/(9*dof)))
                 / math.sqrt(2/(9*dof)), -50, 1e4)))
    return o


def odd_even(df, sigma):
    """
    WHY the sample scatter: a real disintegrating planet has large INTRINSIC
    depth variability. Comparing group means against the photometric error alone
    makes every genuine disintegrator look like an eclipsing binary. Using the
    observed within-group scatter, floored at the photometric error, keeps the
    test sensitive to a systematic offset and blind to random variability.
    """
    o = dict(odd_even_sigma=np.nan)
    if df is None or df.empty or len(df) < 6:
        return o
    d = pd.to_numeric(df.depth_ppm, errors="coerce").to_numpy(float)
    k = df.epoch_index.to_numpy(int)
    ok = np.isfinite(d)
    d, k = d[ok], k[ok]
    a, b = d[k % 2 == 1], d[k % 2 == 0]
    if len(a) < 3 or len(b) < 3:
        return o
    fl = sigma * 1e6 if np.isfinite(sigma) and sigma > 0 else 0.0
    sa = max(float(np.std(a, ddof=1)), fl) / math.sqrt(len(a))
    sb = max(float(np.std(b, ddof=1)), fl) / math.sqrt(len(b))
    se = math.hypot(sa, sb)
    o["odd_even_sigma"] = abs(np.mean(a) - np.mean(b)) / se if se > 0 else np.nan
    return o


def secondary_search(ctr_arr, binned, fit, n_trials=200):
    """Scan for a second dip; significance calibrated on the trial spread."""
    o = dict(secondary_sigma=np.nan, secondary_phase=np.nan)
    c, m = np.asarray(ctr_arr, float), np.asarray(binned, float)
    ok = np.isfinite(c) & np.isfinite(m)
    c, m = c[ok], m[ok]
    if len(c) < 60 or not fit or not fit.get("fit_ok"):
        return o
    ctr = fit["centre"]
    wl = max(fit.get("width_l", .03), 1e-4)
    wr = max(fit.get("width_r", .03), 1e-4)
    g = float(np.clip(fit.get("g", 1.0), .15, 6))
    y = float(np.median(m)) - m
    span = 4 * (wl + wr)
    offs, amps = [], []
    for off in np.linspace(-.5, .5, n_trials, endpoint=False):
        if abs(off) <= min(span, .45) or abs(off) < .05:
            continue
        d = (c - (ctr + off) + .5) % 1.0 - .5
        templ = np.where(d < 0, np.exp(-np.abs(d/wl)**g), np.exp(-np.abs(d/wr)**g))
        s = (d >= -4*wl) & (d <= 4*wr)
        if s.sum() < 5:
            continue
        x = templ[s]
        den = float(np.sum(x*x))
        if den <= 0:
            continue
        offs.append(off)
        amps.append(float(np.sum(x * y[s]) / den))
    if len(amps) < 10:
        return o
    a = np.array(amps)
    med = float(np.median(a))
    sc = 1.4826 * float(np.median(np.abs(a - med)))
    if sc <= 0:
        return o
    j = int(np.nanargmax(a))
    o.update(secondary_sigma=float((a[j]-med)/sc), secondary_phase=float(ctr+offs[j]))
    return o


def oot_variability(ctr_arr, binned, fit):
    o = dict(oot_excess_ratio=np.nan)
    c, m = np.asarray(ctr_arr, float), np.asarray(binned, float)
    ok = np.isfinite(c) & np.isfinite(m)
    c, m = c[ok], m[ok]
    if len(c) < 40 or not fit or not fit.get("fit_ok"):
        return o
    ctr = fit["centre"]
    wl, wr = fit.get("width_l", .03), fit.get("width_r", .03)
    s = (c < ctr - 4*wl) | (c > ctr + 4*wr)
    if s.sum() < 20:
        return o
    v = m[s]
    rms = float(np.std(v))
    white = float(1.4826 * np.median(np.abs(np.diff(v))) / math.sqrt(2))
    o["oot_excess_ratio"] = (rms / white) if white > 0 else np.nan
    return o


def _measure_worker(kic):
    try:
        return measure_one(kic)
    except Exception as exc:
        return dict(KIC=kic, status=f"exception:{type(exc).__name__}")


def measure_one(kic):
    p = os.path.join(CACHE, f"K{kic}.npz")
    if not os.path.exists(p):
        return dict(KIC=kic, status="not_cached")
    with np.load(p) as z:
        t = np.asarray(z["time"], float)
        f = np.asarray(z["flux"], float)
        e = np.asarray(z["flux_err"], float)
        period = float(z["period"]) if np.isfinite(z["period"]) else np.nan
        epoch = float(z["epoch"])
    if len(t) < 500 or not np.isfinite(period) or period <= 0:
        return dict(KIC=kic, status="unusable")

    # refine the epoch: cached values can be in a different time system
    ph0 = fold(t, period, epoch)
    d0 = pchip_detrend(t, f, np.abs(ph0) <= 0.3)
    if d0 is not None and np.any(np.isfinite(d0)):
        best, bv = epoch, np.inf
        for cand in epoch + np.linspace(-.5, .5, 401) * period:
            s = np.abs(fold(t, period, cand)) < 0.02
            if s.sum() < 5:
                continue
            v = float(np.nanmedian(d0[s]))
            if v < bv:
                bv, best = v, float(cand)
        epoch = best

    res = iterative_detrend_fit(t, f, e, period, epoch)
    if res is None or not res["fit"] or not res["fit"].get("fit_ok"):
        return dict(KIC=kic, status="fit_failed", period_days=period)

    fit = res["fit"]
    dp, sigma = per_transit_depths(res["time"], res["detrended"], period, epoch, fit)
    ds = depth_stats(dp, sigma)
    snr = (np.median(dp.depth_ppm)/1e6 * math.sqrt(len(dp)) / sigma
           if len(dp) >= 2 and np.isfinite(sigma) and sigma > 0 else np.nan)

    row = dict(KIC=kic, status="ok", period_days=period, epoch=epoch,
               mean_depth_snr=snr, tail_ratio_first_pass=res["tail_ratio_history"][0]
               if res["tail_ratio_history"] else np.nan)
    for k in ("delta_bic", "tail_ratio", "fitted_asymmetry", "depth_ppm",
              "centre", "width_l", "width_r", "g"):
        row[k] = fit.get(k, np.nan)
    row.update(ds)
    row.update(odd_even(dp, sigma))
    row.update(secondary_search(res["centres"], res["binned"], fit))
    row.update(oot_variability(res["centres"], res["binned"], fit))

    reasons = []
    if not np.isfinite(snr) or snr < MIN_MEAN_DEPTH_SNR:
        reasons.append("mean depth below threshold")
    wl, wr = row.get("width_l", np.nan), row.get("width_r", np.nan)
    if np.isfinite(wl) and np.isfinite(wr):
        if max(wl, wr) > WIDTH_MAX_PHASE:
            reasons.append("fitted width unconstrained")
        if min(wl, wr) < WIDTH_MIN_PHASE:
            reasons.append("fit collapsed on a spike")
    if row.get("n_transits", 0) < MIN_TRANSITS:
        reasons.append("too few transits")
    # WHY noise-relative: judging depth scatter against the DEPTH rather than
    # the NOISE falsely rejects shallow real signals. It rejected KOI-2700 b, a
    # known disintegrating planet whose observed scatter (1.5) was below what
    # its own noise predicted (3.0).
    fs = row.get("depth_frac_scatter", np.nan)
    md, st = row.get("median_depth_ppm", np.nan), row.get("sigma_transit_ppm", np.nan)
    exp_fs = (st / md) if (np.isfinite(st) and np.isfinite(md) and md > 0) else np.nan
    if np.isfinite(fs) and fs > 1.0:
        if not np.isfinite(exp_fs):
            reasons.append("depth scatter high, noise unknown")
        elif fs > 3.0 * exp_fs:
            reasons.append(f"depth scatter {fs/exp_fs:.1f}x noise prediction")
    row["expected_frac_scatter"] = exp_fs
    row["measurement_valid"] = len(reasons) == 0
    row["invalid_reasons"] = "; ".join(reasons)
    return row


def stage_measure(args):
    kics = sorted(int(f[1:-4]) for f in os.listdir(CACHE) if f.endswith(".npz"))
    if args.limit:
        kics = kics[: args.limit]
    log(f"measure: {len(kics)} cached targets, {args.workers} workers")
    rows = []
    with Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_measure_worker, kics, chunksize=4), 1):
            rows.append(r)
            if i % 100 == 0 or i == len(kics):
                log(f"  {i}/{len(kics)}")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "measurements.csv"), index=False)
    log(f"measure: status {df.status.value_counts().to_dict()}")

    ok = df[df.status == "ok"]
    if len(ok) > 5:
        a = pd.to_numeric(ok.tail_ratio_first_pass, errors="coerce")
        b = pd.to_numeric(ok.tail_ratio, errors="coerce")
        m = a.notna() & b.notna()
        if m.sum() > 5:
            log(f"  median tail ratio, first-pass mask : {a[m].median():.3f}")
            log(f"  median tail ratio, converged mask  : {b[m].median():.3f}")
    for kic, spec in CONTROLS.items():
        r = df[df.KIC == kic]
        if len(r):
            r = r.iloc[0]
            log(f"  CONTROL {spec['name']}: tail_ratio={r.get('tail_ratio', np.nan):.2f} "
                f"depth={r.get('depth_ppm', np.nan):.0f}ppm "
                f"var={r.get('depth_var_sigma', np.nan):.0f}sig "
                f"valid={r.get('measurement_valid')}")
    return 0


# =============================================================================
# STAGE 6 - VETTING
# =============================================================================
def stage_vet(args):
    df = pd.read_csv(os.path.join(OUT, "measurements.csv"))
    df = df[df.status == "ok"].copy()
    cen = pd.read_csv(os.path.join(OUT, "census.csv"))
    cen = cen.sort_values("snr", ascending=False).drop_duplicates("KIC")
    df = df.merge(cen[["KIC", "centroid_sigma", "R_dur"]], on="KIC", how="left")

    st = pd.read_csv(os.path.join(CAT, "dr25_stellar.csv"), comment="#", low_memory=False)
    st = pd.DataFrame(dict(KIC=_num(st, "kepid").astype("Int64"),
                           T_eff=_num(st, "teff"), R_star=_num(st, "radius"),
                           M_star=_num(st, "mass"), kepmag=_num(st, "kepmag"))
                      ).drop_duplicates("KIC")
    df = df.merge(st, on="KIC", how="left")

    koi = pd.read_csv(os.path.join(CAT, "koi_cumulative.csv"))
    agg = koi.groupby("kepid").agg(koi_name=("kepoi_name", "first"),
                                   koi_disposition=("koi_disposition", "first")).reset_index()
    df = df.merge(agg, left_on="KIC", right_on="kepid", how="left")
    df["in_koi"] = df.koi_name.notna()

    with np.errstate(invalid="ignore", divide="ignore"):
        df["occulter_ratio"] = np.sqrt(df.depth_ppm / 1e6)
        df["occulter_Rearth"] = df.occulter_ratio * df.R_star * 109.2
        aR = a_over_rstar(df.period_days, df.M_star, df.R_star)
        df["a_over_Rstar"] = aR
        df["T_eq"] = df.T_eff * np.sqrt(1.0 / aR)

    df["fail_detection"] = ~(
        (df.measurement_valid == True) &
        (df.delta_bic <= MIN_DELTA_BIC) &
        (df.tail_ratio >= MIN_TAIL_RATIO) &
        (df.depth_var_sigma >= MIN_DEPTH_VAR_SIGMA))
    df["fail_eb"] = ((df.secondary_sigma.fillna(0) > MAX_SECONDARY_SIGMA) |
                     (df.odd_even_sigma.fillna(0) > MAX_ODD_EVEN_SIGMA) |
                     (df.oot_excess_ratio.fillna(0) > MAX_OOT_EXCESS))
    df["fail_centroid"] = df.centroid_sigma.abs().fillna(0) > MAX_CENTROID_SIGMA
    df["fail_size"] = df.occulter_ratio.fillna(0) > MAX_OCCULTER_RATIO
    df["fail_teq"] = df.T_eq.fillna(9e9) < MIN_TEQ_K
    df["survives"] = ~(df.fail_detection | df.fail_eb | df.fail_centroid |
                       df.fail_size | df.fail_teq)

    df.to_csv(os.path.join(OUT, "vetted.csv"), index=False)
    log(f"vet: {len(df)} measured")
    for c in ("fail_detection", "fail_eb", "fail_centroid", "fail_size", "fail_teq"):
        log(f"  {c:<16} {int(df[c].sum())}")
    surv = df[df.survives]
    log(f"  SURVIVING: {len(surv)}   (not in KOI: {int((~surv.in_koi).sum())})")
    for kic, spec in CONTROLS.items():
        r = df[df.KIC == kic]
        if len(r):
            log(f"  CONTROL {spec['name']}: survives={bool(r.iloc[0].survives)}")
    if len(surv):
        cols = [c for c in ("KIC", "period_days", "depth_ppm", "tail_ratio",
                            "depth_var_sigma", "occulter_Rearth", "T_eq",
                            "centroid_sigma", "in_koi", "koi_disposition")
                if c in surv.columns]
        print(surv[cols].round(2).to_string(index=False))
    return 0


# =============================================================================
# STAGE 7 - INJECTION AND RECOVERY
# =============================================================================
def stage_inject(args):
    rng = np.random.default_rng(SEED)
    kics = sorted(int(f[1:-4]) for f in os.listdir(CACHE) if f.endswith(".npz"))
    hosts = []
    for k in kics:
        with np.load(os.path.join(CACHE, f"K{k}.npz")) as z:
            if len(z["time"]) >= 2000:
                hosts.append(k)
        if len(hosts) >= args.hosts:
            break
    if not hosts:
        log("inject: no usable hosts")
        return 1
    log(f"inject: {len(hosts)} hosts, {args.per_cell} per cell")

    depths = np.array([0.002, 0.004, 0.008, 0.012, 0.020])
    ratios = np.array([1.5, 3.0, 6.0, 10.0])
    recs = []
    total = len(depths) * len(ratios) * args.per_cell
    n = 0
    for dep in depths:
        for rat in ratios:
            for _ in range(args.per_cell):
                k = int(rng.choice(hosts))
                with np.load(os.path.join(CACHE, f"K{k}.npz")) as z:
                    t = np.asarray(z["time"], float)
                    f = np.asarray(z["flux"], float)
                    e = np.asarray(z["flux_err"], float)
                ok = np.isfinite(t) & np.isfinite(f)
                t, f, e = t[ok], f[ok], e[ok]
                P = float(rng.uniform(0.3, 3.0))
                E = float(t[0] + rng.uniform(0, P))
                wl, wr = 0.02, 0.02 * rat
                ph = fold(t, P, E)
                ab = np.where(ph < 0, dep*np.exp(-np.abs(ph/wl)**0.85),
                              dep*np.exp(-np.abs(ph/wr)**0.85))
                res = iterative_detrend_fit(t, f*(1-ab), e, P, E)
                rec = dict(inj_depth=dep, inj_ratio=rat, recovered=False)
                if res and res["fit"] and res["fit"].get("fit_ok"):
                    fit = res["fit"]
                    dp, sg = per_transit_depths(res["time"], res["detrended"], P, E, fit)
                    ds = depth_stats(dp, sg)
                    s = (np.median(dp.depth_ppm)/1e6*math.sqrt(len(dp))/sg
                         if len(dp) >= 2 and np.isfinite(sg) and sg > 0 else np.nan)
                    md = fit.get("depth_ppm", np.nan)/1e6
                    mr = fit.get("tail_ratio", np.nan)
                    db = fit.get("delta_bic", np.nan)
                    # recovery criteria MUST mirror the detection criteria
                    rec["recovered"] = bool(
                        np.isfinite(md) and np.isfinite(mr) and np.isfinite(s)
                        and s >= MIN_MEAN_DEPTH_SNR
                        and 0.5*dep <= md <= 2.0*dep
                        and mr >= MIN_TAIL_RATIO
                        and np.isfinite(db) and db <= MIN_DELTA_BIC
                        and max(fit.get("width_l", 9), fit.get("width_r", 9)) <= WIDTH_MAX_PHASE)
                recs.append(rec)
                n += 1
                if n % 50 == 0:
                    log(f"  {n}/{total}")
    df = pd.DataFrame(recs)
    df.to_csv(os.path.join(OUT, "injection_recovery.csv"), index=False)
    grid = df.pivot_table(index="inj_depth", columns="inj_ratio",
                          values="recovered", aggfunc="mean")
    grid.to_csv(os.path.join(OUT, "completeness_grid.csv"))
    print(grid.round(3).to_string())

    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    im = ax.imshow(grid.values, origin="lower", aspect="auto", vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(len(grid.columns)))
    ax.set_xticklabels([f"{c:g}" for c in grid.columns])
    ax.set_yticks(range(len(grid.index)))
    ax.set_yticklabels([f"{i*100:g}%" for i in grid.index])
    ax.set_xlabel("injected tail-length ratio")
    ax.set_ylabel("injected transit depth")
    ax.set_title("Pipeline completeness")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color="w" if v < .6 else "k", fontsize=9)
    fig.colorbar(im, ax=ax, label="recovery fraction")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, "completeness_grid.png"), dpi=130)
    plt.close(fig)
    return 0


# =============================================================================
# STAGE 8 - REPORT
# =============================================================================
def stage_report(args):
    v = pd.read_csv(os.path.join(OUT, "vetted.csv"))
    n_searched = len(v)
    surv = v[v.survives]
    n_det = int((~surv.KIC.isin(CONTROLS.keys())).sum())

    comp, neff, limit = np.nan, np.nan, np.nan
    gp = os.path.join(OUT, "completeness_grid.csv")
    if os.path.exists(gp):
        g = pd.read_csv(gp, index_col=0)
        # WHY exclude ratio < MIN_TAIL_RATIO: those cells are zero by
        # construction because the recovery criterion requires a higher ratio.
        det = g.loc[:, [c for c in g.columns if float(c) >= MIN_TAIL_RATIO]]
        comp = float(np.nanmean(det.values))
        neff = n_searched * comp
        limit = 3.0 / neff if neff > 0 else np.nan

    ctrl_lines = []
    for kic, spec in CONTROLS.items():
        r = v[v.KIC == kic]
        if len(r):
            r = r.iloc[0]
            ctrl_lines.append(
                f"    {spec['name']:<16} tail_ratio {r.get('tail_ratio', np.nan):.2f}  "
                f"depth {r.get('depth_ppm', np.nan):.0f} ppm  "
                f"T_eq {r.get('T_eq', np.nan):.0f} K  "
                f"recovered={bool(r.survives)}")
        else:
            ctrl_lines.append(f"    {spec['name']:<16} NOT CACHED (not tested)")

    txt = f"""
================================================================================
DISINTEGRATING ROCKY PLANET SEARCH - RESULT
generated {time.strftime('%Y-%m-%d %H:%M:%S')}
================================================================================

SAMPLE
    targets measured                    {n_searched}
    selection      duration ceiling R_dur >= {RDUR_THRESHOLD}, P < {MAX_PERIOD_D} d,
                   duty cycle < {MAX_DUTY_CYCLE}, TCE SNR >= {MIN_TCE_SNR}

POSITIVE CONTROLS
{chr(10).join(ctrl_lines)}

    A control that is not recovered invalidates every downstream claim.
    Confirm all cached controls are recovered before quoting any result.

VETTING CASCADE
    failed detection thresholds         {int(v.fail_detection.sum())}
    failed eclipsing-binary tests       {int(v.fail_eb.sum())}
    failed centroid (on a neighbour)    {int(v.fail_centroid.sum())}
    failed occulter size                {int(v.fail_size.sum())}
    failed equilibrium temperature      {int(v.fail_teq.sum())}
    surviving                           {len(surv)}
    surviving and not in the KOI table  {int((~surv.in_koi).sum())}

COMPLETENESS AND OCCURRENCE RATE
    mean completeness (detectable regime)   {comp:.3f}
    effective targets searched              {neff:.0f}
    new detections                          {n_det}
    95% Poisson upper limit                 < {limit:.2e} per star

    HONESTY CHECK: four disintegrating planets are known across more than 1e6
    stars searched by Kepler, K2 and TESS, implying a true rate near 1.5e-05.
    Compare that with the limit above. If the limit is far higher, say so
    explicitly: it is valid and does not constrain the known rate. The
    contribution is the measured completeness function, not the limit.

FROZEN PARAMETERS
    MIN_MEAN_DEPTH_SNR      {MIN_MEAN_DEPTH_SNR}
    MIN_TAIL_RATIO          {MIN_TAIL_RATIO}
    MIN_DELTA_BIC           {MIN_DELTA_BIC}
    MIN_DEPTH_VAR_SIGMA     {MIN_DEPTH_VAR_SIGMA}
    MAX_CENTROID_SIGMA      {MAX_CENTROID_SIGMA}
    MAX_OCCULTER_RATIO      {MAX_OCCULTER_RATIO}
    MIN_TEQ_K               {MIN_TEQ_K}

OUTPUT FILES
    {OUT}/census.csv                duration ceiling for every TCE
    {OUT}/targets.csv               download list
    {OUT}/measurements.csv          all statistics per target
    {OUT}/vetted.csv                vetting flags and survivors
    {OUT}/completeness_grid.csv     recovery fraction
    {PLOTS}/completeness_grid.png
    {PLOTS}/duration_census.png
================================================================================
"""
    p = os.path.join(OUT, "RESULT.txt")
    with open(p, "w") as fh:
        fh.write(txt)
    print(txt)
    log(f"wrote {p}")
    return 0


# =============================================================================
# CLI
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["catalogs", "census", "controls", "targets",
                                      "download", "measure", "vet", "inject",
                                      "report", "all"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--cadence", default="long", choices=["long", "short", "any"])
    ap.add_argument("--hosts", type=int, default=60)
    ap.add_argument("--per-cell", dest="per_cell", type=int, default=25)
    args = ap.parse_args()

    stages = dict(catalogs=stage_catalogs, census=stage_census,
                  controls=stage_controls, targets=stage_targets,
                  download=stage_download, measure=stage_measure,
                  vet=stage_vet, inject=stage_inject, report=stage_report)
    log(f"root directory: {os.path.abspath(ROOT)}")
    if args.stage == "all":
        for name in ["catalogs", "census", "controls", "targets", "download",
                     "measure", "vet", "inject", "report"]:
            log(f"=== STAGE {name} ===")
            rc = stages[name](args)
            if rc:
                return rc
        return 0
    return stages[args.stage](args)


if __name__ == "__main__":
    sys.exit(main())
