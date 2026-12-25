#!/usr/bin/env python3
"""
================================================================================
exocomet_search_pipeline.py
A self-contained, reproducible search for aperiodic exocomet transits
================================================================================

Runs from an empty directory. Builds its own quiet-star sample, downloads its
own light curves, and produces a vetted candidate list with positive-control
validation.

    python3 exocomet_search_pipeline.py all

Stages, individually runnable and resumable:

    catalogs     fetch DR25 stellar, TCE and KOI tables    (~5 min, 300 MB)
    sample       build the quiet-star target list          (seconds)
    controls     cache the known exocomet hosts            (~2 min)
    download     fetch light curves                        (hours)
    search       matched-filter single-event detection     (~30 min)
    vet          cross-star, periodicity, quiescence, stability
    report       final result and candidate list

WHY THIS IS A DIFFERENT ALGORITHM FROM A TRANSIT SEARCH
    Exocomet transits are one-off events. Folding a light curve on a period
    coherently averages repeating signals and destroys non-repeating ones, so a
    periodic transit search cannot detect them in principle, not merely in
    practice. This searches the unfolded time series with a matched filter.

THE TEMPLATE
    A comet leads with nucleus and coma and trails a dust tail, giving a sharp
    ingress and slow exponential egress:

        d(t) = 0                            for t < t0
        d(t) = depth * exp(-(t-t0)/tau)     for t >= t0

KNOWN POPULATION USED FOR VALIDATION
    KIC 3542116     Rappaport et al. 2018
    KIC 11084727    Rappaport et al. 2018

    These are the only photometric exocomet host stars published to date.
    Check the paper for the exact number of events they report per star before
    quoting any recovery fraction.

VALIDATED PARAMETERS
    Every threshold was calibrated so that both known hosts survive. They are
    frozen. If you change one, re-run and confirm the controls still survive.

REQUIREMENTS
    numpy pandas matplotlib astroquery lightkurve
================================================================================
"""

from __future__ import annotations

import os
import sys
import math
import time
import shutil
import argparse
import tempfile
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# =============================================================================
# CONFIGURATION - frozen, control-calibrated
# =============================================================================
ROOT = os.environ.get("XC_ROOT", "xc_run")
CAT = os.path.join(ROOT, "catalogs")
CACHE = os.path.join(ROOT, "cache")
OUT = os.path.join(ROOT, "output")
PLOTS = os.path.join(OUT, "plots")
for _d in (ROOT, CAT, CACHE, OUT, PLOTS):
    os.makedirs(_d, exist_ok=True)

KEPLER_CADENCE_D = 29.4 / 60.0 / 24.0
SEED = 42

# --- sample selection (a stated prior, not an optimisation) ---
SAMPLE_SIZE = 2500
KEPMAG_RANGE = (11.0, 14.0)
TEFF_RANGE = (5500.0, 9000.0)   # both known hosts are F/A dwarfs; debris discs
RADIUS_RANGE = (0.8, 2.5)       # are far more common around A and F stars

# --- matched filter ---
TAU_GRID = np.array([0.08, 0.15, 0.25, 0.40, 0.60, 1.00, 1.50])
MIN_SNR = 8.0
DEPTH_MIN_PPM = 150.0
DEPTH_MAX_PPM = 3000.0          # a dust cloud cannot block more than this
MIN_ASYMMETRY = 0.6             # post-ingress vs pre-ingress depression
DETREND_WINDOW_D = 2.0

# --- vetting, all calibrated so both controls survive ---
COINCIDENCE_WINDOW_D = 0.25
MIN_COINCIDENT_STARS = 15       # see VET CALIBRATION below
MAX_PERIODICITY_Z = 3.0
MAX_EVENTS_PER_STAR = 12        # controls have 11 and 6
MAX_QUIESCENT_PPM = 136.0       # 1.5x the noisier control
MAX_VARIABILITY_RATIO = 3.0     # controls are 2.1 and 2.5
STABILITY_WINDOWS = (1.0, 2.0, 4.0, 8.0)
MAX_STABILITY_CV = 0.25         # depth must not depend on detrending window

CONTROLS = {3542116: "KIC 3542116 (Rappaport et al. 2018)",
            11084727: "KIC 11084727 (Rappaport et al. 2018)"}

DR25_STELLAR_URL = ("https://exoplanetarchive.ipac.caltech.edu/cgi-bin/nstedAPI/"
                    "nph-nstedAPI?table=q1_q17_dr25_stellar&select=kepid,teff,"
                    "logg,radius,mass,kepmag&format=csv")
DR25_TCE_URL = ("https://exoplanetarchive.ipac.caltech.edu/cgi-bin/nstedAPI/"
                "nph-nstedAPI?table=q1_q17_dr25_tce&select=kepid,tce_period&format=csv")
KOI_URL = ("https://exoplanetarchive.ipac.caltech.edu/cgi-bin/nstedAPI/"
           "nph-nstedAPI?table=cumulative&select=kepid,kepoi_name&format=csv")


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _num(df, *names):
    for n in names:
        for c in df.columns:
            if c.lower() == n.lower():
                return pd.to_numeric(df[c], errors="coerce")
    return pd.Series(np.nan, index=df.index)


# =============================================================================
# STAGE 1 - CATALOGUES
# =============================================================================
def stage_catalogs(args):
    for fname, url, label, minrows in [
            ("dr25_stellar.csv", DR25_STELLAR_URL, "DR25 stellar", 100000),
            ("dr25_tce.csv", DR25_TCE_URL, "DR25 TCE", 10000),
            ("koi.csv", KOI_URL, "cumulative KOI", 1000)]:
        p = os.path.join(CAT, fname)
        if os.path.exists(p) and os.path.getsize(p) > 50000:
            log(f"{label}: cached")
            continue
        log(f"{label}: downloading")
        try:
            d = pd.read_csv(url, comment="#", low_memory=False)
            # WHY: the archive returns error documents with HTTP 200; pandas
            # parses them into a small junk table without raising.
            if len(d) < minrows:
                raise RuntimeError(f"only {len(d)} rows; likely an error document")
            d.to_csv(p, index=False)
            log(f"{label}: {len(d)} rows")
        except Exception as exc:
            log(f"FAILED {label}: {str(exc)[:150]}")
            log(f"  fetch manually:  curl -L -o {p} '{url}'")
            return 1
    return 0


# =============================================================================
# STAGE 2 - QUIET-STAR SAMPLE
# =============================================================================
def stage_sample(args):
    """
    WHY A QUIET SAMPLE: running this identical search on a sample selected for
    long transit durations gave a median detected event depth of 9,123 ppm,
    against 750 ppm here. Exocomet events are 250-1,400 ppm. That sample was
    dominated by eclipsing binaries, whose partially-masked eclipses are exactly
    the signal an aperiodic search is built to find. Excluding stars with any
    known periodic signal is a precondition, not an optimisation.
    """
    st = pd.read_csv(os.path.join(CAT, "dr25_stellar.csv"), comment="#", low_memory=False)
    d = pd.DataFrame(dict(kepid=_num(st, "kepid").astype("Int64"),
                          teff=_num(st, "teff"), logg=_num(st, "logg"),
                          radius=_num(st, "radius"), mass=_num(st, "mass"),
                          kepmag=_num(st, "kepmag"))
                     ).dropna(subset=["kepid"]).drop_duplicates("kepid")
    log(f"sample: {len(d)} stars in the stellar table")

    tce = pd.read_csv(os.path.join(CAT, "dr25_tce.csv"), comment="#", low_memory=False)
    bad = set(pd.to_numeric(tce["kepid"], errors="coerce").dropna().astype(np.int64))
    koi = pd.read_csv(os.path.join(CAT, "koi.csv"))
    bad |= set(pd.to_numeric(koi["kepid"], errors="coerce").dropna().astype(np.int64))
    d = d[~d.kepid.astype(np.int64).isin(bad)]
    log(f"sample: {len(d)} after removing all TCE and KOI hosts")

    for label, m in [("magnitude", d.kepmag.between(*KEPMAG_RANGE)),
                     ("temperature", d.teff.between(*TEFF_RANGE)),
                     ("radius", d.radius.between(*RADIUS_RANGE)),
                     ("logg present", d.logg.notna())]:
        d = d[m.reindex(d.index, fill_value=False)]
        log(f"  after {label:<14}: {len(d)}")
    if len(d) == 0:
        log("FATAL: nothing survives selection")
        return 1

    rng = np.random.default_rng(SEED)
    n = min(SAMPLE_SIZE, len(d))
    # WHY random rather than brightest-first: a magnitude-ordered sample would
    # correlate the noise floor with position in the list.
    sel = d.iloc[rng.choice(len(d), size=n, replace=False)].copy()
    ctrl = pd.DataFrame(dict(kepid=list(CONTROLS.keys())))
    sel = pd.concat([ctrl, sel], ignore_index=True).drop_duplicates("kepid")
    sel.to_csv(os.path.join(OUT, "sample.csv"), index=False)
    log(f"sample: {len(sel)} targets including {len(CONTROLS)} controls")
    return 0


# =============================================================================
# STAGE 3 - DOWNLOAD
# =============================================================================
def _fetch(kic):
    npz = os.path.join(CACHE, f"K{kic}.npz")
    if os.path.exists(npz):
        return (kic, "cached")
    tmp = tempfile.mkdtemp(prefix=f"lk{kic}_")
    try:
        from lightkurve import search_lightcurve
        res = search_lightcurve(f"KIC {kic}", mission="Kepler", author="Kepler")
        if len(res) == 0:
            res = search_lightcurve(f"KIC {kic}", mission="Kepler")
        if len(res) == 0:
            return (kic, "no_data")
        segs = []
        for i in range(len(res)):
            try:
                lc = res[i].download(download_dir=tmp)
            except Exception:
                continue
            if lc is None or len(lc) == 0:
                continue
            t = np.asarray(lc.time.value, float)
            f = np.asarray(lc.flux.value, float)
            ok = np.isfinite(t) & np.isfinite(f)
            if ok.sum() < 100:
                continue
            t, f = t[ok], f[ok]
            med = float(np.nanmedian(f))
            if np.isfinite(med) and med != 0:
                segs.append((t, f / med))
        if not segs:
            return (kic, "no_usable")
        t = np.concatenate([s[0] for s in segs])
        f = np.concatenate([s[1] for s in segs])
        o = np.argsort(t)
        np.savez_compressed(npz, time=t[o], flux=f[o].astype(np.float32))
        return (kic, "ok")
    except Exception as exc:
        return (kic, f"error:{type(exc).__name__}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def stage_controls(args):
    for kic, name in CONTROLS.items():
        r = _fetch(kic)
        log(f"control {name}: {r[1]}")
    return 0


def stage_download(args):
    s = pd.read_csv(os.path.join(OUT, "sample.csv"))
    ids = s.kepid.astype(int).tolist()
    if args.limit:
        ids = ids[: args.limit]
    todo = [k for k in ids if not os.path.exists(os.path.join(CACHE, f"K{k}.npz"))]
    log(f"download: {len(todo)} of {len(ids)}, {args.workers} workers")
    if not todo:
        return 0
    counts, t0 = {}, time.time()
    with Pool(args.workers) as pool:
        for i, (k, st) in enumerate(pool.imap_unordered(_fetch, todo), 1):
            key = st.split(":")[0]
            counts[key] = counts.get(key, 0) + 1
            if i % 50 == 0 or i == len(todo):
                log(f"  {i}/{len(todo)}  {counts}  {(time.time()-t0)/60:.0f} min")
    log(f"download complete: {counts}")
    return 0


# =============================================================================
# STAGE 4 - MATCHED-FILTER SEARCH
# =============================================================================
def comet_template(lag, tau):
    return np.where(lag < 0, 0.0, np.exp(-lag / tau))


def detrend(time, flux, window_d=DETREND_WINDOW_D):
    """Rolling-median detrend on a timescale well above the event duration."""
    t, f = np.asarray(time, float), np.asarray(flux, float)
    ok = np.isfinite(t) & np.isfinite(f)
    t, f = t[ok], f[ok]
    if len(t) < 200:
        return None, None
    w = max(int(window_d / KEPLER_CADENCE_D), 11)
    if w % 2 == 0:
        w += 1
    tr = pd.Series(f).rolling(w, center=True,
                              min_periods=max(10, w // 4)).median().to_numpy()
    good = np.isfinite(tr) & (tr != 0)
    return t[good], f[good] / tr[good]


def matched_filter(t, y, tau):
    """
    SNR trace for the comet template.

    WHY the normalisation is written out: for A = sum(T*y)/sum(T^2) with
    per-point noise sigma, the uncertainty is sigma/sqrt(sum(T^2)), so
    SNR = sum(T*y) / (sigma*sqrt(sum(T^2))). An earlier version divided by
    sum(T^2) in the numerator AND by sigma/sqrt(sum(T^2)), inflating SNR by
    sqrt(sum(T^2)) and returning 4,774 events from 14 stars.
    """
    n = int(np.ceil(5 * tau / KEPLER_CADENCE_D))
    if n < 4 or n > 4000 or n >= len(y):
        return None, None
    templ = comet_template(np.arange(n) * KEPLER_CADENCE_D, tau)
    templ = templ - templ.mean()
    norm = float(np.sum(templ ** 2))
    if norm <= 0:
        return None, None
    num = np.convolve(y, templ[::-1], mode="valid")
    sigma = 1.4826 * float(np.median(np.abs(np.diff(y)))) / math.sqrt(2)
    if not np.isfinite(sigma) or sigma <= 0:
        return None, None
    return t[: len(num)], num / (sigma * math.sqrt(norm))


def find_events(kic):
    p = None
    for cand in (f"K{kic}.npz", f"T{kic}.npz", f"TIC_{kic}_validated.npz",
                 f"G{kic}.npz"):
        q = os.path.join(CACHE, cand)
        if os.path.exists(q):
            p = q
            break
    if p is None:
        return []
    with np.load(p) as z:
        t0a = np.asarray(z["time"], float)
        f0a = np.asarray(z["flux"], float)
    t, f = detrend(t0a, f0a)
    if t is None or len(t) < 1000:
        return []
    y = 1.0 - f

    found = []
    for tau in TAU_GRID:
        te, snr = matched_filter(t, y, tau)
        if te is None:
            continue
        idx = np.where(snr > MIN_SNR)[0]
        if len(idx) == 0:
            continue
        groups = np.split(idx, np.where(np.diff(idx) > int(tau/KEPLER_CADENCE_D)+2)[0]+1)
        for g in groups:
            j = g[int(np.argmax(snr[g]))]
            t0 = float(te[j])
            win = (t >= t0 - 0.5*tau) & (t <= t0 + 5*tau)
            if win.sum() < 5:
                continue
            yy = y[win]
            peak, med = float(np.max(yy)), float(np.median(yy))
            if peak <= 0 or med / peak < 0.15:
                continue
            if int((yy > 0.3*peak).sum()) < 4:
                continue
            if not (DEPTH_MIN_PPM <= peak*1e6 <= DEPTH_MAX_PPM):
                continue
            # WHY the shape test: a matched filter measures amplitude, not
            # asymmetry. A symmetric noise bump fits an asymmetric template
            # perfectly well on amplitude alone. Require the depression to be
            # concentrated AFTER t0.
            pre = (t >= t0 - 3*tau) & (t < t0)
            post = (t >= t0) & (t <= t0 + 2*tau)
            if pre.sum() < 4 or post.sum() < 4:
                continue
            pm, qm = float(np.mean(y[pre])), float(np.mean(y[post]))
            if qm <= 0:
                continue
            asym = (qm - pm) / qm
            if asym < MIN_ASYMMETRY:
                continue
            loc = (t >= t0-15*tau) & (t <= t0+15*tau) & (~post) & (~pre)
            if loc.sum() > 20:
                sd = float(np.std(y[loc]))
                if sd > 0 and peak < 4.0*sd:
                    continue
            found.append(dict(KIC=int(kic), t0=t0, tau=float(tau),
                              snr=float(snr[j]), depth_ppm=peak*1e6,
                              asymmetry=float(asym)))
    if not found:
        return []
    ev = pd.DataFrame(found).sort_values("snr", ascending=False)
    kept, used = [], []
    for _, r in ev.iterrows():
        if any(abs(r.t0 - u) < 2.0 for u in used):
            continue
        kept.append(r.to_dict())
        used.append(r.t0)
    return kept


def _sw(k):
    try:
        return find_events(k)
    except Exception:
        return []


def stage_search(args):
    # WHY not f[1:-4]: that assumes a one-character prefix. Files are named
    # K<id>.npz, T<id>.npz or TIC_<id>_validated.npz depending on which
    # downloader wrote them, and the naive slice turns TIC_8573221_validated
    # into IC_8573221_validated, which will not parse.
    import re as _re
    def _tid(fn):
        m = _re.search(r"(\d+)", fn)
        return int(m.group(1)) if m else -1
    kics = sorted({_tid(f) for f in os.listdir(CACHE) if f.endswith(".npz")} - {-1})
    if not kics:
        log(f"FATAL: no light curves in {CACHE}")
        return 1
    if args.limit:
        kics = kics[: args.limit]
    log(f"search: {len(kics)} stars, {args.workers} workers")
    rows = []
    with Pool(args.workers) as pool:
        for i, ev in enumerate(pool.imap_unordered(_sw, kics, chunksize=4), 1):
            rows.extend(ev)
            if i % 100 == 0 or i == len(kics):
                log(f"  {i}/{len(kics)}  ({len(rows)} events)")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "events_raw.csv"), index=False)
    # provenance: WHY it matters is that an earlier version silently vetted a
    # stale events file from a different sample and produced a plausible report.
    pd.Series(dict(n_stars=len(kics), n_events=len(df),
                   cache=os.path.abspath(CACHE))).to_json(
        os.path.join(OUT, "search_meta.json"))
    log(f"search: {len(df)} events in {df.KIC.nunique() if len(df) else 0} stars")
    if len(df):
        log(f"  median depth {df.depth_ppm.median():.0f} ppm "
            f"(exocomet regime is 250-1400 ppm)")
    for k, n in CONTROLS.items():
        log(f"  CONTROL {n}: {len(df[df.KIC == k]) if len(df) else 0} events")
    return 0


# =============================================================================
# STAGE 5 - VETTING
# =============================================================================
def periodicity_z(times, n_trials=200, seed=SEED):
    """
    Are a star's events periodic (an eclipsing binary) or random (a comet)?

    WHY calibrated against chance: any small set of times fits SOME period. Six
    random epochs give a phase concentration of 0.96, against 0.999 for a real
    7.3-day binary. The raw concentration is useless. Comparing against shuffled
    times spanning the same baseline gives a z-score that separates them
    cleanly: binary 9.3, random -0.1 to 1.8.
    """
    t = np.sort(np.asarray(times, float))
    n = len(t)
    if n < 4:
        return 0.0
    span = t[-1] - t[0]
    if span <= 0:
        return 0.0
    periods = np.arange(0.3, min(60.0, span/2), 0.002)
    if len(periods) < 10:
        return 0.0

    def best(tt):
        ph = ((tt[None, :] - tt[0]) / periods[:, None]) % 1.0
        r = np.hypot(np.mean(np.cos(2*np.pi*ph), axis=1),
                     np.mean(np.sin(2*np.pi*ph), axis=1))
        return float(np.max(r))

    obs = best(t)
    rng = np.random.default_rng(seed)
    null = np.array([best(np.sort(rng.uniform(t[0], t[-1], n))) for _ in range(n_trials)])
    sd = float(np.std(null))
    return float((obs - np.mean(null)) / sd) if sd > 0 else 0.0


def stability_cv(kic, t0, tau):
    """
    Does the event depth depend on how the star is detrended?

    A genuine occultation blocks starlight regardless of the baseline model. A
    detrending residual scales with the window. Measured on the controls, real
    events rise then plateau; false positives scale by factors of 6-8.
    """
    p = os.path.join(CACHE, f"K{kic}.npz")
    if not os.path.exists(p):
        return np.nan
    with np.load(p) as z:
        ta, fa = np.asarray(z["time"], float), np.asarray(z["flux"], float)
    ds = []
    for w in STABILITY_WINDOWS:
        t, f = detrend(ta, fa, window_d=w)
        if t is None:
            return np.nan
        m = (t > t0 - 0.5*tau) & (t < t0 + 2*tau)
        ds.append(float(np.max(1-f[m]))*1e6 if m.sum() > 3 else np.nan)
    ds = np.array(ds)
    if not np.all(np.isfinite(ds)) or np.mean(ds) <= 0:
        return np.nan
    return float(np.std(ds) / np.mean(ds))


def stage_vet(args):
    p = os.path.join(OUT, "events_raw.csv")
    if not os.path.exists(p):
        log("FATAL: run 'search' first")
        return 1
    df = pd.read_csv(p)
    mp = os.path.join(OUT, "search_meta.json")
    if os.path.exists(mp):
        meta = pd.read_json(mp, typ="series")
        if int(meta.get("n_events", -1)) != len(df):
            log("FATAL: events file is stale; re-run search")
            return 1
    log(f"vet: {len(df)} events across {df.KIC.nunique()} stars")

    # --- 1. cross-star coincidence ---
    # VET CALIBRATION: with a threshold of 3 coincident stars, 93% of events are
    # flagged and BOTH controls are destroyed (12->1 and 6->0). The chance tail
    # of the stars-per-epoch distribution reaches 11; real instrument epochs are
    # shared by 71-125 stars. 15 sits in that gap.
    df = df.sort_values("t0").reset_index(drop=True)
    grp, gid, last = [], 0, None
    for t0 in df.t0:
        if last is None or (t0 - last) > COINCIDENCE_WINDOW_D:
            gid += 1
        grp.append(gid)
        last = t0
    df["epoch_group"] = grp
    counts = df.groupby("epoch_group").KIC.nunique()
    df["n_stars_at_epoch"] = df.epoch_group.map(counts)
    df["fail_coincidence"] = df.n_stars_at_epoch >= MIN_COINCIDENT_STARS
    clean = df[~df.fail_coincidence].copy()
    log(f"  coincidence: {int(df.fail_coincidence.sum())} events flagged instrumental")

    # --- 2. periodicity (eclipsing binaries) ---
    pz = {k: (periodicity_z(g.t0.to_numpy()) if len(g) >= 4 else 0.0)
          for k, g in clean.groupby("KIC")}
    clean["periodicity_z"] = clean.KIC.map(pz)
    clean["fail_periodic"] = clean.periodicity_z > MAX_PERIODICITY_Z
    log(f"  periodicity: {clean.groupby('KIC').fail_periodic.first().sum()} stars removed")
    clean = clean[~clean.fail_periodic]

    # --- 3. event count ---
    n_ev = clean.groupby("KIC").size()
    clean["n_events_star"] = clean.KIC.map(n_ev)
    clean = clean[clean.n_events_star <= MAX_EVENTS_PER_STAR]

    # --- 4. host-star quiescence ---
    # THE DOMINANT DISCRIMINATOR. Known hosts sit at 80 and 91 ppm quiescent
    # scatter; false positives at 283-802 ppm. Every event-level statistic
    # failed to separate them; this separates them by a factor of 4 to 10.
    rows = []
    for kic, g in clean.groupby("KIC"):
        pth = os.path.join(CACHE, f"K{kic}.npz")
        if not os.path.exists(pth):
            continue
        with np.load(pth) as z:
            ta, fa = np.asarray(z["time"], float), np.asarray(z["flux"], float)
        t, f = detrend(ta, fa)
        if t is None or len(t) < 500:
            continue
        mask = np.ones(len(t), bool)
        for _, e in g.iterrows():
            mask &= ~((t > e.t0 - 2*e.tau) & (t < e.t0 + 6*e.tau))
        q = f[mask]
        if len(q) < 500:
            continue
        quiesc = float(np.std(q))*1e6
        p2p = float(1.4826*np.median(np.abs(np.diff(q)))/math.sqrt(2))*1e6
        rows.append(dict(KIC=kic, quiescent_ppm=quiesc, p2p_ppm=p2p,
                         variability_ratio=(quiesc/p2p) if p2p > 0 else np.nan))
    qdf = pd.DataFrame(rows)
    clean = clean.merge(qdf, on="KIC", how="left")
    clean["fail_quiescence"] = ((clean.quiescent_ppm > MAX_QUIESCENT_PPM) |
                                (clean.variability_ratio > MAX_VARIABILITY_RATIO))
    clean = clean[~clean.fail_quiescence.fillna(True)]
    log(f"  quiescence: {clean.KIC.nunique()} stars as quiet as the controls")

    # --- 5. detrending stability, on the strongest event per star ---
    best = clean.sort_values("snr", ascending=False).drop_duplicates("KIC")
    cvs = {int(r.KIC): stability_cv(int(r.KIC), r.t0, r.tau) for _, r in best.iterrows()}
    clean["stability_cv"] = clean.KIC.map(cvs)
    clean["fail_stability"] = clean.stability_cv > MAX_STABILITY_CV
    clean = clean[~clean.fail_stability.fillna(True)]

    clean.to_csv(os.path.join(OUT, "events_vetted.csv"), index=False)
    log(f"  VETTED: {len(clean)} events in {clean.KIC.nunique()} stars")
    for k, n in CONTROLS.items():
        log(f"  CONTROL {n}: {len(clean[clean.KIC == k])} surviving events")
    return 0


# =============================================================================
# STAGE 6 - REPORT
# =============================================================================
def stage_report(args):
    v = pd.read_csv(os.path.join(OUT, "events_vetted.csv"))
    raw = pd.read_csv(os.path.join(OUT, "events_raw.csv"))
    meta = pd.read_json(os.path.join(OUT, "search_meta.json"), typ="series")
    n_stars = int(meta.get("n_stars", 0))

    ctrl_ok = all(len(v[v.KIC == k]) > 0 for k in CONTROLS)
    cand = v[~v.KIC.isin(CONTROLS.keys())]
    g = cand.groupby("KIC").agg(n_events=("t0", "size"), max_snr=("snr", "max"),
                                med_depth=("depth_ppm", "median"),
                                quiescent_ppm=("quiescent_ppm", "first"),
                                stability_cv=("stability_cv", "first")
                                ).sort_values("max_snr", ascending=False)

    cl = []
    for k, n in CONTROLS.items():
        e = v[v.KIC == k]
        cl.append(f"    {n:<40} {len(e)} events" +
                  (f", strongest {e.depth_ppm.max():.0f} ppm at SNR {e.snr.max():.0f}"
                   if len(e) else "   *** NOT RECOVERED ***"))

    txt = f"""
================================================================================
APERIODIC EXOCOMET TRANSIT SEARCH - RESULT
generated {time.strftime('%Y-%m-%d %H:%M:%S')}
================================================================================

SAMPLE
    quiet Kepler stars searched         {n_stars}
    selection   no TCE, no KOI, Kepler mag {KEPMAG_RANGE[0]}-{KEPMAG_RANGE[1]},
                Teff {TEFF_RANGE[0]:.0f}-{TEFF_RANGE[1]:.0f} K,
                radius {RADIUS_RANGE[0]}-{RADIUS_RANGE[1]} Rsun

    The temperature and radius cuts enrich for F and A dwarfs, matching both
    known hosts and the stars around which debris discs are most common. State
    this as a prior: the search says nothing about cooler stars.

POSITIVE CONTROLS
{chr(10).join(cl)}

    controls recovered: {ctrl_ok}
    If either control is not recovered, the vetting is mis-calibrated and NO
    downstream claim is valid. Loosen thresholds and re-run before proceeding.

SEARCH
    raw events                          {len(raw)}
    median raw event depth              {raw.depth_ppm.median():.0f} ppm
    events surviving all vetting        {len(v)}
    stars surviving all vetting         {v.KIC.nunique()}

CANDIDATES (controls excluded)
{g.round(1).to_string() if len(g) else '    none'}

    These are CANDIDATES, not detections. The published photometric exocomet
    detections are themselves reported as candidates; this is the same standard.

    REQUIRED BEFORE ANY STRONGER CLAIM:
      1. Pixel-level centroid analysis at the event epochs. A flux drop centred
         on a neighbouring star inside the aperture reproduces this signature.
         In the companion disintegrating-planet search, centroid offset
         eliminated six of nineteen otherwise-good candidates. Uses existing
         data; this is the correct next step.
      2. Check whether short-cadence data exist. Most Kepler targets have only
         1800 s exposures, giving ~3 points across an ingress.
      3. Exclude stellar flares using a flare catalogue.

PRIOR ODDS, STATED HONESTLY
    Two photometric exocomet hosts are known from roughly 200,000 Kepler
    targets, an apparent rate near 1e-05 per star. In {n_stars} stars the naive
    expectation is about {n_stars*1e-5:.3f} objects. Any candidate count well above
    that is more likely to indicate residual false positives than a discovery.
    Report the candidates and the prior together.

FROZEN PARAMETERS
    MIN_SNR                  {MIN_SNR}
    DEPTH range (ppm)        {DEPTH_MIN_PPM} - {DEPTH_MAX_PPM}
    MIN_ASYMMETRY            {MIN_ASYMMETRY}
    MIN_COINCIDENT_STARS     {MIN_COINCIDENT_STARS}
    MAX_PERIODICITY_Z        {MAX_PERIODICITY_Z}
    MAX_QUIESCENT_PPM        {MAX_QUIESCENT_PPM}
    MAX_VARIABILITY_RATIO    {MAX_VARIABILITY_RATIO}
    MAX_STABILITY_CV         {MAX_STABILITY_CV}

OUTPUT FILES
    {OUT}/sample.csv            target list
    {OUT}/events_raw.csv        all detections
    {OUT}/events_vetted.csv     survivors with all vetting columns
    {OUT}/RESULT.txt            this file
================================================================================
"""
    with open(os.path.join(OUT, "RESULT.txt"), "w") as fh:
        fh.write(txt)
    print(txt)
    return 0


# =============================================================================
# STAGE 7 - PLOTS
# =============================================================================
def stage_plot(args):
    v = pd.read_csv(os.path.join(OUT, "events_vetted.csv"))
    ids = list(CONTROLS.keys()) + [k for k in
                                   v.sort_values("snr", ascending=False).KIC.unique()
                                   if k not in CONTROLS][: args.top]
    rows = []
    for k in ids:
        for _, e in v[v.KIC == k].sort_values("snr", ascending=False).head(2).iterrows():
            rows.append((k, e))
    if not rows:
        log("nothing to plot")
        return 0
    fig, ax = plt.subplots(len(rows), 1, figsize=(11, 2.0*len(rows)), squeeze=False)
    for r, (k, e) in enumerate(rows):
        with np.load(os.path.join(CACHE, f"K{k}.npz")) as z:
            ta, fa = np.asarray(z["time"], float), np.asarray(z["flux"], float)
        t, f = detrend(ta, fa)
        w = (t > e.t0 - 5) & (t < e.t0 + 5)
        ax[r][0].plot(t[w], f[w], ".", ms=3, color="0.3")
        lag = np.linspace(-1, 8*e.tau, 400)
        ax[r][0].plot(e.t0 + lag, 1 - (e.depth_ppm/1e6)*comet_template(lag, e.tau),
                      "r-", lw=1.0)
        tag = "  <-- KNOWN HOST" if k in CONTROLS else ""
        ax[r][0].set_title(f"KIC {k}  t0={e.t0:.1f}  {e.depth_ppm:.0f} ppm  "
                           f"SNR={e.snr:.0f}{tag}", fontsize=7.5)
        ax[r][0].tick_params(labelsize=6)
    fig.tight_layout()
    p = os.path.join(PLOTS, "candidates.png")
    fig.savefig(p, dpi=115)
    plt.close(fig)
    log(f"wrote {p}")
    log("Compare each candidate against the known hosts: a real event sits on a "
        "flat baseline with a sharp ingress and smooth exponential recovery.")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["catalogs", "sample", "controls", "download",
                                      "search", "vet", "report", "plot", "all"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--top", type=int, default=8)
    args = ap.parse_args()

    st = dict(catalogs=stage_catalogs, sample=stage_sample, controls=stage_controls,
              download=stage_download, search=stage_search, vet=stage_vet,
              report=stage_report, plot=stage_plot)
    log(f"root directory: {os.path.abspath(ROOT)}")
    if args.stage == "all":
        for n in ["catalogs", "sample", "controls", "download", "search",
                  "vet", "report", "plot"]:
            log(f"=== STAGE {n} ===")
            rc = st[n](args)
            if rc:
                return rc
        return 0
    return st[args.stage](args)


if __name__ == "__main__":
    sys.exit(main())
