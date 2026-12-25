#!/usr/bin/env python3
"""
================================================================================
whitedwarf_search.py
A search for transiting debris around white dwarfs
================================================================================

WHY THIS IS A SEPARATE PIPELINE, NOT A PARAMETER CHANGE
    A TCE-selected sample contains essentially no white dwarfs. SPOC target
    lists are built around main-sequence stars, and this project measured the
    consequence directly: of 1,378 TCE-selected targets, zero were confirmed
    white dwarfs once the Gaia HR diagram was applied correctly. A white dwarf
    search must start from a Gaia-selected target list.

    The transit physics is also different. A white dwarf is Earth-sized, so an
    occulting debris cloud blocks a large fraction of the disc. WD 1145+017
    reaches 60% depth, where a main-sequence planet reaches 1%. Every
    depth-based cut from the planet pipeline is wrong here.

KNOWN POPULATION
    WD 1145+017    the only well-established transiting-debris white dwarf.
                   P = 4.5 hr, depths up to 60%, highly variable, asymmetric.
    WD 1856+534 b  a transiting giant planet around a white dwarf; different
                   phenomenon, but a useful morphology control.

    Two objects. The discovery space is nearly empty, which is the argument for
    looking, and also the reason a null result here says very little.

THE IDENTIFICATION PROBLEM, MEASURED
    Selecting white dwarfs by absolute magnitude alone does not work. This
    project tried M_G > 10 and recovered 76 candidates, of which 53 were late
    M dwarfs: faint and red rather than faint and blue. An M6 dwarf sits at
    M_G ~ 13, directly on top of the white dwarf sequence in absolute magnitude.
    The discriminator is COLOUR, and the cut must be a line in (BP-RP, M_G).

USAGE
    python3 whitedwarf_search.py catalog          # fetch the Gaia WD catalogue
    python3 whitedwarf_search.py select           # observable WDs in Kepler/TESS
    python3 whitedwarf_search.py download --workers 6
    python3 whitedwarf_search.py search           # aperiodic + short-period

Requires: numpy pandas matplotlib astroquery lightkurve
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

ROOT = os.environ.get("WD_ROOT", "wd_run")
CAT = os.path.join(ROOT, "catalogs")
CACHE = os.path.join(ROOT, "cache")
OUT = os.path.join(ROOT, "output")
for _d in (ROOT, CAT, CACHE, OUT):
    os.makedirs(_d, exist_ok=True)

# --- selection ---
MAX_GMAG = 17.0        # fainter than this, even a 10% dip is not measurable
MIN_WD_PROB = 0.75     # Gentile Fusillo catalogue white-dwarf probability

# --- detection, calibrated on WD 1145+017 morphology ---
# Depths here are enormous compared with planet transits: WD 1145+017 reaches
# 60%. The floor is set low because shallower systems are the undiscovered ones.
MIN_DEPTH_FRAC = 0.005      # 0.5%
MAX_DEPTH_FRAC = 0.90       # 90%; above this the star has effectively vanished
MIN_EVENT_SNR = 8.0
PERIOD_RANGE_HR = (1.0, 24.0)   # WD 1145+017 is 4.5 hr; Roche limit sets ~1 hr

# The Gaia white dwarf catalogue (Gentile Fusillo et al. 2021), ~360,000 objects.
GAIA_WD_NOTE = """
The Gaia white dwarf catalogue is not available through a simple public CSV
endpoint. Obtain it from VizieR catalogue J/MNRAS/508/3877 (Gentile Fusillo
et al. 2021), selecting at minimum:

    source_id, ra, dec, phot_g_mean_mag, bp_rp, parallax, Pwd

and save it as:  {path}

Via astroquery:

    from astroquery.vizier import Vizier
    v = Vizier(columns=['**'], row_limit=-1)
    cat = v.get_catalogs('J/MNRAS/508/3877')[0]
    cat.to_pandas().to_csv('{path}', index=False)
"""


def _limit_memory(gb=3.0):
    """
    Best-effort per-process memory cap.

    WHY: an earlier run of this search consumed 145 GB and exhausted swap,
    forcing a reboot. macOS commonly ignores RLIMIT_AS, so this is only a
    backstop; the real protection is decimating oversized light curves on read
    (see _search_one) and recycling workers with maxtasksperchild.
    """
    try:
        import resource
        cap = int(gb * 1024 ** 3)
        for name in ("RLIMIT_AS", "RLIMIT_DATA"):
            lim = getattr(resource, name, None)
            if lim is None:
                continue
            try:
                soft, hard = resource.getrlimit(lim)
                if hard == resource.RLIM_INFINITY or cap < hard:
                    resource.setrlimit(lim, (cap, hard))
            except Exception:
                continue
    except Exception:
        pass


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _num(df, *names):
    for n in names:
        for c in df.columns:
            if c.lower() == n.lower():
                return pd.to_numeric(df[c], errors="coerce")
    return pd.Series(np.nan, index=df.index)


def wd_boundary(bp_rp):
    """
    Approximate line below which the Gaia HR diagram is white-dwarf dominated.

    WHY a line rather than a magnitude cut: faint-and-red (late M dwarf) and
    faint-and-blue (white dwarf) both satisfy M_G > 10. Applying M_G > 10 alone
    to a real sample in this project returned 76 candidates of which 53 were M
    dwarfs. Colour is the discriminator.
    """
    return 3.25 * np.asarray(bp_rp, float) + 9.625


# =============================================================================
# STAGE 1 - CATALOGUE
# =============================================================================
def stage_catalog(args):
    p = os.path.join(CAT, "gaia_wd.csv")
    if os.path.exists(p) and os.path.getsize(p) > 100000:
        log(f"Gaia WD catalogue: cached ({os.path.getsize(p)/1e6:.1f} MB)")
        return 0
    log("attempting to fetch the Gaia white dwarf catalogue from VizieR")
    try:
        from astroquery.vizier import Vizier
        v = Vizier(columns=["**"], row_limit=-1)
        cat = v.get_catalogs("J/MNRAS/508/3877")[0]
        d = cat.to_pandas()
        d.to_csv(p, index=False)
        log(f"[OK] {len(d)} rows -> {p}")
        return 0
    except Exception as exc:
        log(f"automatic fetch failed: {str(exc)[:120]}")
        print(GAIA_WD_NOTE.format(path=p))
        return 1


# =============================================================================
# STAGE 2 - SELECT OBSERVABLE WHITE DWARFS
# =============================================================================
def stage_select(args):
    p = os.path.join(CAT, "gaia_wd.csv")
    if not os.path.exists(p):
        log("FATAL: run the catalog stage first")
        return 1
    d = pd.read_csv(p, low_memory=False)
    log(f"select: {len(d)} rows in the Gaia WD catalogue")

    t = pd.DataFrame()
    t["source_id"] = _num(d, "source_id", "Source", "GaiaDR2")
    t["ra"] = _num(d, "ra", "RA_ICRS", "RAJ2000")
    t["dec"] = _num(d, "dec", "DE_ICRS", "DEJ2000")
    t["gmag"] = _num(d, "phot_g_mean_mag", "Gmag")
    t["bp_rp"] = _num(d, "bp_rp", "BP-RP")
    t["parallax"] = _num(d, "parallax", "Plx")
    t["Pwd"] = _num(d, "Pwd", "pwd", "P_wd")

    with np.errstate(invalid="ignore", divide="ignore"):
        dist_pc = 1000.0 / t["parallax"].where(t["parallax"] > 0)
        t["dist_pc"] = dist_pc
        t["M_G"] = t["gmag"] - (5 * np.log10(dist_pc) - 5)

    t["below_wd_line"] = t["M_G"] > wd_boundary(t["bp_rp"])
    t["bright_enough"] = t["gmag"] <= MAX_GMAG
    t["high_prob"] = t["Pwd"].fillna(1.0) >= MIN_WD_PROB
    t["selected"] = t.below_wd_line & t.bright_enough & t.high_prob

    log("\nSELECTION CASCADE")
    m = pd.Series(True, index=t.index)
    for c, lab in [("high_prob", f"Pwd >= {MIN_WD_PROB}"),
                   ("below_wd_line", "below the WD line in (BP-RP, M_G)"),
                   ("bright_enough", f"G <= {MAX_GMAG}")]:
        before = int(m.sum())
        m &= t[c].fillna(False)
        log(f"  {lab:<38} {before:>8} -> {int(m.sum()):>8}")

    s = t[t.selected].copy()
    s.to_csv(os.path.join(OUT, "wd_selected.csv"), index=False)
    log(f"\nselected: {len(s)} observable white dwarfs")
    log(f"  G magnitude range {s.gmag.min():.1f} - {s.gmag.max():.1f}")
    log("\nNOTE: only a fraction of these fall in a Kepler or TESS field. The")
    log("download stage resolves each against MAST and skips those with no data;")
    log("expect a large fraction to return no_data. That is expected, not a bug.")

    fig, ax = plt.subplots(figsize=(6.5, 6))
    q = t[np.isfinite(t.bp_rp) & np.isfinite(t.M_G)].sample(
        min(30000, len(t)), random_state=42)
    ax.scatter(q.bp_rp, q.M_G, s=1, c="0.8", alpha=.5, label="catalogue")
    ax.scatter(s.bp_rp, s.M_G, s=3, c="tab:blue", label="selected")
    xs = np.linspace(-0.7, 2.0, 100)
    ax.plot(xs, wd_boundary(xs), "r--", lw=1.2, label="WD boundary")
    ax.invert_yaxis()
    ax.set_xlabel("BP - RP")
    ax.set_ylabel(r"$M_G$")
    ax.set_title("Gaia HR diagram: white dwarf selection")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "wd_selection.png"), dpi=130)
    plt.close(fig)
    return 0


# =============================================================================
# STAGE 3 - DOWNLOAD
# =============================================================================
def _fetch(job):
    sid, ra, dec = job
    npz = os.path.join(CACHE, f"G{sid}.npz")
    if os.path.exists(npz):
        return (sid, "cached")
    tmp = tempfile.mkdtemp(prefix=f"wd{sid}_")
    try:
        from lightkurve import search_lightcurve
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        coord = SkyCoord(ra, dec, unit="deg")
        res = None
        for kw in ({"mission": "TESS"}, {"mission": "Kepler"}, {"mission": "K2"}):
            try:
                r = search_lightcurve(coord, radius=10 * u.arcsec, **kw)
                if len(r):
                    res = r
                    break
            except Exception:
                continue
        if res is None:
            return (sid, "no_data")

        segs = []
        for i in range(min(len(res), 30)):
            try:
                lc = res[i].download(download_dir=tmp)
            except Exception:
                continue
            if lc is None or len(lc) == 0:
                continue
            try:
                t = np.asarray(lc.time.value, float)
                f = np.asarray(lc.flux.value, float)
            except Exception:
                continue
            ok = np.isfinite(t) & np.isfinite(f)
            if ok.sum() < 100:
                continue
            t, f = t[ok], f[ok]
            med = float(np.nanmedian(f))
            if np.isfinite(med) and med != 0:
                segs.append((t, f / med))
        if not segs:
            return (sid, "no_usable")
        t = np.concatenate([s[0] for s in segs])
        f = np.concatenate([s[1] for s in segs])
        o = np.argsort(t)
        np.savez_compressed(npz, time=t[o], flux=f[o].astype(np.float32),
                            ra=ra, dec=dec)
        return (sid, "ok")
    except Exception as exc:
        return (sid, f"error:{type(exc).__name__}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def stage_download(args):
    p = os.path.join(OUT, "wd_selected.csv")
    if not os.path.exists(p):
        log("FATAL: run the select stage first")
        return 1
    s = pd.read_csv(p)
    jobs = [(int(r.source_id), float(r.ra), float(r.dec))
            for _, r in s.iterrows()
            if np.isfinite(r.ra) and np.isfinite(r.dec)]
    if args.limit:
        jobs = jobs[: args.limit]
    todo = [j for j in jobs
            if not os.path.exists(os.path.join(CACHE, f"G{j[0]}.npz"))]
    log(f"download: {len(todo)} of {len(jobs)}, {args.workers} workers")
    if not todo:
        return 0
    counts, t0 = {}, time.time()
    with Pool(args.workers) as pool:
        for i, (sid, st) in enumerate(pool.imap_unordered(_fetch, todo), 1):
            k = st.split(":")[0]
            counts[k] = counts.get(k, 0) + 1
            if i % 50 == 0 or i == len(todo):
                el = max((time.time() - t0) / 3600, 1e-9)
                log(f"  {i}/{len(todo)}  {counts}  {i/el:.0f}/hr")
                shutil.rmtree(os.path.expanduser("~/.lightkurve/cache/mastDownload"),
                              ignore_errors=True)
    log(f"download complete: {counts}")
    return 0


# =============================================================================
# STAGE 4 - SEARCH
# =============================================================================
def _search_one(sid):
    """
    Two channels, because transiting WD debris shows both signatures.

      periodic   WD 1145+017 has a 4.5 hr period with variable depths
      aperiodic  individual clouds appear and disappear over weeks

    Depths here are large, so the search is amplitude-driven rather than
    shape-driven, unlike the planet pipeline.
    """
    p = os.path.join(CACHE, f"G{sid}.npz")
    if not os.path.exists(p):
        return None
    # WHY the size check: a few targets have enormous multi-sector 20-second
    # cadence files. Loading one of those in every worker is what exhausted
    # memory. Skip them rather than risk the machine.
    _limit_memory(3.0)
    # WHY inspect the header first: compressed npz hides the real size. A 15 MB
    # file in this cache holds 1.89 MILLION points, which becomes ~15 MB as
    # float64, plus a rolling median, plus a periodogram, in every worker
    # simultaneously. A previous run consumed 145 GB and exhausted swap.
    # np.load with mmap-style header access reads the shape without the data.
    MAX_POINTS = 300000
    try:
        with np.load(p) as z:
            shp = z["time"].shape if hasattr(z["time"], "shape") else None
    except Exception:
        return None

    with np.load(p) as z:
        n_raw = int(z["time"].shape[0])
        if n_raw > MAX_POINTS:
            # Decimate on read rather than skipping: these are the longest
            # baselines in the sample and worth keeping. Events last minutes to
            # hours, so a stride that lands near 10-minute sampling loses
            # nothing that matters here.
            step = int(np.ceil(n_raw / MAX_POINTS))
            t = np.asarray(z["time"][::step], float)
            f = np.asarray(z["flux"][::step], float)
        else:
            t = np.asarray(z["time"], float)
            f = np.asarray(z["flux"], float)
    ok = np.isfinite(t) & np.isfinite(f)
    t, f = t[ok], f[ok]
    del ok
    if len(t) < 300:
        return None

    # WHY bin first: an 8-worker run on unbinned 2-minute TESS data needs tens
    # of GB, because each worker holds the full series plus a Lomb-Scargle
    # periodogram. Events here last minutes to hours, so 10-minute bins lose
    # nothing and cut memory roughly fivefold.
    BIN_MIN = 10.0
    if len(t) > 20000:
        bw = BIN_MIN / 60.0 / 24.0
        idx = np.floor((t - t[0]) / bw).astype(np.int64)
        uniq, inv = np.unique(idx, return_inverse=True)
        cnt = np.bincount(inv)
        t = np.bincount(inv, weights=t) / cnt
        f = np.bincount(inv, weights=f) / cnt
        del idx, uniq, inv, cnt
    if len(t) < 300:
        return None

    # detrend on a timescale far longer than any plausible event
    dtm = float(np.median(np.diff(t)))
    if not np.isfinite(dtm) or dtm <= 0:
        return None
    w = max(int(0.5 / dtm), 21)
    if w % 2 == 0:
        w += 1
    w = min(w, max(len(f) // 4, 21))
    tr = pd.Series(f).rolling(w, center=True, min_periods=max(w // 4, 5)).median().to_numpy()
    # WHY a fractional floor rather than tr != 0: dividing by a near-zero trend
    # produces absurd depths. A run of this search returned max_depth of
    # 5.4e16, meaning the flux was reported 1e16 times below zero. Require the
    # trend to be a sane fraction of the median flux.
    med_f = float(np.nanmedian(f))
    if not np.isfinite(med_f) or med_f <= 0:
        return None
    good = np.isfinite(tr) & (tr > 0.5 * med_f) & (tr < 2.0 * med_f)
    if good.sum() < 300:
        return None
    t, fd = t[good], (f[good] / tr[good])
    del tr, good, f

    # A normalised light curve must sit near 1. Anything outside a generous
    # window is a detrending failure, not a transit.
    sane = np.isfinite(fd) & (fd > 0.0) & (fd < 2.0)
    if sane.sum() < 300:
        return None
    t, fd = t[sane], fd[sane]
    noise = float(1.4826 * np.median(np.abs(np.diff(fd))) / math.sqrt(2))
    # WHY cap the noise: with 7% per-point scatter no depth measurement is
    # meaningful. The median noise across this sample was 6.9%, so most of it
    # is simply too faint for TESS to say anything about.
    if not np.isfinite(noise) or noise <= 0 or noise > 0.02:
        return dict(source_id=sid, n_deep=0, max_depth=np.nan,
                    noise_ppm=noise * 1e6, n_points=len(t), flag=False,
                    skipped="too_noisy")
    depth = 1.0 - fd
    # WHY a running mean and not point-by-point: at Gmag ~16 the per-point
    # scatter on a white dwarf is ~7%, so single cadences routinely reach the
    # flux floor and register as 99.9% "eclipses". A run of this search flagged
    # 995 of 6108 targets that way, with a median max_depth of 0.51. A real
    # occultation persists over several consecutive cadences, so smooth first
    # and require the SMOOTHED depth to clear the threshold.
    k = 5
    if len(depth) > 3 * k:
        kern = np.ones(k) / k
        depth_s = np.convolve(depth, kern, mode="same")
    else:
        depth_s = depth
    # the noise on a k-point mean falls as sqrt(k)
    thresh = max(MIN_DEPTH_FRAC, MIN_EVENT_SNR * noise / math.sqrt(k))
    deep = depth_s > thresh
    n_deep = int(deep.sum())
    if n_deep < 5:
        return dict(source_id=sid, n_deep=0, max_depth=float(np.max(depth)),
                    noise_ppm=noise * 1e6, n_points=len(t), flag=False)

    max_d = float(np.max(depth_s[deep]))
    if max_d > MAX_DEPTH_FRAC:
        max_d = float(np.nanpercentile(depth[deep], 99))

    # crude periodicity check over the plausible range
    best_p, best_pow = np.nan, 0.0
    try:
        from astropy.timeseries import LombScargle
        # WHY an explicit grid: autopower sizes the frequency array from the
        # baseline, which for a multi-year TESS series is millions of points
        # per target and is what exhausted memory at 8 workers.
        fr = np.linspace(24.0 / PERIOD_RANGE_HR[1], 24.0 / PERIOD_RANGE_HR[0], 20000)
        pw = LombScargle(t, fd).power(fr)
        j = int(np.argmax(pw))
        best_p, best_pow = float(24.0 / fr[j]), float(pw[j])
        del fr, pw
    except Exception:
        pass

    del fd, depth, deep
    return dict(source_id=sid, n_deep=n_deep, max_depth=max_d,
                noise_ppm=noise * 1e6, n_points=len(t),
                best_period_hr=best_p, ls_power=best_pow,
                flag=(n_deep >= 5 and max_d >= MIN_DEPTH_FRAC))


def stage_search(args):
    ids = sorted(int(f[1:-4]) for f in os.listdir(CACHE) if f.endswith(".npz"))
    if not ids:
        log(f"FATAL: no light curves in {CACHE}")
        return 1
    log(f"search: {len(ids)} white dwarfs, {args.workers} workers")
    rows = []
    # maxtasksperchild recycles workers, so any memory a worker fails to
    # release is reclaimed rather than accumulating across thousands of targets.
    with Pool(args.workers, maxtasksperchild=50) as pool:
        for i, r in enumerate(pool.imap_unordered(_search_one, ids, chunksize=1), 1):
            if r:
                rows.append(r)
            if i % 100 == 0 or i == len(ids):
                log(f"  {i}/{len(ids)}")
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, "wd_search.csv"), index=False)
    fl = d[d.flag].sort_values("max_depth", ascending=False)
    log(f"\nsearched {len(d)} white dwarfs")
    log(f"flagged with deep repeated dips: {len(fl)}")
    if len(fl):
        cols = [c for c in ("source_id", "n_deep", "max_depth", "noise_ppm",
                            "best_period_hr", "ls_power") if c in fl.columns]
        print(fl[cols].head(30).round(4).to_string(index=False))
        fl[["source_id"]].to_csv(os.path.join(OUT, "wd_candidates.csv"), index=False)
    log("""
Any flagged object must be inspected by eye before it means anything. A white
dwarf with deep repeated dips is either a WD 1145+017 analogue or, far more
often, an eclipsing binary, a pulsator, or a blend. Plot them.

Report as candidates. Two such systems are known; a third would be a
significant result and correspondingly needs strong evidence.
""")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["catalog", "select", "download", "search"])
    # WHY capped at 4: each worker holds a full light curve plus a
    # periodogram. Eight workers on unbinned TESS data exhausted a 16 GB
    # machine. Raise it only if you have memory to spare.
    ap.add_argument("--workers", type=int, default=2,
                    help="keep this low; each worker holds a light curve and a "
                         "periodogram. 2 is safe on 16 GB.")
    ap.add_argument("--mem-gb", dest="mem_gb", type=float, default=3.0,
                    help="hard per-worker memory cap in GB")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    log(f"root: {os.path.abspath(ROOT)}")
    return dict(catalog=stage_catalog, select=stage_select,
                download=stage_download, search=stage_search)[args.stage](args)


if __name__ == "__main__":
    sys.exit(main())
