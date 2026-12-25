#!/usr/bin/env python3
"""
================================================================================
difference_imaging.py
Pixel-level localisation of single exocomet events in Kepler photometry
================================================================================

THE QUESTION
    A flux deficit in an aperture does not tell you which star lost the flux.
    If the dip is centred on a neighbouring star inside the aperture, the
    candidate is dead. This script builds a difference image from in-event and
    out-of-event cadences and measures where the missing flux actually came
    from.

WHY THIS SHOULD WORK HERE, WHEN IT FAILED FOR THE DISINTEGRATING PLANETS
    The planet candidates had per-point S/N of 0.11: no individual transit was
    visible and the detection came entirely from averaging ~900 transits. A
    difference image built from a signal that shallow contains no real flux
    deficit and its centroid measures where the noise peaked.

    KIC 5607728's strongest event is 1972 ppm against 110 ppm quiescent
    scatter, roughly 18 sigma PER CADENCE, with ~24 cadences in the event.
    That is a different regime. KIC 6294042 at 503 ppm against 125 ppm is
    ~4 sigma per cadence, weaker but still workable.

THE CONTROLS ARE NOT OPTIONAL
    Both known hosts are analysed by default, with the identical code and no
    target-specific parameters. Read the control results FIRST:

      controls localise on-target, candidates localise on-target
          -> the candidates survive their most dangerous test
      controls localise on-target, a candidate shows a significant offset
          -> that candidate is a blend. This is a real result, publish it
      controls do NOT localise
          -> the method is uninformative at these depths. Conclude nothing
             about the candidates. Do not quietly drop this case

USAGE
    pip install lightkurve astroquery matplotlib numpy pandas
    python difference_imaging.py                 # all four targets
    python difference_imaging.py --dry-run       # which quarters, no download
    python difference_imaging.py --kic 5607728   # one target
    python difference_imaging.py --no-gaia       # skip the neighbour query
                                                 # (do this if Gaia is slow;
                                                 #  it is not needed for the
                                                 #  localisation itself)

RUNTIME
    Roughly 1-3 minutes per target on a normal connection: a MAST query of
    10-30 s, ONE TPF download of 20-90 s (30-80 MB), a few seconds of
    analysis, and a Gaia cone search of about 10 s. Four targets is therefore
    5-12 minutes. TPFs are cached, so re-runs take seconds.

    If it sits silent for more than about two minutes on a single line, MAST
    is slow or unreachable rather than the script being stuck. Try --dry-run
    first: it does the queries and reports which quarter it would fetch,
    without downloading anything.

    MAST fails transiently, most often as "the session is in the kill state",
    which is their backend aborting the query. Bursts of requests trigger it.
    Searches and downloads are retried with backoff and there is a short pause
    between targets. If every retry fails, wait a few minutes and re-run:
    anything already downloaded is cached and will be skipped.

OUTPUT
    $XC_ROOT/output/difference_imaging.csv     one row per target
    $XC_ROOT/output/plots/KIC<id>_diffimage.png  images, per-pixel light
                                                 curves, centroid comparison

    Place this file in scripts/ alongside exocomet_search_pipeline.py and run
    it from that directory, as run_all.sh does. It shares XC_ROOT with the
    search pipeline; TPFs are cached under $XC_ROOT/tpf_cache so reruns are
    free. It reads nothing the search wrote, so it can be run independently.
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

# Paths follow the convention of the other scripts in this directory:
# <PREFIX>_ROOT env var, cache/ and output/ beneath it. Sharing XC_ROOT with
# exocomet_search_pipeline.py keeps the whole exocomet analysis in one tree.
ROOT = os.environ.get("XC_ROOT", "xc_run")
OUT = os.path.join(ROOT, "output")
PLOTS = os.path.join(OUT, "plots")
TPF_CACHE = os.path.join(ROOT, "tpf_cache")

KEPLER_PIXEL_ARCSEC = 3.98

# t0 and tau from the search pipeline. Controls first, deliberately.
TARGETS = [
    dict(kic=3542116,  t0=1268.17, tau=0.25, role="control (Rappaport+2018)"),
    dict(kic=11084727, t0=1076.03, tau=0.25, role="control (Rappaport+2018)"),
    dict(kic=5607728,  t0=630.4,   tau=0.25, role="candidate"),
    dict(kic=6294042,  t0=877.1,   tau=0.25, role="candidate"),
]

# Event window matches stability_cv() in the search pipeline: -0.5 tau to +2 tau.
IN_LO, IN_HI = -0.5, 2.0
# Out-of-event baseline, IN HOURS either side of the event window.
#
# WHY HOURS AND NOT DAYS: an earlier version used +/- 12 tau, i.e. +/- 3 days.
# Over that span Kepler's differential velocity aberration moves stars
# measurably across the detector, and a shifted PSF produces a positive and
# negative lobe on opposite sides of the star. That dipole swamps a
# millimagnitude occultation: on KIC 6294042 the per-pixel drift signal was
# 2-4 per cent against a 503 ppm event, a factor of 40-80. Keeping the
# baseline within a few hours limits how far the star can move.
BASELINE_HOURS = 6.0
GUARD_HOURS = 2.0
N_BOOT = 400
PAUSE_BETWEEN_TARGETS = 5     # MAST rate-limits bursts of queries
# A displacement must be BOTH statistically significant AND physically
# meaningful. This is criterion 2 of the disintegrating-planet paper: a
# precisely measured tiny offset yields a huge significance, and cutting on
# significance alone conflates "large" with "well-measured". KOI-2700 b is
# formally offset at 38.9 sigma. Cut on displacement, use sigma as support.
MIN_OFFSET_PIX = 0.5          # ~2 arcsec; below this, centroid systematics
MIN_OFFSET_SIGMA = 3.0


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


# Approximate Kepler quarter coverage in BKJD. Used ONLY to decide which
# product to try first: the post-download check below is what actually
# guarantees the right file, so small errors here cost one extra download
# rather than a wrong answer.
QUARTER_BKJD = {
    0: (120, 131),    1: (131, 165),    2: (169, 259),    3: (260, 350),
    4: (352, 443),    5: (443, 539),    6: (539, 630),    7: (630, 720),
    8: (735, 803),    9: (808, 906),   10: (907, 1001),  11: (1001, 1099),
    12: (1099, 1183), 13: (1184, 1274), 14: (1274, 1372), 15: (1373, 1472),
    16: (1472, 1559), 17: (1559, 1592),
}


def _elapsed(t_start):
    return f"{time.time() - t_start:5.1f}s"


def _quarter_of(row_mission):
    """Pull the quarter number out of a MAST mission string."""
    import re
    m = re.search(r"[Qq]uarter\s*(\d+)", str(row_mission))
    return int(m.group(1)) if m else None


def _rank_products(sr, t0):
    """Order product indices by how likely each quarter is to contain t0."""
    try:
        tab = sr.table
        col = next((c for c in tab.colnames if c.lower() == "mission"), None)
        if col is None:
            return list(range(len(sr))), None
        scored = []
        for i in range(len(tab)):
            q = _quarter_of(tab[col][i])
            if q is None or q not in QUARTER_BKJD:
                scored.append((1e9, i, q))
                continue
            lo, hi = QUARTER_BKJD[q]
            d = 0.0 if lo <= t0 <= hi else min(abs(t0 - lo), abs(t0 - hi))
            scored.append((d, i, q))
        scored.sort()
        return [i for _, i, _ in scored], scored[0][2]
    except Exception:
        return list(range(len(sr))), None


def _retry(fn, what, tries=4, base=20):
    """
    MAST fails transiently under load: 'the session is in the kill state' is
    their backend aborting a query, and rate limiting produces the same thing
    after several requests in quick succession. Retry with backoff rather than
    losing the run.
    """
    for k in range(1, tries + 1):
        try:
            return fn()
        except Exception as e:
            msg = str(e).replace("\n", " ")[:140]
            if k == tries:
                log(f"    {what} failed after {tries} attempts: {msg}")
                raise
            wait = base * k
            log(f"    {what} attempt {k} failed ({msg})")
            log(f"    MAST is refusing requests; waiting {wait}s and retrying")
            time.sleep(wait)


def get_tpf(kic, t0, dry_run=False):
    """
    Download the one Kepler TPF whose coverage contains t0.

    Products are ranked by their quarter's nominal BKJD range so the likely
    file is fetched first; the time range of the downloaded file is then
    checked, and if it does not contain t0 the next candidate is tried. This
    normally means exactly one download instead of up to 18.
    """
    import lightkurve as lk
    os.makedirs(TPF_CACHE, exist_ok=True)

    t_s = time.time()
    log("    querying MAST for long-cadence TPFs ...")
    sr = _retry(lambda: lk.search_targetpixelfile(f"KIC {kic}",
                                                  mission="Kepler",
                                                  exptime=1800),
                "MAST search")
    log(f"    {_elapsed(t_s)}  {len(sr)} products returned")
    if len(sr) == 0:
        log("    no long-cadence TPFs found")
        return None

    order, best_q = _rank_products(sr, t0)
    if best_q is not None:
        lo, hi = QUARTER_BKJD.get(best_q, (float("nan"),) * 2)
        log(f"    BKJD {t0} sits in quarter {best_q} "
            f"(nominal {lo}-{hi}); trying that product first")
    else:
        log("    could not read quarter labels; will probe in listed order")

    if dry_run:
        log("    --dry-run: stopping before download")
        return "DRY_RUN"

    for attempt, i in enumerate(order, 1):
        t_d = time.time()
        log(f"    download attempt {attempt}: product {i} ...")
        try:
            tpf = _retry(lambda: sr[i].download(quality_bitmask="default",
                                                download_dir=TPF_CACHE),
                         "download", tries=3, base=15)
        except Exception as e:
            log(f"      giving up on this product: {e}")
            continue
        if tpf is None:
            continue
        t = np.asarray(tpf.time.value, float)
        log(f"    {_elapsed(t_d)}  quarter {getattr(tpf, 'quarter', '?')}, "
            f"{len(t)} cadences, {tpf.shape[1]}x{tpf.shape[2]} px, "
            f"BKJD {np.nanmin(t):.1f}-{np.nanmax(t):.1f}")
        if np.nanmin(t) <= t0 <= np.nanmax(t):
            return tpf
        log("      does not cover the epoch, trying next")
        if attempt >= 4:
            log("      giving up after 4 attempts")
            break
    log(f"    no TPF covers BKJD {t0}")
    return None


def centroid(img, snr=None, min_snr=2.0, min_pix=3):
    """
    Flux-weighted first moment over SIGNIFICANT pixels only.

    WHY NOT THE WHOLE ARRAY: clipping negatives to zero and taking the moment
    over every pixel lets positive noise contribute weight everywhere while
    negative noise contributes none. That manufactures a uniform positive
    background whose centroid is the middle of the array, dragging the
    measured position toward the array centre by an amount that grows with how
    far off-centre the star sits. It is invisible at low S/N and dominates at
    high S/N, which is the worst failure mode available: it looks exactly like
    a confident detection of a real offset. Restricting the moment to pixels
    carrying actual signal removes it.
    """
    a = np.nan_to_num(img, nan=0.0)
    if snr is not None:
        m = (snr >= min_snr) & (a > 0)
        if m.sum() < min_pix:                    # fall back to the peak pixels
            top = np.argsort(a, axis=None)[::-1][:min_pix]
            m = np.zeros(a.shape, bool)
            m.ravel()[top] = True
            m &= a > 0
    else:
        m = a > 0
    if m.sum() == 0:
        return np.nan, np.nan
    w = np.where(m, a, 0.0)
    if w.sum() <= 0:
        return np.nan, np.nan
    ny, nx = w.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    return float((w * xx).sum() / w.sum()), float((w * yy).sum() / w.sum())


def analyse(tpf, t0, tau, kic, role, target_xy=None):
    t = np.asarray(tpf.time.value, float)
    cube = np.asarray(tpf.flux.value, float)          # (ncad, ny, nx)

    ev_lo, ev_hi = t0 + IN_LO * tau, t0 + IN_HI * tau
    g, b = GUARD_HOURS / 24.0, BASELINE_HOURS / 24.0
    in_win = (t >= ev_lo) & (t <= ev_hi)
    out_win = (((t >= ev_lo - g - b) & (t < ev_lo - g)) |
               ((t > ev_hi + g) & (t <= ev_hi + g + b)))

    # GOOD-PIXEL MASK. Kepler TPFs carry pixels that are NaN in every cadence,
    # outside the downlinked aperture. Requiring every pixel in a frame to be
    # finite therefore rejects every cadence. Instead: keep pixels that are
    # finite in most frames, and judge each cadence only on those.
    finite_frac = np.isfinite(cube).mean(axis=0)
    good_pix = finite_frac > 0.9
    if good_pix.sum() < 4:
        return dict(kic=kic, role=role, t0=t0,
                    verdict="too few usable pixels in the aperture"), None

    ok_cad = np.isfinite(cube[:, good_pix]).all(axis=1)
    in_m, out_m = in_win & ok_cad, out_win & ok_cad

    res = dict(kic=kic, role=role, t0=t0,
               n_pix_good=int(good_pix.sum()), n_pix_total=int(good_pix.size),
               n_in_window=int(in_win.sum()), n_out_window=int(out_win.sum()),
               n_in=int(in_m.sum()), n_out=int(out_m.sum()))

    if in_m.sum() < 3 or out_m.sum() < 20:
        res["verdict"] = (f"insufficient cadences "
                          f"({in_win.sum()} in-window and {out_win.sum()} "
                          f"out-of-window before the quality cut, "
                          f"{in_m.sum()} and {out_m.sum()} after)")
        return res, None

    # work inside the good-pixel mask only
    cube = cube.copy()
    cube[:, ~good_pix] = np.nan

    # NO PER-FRAME FLUX NORMALISATION.
    #
    # An earlier version scaled every frame by median(out-of-event total) /
    # frame total, intending to remove throughput drift. In-event frames have
    # a lower total BECAUSE OF THE DIP, so that scaling multiplied them back
    # up and divided out the signal, leaving an inverted residual: the star
    # appeared BRIGHTER in-event. On KIC 11084727 this produced -250 e/s at
    # the star and a stable, high-significance, meaningless 4.05 arcsec
    # offset. The events are visible in the raw aperture sum at 11-31 sigma
    # per cadence, so there is nothing here that needs normalising away.

    img_in = np.nanmean(cube[in_m], axis=0)
    img_out = np.nanmean(cube[out_m], axis=0)
    deficit = img_out - img_in                      # positive = flux lost

    # DRIFT DIAGNOSTIC. Measure how far the scene itself moved between the two
    # sets of frames. If that motion is comparable to the offset we are trying
    # to measure, the difference image is drift-dominated and no centroid of
    # it means anything.
    cin = centroid(img_in)
    cot = centroid(img_out)
    drift_pix = float(np.hypot(cin[0] - cot[0], cin[1] - cot[1]))
    res["drift_pix"] = drift_pix
    res["drift_arcsec"] = drift_pix * KEPLER_PIXEL_ARCSEC

    # per-pixel noise on the difference, from the scatter of out-of-event frames
    pix_sd = np.nanstd(cube[out_m], axis=0)
    sem = pix_sd * np.sqrt(1.0 / in_m.sum() + 1.0 / out_m.sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        snr_map = np.where(sem > 0, deficit / sem, 0.0)

    res["max_deficit_snr"] = float(np.nanmax(snr_map))
    res["total_deficit_e_s"] = float(np.nansum(np.clip(deficit, 0, None)))
    res["depth_ppm"] = float(1e6 * np.nansum(deficit) / np.nansum(img_out))

    # REFERENCE POSITION. The out-of-event image is the centroid of the whole
    # SCENE, which in a crowded aperture is pulled toward the neighbour. Using
    # it as the reference reports an offset even when the dip is on target.
    # The correct reference is the target star's own position, from the WCS.
    cx_out, cy_out = centroid(img_out)
    ny_, nx_ = img_out.shape
    ref_src = "scene centroid (FALLBACK - crowding biases this)"
    if target_xy is not None:
        cx_ref, cy_ref = target_xy
        ref_src = "supplied target position"
    else:
        cx_ref, cy_ref = cx_out, cy_out
        try:
            from astropy.coordinates import SkyCoord
            sc = SkyCoord(tpf.ra, tpf.dec, unit="deg")
            px, py = tpf.wcs.world_to_pixel(sc)
            px, py = float(px), float(py)
            # sanity: the target must land inside the cutout
            if np.isfinite(px) and np.isfinite(py) and \
               -1 <= px <= nx_ and -1 <= py <= ny_:
                cx_ref, cy_ref = px, py
                ref_src = "target position from WCS"
            else:
                log(f"      WCS put the target at ({px:.1f},{py:.1f}), "
                    f"outside the {nx_}x{ny_} cutout; using scene centroid")
        except Exception as e:
            log(f"      WCS lookup failed ({e}); using scene centroid")
    res["reference"] = ref_src

    log(f"    reference: {ref_src} at pixel ({cx_ref:.2f}, {cy_ref:.2f}); "
        f"scene centroid at ({cx_out:.2f}, {cy_out:.2f})")
    cx_dif, cy_dif = centroid(deficit, snr=snr_map)
    dx, dy = cx_dif - cx_ref, cy_dif - cy_ref
    off_pix = float(np.hypot(dx, dy))

    # bootstrap the offset over cadences
    boots = []
    rng = np.random.default_rng(42)
    idx_in, idx_out = np.where(in_m)[0], np.where(out_m)[0]
    for _ in range(N_BOOT):
        bi = rng.choice(idx_in, len(idx_in), replace=True)
        bo = rng.choice(idx_out, len(idx_out), replace=True)
        d = np.nanmean(cube[bo], axis=0) - np.nanmean(cube[bi], axis=0)
        bx, by = centroid(d, snr=snr_map)
        if np.isfinite(bx):
            boots.append(np.hypot(bx - cx_ref, by - cy_ref))
    off_sd = float(np.std(boots)) if len(boots) > 20 else np.nan

    res.update(
        offset_pix=off_pix,
        offset_arcsec=off_pix * KEPLER_PIXEL_ARCSEC,
        offset_sd_pix=off_sd,
        offset_sd_arcsec=off_sd * KEPLER_PIXEL_ARCSEC if np.isfinite(off_sd) else np.nan,
        offset_sigma=off_pix / off_sd if (np.isfinite(off_sd) and off_sd > 0) else np.nan,
    )

    # verdict, deliberately conservative
    if drift_pix > 0.05:
        res["verdict"] = (f"UNINFORMATIVE - scene moved {drift_pix:.3f} px "
                          f"({res['drift_arcsec']:.2f}\") between the frame "
                          f"sets; difference image is drift-dominated")
    elif res["max_deficit_snr"] < 3:
        res["verdict"] = "UNINFORMATIVE - difference image is noise-dominated"
    elif not np.isfinite(res["offset_sigma"]):
        res["verdict"] = "UNINFORMATIVE - offset uncertainty undefined"
    elif off_pix >= MIN_OFFSET_PIX and res["offset_sigma"] >= MIN_OFFSET_SIGMA:
        res["verdict"] = "OFFSET - deficit not centred on the target"
    elif off_pix < MIN_OFFSET_PIX:
        res["verdict"] = "ON TARGET - displacement below half a pixel"
    else:
        res["verdict"] = "ON TARGET - offset not significant"

    return res, dict(img_in=img_in, img_out=img_out, deficit=deficit,
                     snr_map=snr_map, cx_out=cx_out, cy_out=cy_out,
                     cx_ref=cx_ref, cy_ref=cy_ref,
                     cx_dif=cx_dif, cy_dif=cy_dif, t=t, cube=cube,
                     in_m=in_m, out_m=out_m)


def gaia_neighbours(tpf, kic, timeout=60):
    """
    List Gaia sources projected inside the TPF footprint.

    Uses a synchronous ADQL cone query rather than cone_search_async: the
    async job goes into Gaia's queue and can sit for minutes with no output,
    which looks exactly like a hang.
    """
    try:
        from astroquery.gaia import Gaia
    except Exception as e:
        log(f"    Gaia query skipped ({e})")
        return None

    ny, nx = tpf.shape[1:]
    radius_as = 0.5 * max(ny, nx) * KEPLER_PIXEL_ARCSEC * 1.4
    log(f"    querying Gaia DR3 within {radius_as:.0f} arcsec "
        f"(synchronous, up to {timeout}s) ...")
    t_g = time.time()
    try:
        Gaia.ROW_LIMIT = 50
        adql = (
            "SELECT TOP 50 source_id, ra, dec, phot_g_mean_mag, ruwe, "
            f"DISTANCE(POINT({float(tpf.ra)}, {float(tpf.dec)}), "
            "POINT(ra, dec)) * 3600 AS sep_arcsec "
            "FROM gaiadr3.gaia_source WHERE 1 = CONTAINS("
            f"POINT({float(tpf.ra)}, {float(tpf.dec)}), "
            f"CIRCLE(ra, dec, {radius_as / 3600.0})) "
            "ORDER BY sep_arcsec ASC"
        )
        job = Gaia.launch_job(adql)
        r = job.get_results().to_pandas()
        log(f"    {_elapsed(t_g)}  {len(r)} Gaia sources in the footprint")
        for _, row in r.head(5).iterrows():
            log(f"      G={row['phot_g_mean_mag']:.2f} at "
                f"{row['sep_arcsec']:.1f} arcsec  "
                f"RUWE={row.get('ruwe', float('nan')):.2f}")
        return r
    except Exception as e:
        log(f"    Gaia query failed after {_elapsed(t_g)} "
            f"({str(e)[:100]}); continuing without it")
        return None


def plot(kic, role, d, res):
    fig, ax = plt.subplots(2, 3, figsize=(13, 8))
    fig.suptitle(f"KIC {kic}  ({role})   t0 = {res['t0']}   "
                 f"{res['verdict']}", fontsize=11)

    for a, im, ttl in [(ax[0, 0], d["img_out"], "out-of-event mean"),
                       (ax[0, 1], d["img_in"], "in-event mean"),
                       (ax[0, 2], d["deficit"], "difference (flux lost)")]:
        m = a.imshow(im, origin="lower", cmap="viridis")
        plt.colorbar(m, ax=a, fraction=0.046)
        a.set_title(ttl, fontsize=9)

    m = ax[1, 0].imshow(d["snr_map"], origin="lower", cmap="RdBu_r",
                        vmin=-5, vmax=5)
    plt.colorbar(m, ax=ax[1, 0], fraction=0.046)
    ax[1, 0].set_title("difference S/N per pixel", fontsize=9)

    a = ax[1, 1]
    a.imshow(d["img_out"], origin="lower", cmap="Greys_r")
    a.plot(d["cx_ref"], d["cy_ref"], "wx", ms=12, mew=2, label="target position")
    a.plot(d["cx_dif"], d["cy_dif"], "r+", ms=14, mew=2, label="deficit centroid")
    a.legend(fontsize=7, loc="upper right")
    a.set_title(f"offset {res.get('offset_arcsec', np.nan):.2f}\" "
                f"({res.get('offset_sigma', np.nan):.1f} sigma)", fontsize=9)

    # per-pixel light curves around the brightest pixels
    a = ax[1, 2]
    t, cube = d["t"], d["cube"]
    near = (t > res["t0"] - 3) & (t < res["t0"] + 3)
    ny, nx = d["img_out"].shape
    flat = np.nan_to_num(d["img_out"], nan=-np.inf).ravel()
    order = np.dstack(np.unravel_index(
        np.argsort(flat)[::-1], (ny, nx)))[0][:4]
    for (yy, xx) in order:
        lc = cube[near, yy, xx]
        base = np.nanmedian(lc)
        if base > 0:
            a.plot(t[near], lc / base, lw=0.8, label=f"pix ({xx},{yy})")
    a.axvline(res["t0"], color="k", ls="--", lw=0.8)
    a.set_xlabel("BKJD")
    a.set_ylabel("normalised pixel flux")
    a.legend(fontsize=6)
    a.set_title("brightest pixels through the event", fontsize=9)

    fig.tight_layout()
    p = os.path.join(PLOTS, f"KIC{kic}_diffimage.png")
    fig.savefig(p, dpi=140)
    plt.close(fig)
    log(f"    wrote {p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kic", type=int, default=None)
    ap.add_argument("--baseline-hours", type=float, default=6.0,
                    help="out-of-event baseline half-width in hours")
    ap.add_argument("--no-gaia", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="report which quarter would be fetched, download nothing")
    args = ap.parse_args()

    global BASELINE_HOURS
    BASELINE_HOURS = args.baseline_hours

    for d in (ROOT, OUT, PLOTS, TPF_CACHE):
        os.makedirs(d, exist_ok=True)
    log(f"root directory: {os.path.abspath(ROOT)}")
    todo = [x for x in TARGETS if args.kic is None or x["kic"] == args.kic]

    log(f"{len(todo)} target(s) to process")
    log(f"baseline: +/- {BASELINE_HOURS} h either side, {GUARD_HOURS} h guard")
    log("expect roughly 1-3 min each: MAST query ~10-30 s, one TPF download "
        "~20-90 s, analysis ~5 s, Gaia ~10 s")
    log("TPFs are cached, so re-runs skip the download entirely")

    rows = []
    t_all = time.time()
    for n, spec in enumerate(todo, 1):
        if n > 1:
            time.sleep(PAUSE_BETWEEN_TARGETS)
        t_tgt = time.time()
        log("")
        log(f"=== [{n}/{len(todo)}] KIC {spec['kic']}  [{spec['role']}] ===")
        tpf = get_tpf(spec["kic"], spec["t0"], dry_run=args.dry_run)
        if tpf == "DRY_RUN":
            rows.append(dict(kic=spec["kic"], role=spec["role"],
                             verdict="dry run - nothing downloaded"))
            continue
        if tpf is None:
            rows.append(dict(kic=spec["kic"], role=spec["role"],
                             verdict="no TPF covering the event"))
            continue
        log("    building difference image ...")
        res, d = analyse(tpf, spec["t0"], spec["tau"], spec["kic"], spec["role"])
        log(f"    {res.get('n_pix_good','?')}/{res.get('n_pix_total','?')} pixels usable; "
            f"{res.get('n_in','?')} in-event and {res.get('n_out','?')} "
            f"out-of-event cadences "
            f"(of {res.get('n_in_window','?')} and {res.get('n_out_window','?')} in window)")
        if d is not None:
            log(f"    bootstrapping centroid ({N_BOOT} resamples) ...")
            plot(spec["kic"], spec["role"], d, res)
            if not args.no_gaia:
                g = gaia_neighbours(tpf, spec["kic"])
                if g is not None and len(g) > 1:
                    res["n_gaia_in_footprint"] = int(len(g))
                    res["nearest_neighbour_arcsec"] = float(g["sep_arcsec"].iloc[1])
                    res["target_ruwe"] = float(g["ruwe"].iloc[0])
        log(f"    scene drift between frame sets "
            f"{res.get('drift_pix', np.nan):.3f} px "
            f"({res.get('drift_arcsec', np.nan):.2f} arcsec)")
        log(f"    max deficit S/N {res.get('max_deficit_snr', np.nan):.1f}   "
            f"offset {res.get('offset_arcsec', np.nan):.2f}\" "
            f"+/- {res.get('offset_sd_arcsec', np.nan):.2f}\"")
        log(f"    VERDICT: {res['verdict']}")
        log(f"    target done in {_elapsed(t_tgt)}")
        rows.append(res)

    log("")
    log(f"all targets done in {_elapsed(t_all)}")

    df = pd.DataFrame(rows)
    p = os.path.join(OUT, "difference_imaging.csv")
    df.to_csv(p, index=False)
    log(f"\nwrote {p}\n")
    cols = [c for c in ["kic", "role", "max_deficit_snr", "offset_arcsec",
                        "offset_sigma", "verdict"] if c in df.columns]
    log(df[cols].to_string(index=False))

    log("\n" + "=" * 74)
    log("READ THE CONTROLS FIRST. If KIC 3542116 and KIC 11084727 do not")
    log("localise on-target, this method is uninformative at these depths and")
    log("the candidate rows mean nothing. Report that outcome rather than")
    log("discarding it.")
    log("=" * 74)


if __name__ == "__main__":
    main()
