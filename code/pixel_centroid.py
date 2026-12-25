#!/usr/bin/env python3
"""
================================================================================
pixel_centroid.py
Pixel-level difference imaging for TESS transit candidates
================================================================================

WHAT THIS TEST DOES
    A transit signal in an aperture-summed light curve tells you that SOME star
    in the aperture dimmed. It does not tell you WHICH star. TESS pixels are 21
    arcsec, so a background eclipsing binary several pixels away can inject a
    diluted, shallow, planet-like signal into the target's light curve.

    Difference imaging answers the question directly. Build a mean image from
    in-transit cadences, another from out-of-transit cadences, subtract, and
    measure the flux-weighted centroid of the residual. If the residual centroid
    sits on the target, the target is the source. If it sits on a neighbour, it
    is not.

    This is the single most decisive test available without new observations,
    and it eliminated six of nineteen otherwise-good candidates earlier in this
    project.

WHAT IT MEASURES
    offset_px, offset_arcsec  displacement of the difference-image centroid
                              from the out-of-transit (target) centroid
    offset_sigma              that displacement in units of its scatter across
                              sectors, which is the honest uncertainty
    per-sector values         a real offset is consistent across sectors; a
                              noise-driven one is not

HOW TO READ THE RESULT
    offset < 1 arcsec and consistent across sectors
        the transit is on the target. The candidate survives.
    offset > 1 pixel (21 arcsec) and consistent
        the transit is on a neighbour. The candidate is dead.
    large offset but inconsistent between sectors
        the difference image is noise-dominated. Inconclusive, which for a
        shallow transit is the most likely outcome and must be reported as
        such rather than as a pass.

A CAUTION LEARNED IN THIS PROJECT
    KOI-2700 b, a published disintegrating planet, has a catalogued centroid
    offset of 5.53 arcsec (1.39 Kepler pixels) at 38.9 sigma, while Rappaport
    et al. (2014) measure 1.3 arcsec for the same object and conclude it is
    on-target. For shallow transits the difference image is noise-dominated and
    the fitted centroid wanders. Do not treat a large offset on a sub-1000 ppm
    transit as proof of a blend without checking sector-to-sector consistency.

USAGE
    python3 pixel_centroid.py --tic 441718844 --period 0.5758
    python3 pixel_centroid.py --targets candidates.csv
    python3 pixel_centroid.py --tic 441718844 --period 0.5758 --sectors 55 82

Requires: numpy pandas matplotlib lightkurve astropy
================================================================================
"""

from __future__ import annotations

import os
import sys
import math
import argparse
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

OUT = os.environ.get("PX_OUT", "pixel_centroid_output")
os.makedirs(OUT, exist_ok=True)

TESS_PIXEL_ARCSEC = 21.0
KEPLER_PIXEL_ARCSEC = 3.98

# In-transit phase window as a fraction of the period, and the out-of-transit
# reference window. Deliberately generous on the transit side because these
# targets have extended tails.
IN_PHASE = 0.10
OOT_MIN, OOT_MAX = 0.25, 0.45


def log(m):
    print(f"[{m}]" if False else m, flush=True)


def centroid(image):
    """
    Flux-weighted centroid of a 2-D image.

    Negative pixels are clipped to zero first: the difference image is
    (out-of-transit minus in-transit), so real signal is positive and noise
    scatters both ways. Including negative weights makes the centroid unstable.
    """
    img = np.array(image, dtype=float)
    img[~np.isfinite(img)] = 0.0
    img = np.clip(img, 0, None)
    tot = img.sum()
    if tot <= 0:
        return np.nan, np.nan, 0.0
    ny, nx = img.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    return float((xx * img).sum() / tot), float((yy * img).sum() / tot), float(tot)


def analyse_sector(tpf, period, epoch, tic):
    """Difference image and centroid offset for one target pixel file."""
    t = np.asarray(tpf.time.value, float)
    flux = np.asarray(tpf.flux.value, float)          # (ncad, ny, nx)
    ok = np.isfinite(t) & np.isfinite(flux).all(axis=(1, 2))
    if ok.sum() < 200:
        return None
    t, flux = t[ok], flux[ok]

    if not np.isfinite(epoch):
        epoch = t[0]
    ph = ((t - epoch) / period + 0.5) % 1.0 - 0.5

    in_tr = np.abs(ph) <= IN_PHASE
    oot = (np.abs(ph) >= OOT_MIN) & (np.abs(ph) <= OOT_MAX)
    if in_tr.sum() < 20 or oot.sum() < 40:
        return None

    img_in = np.nanmean(flux[in_tr], axis=0)
    img_oot = np.nanmean(flux[oot], axis=0)
    diff = img_oot - img_in                # positive where the star dimmed

    cx_d, cy_d, tot_d = centroid(diff)     # where the dimming happened
    cx_o, cy_o, _ = centroid(img_oot)      # where the target is
    if not np.isfinite(cx_d) or not np.isfinite(cx_o):
        return None

    dx, dy = cx_d - cx_o, cy_d - cy_o
    off_px = math.hypot(dx, dy)

    # noise level of the difference image, from out-of-transit cadence scatter
    resid = np.nanstd(flux[oot], axis=0) / math.sqrt(max(oot.sum(), 1))
    snr = tot_d / (np.nansum(resid) + 1e-30)

    return dict(sector=int(getattr(tpf, "sector", -1) or -1),
                n_in=int(in_tr.sum()), n_oot=int(oot.sum()),
                dx_px=dx, dy_px=dy, offset_px=off_px,
                offset_arcsec=off_px * TESS_PIXEL_ARCSEC,
                diff_flux=tot_d, diff_snr=float(snr),
                img_diff=diff, img_oot=img_oot,
                cx_d=cx_d, cy_d=cy_d, cx_o=cx_o, cy_o=cy_o)


def analyse_target(tic, period, epoch=np.nan, sectors=None, max_sectors=8):
    from lightkurve import search_targetpixelfile

    print(f"\n{'='*70}\nTIC {tic}   P = {period} d\n{'='*70}")
    try:
        res = search_targetpixelfile(f"TIC {tic}", mission="TESS")
    except Exception as exc:
        print(f"  search failed: {str(exc)[:120]}")
        return None
    if len(res) == 0:
        print("  no target pixel files available")
        return None
    print(f"  {len(res)} target pixel files found")

    rows, images = [], []
    n_done = 0
    for i in range(len(res)):
        if n_done >= max_sectors:
            break
        try:
            tpf = res[i].download()
        except Exception:
            continue
        if tpf is None:
            continue
        sec = getattr(tpf, "sector", None)
        if sectors and sec not in sectors:
            continue
        r = analyse_sector(tpf, period, epoch, tic)
        if r is None:
            continue
        images.append((r.pop("img_diff"), r.pop("img_oot"), r))
        rows.append(r)
        n_done += 1
        print(f"    sector {r['sector']:>3}: offset {r['offset_px']:.3f} px "
              f"= {r['offset_arcsec']:.2f} arcsec   "
              f"(in {r['n_in']}, oot {r['n_oot']}, diff SNR {r['diff_snr']:.1f})")

    if not rows:
        print("  no usable sectors")
        return None

    d = pd.DataFrame(rows)
    # A real offset repeats across sectors. Scatter between sectors is the
    # honest uncertainty, not the formal error within one image.
    # WHY the magnitude and not the vector mean: averaging signed dx and dy
    # lets offsets in opposing directions cancel. TIC 441718844 showed
    # per-sector offsets of 0.69-1.94 px in every sector, and the vector mean
    # came out 0.08 px, reporting ON TARGET for a star whose difference-image
    # centroid was displaced by more than a pixel in all six sectors.
    # A genuine blend gives a CONSISTENT offset in a consistent DIRECTION, so
    # report both: the typical magnitude, and how well the direction agrees.
    mean_off = float(d.offset_px.median())
    ang = np.arctan2(d.dy_px, d.dx_px)
    dir_coherence = float(np.hypot(np.mean(np.cos(ang)), np.mean(np.sin(ang))))
    med_snr = float(d.diff_snr.median())
    sd = float(np.hypot(d.dx_px.std(ddof=1), d.dy_px.std(ddof=1))) if len(d) > 1 else np.nan
    sem = sd / math.sqrt(len(d)) if np.isfinite(sd) and len(d) > 1 else np.nan
    sig = mean_off / sem if (np.isfinite(sem) and sem > 0) else np.nan

    print(f"\n  sectors used            : {len(d)}")
    print(f"  mean offset             : {mean_off:.3f} px "
          f"= {mean_off*TESS_PIXEL_ARCSEC:.2f} arcsec")
    print(f"  sector-to-sector scatter: {sd:.3f} px" if np.isfinite(sd) else
          "  sector-to-sector scatter: n/a (single sector)")
    print(f"  median difference SNR   : {med_snr:.1f}"
          "   (below 5 the image is noise)")
    print(f"  direction coherence     : {dir_coherence:.2f}"
          "   (1.0 = all offsets point the same way)")

    # The difference-image SNR gates everything. Below ~5 the image is noise and
    # no centroid statement is meaningful, whatever the offset happens to be.
    if med_snr < 5:
        verdict = (f"INCONCLUSIVE - difference image SNR {med_snr:.1f} is too low "
                   "for a centroid measurement")
    elif dir_coherence < 0.7:
        verdict = (f"INCONCLUSIVE - offsets point in inconsistent directions "
                   f"(coherence {dir_coherence:.2f}), so they are noise-driven")
    elif mean_off < 0.25:
        verdict = "ON TARGET - transit source is the target star"
    elif mean_off > 1.0:
        verdict = "OFF TARGET - transit source is a neighbour. REJECT."
    else:
        verdict = (f"MARGINAL - {mean_off*TESS_PIXEL_ARCSEC:.1f} arcsec, "
                   "coherent. Check the field for close neighbours.")
    print(f"  VERDICT                 : {verdict}")

    _plot(tic, images, d, mean_off, verdict)
    d.insert(0, "TIC_ID", tic)
    d["mean_offset_px"] = mean_off
    d["mean_offset_arcsec"] = mean_off * TESS_PIXEL_ARCSEC
    d["offset_sigma"] = sig
    d["verdict"] = verdict
    return d


def _plot(tic, images, d, mean_off, verdict):
    n = min(len(images), 4)
    fig, ax = plt.subplots(2, n, figsize=(3.4*n, 7), squeeze=False)
    for i in range(n):
        diff, oot, r = images[i]
        a = ax[0][i]
        a.imshow(oot, origin="lower", cmap="viridis")
        a.plot(r["cx_o"], r["cy_o"], "w+", ms=12, mew=2)
        a.set_title(f"sector {r['sector']}  out-of-transit", fontsize=8)
        a.tick_params(labelsize=6)

        b = ax[1][i]
        b.imshow(diff, origin="lower", cmap="magma")
        b.plot(r["cx_o"], r["cy_o"], "w+", ms=12, mew=2, label="target")
        b.plot(r["cx_d"], r["cy_d"], "cx", ms=10, mew=2, label="dimming")
        b.set_title(f"difference   offset {r['offset_arcsec']:.1f}\"", fontsize=8)
        b.tick_params(labelsize=6)
        if i == 0:
            b.legend(fontsize=6, loc="upper right")
    fig.suptitle(f"TIC {tic}   mean offset {mean_off*TESS_PIXEL_ARCSEC:.2f} arcsec\n{verdict}",
                 fontsize=10)
    fig.tight_layout()
    p = os.path.join(OUT, f"TIC_{tic}_difference_image.png")
    fig.savefig(p, dpi=125)
    plt.close(fig)
    print(f"  wrote {p}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tic", type=int, default=None)
    ap.add_argument("--period", type=float, default=None)
    ap.add_argument("--epoch", type=float, default=np.nan)
    ap.add_argument("--targets", default=None,
                    help="CSV with TIC_ID and period_days columns")
    ap.add_argument("--sectors", type=int, nargs="*", default=None)
    ap.add_argument("--max-sectors", dest="max_sectors", type=int, default=8)
    args = ap.parse_args()

    jobs = []
    if args.targets:
        t = pd.read_csv(args.targets)
        idc = next(c for c in t.columns if c.upper() in ("TIC_ID", "TIC"))
        pc = next(c for c in t.columns if "period" in c.lower())
        ec = next((c for c in t.columns if "epoch" in c.lower()), None)
        for _, r in t.iterrows():
            jobs.append((int(r[idc]), float(r[pc]),
                         float(r[ec]) if ec and np.isfinite(r[ec]) else np.nan))
    elif args.tic and args.period:
        jobs.append((args.tic, args.period, args.epoch))
    else:
        ap.print_help()
        return 1

    all_rows = []
    for tic, P, E in jobs:
        d = analyse_target(tic, P, E, args.sectors, args.max_sectors)
        if d is not None:
            all_rows.append(d)

    if all_rows:
        out = pd.concat(all_rows, ignore_index=True)
        p = os.path.join(OUT, "centroid_results.csv")
        out.to_csv(p, index=False)
        print(f"\n[OK] {p}")
        print("\nSUMMARY")
        s = out.groupby("TIC_ID").agg(
            sectors=("sector", "count"),
            offset_arcsec=("mean_offset_arcsec", "first"),
            sigma=("offset_sigma", "first"),
            verdict=("verdict", "first"))
        print(s.round(2).to_string())
    print("""
INTERPRETATION
  A shallow transit gives a noise-dominated difference image, so an
  inconclusive result is the most common outcome and is NOT a pass. Report it
  as inconclusive. Only a small offset that is consistent across several
  sectors supports an on-target source.
""")
    return 0


if __name__ == "__main__":
    sys.exit(main())
