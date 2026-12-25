#!/usr/bin/env python3
"""
kepler_download.py

Parallel, resumable download of Kepler light curves for the census target list,
written straight into the npz schema dusttail_rescue.py reads.

Design notes, all of them learned the hard way this week:

  * ONE PRODUCT AT A TIME. download_all() is all-or-nothing, so a single broken
    HLSP kills the whole target. That is what cost us K2-22 b.

  * PER-QUARTER NORMALISATION. Kepler has 17 quarters with different apertures
    and focus. Concatenating without normalising each quarter by its own median
    leaves step functions that a two-sided profile happily fits as a dust tail.
    This is the same class of error as the detrending mask artifact.

  * BOUNDED DISK. Each worker downloads into its own temporary directory which
    is deleted after every target, so peak usage is one target's FITS files
    rather than the whole survey. Runs comfortably in 30 GB.

  * RESUMABLE. Targets with an existing npz are skipped, so you can stop and
    restart freely. Failures are logged, never fatal.

  * LONG CADENCE BY DEFAULT. Short cadence is 30x the data volume. Note the
    tradeoff honestly: Kepler long cadence is 29.4 minutes, so a 1.3-hour
    transit gets only about 3 in-transit samples. That smearing suppresses
    exactly the asymmetry you are looking for. Survey in long cadence, then
    re-download survivors in short cadence with --cadence short.

Usage:

    python3 kepler_download.py \\
        --list kepler_download_list.csv \\
        --catalog catalogs/kepler/kepler_dr25_tce.csv \\
        --out validated_pipeline_v2/cache \\
        --workers 6

Check progress from another terminal:

    ls validated_pipeline_v2/cache/*.npz | wc -l
    tail -f kepler_download.log
"""

from __future__ import annotations

import os
import sys
import json
import time
import shutil
import argparse
import tempfile
import warnings
import traceback
from multiprocessing import Pool

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

LOG = "kepler_download.log"


# =============================================================================
# CATALOG
# =============================================================================
def load_targets(list_path, catalog_path, require_period=True):
    """
    Target ids from the list, with period and epoch from the DR25 catalogue.

    require_period=False is for samples of stars deliberately chosen to have NO
    TCE, such as an exocomet search. Those stars have no catalogue period, and
    a single-event search does not need one: it works on the unfolded series.
    """
    ids = pd.read_csv(list_path)
    col = next((c for c in ids.columns if c.upper() in
                ("TIC_ID", "KEPID", "KIC", "ID")), ids.columns[0])
    want = pd.to_numeric(ids[col], errors="coerce").dropna().astype(np.int64).unique()

    if not require_period or not catalog_path or not os.path.exists(catalog_path):
        print(f"[INFO] no period required: {len(want)} targets, "
              "raw time series only")
        return [dict(kic=int(i), period=np.nan, epoch=np.nan) for i in want]

    cat = pd.read_csv(catalog_path, comment="#", low_memory=False)
    kid = next((c for c in cat.columns if c.lower() in ("kepid", "ticid", "id")), None)
    per = next((c for c in cat.columns if c.lower() in
                ("tce_period", "koi_period", "period")), None)
    epo = next((c for c in cat.columns if c.lower() in
                ("tce_time0bk", "tce_time0bt", "koi_time0bk", "epoch")), None)
    snr = next((c for c in cat.columns if c.lower() in
                ("tce_model_snr", "koi_model_snr", "snr")), None)
    if kid is None or per is None:
        raise SystemExit(f"[FATAL] catalogue lacks id/period columns; has {list(cat.columns)[:15]}")

    cat["_id"] = pd.to_numeric(cat[kid], errors="coerce").astype("Int64")
    cat["_p"] = pd.to_numeric(cat[per], errors="coerce")
    cat["_e"] = pd.to_numeric(cat[epo], errors="coerce") if epo else np.nan
    cat["_s"] = pd.to_numeric(cat[snr], errors="coerce") if snr else 0.0

    # A star can host several TCEs. Keep the strongest.
    cat = cat.sort_values("_s", ascending=False).drop_duplicates("_id")
    lut = cat.set_index("_id")[["_p", "_e"]].to_dict("index")

    out, missing = [], 0
    for i in want:
        r = lut.get(i)
        if r is None or not np.isfinite(r["_p"]) or r["_p"] <= 0:
            if require_period:
                missing += 1
                continue
            out.append(dict(kic=int(i), period=np.nan, epoch=np.nan))
            continue
        out.append(dict(kic=int(i), period=float(r["_p"]),
                        epoch=float(r["_e"]) if np.isfinite(r["_e"]) else np.nan))
    if missing:
        print(f"[INFO] {missing} targets had no catalogue period and were skipped "
              "(pass --no-period to keep them)")
    return out


# =============================================================================
# DOWNLOAD
# =============================================================================
BAD_AUTHORS = {"K2VARCAT", "K2SC"}


def fetch_one(kic, cadence, tmpdir):
    """Download products individually into tmpdir, tolerating failures."""
    from lightkurve import search_lightcurve

    kwargs = dict(mission="Kepler", author="Kepler")
    if cadence:
        kwargs["cadence"] = cadence
    res = search_lightcurve(f"KIC {kic}", **kwargs)
    if len(res) == 0:
        res = search_lightcurve(f"KIC {kic}", mission="Kepler")
        if len(res) == 0:
            return []

    segments = []
    for i in range(len(res)):
        one = res[i]
        try:
            a = str(one.table["author"][0]) if "author" in one.table.colnames else ""
        except Exception:
            a = ""
        if a.upper() in BAD_AUTHORS:
            continue
        try:
            lc = one.download(download_dir=tmpdir)
        except Exception:
            continue
        if lc is None or len(lc) == 0:
            continue
        try:
            t = np.asarray(lc.time.value, dtype=float)
            f = np.asarray(lc.flux.value, dtype=float)
            try:
                e = np.asarray(lc.flux_err.value, dtype=float)
            except Exception:
                e = np.full_like(f, np.nan)
        except Exception:
            continue
        ok = np.isfinite(t) & np.isfinite(f)
        if ok.sum() < 100:
            continue
        t, f, e = t[ok], f[ok], e[ok]
        med = float(np.nanmedian(f))
        if not np.isfinite(med) or med == 0:
            continue
        # normalise this quarter by its own median before concatenating
        segments.append((t, f / med, e / med))
    return segments


def write_npz(out_dir, kic, period, epoch, segments):
    t = np.concatenate([s[0] for s in segments])
    f = np.concatenate([s[1] for s in segments])
    e = np.concatenate([s[2] for s in segments])
    q = np.concatenate([np.full(len(s[0]), i, dtype=np.int16)
                        for i, s in enumerate(segments)])
    order = np.argsort(t)
    t, f, e, q = t[order], f[order], e[order], q[order]
    n = len(t)

    npz = os.path.join(out_dir, f"TIC_{kic}_validated.npz")
    js = os.path.join(out_dir, f"TIC_{kic}_summary.json")
    np.savez_compressed(
        npz,
        time=t, raw_flux=f.astype(np.float32), trend=np.ones(n, dtype=np.float32),
        detrended_time_flux=f.astype(np.float32),
        flux_err_time=e.astype(np.float32), sector_time=q,
        phase=np.zeros(1, dtype=np.float32), flux=f.astype(np.float32),
        flux_err=e.astype(np.float32), sector=np.unique(q),
        local_centers=np.zeros(1), local_flux=np.zeros(1),
        local_unc=np.zeros(1), local_count=np.zeros(1), vector=np.zeros(1),
    )
    with open(js, "w", encoding="utf-8") as fh:
        json.dump({"TIC_ID": int(kic), "mission": "Kepler",
                   "period_days": (float(period) if np.isfinite(period) else None),
                   "epoch": float(epoch) if np.isfinite(epoch) else float(t[0]),
                   "no_tce": bool(not np.isfinite(period)),
                   "n_points": int(n), "n_quarters": int(len(segments)),
                   "baseline_days": float(t[-1] - t[0])}, fh, indent=2)
    return n, float(t[-1] - t[0])


def worker(job):
    kic, period, epoch, out_dir, cadence = job
    npz = os.path.join(out_dir, f"TIC_{kic}_validated.npz")
    if os.path.exists(npz):
        return (kic, "cached", 0, 0.0)

    tmpdir = tempfile.mkdtemp(prefix=f"lk_{kic}_")
    try:
        segments = fetch_one(kic, cadence, tmpdir)
        if not segments:
            return (kic, "no_data", 0, 0.0)
        n, span = write_npz(out_dir, kic, period, epoch, segments)
        return (kic, "ok", n, span)
    except Exception as exc:
        return (kic, f"error: {type(exc).__name__}: {str(exc)[:70]}", 0, 0.0)
    finally:
        # bounded disk: this target's FITS files go away immediately
        shutil.rmtree(tmpdir, ignore_errors=True)


# =============================================================================
# MAIN
# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--catalog", default=None,
                    help="DR25 TCE csv; omit with --no-period")
    ap.add_argument("--no-period", dest="no_period", action="store_true",
                    help="targets have no TCE; fetch raw time series only")
    ap.add_argument("--out", default="validated_pipeline_v2/cache")
    ap.add_argument("--workers", type=int, default=6,
                    help="6-8 is polite to MAST; more invites throttling")
    ap.add_argument("--cadence", default="long", choices=["long", "short", "any"])
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    targets = load_targets(args.list, args.catalog,
                           require_period=not args.no_period)
    if args.limit:
        targets = targets[: args.limit]

    todo = [t for t in targets
            if not os.path.exists(os.path.join(args.out, f"TIC_{t['kic']}_validated.npz"))]
    print(f"targets in list      : {len(targets)}")
    print(f"already cached       : {len(targets) - len(todo)}")
    print(f"to download          : {len(todo)}")
    print(f"workers              : {args.workers}")
    print(f"cadence              : {args.cadence}")
    print(f"output               : {args.out}")
    print(f"log                  : {LOG}\n")
    if not todo:
        print("nothing to do.")
        return 0

    cadence = None if args.cadence == "any" else args.cadence
    jobs = [(t["kic"], t["period"], t["epoch"], args.out, cadence) for t in todo]

    t0 = time.time()
    counts = {"ok": 0, "no_data": 0, "cached": 0, "error": 0}
    with open(LOG, "a", encoding="utf-8") as log:
        log.write(f"\n=== run started {time.ctime()}  {len(todo)} targets ===\n")
        with Pool(args.workers) as pool:
            for i, (kic, status, n, span) in enumerate(
                    pool.imap_unordered(worker, jobs, chunksize=1), 1):
                key = "error" if status.startswith("error") else status
                counts[key] = counts.get(key, 0) + 1
                log.write(f"{kic}\t{status}\t{n}\t{span:.1f}\n")
                log.flush()
                if i % 25 == 0 or i == len(todo):
                    el = time.time() - t0
                    rate = i / el if el > 0 else 0
                    eta = (len(todo) - i) / rate / 60 if rate > 0 else 0
                    print(f"  {i}/{len(todo)}  ok={counts['ok']} "
                          f"no_data={counts['no_data']} err={counts['error']}  "
                          f"{rate * 3600:.0f}/hr  eta {eta:.0f} min")

    print("\nDONE")
    for k, v in counts.items():
        print(f"  {k:<10} {v}")
    print(f"\nelapsed: {(time.time() - t0) / 60:.1f} min")

    for k in (12557548, 8639908):
        p = os.path.join(args.out, f"TIC_{k}_validated.npz")
        print(f"  control {k}: {'cached' if os.path.exists(p) else 'MISSING'}")

    print("\nNext:")
    print("  python3 dusttail_rescue.py restats --plots 60")
    print("  python3 dusttail_rescue.py vet")
    return 0


if __name__ == "__main__":
    sys.exit(main())
