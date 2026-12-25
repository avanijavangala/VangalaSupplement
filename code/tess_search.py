#!/usr/bin/env python3
"""
================================================================================
tess_search.py
Scale the disintegrating-planet search to TESS
================================================================================

Kepler's TCE catalogue is exhausted: 17,230 unique stars, of which 2,611 are
physically eligible, all searched, zero new candidates. That sample is two
orders of magnitude below what a realistic search requires.

TESS is the only way to get there. This module builds a TESS target list from
the SPOC TCE catalogues across all sectors, applies the same physics gate that
was validated to retain the entire catalogued known population, and downloads
light curves for the survivors.

WHY TESS IS HARDER THAN KEPLER, STATED HONESTLY
    baseline      27 days per sector, against Kepler's 4 years. Depth
                  variability, the single most diagnostic statistic for this
                  class of object, needs many transits. A 1-day-period planet
                  gives 27 transits per sector against Kepler's 2,000. Prefer
                  targets observed in many sectors.
    precision     TESS is a 10 cm aperture against Kepler's 95 cm. A 500 ppm
                  transit, comfortably detected by Kepler, is marginal in TESS
                  for all but the brightest stars.
    crowding      21 arcsec pixels against Kepler's 4. Blending is far worse,
                  so the centroid and contamination checks matter more.

    The compensation is sample size: TESS has observed millions of stars
    against Kepler's 200,000. That is the whole argument for going there.

RECOMMENDED SCALE
    A machine with 32 GB RAM and 1 TB free disk can hold roughly 100,000 TESS
    2-minute light curves as npz. At an occurrence rate near 1.5e-05 that gives
    an expected yield of about 1.5 objects: the first search in this project
    with a realistic chance of a detection.

USAGE
    python3 tess_search.py catalogs --first 1 --last 90
    python3 tess_search.py gate
    python3 tess_search.py download --workers 8
    # then measure with disintegrating_planet_search.py pointed at the cache

Requires: numpy pandas matplotlib astroquery lightkurve
================================================================================
"""

from __future__ import annotations

import os
import sys
import glob
import math
import time
import shutil
import argparse
import tempfile
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = os.environ.get("TESS_ROOT", "tess_run")
CAT = os.path.join(ROOT, "catalogs")
CACHE = os.path.join(ROOT, "cache")
OUT = os.path.join(ROOT, "output")
for _d in (ROOT, CAT, CACHE, OUT):
    os.makedirs(_d, exist_ok=True)

G = 6.67430e-11
M_SUN = 1.98847e30
R_SUN = 6.957e8
R_EARTH = 6.371e6
DAY = 86400.0

# Physics gate: identical thresholds to physics_gate.py, which was validated to
# retain Kepler-1520 b and KOI-2700 b. Do not change these without re-running
# that validation.
MAX_PERIOD_D = 5.0
MIN_TEQ_K = 1400.0
MAX_OCCULTER_RATIO = 0.30
MIN_DEPTH_PPM = 100.0
MAX_DEPTH_PPM = 50000.0
MIN_SNR = 7.0
MAX_TMAG = 99.0   # disabled: no magnitude column in the SPOC TCE files            # fainter than this, a 1000 ppm transit is marginal
MIN_SECTORS = 2            # a single sector gives too few transits

TCE_BASE = "https://archive.stsci.edu/missions/tess/catalogs/tce/"

# BD+05 4868 Ab, the TESS-discovered disintegrating planet, is the positive
# control for this sample.
CONTROL_TIC = 466376085
CONTROL_NAME = "BD+05 4868 Ab"


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _num(df, *names):
    for n in names:
        for c in df.columns:
            if c.lower() == n.lower():
                return pd.to_numeric(df[c], errors="coerce")
    return pd.Series(np.nan, index=df.index)


# =============================================================================
# STAGE 1 - SECTOR TCE CATALOGUES
# =============================================================================
def stage_catalogs(args):
    """
    Emit a shell script that fetches the per-sector SPOC TCE stats CSVs.

    These are small text files, a few MB per sector. Downloading them for the
    whole mission is minutes, not hours, and it is the only catalogue step
    required before the physics gate can run.
    """
    sh = os.path.join(ROOT, "fetch_tess_tce.sh")
    with open(sh, "w") as fh:
        fh.write(f"""#!/usr/bin/env bash
set -u
mkdir -p "{CAT}" && cd "{CAT}"
BASE="{TCE_BASE}"
curl -sL "$BASE" -o _index.html
grep -oE 'tess[0-9]+-s[0-9]{{4}}-s[0-9]{{4}}_dvr-tcestats\\.csv' _index.html \\
  | sort -u > _all.txt
awk -F'-s' '{{ s=substr($2,1,4)+0;
  if (s >= {args.first} && s <= {args.last}) print }}' _all.txt > _want.txt
echo "sector files to fetch: $(wc -l < _want.txt)"
while read -r f; do
  [ -s "$f" ] && {{ echo "have $f"; continue; }}
  echo "fetching $f"
  curl -sL --retry 3 --retry-delay 2 "$BASE$f" -o "$f"
done < _want.txt
echo "done; csv files in $(pwd)"
""")
    os.chmod(sh, 0o755)
    log(f"wrote {sh}")
    log(f"run it:  bash {sh}")
    log("then:    python3 tess_search.py gate")
    return 0


# =============================================================================
# STAGE 2 - PHYSICS GATE
# =============================================================================
def stage_gate(args):
    files = sorted(glob.glob(os.path.join(CAT, "*.csv")))
    files = [f for f in files if not os.path.basename(f).startswith("_")]
    if not files:
        log(f"FATAL: no sector CSVs in {CAT}. Run the catalogs stage first.")
        return 1

    frames = []
    for f in files:
        try:
            d = pd.read_csv(f, comment="#", low_memory=False)
        except Exception:
            continue
        if len(d):
            d["source_file"] = os.path.basename(f)
            frames.append(d)
    if not frames:
        log("FATAL: no readable sector files")
        return 1
    t = pd.concat(frames, ignore_index=True, sort=False)
    log(f"gate: {len(t)} TCE rows from {len(frames)} sector files")

    d = pd.DataFrame()
    d["TIC"] = _num(t, "ticid", "tic_id", "tic").astype("Int64")
    d["period_days"] = _num(t, "tce_period", "orbital_period")
    d["duration_hr"] = _num(t, "tce_duration", "transit_duration")
    d["depth_ppm"] = _num(t, "tce_depth", "transit_depth")
    d["snr"] = _num(t, "tce_model_snr", "tce_snr")
    d["epoch"] = _num(t, "tce_time0bt", "tce_time0bk")
    d["R_star"] = _num(t, "tce_srad", "tce_sradius", "star_radius")
    d["logg"] = _num(t, "tce_slogg", "star_logg")
    d["T_eff"] = _num(t, "tce_steff", "star_teff")
    d["Tmag"] = _num(t, "tce_tmag", "tmag", "tess_mag", "tmag_tce",
                     "tessmag", "TESSmag", "mag", "kepmag")
    mass = _num(t, "tce_smass", "star_mass")

    with np.errstate(invalid="ignore", divide="ignore"):
        m_logg = (np.power(10.0, d["logg"]) * 1e-2 *
                  (d["R_star"] * R_SUN) ** 2 / G / M_SUN)
        d["M_star"] = np.where(np.isfinite(mass) & (mass > 0), mass, m_logg)
        a = np.cbrt(G * d["M_star"] * M_SUN * (d["period_days"] * DAY) ** 2
                    / (4 * np.pi ** 2))
        d["a_over_Rstar"] = a / (d["R_star"] * R_SUN)
        d["T_eq"] = d["T_eff"] * np.sqrt(1.0 / d["a_over_Rstar"])
        d["occulter_ratio"] = np.sqrt(d["depth_ppm"] / 1e6)
        d["occulter_Rearth"] = d["occulter_ratio"] * d["R_star"] * 109.2
        arg = np.clip(1.0 / d["a_over_Rstar"], -1, 1)
        d["T_max_hr"] = d["period_days"] * np.arcsin(arg) / np.pi * 24.0
        d["R_dur"] = d["duration_hr"] / d["T_max_hr"]

    # how many sectors observed each target: more sectors, more transits
    sec = d.groupby("TIC").size().rename("n_tce_rows")
    d = d.merge(sec, on="TIC", how="left")

    d["pass_snr"] = d.snr >= MIN_SNR
    d["pass_period"] = d.period_days.between(0.1, MAX_PERIOD_D)
    d["pass_depth"] = d.depth_ppm.between(MIN_DEPTH_PPM, MAX_DEPTH_PPM)
    d["pass_size"] = d.occulter_ratio < MAX_OCCULTER_RATIO
    d["pass_teq"] = d.T_eq > MIN_TEQ_K
    d["pass_mag"] = d.Tmag.fillna(99) <= MAX_TMAG
    hard = ["pass_snr", "pass_period", "pass_depth", "pass_size",
            "pass_teq", "pass_mag"]
    d["passes_gate"] = d[hard].fillna(False).all(axis=1)

    log("\nHARD CUT CASCADE")
    m = pd.Series(True, index=d.index)
    for c, lab in zip(hard, [f"SNR >= {MIN_SNR}", f"P < {MAX_PERIOD_D} d",
                             f"depth {MIN_DEPTH_PPM:.0f}-{MAX_DEPTH_PPM:.0f} ppm",
                             f"occulter < {MAX_OCCULTER_RATIO}",
                             f"T_eq > {MIN_TEQ_K:.0f} K",
                             f"Tmag <= {MAX_TMAG}"]):
        before = int(m.sum())
        m &= d[c].fillna(False)
        log(f"  {lab:<28} {before:>8} -> {int(m.sum()):>8}")

    p = d[d.passes_gate].sort_values("snr", ascending=False).drop_duplicates("TIC")
    d.to_csv(os.path.join(OUT, "tess_gate_full.csv"), index=False)
    p.to_csv(os.path.join(OUT, "tess_gate_passing.csv"), index=False)
    p[["TIC"]].rename(columns={"TIC": "TIC_ID"}).to_csv(
        os.path.join(OUT, "tess_download_list.csv"), index=False)

    log(f"\nunique TIC passing the gate: {len(p)} of {d.TIC.nunique()}")
    c = d[d.TIC == CONTROL_TIC]
    if len(c):
        log(f"  CONTROL {CONTROL_NAME}: in catalogue, "
            f"passes={bool(c.passes_gate.any())}")
    else:
        log(f"  CONTROL {CONTROL_NAME}: not in these sectors "
            f"(it is in sectors 55 and 82)")
    est_gb = len(p) * 0.0015 * 3
    log(f"\nestimated download: about {est_gb:.0f} GB, "
        f"{len(p)/900:.0f} hours at 8 workers")
    return 0


# =============================================================================
# STAGE 3 - DOWNLOAD
# =============================================================================
def _fetch(job):
    tic, cadence = job
    npz = os.path.join(CACHE, f"T{tic}.npz")
    if os.path.exists(npz):
        return (tic, "cached")
    tmp = tempfile.mkdtemp(prefix=f"tl{tic}_")
    try:
        from lightkurve import search_lightcurve
        res = None
        for kw in ({"mission": "TESS", "author": "SPOC"},
                   {"mission": "TESS", "author": "QLP"},
                   {"mission": "TESS"}):
            try:
                r = search_lightcurve(f"TIC {tic}", **kw)
                if len(r):
                    res = r
                    break
            except Exception:
                continue
        if res is None:
            return (tic, "no_data")

        segs = []
        for i in range(len(res)):
            try:
                lc = res[i].download(download_dir=tmp)
            except Exception:
                continue
            if lc is None or len(lc) == 0:
                continue
            try:
                t = np.asarray(lc.time.value, float)
                f = np.asarray(lc.flux.value, float)
                try:
                    e = np.asarray(lc.flux_err.value, float)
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
            # per-sector normalisation, for the same reason as per-quarter
            # normalisation in Kepler: sector-to-sector offsets otherwise look
            # like transit structure when folded.
            segs.append((t, f / med, e / med))
        if not segs:
            return (tic, "no_usable")
        if len(segs) < MIN_SECTORS:
            return (tic, "too_few_sectors")

        t = np.concatenate([s[0] for s in segs])
        f = np.concatenate([s[1] for s in segs])
        e = np.concatenate([s[2] for s in segs])
        sec = np.concatenate([np.full(len(s[0]), i, np.int16)
                              for i, s in enumerate(segs)])
        o = np.argsort(t)
        np.savez_compressed(npz, time=t[o], flux=f[o].astype(np.float32),
                            flux_err=e[o].astype(np.float32), sector=sec[o],
                            n_sectors=len(segs))
        return (tic, "ok")
    except Exception as exc:
        return (tic, f"error:{type(exc).__name__}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def stage_download(args):
    lp = os.path.join(OUT, "tess_download_list.csv")
    if not os.path.exists(lp):
        log("FATAL: run the gate stage first")
        return 1
    ids = pd.read_csv(lp).TIC_ID.astype(int).tolist()
    if args.limit:
        ids = ids[: args.limit]
    todo = [i for i in ids if not os.path.exists(os.path.join(CACHE, f"T{i}.npz"))]
    log(f"download: {len(todo)} of {len(ids)}, {args.workers} workers")
    if not todo:
        return 0
    jobs = [(i, args.cadence) for i in todo]
    counts, t0 = {}, time.time()
    with Pool(args.workers) as pool:
        for i, (tic, st) in enumerate(pool.imap_unordered(_fetch, jobs), 1):
            k = st.split(":")[0]
            counts[k] = counts.get(k, 0) + 1
            if i % 50 == 0 or i == len(todo):
                el = (time.time() - t0) / 3600
                rate = i / max(el, 1e-9)
                log(f"  {i}/{len(todo)}  {counts}  {rate:.0f}/hr  "
                    f"eta {(len(todo)-i)/max(rate,1e-9):.1f} h")
                # bounded disk: clear the shared lightkurve cache periodically
                lk = os.path.expanduser("~/.lightkurve/cache/mastDownload")
                shutil.rmtree(lk, ignore_errors=True)
    log(f"download complete: {counts}")
    log(f"\nNext: measure with disintegrating_planet_search.py pointed at {CACHE}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["catalogs", "gate", "download"])
    ap.add_argument("--first", type=int, default=1)
    ap.add_argument("--last", type=int, default=90)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--cadence", default="long")
    args = ap.parse_args()
    log(f"root: {os.path.abspath(ROOT)}")
    return dict(catalogs=stage_catalogs, gate=stage_gate,
                download=stage_download)[args.stage](args)


if __name__ == "__main__":
    sys.exit(main())
