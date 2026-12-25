#!/usr/bin/env python3
"""
================================================================================
kepler_nontce_sample.py
Build the non-TCE Kepler parent sample
================================================================================

WHY THIS EXISTS
    The Kepler TCE catalogue has been exhausted by this project: 17,230 unique
    stars, 2,611 physically eligible, all searched, zero new candidates.

    But a TCE is produced by a periodic transit search. A disintegrating planet
    whose depth varies by a factor of several, or whose transits are
    intermittent, or whose profile is so asymmetric that a box fit finds nothing
    convincing, may never generate a TCE at all. Those objects are invisible to
    any search that starts from the TCE list, including everything done so far
    in this project.

    This module builds the complement: physically plausible Kepler host stars
    with NO TCE. Roughly 180,000 of Kepler's 200,000 targets fall in this class,
    which is two orders of magnitude larger than the searched sample.

WHAT TO DO WITH IT
    These light curves have no catalogue period, so a folded transit search
    cannot be applied directly. Two options:

      1. Run a period search yourself (BLS or Lomb-Scargle) allowing for
         variable depth, then measure asymmetry at the recovered period. This
         is the template-free discovery channel.
      2. Run the aperiodic single-event search from exocomet_search_pipeline.py,
         which needs no period at all, and look for clusters of asymmetric
         events in the same star.

    Option 2 is cheaper and is the one this project has already validated.

SELECTION, STATED AS A PRIOR
    All four known disintegrating planets orbit cool dwarfs: Teff 3800-4600 K,
    radius 0.53-0.69 Rsun. The default cuts below target that population. This
    raises expected yield and means the search says nothing about hotter hosts.
    Widen with --teff-max if you want an unbiased sample.

USAGE
    python3 kepler_nontce_sample.py --n 50000
    python3 kepler_nontce_sample.py --n 50000 --teff-max 7000 --kepmag-max 15

Then download with kepler_download.py --no-period.
================================================================================
"""

from __future__ import annotations

import os
import argparse

import numpy as np
import pandas as pd

CAT = os.environ.get("KNT_CAT", "catalogs/kepler")
OUT = os.environ.get("KNT_OUT", ".")


def _num(df, *names):
    for n in names:
        for c in df.columns:
            if c.lower() == n.lower():
                return pd.to_numeric(df[c], errors="coerce")
    return pd.Series(np.nan, index=df.index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50000)
    ap.add_argument("--kepmag-min", dest="kmin", type=float, default=9.0)
    ap.add_argument("--kepmag-max", dest="kmax", type=float, default=15.5)
    ap.add_argument("--teff-min", dest="tmin", type=float, default=3300.0)
    ap.add_argument("--teff-max", dest="tmax", type=float, default=5500.0)
    ap.add_argument("--rad-min", dest="rmin", type=float, default=0.2)
    ap.add_argument("--rad-max", dest="rmax", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    sp = os.path.join(CAT, "dr25_stellar.csv")
    tp = os.path.join(CAT, "kepler_dr25_tce.csv")
    for p in (sp, tp):
        if not os.path.exists(p):
            print(f"[FATAL] {p} not found")
            return 1

    st = pd.read_csv(sp, comment="#", low_memory=False)
    d = pd.DataFrame(dict(kepid=_num(st, "kepid").astype("Int64"),
                          teff=_num(st, "teff"), logg=_num(st, "logg"),
                          radius=_num(st, "radius"), mass=_num(st, "mass"),
                          kepmag=_num(st, "kepmag"))
                     ).dropna(subset=["kepid"]).drop_duplicates("kepid")
    print(f"[INFO] DR25 stellar table: {len(d)} stars")

    tce = pd.read_csv(tp, comment="#", low_memory=False)
    have_tce = set(pd.to_numeric(tce["kepid"], errors="coerce").dropna().astype(np.int64))
    d = d[~d.kepid.astype(np.int64).isin(have_tce)]
    print(f"[INFO] {len(d)} stars with NO TCE "
          f"({len(have_tce)} have at least one)")

    for label, m in [("magnitude", d.kepmag.between(args.kmin, args.kmax)),
                     ("temperature", d.teff.between(args.tmin, args.tmax)),
                     ("radius", d.radius.between(args.rmin, args.rmax)),
                     ("logg present", d.logg.notna())]:
        before = len(d)
        d = d[m.reindex(d.index, fill_value=False)]
        print(f"       after {label:<14}: {len(d):>7}  (removed {before-len(d)})")

    if len(d) == 0:
        print("[FATAL] nothing survives; loosen the cuts")
        return 1

    rng = np.random.default_rng(args.seed)
    n = min(args.n, len(d))
    sel = d.iloc[rng.choice(len(d), size=n, replace=False)].copy()

    p = os.path.join(OUT, "kepler_nontce_list.csv")
    sel[["kepid"]].rename(columns={"kepid": "TIC_ID"}).to_csv(p, index=False)
    sel.to_csv(os.path.join(OUT, "kepler_nontce_full.csv"), index=False)

    print(f"\n[OK] {p}  ({len(sel)} targets)")
    print(sel[["kepmag", "teff", "radius"]].describe().round(2).to_string())
    print(f"""
estimated download: about {len(sel)*0.0011:.0f} GB,
                    {len(sel)/1000:.0f} hours at 6 workers

NEXT
    python3 kepler_download.py --list kepler_nontce_list.csv --no-period \\
        --out nontce_root/cache --workers 6

    Then, since these have no catalogue period, run the APERIODIC search:

    COMET_OUT=nontce_events XC_ROOT=nontce_root \\
        python3 exocomet_search_pipeline.py search

    A disintegrating planet missed by the TCE pipeline should appear as a
    cluster of asymmetric events in one star, recurring on a short period.
    Check the periodicity z-score: for an exocomet you want it LOW, but for a
    missed disintegrating planet you want it HIGH, since the events repeat.
""")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
