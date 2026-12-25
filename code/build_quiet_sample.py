#!/usr/bin/env python3
"""
build_quiet_sample.py

Build the RIGHT target list for an exocomet search: quiet Kepler stars with no
Threshold Crossing Event and no Kepler Object of Interest.

WHY A NEW SAMPLE
    The 1,238 stars already on disk were selected for anomalously long transit
    durations (R_dur >= 1.0). That selection enriches for eclipsing binaries,
    which are precisely the contaminant an exocomet search cannot tolerate: a
    partially-masked eclipse looks like a deep single event. Running the comet
    filter on that sample returned a median event depth of 9,123 ppm when real
    exocomet events are 500-1000 ppm.

    Rappaport et al. (2018), the only photometric exocomet detections to date,
    searched quiet stars. Their two hosts, KIC 3542116 and KIC 11084727, are
    ordinary F/A dwarfs with no transiting planet.

SELECTION
    Start from the DR25 stellar table (~200,000 Kepler targets) and keep stars
    that are:

      no TCE          nothing in the DR25 TCE catalogue. This is the key cut:
                      any periodic dimming makes single-event vetting far
                      harder, and it removes the EB population wholesale.
      no KOI          nothing in the cumulative KOI table either.
      bright enough   Kepler magnitude 11-14. Fainter than ~14 and a 500 ppm
                      event is below the noise; brighter than ~11 saturates.
      right spectral  Teff 5,500-9,000 K, radius 0.8-2.5 Rsun. Both known
                      hosts are F/A dwarfs. Debris discs, which supply the
                      comets, are far more common around A and F stars than
                      around M dwarfs, so this is a physically motivated
                      enrichment rather than an arbitrary cut.
      well characterised  radius, Teff and logg all present.

    The Teff cut is worth stating explicitly in a writeup as a prior, because it
    is a choice: it raises the expected yield but means the search says nothing
    about comet populations around cool stars.

USAGE
    python3 build_quiet_sample.py --n 5000
    python3 build_quiet_sample.py --n 5000 --teff-min 4500 --teff-max 10000

Then:
    python3 kepler_download.py --list quiet_sample.csv \\
        --catalog catalogs/kepler/kepler_dr25_tce.csv \\
        --out quiet_cache --workers 6
"""

from __future__ import annotations

import os
import argparse

import numpy as np
import pandas as pd

STELLAR = "catalogs/kepler/dr25_stellar.csv"
TCE = "catalogs/kepler/kepler_dr25_tce.csv"
KOI = "catalogs/kepler/koi_cumulative.csv"
OUT = "quiet_sample.csv"

# The two known photometric exocomet hosts, for reference and as controls.
KNOWN_HOSTS = {3542116: "Rappaport et al. 2018, 3 events",
               11084727: "Rappaport et al. 2018, 3 events"}


def col(df, *names):
    for n in names:
        for c in df.columns:
            if c.lower() == n.lower():
                return pd.to_numeric(df[c], errors="coerce")
    return pd.Series(np.nan, index=df.index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000, help="sample size")
    ap.add_argument("--kepmag-min", dest="kmin", type=float, default=11.0)
    ap.add_argument("--kepmag-max", dest="kmax", type=float, default=14.0)
    ap.add_argument("--teff-min", dest="tmin", type=float, default=5500.0)
    ap.add_argument("--teff-max", dest="tmax", type=float, default=9000.0)
    ap.add_argument("--rad-min", dest="rmin", type=float, default=0.8)
    ap.add_argument("--rad-max", dest="rmax", type=float, default=2.5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    for p in (STELLAR, TCE):
        if not os.path.exists(p):
            print(f"[FATAL] {p} not found.")
            print("        The stellar table comes from:")
            print("        curl -L -o catalogs/kepler/dr25_stellar.csv \\")
            print("          'https://exoplanetarchive.ipac.caltech.edu/cgi-bin/"
                  "nstedAPI/nph-nstedAPI?table=q1_q17_dr25_stellar&"
                  "select=kepid,teff,logg,radius,mass,kepmag&format=csv'")
            return 1

    st = pd.read_csv(STELLAR, comment="#", low_memory=False)
    print(f"[INFO] DR25 stellar table: {len(st)} rows")

    d = pd.DataFrame(dict(
        kepid=col(st, "kepid").astype("Int64"),
        teff=col(st, "teff"), logg=col(st, "logg"),
        radius=col(st, "radius"), mass=col(st, "mass"),
        kepmag=col(st, "kepmag"),
    )).dropna(subset=["kepid"]).drop_duplicates("kepid")

    tce = pd.read_csv(TCE, comment="#", low_memory=False)
    tce_ids = set(pd.to_numeric(tce["kepid"], errors="coerce").dropna().astype(np.int64))
    print(f"[INFO] stars with at least one TCE: {len(tce_ids)}")

    koi_ids = set()
    if os.path.exists(KOI):
        k = pd.read_csv(KOI)
        koi_ids = set(pd.to_numeric(k["kepid"], errors="coerce").dropna().astype(np.int64))
        print(f"[INFO] stars with at least one KOI: {len(koi_ids)}")

    n0 = len(d)
    d = d[~d["kepid"].astype(np.int64).isin(tce_ids | koi_ids)]
    print(f"[INFO] after removing TCE and KOI hosts: {len(d)}  "
          f"({100 * len(d) / n0:.1f}% of the catalogue)")

    steps = [
        ("magnitude", d["kepmag"].between(args.kmin, args.kmax)),
        ("temperature", d["teff"].between(args.tmin, args.tmax)),
        ("radius", d["radius"].between(args.rmin, args.rmax)),
        ("logg present", d["logg"].notna()),
    ]
    for label, mask in steps:
        before = len(d)
        d = d[mask.reindex(d.index, fill_value=False)]
        print(f"       after {label:<14}: {len(d):>7}   (removed {before - len(d)})")

    if len(d) == 0:
        print("[FATAL] nothing survives. Loosen the cuts.")
        return 1

    rng = np.random.default_rng(args.seed)
    n = min(args.n, len(d))
    # Sample at random rather than taking the brightest: a magnitude-ordered
    # sample would correlate the noise floor with any trend across the list.
    sel = d.iloc[rng.choice(len(d), size=n, replace=False)].copy()
    sel = sel.sort_values("kepmag")

    # Add the known exocomet hosts as positive controls if they are in the
    # stellar table. They will not pass the no-TCE cut necessarily, so force them.
    ctrl = []
    for kic, note in KNOWN_HOSTS.items():
        row = pd.DataFrame(dict(kepid=[kic]))
        for c in ("teff", "logg", "radius", "mass", "kepmag"):
            v = d.loc[d["kepid"] == kic, c]
            row[c] = float(v.iloc[0]) if len(v) else np.nan
        ctrl.append(row)
        print(f"[INFO] adding control KIC {kic}  ({note})")
    if ctrl:
        sel = pd.concat([pd.concat(ctrl, ignore_index=True), sel], ignore_index=True)
        sel = sel.drop_duplicates("kepid")

    sel[["kepid"]].rename(columns={"kepid": "TIC_ID"}).to_csv(OUT, index=False)
    sel.to_csv("quiet_sample_full.csv", index=False)

    print(f"\n[OK] {OUT}   ({len(sel)} targets, including "
          f"{len(KNOWN_HOSTS)} known exocomet hosts as controls)")
    print(f"[OK] quiet_sample_full.csv  (with stellar parameters)")
    print("\nSAMPLE PROPERTIES")
    print(sel[["kepmag", "teff", "radius", "logg"]].describe().round(2).to_string())

    est_gb = len(sel) * 0.006
    print(f"\nestimated download: about {est_gb:.1f} GB, "
          f"{len(sel) * 12 / 3600:.1f} h at 6 workers")
    print("""
NEXT
    python3 kepler_download.py --list quiet_sample.csv --no-period \\
        --out quiet_cache --workers 6

    The --no-period flag matters: these stars have no TCE by design, so there is
    no catalogue period to look up. A single-event search needs only the raw
    time series, and without the flag every target would be skipped.
""")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
