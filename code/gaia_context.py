#!/usr/bin/env python3
"""
gaia_context.py

ONE bulk catalog query for your whole sample. No light curves. Minutes, not days.

For every TIC it pulls stellar parameters and contamination from the TESS Input
Catalog and computes:

    M_G   absolute Gaia magnitude  ->  what kind of star this actually is
    contratio / numcont            ->  how crowded the aperture is

Why this matters. TIC 377658867 survived every photometric test in the pipeline
and was killed in ten minutes by two catalog numbers: M_G = 4.70 (so not a white
dwarf) and 152 neighbours within an arcminute (so probably blended). Running that
check on the whole sample BEFORE downloading anything tells you which targets are
worth the download time.

It is also how you find the interesting things. Any target with M_G > 10 is a
white dwarf, and a white dwarf with deep variable asymmetric dips is a
WD 1145+017 analogue. Only one such system is well established. If one is sitting
in your 1,378, this is what surfaces it.

    python3 gaia_context.py                  # all targets in rescued_statistics.csv
    python3 gaia_context.py --ids recache_list.csv recache_control.csv
    python3 gaia_context.py --chunk 100      # smaller chunks if the query times out

Output: gaia_context.csv, plus a printed summary.
"""

from __future__ import annotations

import os
import sys
import time
import argparse

import numpy as np
import pandas as pd

TABLES = os.path.join(os.environ.get("RESCUE_OUT", "rescue_output"), "tables")
STATS = os.path.join(TABLES, "rescued_statistics.csv")
OUT = "gaia_context.csv"
RAW = "gaia_context_raw.csv"

# TIC columns worth keeping. Not every release carries every one, so anything
# missing is filled with NaN rather than crashing the run.
WANT = ["ID", "ra", "dec", "plx", "e_plx", "gallong", "gallat", "Tmag",
        "GAIAmag", "e_GAIAmag", "Teff", "logg", "rad", "mass", "lum", "d",
        "ebv", "contratio", "numcont", "Jmag", "Kmag", "objType", "lumclass"]


def read_ids(paths):
    ids = []
    for p in paths:
        if not os.path.exists(p):
            print(f"[WARN] {p} not found, skipping")
            continue
        d = pd.read_csv(p)
        col = next((c for c in d.columns if c.upper() in
                    ("TIC_ID", "TICID", "TIC", "ID")), None)
        if col is None:
            print(f"[WARN] no TIC column in {p}; columns are {list(d.columns)[:8]}")
            continue
        v = pd.to_numeric(d[col], errors="coerce").dropna().astype(np.int64)
        ids.extend(v.tolist())
        print(f"       {p}: {len(v)} ids")
    return sorted(set(ids))


def query_tic(ids, chunk=200, pause=1.0, retries=3):
    """Chunked TIC query against MAST. Saves progress so a failure loses nothing."""
    try:
        from astroquery.mast import Catalogs
    except ImportError:
        print("[FATAL] astroquery is not installed:  pip install astroquery")
        return None

    done = []
    if os.path.exists(RAW):
        try:
            prev = pd.read_csv(RAW)
            have = set(pd.to_numeric(prev["ID"], errors="coerce").dropna().astype(np.int64))
            ids = [i for i in ids if i not in have]
            done.append(prev)
            print(f"[INFO] resuming: {len(have)} already fetched, {len(ids)} to go")
        except Exception:
            pass

    n = len(ids)
    for k in range(0, n, chunk):
        part = [str(i) for i in ids[k:k + chunk]]
        got = None
        for attempt in range(retries):
            try:
                t = Catalogs.query_criteria(catalog="Tic", ID=part)
                got = t.to_pandas()
                break
            except Exception as exc:
                wait = 3 * (attempt + 1)
                print(f"[WARN] chunk {k // chunk + 1} attempt {attempt + 1} failed "
                      f"({str(exc)[:70]}), retrying in {wait}s")
                time.sleep(wait)
        if got is None:
            print(f"[WARN] chunk {k // chunk + 1} gave up; continuing")
            continue
        done.append(got)
        pd.concat(done, ignore_index=True, sort=False).to_csv(RAW, index=False)
        print(f"       {min(k + chunk, n)}/{n}")
        time.sleep(pause)

    if not done:
        return None
    return pd.concat(done, ignore_index=True, sort=False)


def add_context(t):
    """Absolute magnitude and a stellar classification from what the TIC gives us."""
    for c in WANT:
        if c not in t.columns:
            t[c] = np.nan
    for c in ("plx", "GAIAmag", "Tmag", "d", "Teff", "rad", "mass",
              "contratio", "numcont", "ebv", "gallat"):
        t[c] = pd.to_numeric(t[c], errors="coerce")

    # Distance: prefer the TIC value, fall back to the parallax.
    d_pc = t["d"].copy()
    from_plx = 1000.0 / t["plx"].where(t["plx"] > 0)
    d_pc = d_pc.where(np.isfinite(d_pc) & (d_pc > 0), from_plx)
    t["dist_pc"] = d_pc

    with np.errstate(invalid="ignore", divide="ignore"):
        dm = 5.0 * np.log10(d_pc) - 5.0
        t["M_G"] = t["GAIAmag"] - dm
        # E(B-V) -> A_G is roughly 2.8 * E(B-V); crude but enough to classify.
        t["M_G_dered"] = t["M_G"] - 2.8 * t["ebv"].fillna(0.0)

    def classify(r):
        mg, teff = r["M_G_dered"], r["Teff"]
        if not np.isfinite(mg):
            return "unknown"
        if mg > 10.0:
            return "WHITE_DWARF"
        if mg > 7.5 and np.isfinite(teff) and teff > 7000:
            return "hot_subdwarf_or_WD"
        if mg > 7.5:
            return "late_main_sequence"
        if mg < 1.0 and np.isfinite(teff) and teff < 5500:
            return "giant"
        if mg < 2.0:
            return "luminous_or_evolved"
        return "main_sequence"

    t["star_class"] = t.apply(classify, axis=1)
    t["crowded"] = (t["contratio"].fillna(0) > 0.1) | (t["numcont"].fillna(0) > 5)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*", default=None,
                    help="CSV files with a TIC column; default is rescued_statistics.csv")
    ap.add_argument("--chunk", type=int, default=200)
    args = ap.parse_args()

    paths = args.ids if args.ids else [STATS]
    print("reading TIC ids from:", ", ".join(paths))
    ids = read_ids(paths)
    if not ids:
        print("[FATAL] no TIC ids found.")
        return 1
    print(f"[INFO] {len(ids)} unique TIC ids\n")

    raw = query_tic(ids, chunk=args.chunk)
    if raw is None or raw.empty:
        print("[FATAL] no results returned.")
        return 1

    t = add_context(raw)
    t["TIC_ID"] = pd.to_numeric(t["ID"], errors="coerce").astype("Int64")

    keep = ["TIC_ID", "Tmag", "GAIAmag", "dist_pc", "M_G", "M_G_dered", "ebv",
            "Teff", "rad", "mass", "logg", "star_class", "contratio", "numcont",
            "crowded", "gallat", "ra", "dec"]
    out = t[[c for c in keep if c in t.columns]].drop_duplicates("TIC_ID")

    # Merge the pipeline statistics back in, if present.
    if os.path.exists(STATS):
        s = pd.read_csv(STATS)
        cols = [c for c in ("TIC_ID", "status", "data_mode", "period_days",
                            "depth_ppm", "tail_ratio", "delta_bic",
                            "depth_var_sigma", "mean_depth_snr") if c in s.columns]
        out = out.merge(s[cols], on="TIC_ID", how="left")

    out.to_csv(OUT, index=False)
    print(f"\n[OK] wrote {OUT}  ({len(out)} rows)\n")

    print("STELLAR CLASSIFICATION")
    print("-" * 60)
    for k, v in out["star_class"].value_counts(dropna=False).items():
        print(f"  {str(k):<24} {v:>6}")

    n_crowd = int(out["crowded"].sum()) if "crowded" in out else 0
    print(f"\ncrowded apertures (contratio > 0.1 or > 5 contaminants): {n_crowd}")

    wd = out[out["star_class"].isin(["WHITE_DWARF", "hot_subdwarf_or_WD"])]
    print("\n" + "=" * 60)
    if wd.empty:
        print("No white dwarfs in this sample.")
        print("That is a clean negative and worth stating: your TCE-selected")
        print("sample contains no WD hosts, so a WD-debris search needs a")
        print("Gaia-selected target list rather than a TCE-selected one.")
    else:
        print(f"WHITE DWARF / HOT SUBDWARF CANDIDATES: {len(wd)}")
        print("=" * 60)
        cols = [c for c in ("TIC_ID", "M_G_dered", "Teff", "Tmag", "dist_pc",
                            "period_days", "depth_ppm", "tail_ratio",
                            "depth_var_sigma", "crowded") if c in wd.columns]
        print(wd[cols].round(3).to_string(index=False))
        print("\nAny of these with a deep, variable, asymmetric dip is a")
        print("WD 1145+017 analogue. Only one such system is well established.")
        print("Re-cache these FIRST, ahead of everything else.")

    # Sanity check against the object we already killed by hand.
    ref = out[out["TIC_ID"] == 377658867]
    if not ref.empty:
        r = ref.iloc[0]
        print(f"\n[CHECK] TIC 377658867: M_G = {r.get('M_G', float('nan')):.2f}, "
              f"class = {r.get('star_class')}, crowded = {r.get('crowded')}")
        print("        Expect M_G near 4.7 and 'main_sequence'. If so, the")
        print("        classifier agrees with the manual analysis.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
