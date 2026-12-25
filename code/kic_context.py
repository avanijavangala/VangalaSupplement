#!/usr/bin/env python3
"""
kic_context.py

Stellar context for KEPLER targets, queried against the Kepler Input Catalog.

WHY THIS EXISTS
    gaia_context.py queries catalog="Tic". Kepler targets are identified by KIC
    number, and TIC and KIC are independent catalogues whose integer ID ranges
    overlap. Passing a KIC number to a TIC query silently returns a DIFFERENT
    REAL STAR, so the output looks perfectly reasonable and is entirely wrong.
    Any Kepler row in gaia_context.csv should be discarded.

    Everything here uses catalog="Kic", plus the DR25 stellar table if you have
    it, so the parameters belong to the star you actually observed.

USAGE
    python3 kic_context.py --ids rescue_output/tables/rescued_shortlist.csv
    python3 kic_context.py --ids kepler_download_list.csv --stellar catalogs/kepler/dr25_stellar.csv

Output: kic_context.csv
"""

from __future__ import annotations

import os
import time
import argparse

import numpy as np
import pandas as pd

OUT = "kic_context.csv"


def read_ids(paths):
    ids = []
    for p in paths:
        if not os.path.exists(p):
            print(f"[WARN] {p} not found")
            continue
        d = pd.read_csv(p)
        col = next((c for c in d.columns if c.upper() in
                    ("TIC_ID", "KEPID", "KIC", "ID")), d.columns[0])
        v = pd.to_numeric(d[col], errors="coerce").dropna().astype(np.int64)
        ids.extend(v.tolist())
        print(f"       {p}: {len(v)} ids")
    return sorted(set(ids))


DR25_STELLAR_URL = (
    "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query="
    "select+kepid,teff,logg,radius,mass,dens,feh,kepmag,ra,dec+"
    "from+q1_q17_dr25_stellar&format=csv"
)
LOCAL_STELLAR = "catalogs/kepler/dr25_stellar.csv"


def get_stellar_table(path=None):
    """
    Load the DR25 stellar table, downloading it once if needed.

    MAST does not support criteria queries against the KIC, and the DR25 stellar
    table is the better source regardless: it is the same set of parameters the
    Kepler pipeline itself used, with recalibrated radii and masses rather than
    the original KIC photometric estimates.
    """
    for p in (path, LOCAL_STELLAR, "dr25_stellar.csv"):
        if p and os.path.exists(p):
            print(f"[INFO] using local stellar table: {p}")
            return pd.read_csv(p, comment="#", low_memory=False)

    print("[INFO] downloading the DR25 stellar table (about 200,000 rows, one time)")
    os.makedirs(os.path.dirname(LOCAL_STELLAR), exist_ok=True)
    try:
        df = pd.read_csv(DR25_STELLAR_URL, comment="#", low_memory=False)
        df.to_csv(LOCAL_STELLAR, index=False)
        print(f"[OK] cached to {LOCAL_STELLAR}  ({len(df)} rows)")
        return df
    except Exception as exc:
        print(f"[FATAL] download failed: {str(exc)[:120]}")
        print("\n        Fetch it manually:")
        print(f'        curl -L -o {LOCAL_STELLAR} "{DR25_STELLAR_URL}"')
        return None


def col(df, *names):
    for n in names:
        for c in df.columns:
            if c.lower() == n.lower():
                return pd.to_numeric(df[c], errors="coerce")
    return pd.Series(np.nan, index=df.index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="+", required=True)
    ap.add_argument("--stellar", default=None,
                    help="path to the DR25 stellar CSV; downloaded if absent")
    args = ap.parse_args()

    ids = read_ids(args.ids)
    if not ids:
        print("[FATAL] no ids")
        return 1
    print(f"[INFO] {len(ids)} unique ids\n")

    st = get_stellar_table(args.stellar)
    if st is None:
        return 1

    sid = col(st, "kepid", "kic_kepler_id").astype("Int64")
    tbl = pd.DataFrame(dict(
        KIC=sid,
        T_eff=col(st, "teff"),
        logg=col(st, "logg"),
        R_star=col(st, "radius"),
        M_star=col(st, "mass"),
        dens=col(st, "dens"),
        feh=col(st, "feh"),
        kepmag=col(st, "kepmag"),
    )).drop_duplicates("KIC")

    out = pd.DataFrame({"KIC": pd.Series(ids, dtype="Int64")}).merge(
        tbl, on="KIC", how="left")
    n_found = int(out["R_star"].notna().sum())
    print(f"[INFO] stellar parameters found for {n_found}/{len(out)} targets")
    if n_found < len(out):
        missing = out.loc[out["R_star"].isna(), "KIC"].tolist()
        print(f"       not in the DR25 stellar table: {missing}")
        print("       (TESS targets in the shortlist will not be here; that is expected)")

    stats = os.path.join("rescue_output", "tables", "rescued_statistics.csv")
    if os.path.exists(stats):
        s = pd.read_csv(stats).rename(columns={"TIC_ID": "KIC"})
        keep = [c for c in ("KIC", "period_days", "depth_ppm", "tail_ratio",
                            "delta_bic", "depth_var_sigma", "mean_depth_snr",
                            "n_transits", "secondary_sigma", "odd_even_sigma",
                            "per_transit_snr") if c in s.columns]
        out = out.merge(s[keep], on="KIC", how="left")

        with np.errstate(invalid="ignore", divide="ignore"):
            rr = np.sqrt(out["depth_ppm"] / 1e6)
            out["Rocc_over_Rstar"] = rr
            out["Rocc_Rearth"] = rr * out["R_star"] * 109.2
            # equilibrium temperature: dust tails need extreme irradiation
            a_over_r = np.cbrt(
                6.674e-11 * out["M_star"] * 1.98847e30
                * (out["period_days"] * 86400.0) ** 2 / (4 * np.pi ** 2)
            ) / (out["R_star"] * 6.957e8)
            out["a_over_Rstar"] = a_over_r
            out["T_eq"] = out["T_eff"] * np.sqrt(1.0 / a_over_r)
        out["stellar_companion"] = rr > 0.3

    out.to_csv(OUT, index=False)
    print(f"\n[OK] wrote {OUT}\n")

    show = [c for c in ("KIC", "kepmag", "T_eff", "R_star", "M_star",
                        "period_days", "a_over_Rstar", "T_eq", "depth_ppm",
                        "Rocc_over_Rstar", "Rocc_Rearth", "tail_ratio",
                        "depth_var_sigma") if c in out.columns]
    print("STELLAR CONTEXT")
    print(out[show].round(3).to_string(index=False))

    if "stellar_companion" in out:
        surv = out[~out["stellar_companion"].fillna(False)]
        n_sc = int(out["stellar_companion"].fillna(False).sum())
        print(f"\n{n_sc} rejected: occulter larger than 0.3 R_star, "
              "so a stellar companion rather than a planet.")
        print()
        print("PHYSICAL PLAUSIBILITY OF THE REST")
        print("-" * 70)
        print("The four known disintegrating planets all have T_eq near 1800-2100 K.")
        print("Dust tails require surface temperatures high enough to vaporise rock,")
        print("so a much cooler object is very unlikely to be one, whatever its")
        print("light curve looks like.")
        print()
        for _, r in surv.iterrows():
            teq = r.get("T_eq", np.nan)
            occ = r.get("Rocc_Rearth", np.nan)
            tag = ""
            if np.isfinite(teq):
                if teq > 1500:
                    tag = "  <- hot enough for dust"
                elif teq < 1000:
                    tag = "  <- too cool for a dust tail"
            print(f"  KIC {int(r['KIC']):<10} T_eq = {teq:7.0f} K   "
                  f"R_occ = {occ:6.2f} R_earth   "
                  f"tail ratio = {r.get('tail_ratio', float('nan')):5.2f}{tag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
