#!/usr/bin/env python3
# =============================================================================
# tce_impossible_duration.py
#
# Expand the search from one sector to the whole TESS mission WITHOUT
# downloading light curves.
#
# THE IDEA
# --------
# For a solid body on a circular orbit, the longest possible transit is the
# central (b = 0) crossing:
#
#     T_max = (P / pi) * arcsin( (R_star + R_p) / a )
#     a     = [ G M_star P^2 / (4 pi^2) ]^(1/3)
#
# Every quantity on the right is in the SPOC TCE stats CSV, which is a few MB
# per sector. So the ratio
#
#     R_dur = T_reported / T_max
#
# is computable for every TCE in the mission for the price of some text files.
#
# R_dur > 1 is not possible for a transiting solid body. For BD+05 4868 Ab, the
# fourth known disintegrating planet, R_dur is about 13: its ~20 hr transit sits
# on a 30.5 hr orbit around a 0.69 R_sun star, where the ceiling is 1.5 hr. Even
# the deep core of the transit alone is 2.6x over the limit.
#
# So anything with a large R_dur is necessarily NOT an ordinary transiting
# planet. It is a dust tail, an eclipsing binary, a blend, a disk occultation,
# or a bad fit. That is a well-defined anomaly census, and it tells you exactly
# which handful of light curves are worth spending download time on.
#
# WHY RESTRICT TO SHORT PERIODS
# -----------------------------
# Eccentricity can lengthen a transit, which would weaken the argument. But
# tidal circularization drives e -> 0 for very short periods, so below about
# 2 days the ceiling is hard. Default cut is P < 3 d with a note; use
# --max-period 2 if a referee pushes back.
#
# USAGE
#   # step 1, once: fetch the sector CSVs (small, minutes not days)
#   python3 tce_impossible_duration.py fetch-commands --first 1 --last 90 > get_tce.sh
#   bash get_tce.sh
#
#   # step 2: the census, fully offline
#   python3 tce_impossible_duration.py census --dir tce_csv
#
# Requires only numpy + pandas + matplotlib.
# =============================================================================

from __future__ import annotations

import os
import sys
import glob
import math
import argparse

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

G = 6.67430e-11
M_SUN = 1.98847e30
R_SUN = 6.957e8
R_EARTH = 6.371e6
DAY = 86400.0

OUT_DIR = os.environ.get("CENSUS_OUT", "census_output")
os.makedirs(OUT_DIR, exist_ok=True)


# =============================================================================
# COLUMN RESOLUTION
# =============================================================================
# SPOC TCE stats files have varied slightly across data releases, so resolve
# each quantity from a list of plausible names rather than hard-coding one.
CANDIDATES = {
    "tic":      ["ticid", "tic_id", "ticId", "TIC", "tic",
                 "kepid", "kepler_id", "epic_id", "epic", "id"],
    "period":   ["tce_period", "orbital_period", "period",
                 "koi_period", "pl_orbper"],
    "duration": ["tce_duration", "transit_duration", "duration",
                 "koi_duration", "pl_trandur"],
    "depth":    ["tce_depth", "transit_depth", "depth"],
    "snr":      ["tce_model_snr", "tce_snr", "model_snr", "snr",
                 "koi_model_snr"],
    "srad":     ["tce_srad", "tce_sradius", "star_radius", "srad", "radius",
                 "koi_srad", "st_rad", "radius_star"],
    "slogg":    ["tce_slogg", "star_logg", "slogg", "logg",
                 "koi_slogg", "st_logg"],
    "steff":    ["tce_steff", "star_teff", "steff", "teff"],
    "smass":    ["tce_smass", "star_mass", "smass", "mass",
                 "koi_smass", "st_mass", "mass_star"],
    "srho":     ["tce_srho", "koi_srho", "stellar_density", "srho", "dens"],
    "prad":     ["tce_prad", "planet_radius", "prad"],
    "plnt_num": ["tce_plnt_num", "planet_number", "pl_num"],
}


def resolve(df, key):
    """Return the first present column for a logical quantity, else None."""
    for name in CANDIDATES[key]:
        if name in df.columns:
            return name
    lowered = {c.lower(): c for c in df.columns}
    for name in CANDIDATES[key]:
        if name.lower() in lowered:
            return lowered[name.lower()]
    return None


def numeric(df, key):
    col = resolve(df, key)
    if col is None:
        return pd.Series(np.nan, index=df.index)
    return pd.to_numeric(df[col], errors="coerce")


# =============================================================================
# PHYSICS
# =============================================================================
def stellar_mass_from_logg(radius_rsun, logg_cgs):
    """
    M = g R^2 / G. logg is log10 of surface gravity in cgs (cm/s^2).
    Returns solar masses. Used when the table has no explicit mass column.
    """
    r = np.asarray(radius_rsun, float) * R_SUN
    g_si = np.power(10.0, np.asarray(logg_cgs, float)) * 1e-2   # cm/s^2 -> m/s^2
    with np.errstate(invalid="ignore", divide="ignore"):
        m = g_si * r ** 2 / G
    return m / M_SUN


def a_over_r_from_density(period_days, rho_cgs):
    """
    a/R_star straight from stellar mean density:  a/R = (G rho P^2 / 3pi)^(1/3).

    Useful when a catalogue gives density but not mass, and as a cross-check.
    Note that a density FITTED from the transit model is unreliable for exactly
    the objects we are hunting, since the fit assumes a solid body; prefer a
    catalogue density where the two are distinguishable.
    """
    p = np.asarray(period_days, float) * DAY
    rho = np.asarray(rho_cgs, float) * 1000.0        # g/cm^3 -> kg/m^3
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.cbrt(G * rho * p ** 2 / (3.0 * np.pi))


def semimajor_over_rstar(period_days, mass_msun, radius_rsun):
    """a / R_star for a circular orbit from Kepler's third law."""
    p = np.asarray(period_days, float) * DAY
    m = np.asarray(mass_msun, float) * M_SUN
    r = np.asarray(radius_rsun, float) * R_SUN
    with np.errstate(invalid="ignore", divide="ignore"):
        a = np.cbrt(G * m * p ** 2 / (4.0 * np.pi ** 2))
        return a / r


def max_central_duration_hours(period_days, mass_msun, radius_rsun, prad_rearth=None):
    """
    Longest physically possible transit of a solid body: central crossing,
    circular orbit. Including R_p only makes the ceiling more generous, so the
    resulting flag stays conservative.
    """
    a_over_r = semimajor_over_rstar(period_days, mass_msun, radius_rsun)
    r_star_m = np.asarray(radius_rsun, float) * R_SUN
    if prad_rearth is not None:
        rp = np.nan_to_num(np.asarray(prad_rearth, float), nan=0.0) * R_EARTH
        ratio = (r_star_m + rp) / r_star_m
    else:
        ratio = 1.0
    with np.errstate(invalid="ignore", divide="ignore"):
        arg = np.clip(ratio / a_over_r, -1.0, 1.0)
        frac = np.arcsin(arg) / np.pi
    return np.asarray(period_days, float) * frac * 24.0


# =============================================================================
# CENSUS
# =============================================================================
def load_directory(path):
    """Read every TCE CSV in a directory into one frame, tagged by file."""
    files = sorted(glob.glob(os.path.join(path, "*.csv")))
    if not files:
        print(f"[FATAL] no CSV files in {path}")
        print("        run 'fetch-commands' first, then bash the output.")
        return None
    frames = []
    for f in files:
        try:
            d = pd.read_csv(f, comment="#", low_memory=False)
        except Exception as exc:
            print(f"[WARN] could not read {os.path.basename(f)}: {exc}")
            continue
        if d.empty:
            continue
        d["source_file"] = os.path.basename(f)
        frames.append(d)
        print(f"       {os.path.basename(f)}: {len(d)} rows")
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True, sort=False)


def build_census(df, max_period=3.0):
    out = pd.DataFrame()
    out["TIC_ID"] = numeric(df, "tic").astype("Int64")
    out["source_file"] = df.get("source_file", "")
    out["period_days"] = numeric(df, "period")
    out["duration_hr"] = numeric(df, "duration")
    out["depth_ppm"] = numeric(df, "depth")
    out["snr"] = numeric(df, "snr")
    out["R_star_rsun"] = numeric(df, "srad")
    out["logg"] = numeric(df, "slogg")
    out["Teff"] = numeric(df, "steff")
    out["prad_rearth"] = numeric(df, "prad")

    mass = numeric(df, "smass")
    derived = stellar_mass_from_logg(out["R_star_rsun"], out["logg"])
    out["M_star_msun"] = np.where(np.isfinite(mass) & (mass > 0), mass, derived)
    out["mass_source"] = np.where(np.isfinite(mass) & (mass > 0), "catalog", "from_logg")

    out["a_over_Rstar"] = semimajor_over_rstar(
        out["period_days"], out["M_star_msun"], out["R_star_rsun"])
    rho = numeric(df, "srho")
    if np.isfinite(rho).any():
        from_rho = a_over_r_from_density(out["period_days"], rho)
        need = ~np.isfinite(out["a_over_Rstar"]) | (out["a_over_Rstar"] <= 0)
        out.loc[need, "a_over_Rstar"] = from_rho[need]
        out["arstar_source"] = np.where(need, "density", "mass_radius")
    with np.errstate(invalid="ignore", divide="ignore"):
        arg = np.clip(1.0 / out["a_over_Rstar"], -1.0, 1.0)
        out["T_max_hr"] = out["period_days"] * np.arcsin(arg) / np.pi * 24.0
    with np.errstate(invalid="ignore", divide="ignore"):
        out["R_dur"] = out["duration_hr"] / out["T_max_hr"]
        out["duty_cycle"] = out["duration_hr"] / (out["period_days"] * 24.0)

    usable = (
        np.isfinite(out["period_days"]) & (out["period_days"] > 0)
        & np.isfinite(out["duration_hr"]) & (out["duration_hr"] > 0)
        & np.isfinite(out["R_star_rsun"]) & (out["R_star_rsun"] > 0)
        & np.isfinite(out["M_star_msun"]) & (out["M_star_msun"] > 0)
        & np.isfinite(out["R_dur"])
    )
    out["usable"] = usable
    out["short_period"] = out["period_days"] < max_period
    return out


def cmd_census(args):
    df = load_directory(args.dir)
    if df is None:
        return 1
    print(f"\n[INFO] {len(df)} TCE rows across "
          f"{df['source_file'].nunique() if 'source_file' in df else 1} files")

    have_geom = (resolve(df, "srad") is not None) or (resolve(df, "srho") is not None)
    missing = [k for k in ("tic", "period", "duration") if resolve(df, k) is None]
    if not have_geom:
        missing.append("srad or srho")
    if missing:
        print(f"[FATAL] required columns absent: {missing}\n")
        print("        columns actually present in your CSVs:")
        cols = sorted(df.columns)
        for i in range(0, len(cols), 4):
            print("          " + "  ".join(f"{c:<24}" for c in cols[i:i + 4]))
        print("\n        add the right names to CANDIDATES at the top of this file.")
        return 1

    c = build_census(df, max_period=args.max_period)
    n_usable = int(c["usable"].sum())
    print(f"[INFO] {n_usable} rows have the parameters needed for the ceiling test "
          f"({100*n_usable/max(len(c),1):.1f}%)")
    if n_usable == 0:
        return 1

    u = c[c["usable"]].copy()
    dedup = u.sort_values("R_dur", ascending=False).drop_duplicates("TIC_ID")
    print(f"[INFO] {dedup['TIC_ID'].nunique()} unique TIC IDs")

    flagged = dedup[(dedup["R_dur"] >= args.threshold)
                    & (dedup["snr"].fillna(999) >= args.min_snr)]
    short = flagged[flagged["period_days"] < args.max_period]

    full_p = os.path.join(OUT_DIR, "tce_duration_census.csv")
    c.to_csv(full_p, index=False)
    flag_p = os.path.join(OUT_DIR, "impossible_duration_all_periods.csv")
    flagged.sort_values("R_dur", ascending=False).to_csv(flag_p, index=False)
    short_p = os.path.join(OUT_DIR, "impossible_duration_shortperiod.csv")
    short.sort_values("R_dur", ascending=False).to_csv(short_p, index=False)

    print(f"\n[OK] {full_p}")
    print(f"[OK] {flag_p}   ({len(flagged)} TICs with R_dur >= {args.threshold})")
    print(f"[OK] {short_p}  ({len(short)} of those with P < {args.max_period} d)")
    print("\nThe short-period file is your download list. Fetch light curves for")
    print("those, in R_dur order, and run dusttail_rescue.py on them.")

    if not short.empty:
        cols = ["TIC_ID", "period_days", "duration_hr", "T_max_hr", "R_dur",
                "duty_cycle", "depth_ppm", "snr", "R_star_rsun", "M_star_msun"]
        print(f"\nTOP {min(args.show, len(short))} SHORT-PERIOD ANOMALIES")
        print(short[cols].head(args.show).round(3).to_string(index=False))

    _plot_census(u, args.threshold, args.max_period)
    _write_notes(len(c), n_usable, len(flagged), len(short), args)
    return 0


def _plot_census(u, threshold, max_period):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    m = np.isfinite(u["R_dur"]) & (u["R_dur"] > 0)
    axes[0].hist(np.log10(u.loc[m, "R_dur"]), bins=80, color="0.4")
    axes[0].axvline(0, color="k", ls="-", lw=1.2, label="physical ceiling (R_dur = 1)")
    axes[0].axvline(np.log10(threshold), color="r", ls="--", lw=1.2,
                    label=f"flag threshold ({threshold})")
    axes[0].axvline(np.log10(13.0), color="tab:green", ls=":", lw=1.6,
                    label="BD+05 4868 Ab (~13)")
    axes[0].set_xlabel(r"$\log_{10}$( reported duration / max possible )")
    axes[0].set_ylabel("number of TCEs")
    axes[0].set_title("Duration ceiling test")
    axes[0].legend(fontsize=7)

    s = u[u["period_days"] < max_period]
    sc = axes[1].scatter(s["period_days"], s["R_dur"],
                         c=np.log10(s["depth_ppm"].clip(lower=1)),
                         s=7, cmap="viridis", alpha=0.75)
    axes[1].axhline(1.0, color="k", lw=1.2)
    axes[1].axhline(threshold, color="r", ls="--", lw=1.2)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("period (days)")
    axes[1].set_ylabel("R_dur")
    axes[1].set_title(f"Short-period TCEs (P < {max_period} d)")
    fig.colorbar(sc, ax=axes[1], label=r"$\log_{10}$ depth (ppm)")

    fig.tight_layout()
    p = os.path.join(OUT_DIR, "duration_census.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    print(f"[OK] {p}")


def _write_notes(n_total, n_usable, n_flag, n_short, args):
    txt = f"""DURATION-CEILING ANOMALY CENSUS
{'=' * 64}

TCE rows read                     : {n_total}
rows with sufficient parameters    : {n_usable}
flagged R_dur >= {args.threshold}                : {n_flag}
of those with P < {args.max_period} d            : {n_short}

METHOD
The longest transit a solid body can produce is the central crossing of a
circular orbit:

    T_max = (P / pi) * arcsin( (R_star + R_p) / a ),
    a     = [ G M_star P^2 / (4 pi^2) ]^(1/3)

R_dur = T_reported / T_max therefore cannot exceed 1 for an ordinary
transiting planet. Stellar mass is taken from the catalog where present and
otherwise from M = g R^2 / G using logg.

VALIDATION
BD+05 4868 Ab (TIC 466376085), the fourth known disintegrating planet:
M_star = 0.70 Msun, R_star = 0.69 Rsun, P = 1.271869 d gives a/R_star = 6.36,
matching the 6.4 published by Hon et al. (2025). The ceiling is 1.53 hr against
a reported total duration near 20 hr, so R_dur is about 13. Even the deep core
of the transit alone exceeds the ceiling by a factor 2.6.

WHY THE PERIOD CUT
Eccentricity can lengthen a transit and would weaken the argument, but tidal
circularization drives e toward zero at short period, so the ceiling is hard
below roughly 2 days. Use --max-period 2 for the strictest version.

WHAT THE FLAGGED OBJECTS ARE
By construction none of them can be an ordinary transiting planet. Expect:
  - eclipsing binaries, where the eclipse is set by R1 + R2 rather than R_star.
    This is the dominant contaminant. It caps out near R_dur ~ 2, so raising
    the threshold suppresses it at some cost in completeness.
  - blends and incorrect stellar parameters, which the ceiling test cannot
    distinguish from real anomalies. Check Gaia for close neighbours.
  - poor SPOC fits and period harmonics.
  - dust tails, disk occultations, and dipper-like events. The interesting ones.

HOW TO USE THIS
The short-period file is a download list ordered by how anomalous each object
is. Fetch light curves for the top entries only, then run them through
dusttail_rescue.py. This inverts the original cost structure: the expensive
step now runs on hundreds of pre-selected targets rather than on everything.
"""
    p = os.path.join(OUT_DIR, "census_notes.txt")
    with open(p, "w", encoding="utf-8") as fh:
        fh.write(txt)
    print(f"[OK] {p}")


# =============================================================================
# FETCH HELPER  (prints commands; downloads nothing itself)
# =============================================================================
def cmd_fetch_commands(args):
    """
    Emit a shell script that downloads the per-sector TCE stats CSVs. These are
    small text files. This is the ONLY download the census needs, and it is
    nothing like the light-curve problem.

    The filenames embed a processing timestamp that differs per sector, so the
    reliable route is to list the archive directory and grep, which is what the
    generated script does.
    """
    base = "https://archive.stsci.edu/missions/tess/catalogs/tce/"
    print("#!/usr/bin/env bash")
    print("# Downloads per-sector SPOC TCE stats CSVs (small text files).")
    print("set -u")
    print("mkdir -p tce_csv && cd tce_csv")
    print(f'BASE="{base}"')
    print('curl -sL "$BASE" -o _index.html')
    print('grep -oE \'tess[0-9]+-s[0-9]{4}-s[0-9]{4}_dvr-tcestats\\.csv\' _index.html \\')
    print("  | sort -u > _all_files.txt")
    print(f'awk -F"-s" \'{{ s=substr($2,1,4)+0; '
          f'if (s >= {args.first} && s <= {args.last}) print }}\' _all_files.txt > _want.txt')
    print('echo "sector files to fetch: $(wc -l < _want.txt)"')
    print('while read -r f; do')
    print('  [ -s "$f" ] && { echo "have $f"; continue; }')
    print('  echo "fetching $f"')
    print('  curl -sL --retry 3 --retry-delay 2 "$BASE$f" -o "$f"')
    print('done < _want.txt')
    print('echo "done. csv files in $(pwd)"')
    return 0


# =============================================================================
# CLI
# =============================================================================
def main():
    ap = argparse.ArgumentParser(
        description="Mission-wide TCE anomaly census from catalog values alone.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("fetch-commands",
                        help="print a shell script that downloads the sector CSVs")
    p1.add_argument("--first", type=int, default=1)
    p1.add_argument("--last", type=int, default=90)
    p1.set_defaults(func=cmd_fetch_commands)

    p2 = sub.add_parser("census", help="run the census (offline)")
    p2.add_argument("--dir", default="tce_csv")
    p2.add_argument("--threshold", type=float, default=2.0,
                    help="flag R_dur >= this (2.0 suppresses most EBs)")
    p2.add_argument("--max-period", dest="max_period", type=float, default=3.0)
    p2.add_argument("--min-snr", dest="min_snr", type=float, default=7.5)
    p2.add_argument("--show", type=int, default=25)
    p2.set_defaults(func=cmd_census)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
