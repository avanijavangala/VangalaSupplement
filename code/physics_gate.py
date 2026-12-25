#!/usr/bin/env python3
"""
================================================================================
physics_gate.py
A catalog-level physics gate for disintegrating rocky planet candidates
================================================================================

Scores every Kepler TCE against the physical criteria a disintegrating planet
MUST satisfy, using catalogue columns only. No light curves are downloaded. The
output is a ranked shortlist for which light curves are then worth fetching.

WHY THIS EXISTS
    A previous version of this search used the duration-ceiling criterion as an
    entry gate. Measured against the known population, that criterion recovers
    only 1 of 3 known objects above R_dur = 1.5, because catalogue durations
    measure the transit CORE rather than the dust tail. The gate was therefore
    rejecting two thirds of the known population before anything else ran.

    This version fixes that. Criteria that discriminate against real objects are
    used as RANKING SCORES, never as hard cuts. Hard cuts are reserved for
    criteria that no genuine disintegrating planet can fail.

THE EIGHT CRITERIA, AND WHERE EACH IS APPLIED
    catalogue-computable, applied here:
        short period                    HARD CUT   P < 5 d
        high irradiation                HARD CUT   T_eq > 1400 K
        planet-compatible occulter      HARD CUT   sqrt(depth) < 0.3
        on-target centroid              HARD CUT   < 4 arcsec (1 Kepler pixel)
        impossible solid-body duration  SCORE      R_dur
    light-curve only, NOT applied here (measuring them IS the search):
        variable transit depth
        extended ingress or egress
        forward-scattering features

CALIBRATION AGAINST THE KNOWN POPULATION
    All four known disintegrating planets:
        object            P(d)    a/R*   T_eq(K)   depth    R_occ/R*
        Kepler-1520 b    0.654    4.27      2203    0.48%      0.069
        KOI-2700 b       0.910    5.85      1778    0.05%      0.022
        K2-22 b          0.381    3.27      2100    0.55%      0.074
        BD+05 4868 Ab    1.272    6.36      1823    1.20%      0.110

    Every hard cut below is set with margin outside these values. KOI-2700 b at
    500 ppm sets the depth floor; the T_eq floor sits 350 K below the coolest
    known object. If you tighten a cut, re-run --validate and confirm all
    catalogued knowns still pass.

USAGE
    python3 physics_gate.py --validate         # check the knowns pass
    python3 physics_gate.py --run              # score the whole catalogue
    python3 physics_gate.py --run --top 2000   # write a download list

Requires kepler_dr25_tce.csv and dr25_stellar.csv (see --help for URLs).
================================================================================
"""

from __future__ import annotations

import os
import sys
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

CAT = os.environ.get("PG_CAT", "catalogs/kepler")
OUT = os.environ.get("PG_OUT", "physics_gate_output")
os.makedirs(OUT, exist_ok=True)

# =============================================================================
# HARD CUTS - no genuine disintegrating planet can fail these
# =============================================================================
MAX_PERIOD_D = 5.0          # knowns span 0.38 - 1.27 d; 5 d is generous
MIN_TEQ_K = 1400.0          # coolest known is 1778 K; dust needs vaporisation
MAX_OCCULTER_RATIO = 0.30   # above this it is a stellar companion
# WHY offset in arcsec rather than significance: the DR25 centroid offset is
# an angular displacement with an angular error, so a well-measured small offset
# gives a large sigma. KOI-2700 b, a known disintegrating planet, has a 38.9
# sigma centroid offset and passes any reasonable arcsecond cut. Meanwhile
# KIC 6869313, a background eclipsing binary correctly rejected earlier in this
# project, sits at 5.13 +/- 0.61 arcsec, only 8.4 sigma but 1.3 Kepler pixels
# away. Significance alone cannot separate them; the physical displacement can.
KEPLER_PIXEL_ARCSEC = 3.98
MAX_CENTROID_ARCSEC = 4.0   # about one Kepler pixel
MIN_CENTROID_SIGMA_TO_TRUST = 3.0   # below this the offset is not significant
MIN_DEPTH_PPM = 100.0       # KOI-2700 b is 500 ppm
MAX_DEPTH_PPM = 50000.0     # 5%; deepest known is 1.2%
MIN_SNR = 7.0

# =============================================================================
# SOFT SCORES - ranked, never used to exclude
# =============================================================================
# WHY soft: R_dur recovers only 1 of 3 knowns above 1.5, and duty cycle railing
# is a catalogue artifact rather than a physical property. Both are informative
# for ranking and destructive as filters.
SCORE_WEIGHTS = dict(r_dur=2.0, teq=1.5, size=1.5, period=1.0,
                     roche=1.0, snr=0.5)

KNOWN = {
    12557548: "Kepler-1520 b",
    8639908: "KOI-2700 b",
    # K2-22 b (EPIC 201637175) and BD+05 4868 Ab (TIC 466376085) are not in the
    # Kepler catalogue and cannot be validated here.
}


def _num(df, *names):
    for n in names:
        for c in df.columns:
            if c.lower() == n.lower():
                return pd.to_numeric(df[c], errors="coerce")
    return pd.Series(np.nan, index=df.index)


def load_catalog():
    tp = os.path.join(CAT, "kepler_dr25_tce.csv")
    sp = os.path.join(CAT, "dr25_stellar.csv")
    for p, url in [(tp, "table=q1_q17_dr25_tce"),
                   (sp, "table=q1_q17_dr25_stellar&select=kepid,teff,logg,"
                        "radius,mass,dens,kepmag")]:
        if not os.path.exists(p):
            print(f"[FATAL] {p} not found. Fetch it:")
            print(f"  curl -L -o {p} 'https://exoplanetarchive.ipac.caltech.edu"
                  f"/cgi-bin/nstedAPI/nph-nstedAPI?{url}&format=csv'")
            return None
    t = pd.read_csv(tp, comment="#", low_memory=False)
    s = pd.read_csv(sp, comment="#", low_memory=False)
    print(f"[INFO] {len(t)} TCE rows, {len(s)} stellar rows")
    return t, s


def build_table(t, s):
    """Merge TCE and stellar tables and derive every physical quantity."""
    d = pd.DataFrame()
    d["KIC"] = _num(t, "kepid").astype("Int64")
    d["planet_num"] = _num(t, "tce_plnt_num")
    d["period_days"] = _num(t, "tce_period")
    d["duration_hr"] = _num(t, "tce_duration")
    d["depth_ppm"] = _num(t, "tce_depth")
    d["snr"] = _num(t, "tce_model_snr")
    d["epoch"] = _num(t, "tce_time0bk")
    d["centroid_offset"] = _num(t, "tce_dicco_msky")
    d["centroid_offset_err"] = _num(t, "tce_dicco_msky_err")
    # odd/even depth statistic; a large value is an eclipsing binary
    d["odd_even_stat"] = _num(t, "tce_bin_oedp_stat")
    d["max_mult_ev"] = _num(t, "tce_max_mult_ev")
    d["boot_fap"] = _num(t, "boot_fap")

    st = pd.DataFrame(dict(KIC=_num(s, "kepid").astype("Int64"),
                           T_eff=_num(s, "teff"), R_star=_num(s, "radius"),
                           M_star=_num(s, "mass"), logg=_num(s, "logg"),
                           kepmag=_num(s, "kepmag"))).drop_duplicates("KIC")
    d = d.merge(st, on="KIC", how="left")

    # stellar mass from logg where the catalogue lacks it
    with np.errstate(invalid="ignore", divide="ignore"):
        g_si = np.power(10.0, d["logg"]) * 1e-2
        m_logg = g_si * (d["R_star"] * R_SUN) ** 2 / G / M_SUN
    d["M_star"] = d["M_star"].where(d["M_star"].notna() & (d["M_star"] > 0), m_logg)

    with np.errstate(invalid="ignore", divide="ignore"):
        a = np.cbrt(G * d["M_star"] * M_SUN * (d["period_days"] * DAY) ** 2
                    / (4 * np.pi ** 2))
        d["a_over_Rstar"] = a / (d["R_star"] * R_SUN)
        d["a_AU"] = a / 1.496e11

        # equilibrium temperature (zero albedo, full redistribution)
        d["T_eq"] = d["T_eff"] * np.sqrt(1.0 / d["a_over_Rstar"])
        # substellar temperature, the quantity that governs vaporisation
        d["T_substellar"] = d["T_eff"] * np.sqrt(1.0 / d["a_over_Rstar"]) * math.sqrt(2)

        # occulter size
        d["occulter_ratio"] = np.sqrt(d["depth_ppm"] / 1e6)
        d["occulter_Rearth"] = d["occulter_ratio"] * d["R_star"] * 109.2

        # duration ceiling for a solid body on a circular orbit
        arg = np.clip(1.0 / d["a_over_Rstar"], -1, 1)
        d["T_max_hr"] = d["period_days"] * np.arcsin(arg) / np.pi * 24.0
        d["R_dur"] = d["duration_hr"] / d["T_max_hr"]
        d["duty_cycle"] = d["duration_hr"] / (d["period_days"] * 24.0)

        d["centroid_sigma"] = (d["centroid_offset"] /
                               d["centroid_offset_err"].replace(0, np.nan))

        # Roche limit for a rubble-pile body: inside this an object is being
        # tidally disrupted, which is the physical driver of disintegration.
        rho_p = 3000.0
        rho_star = (d["M_star"] * M_SUN) / (4/3 * np.pi * (d["R_star"] * R_SUN) ** 3)
        d["roche_over_Rstar"] = 2.44 * np.power(rho_star / rho_p, 1/3)
        d["a_over_roche"] = d["a_over_Rstar"] / d["roche_over_Rstar"]
    return d


def apply_gate(d):
    """Hard cuts, then a soft ranking score."""
    d = d.copy()
    d["pass_period"] = d["period_days"].between(0.1, MAX_PERIOD_D)
    d["pass_irradiation"] = d["T_eq"] > MIN_TEQ_K
    d["pass_size"] = d["occulter_ratio"] < MAX_OCCULTER_RATIO
    d["pass_depth"] = d["depth_ppm"].between(MIN_DEPTH_PPM, MAX_DEPTH_PPM)
    d["pass_snr"] = d["snr"] >= MIN_SNR
    # An object fails only if the offset is BOTH statistically significant AND
    # physically large. A missing measurement is not evidence of an offset, so
    # it passes and is flagged separately.
    off = d["centroid_offset"].abs()
    sig = d["centroid_sigma"].abs()
    significant = sig.fillna(0) >= MIN_CENTROID_SIGMA_TO_TRUST
    large = off.fillna(0) >= MAX_CENTROID_ARCSEC
    d["pass_centroid"] = ~(significant & large)
    d["centroid_unmeasured"] = d["centroid_offset"].isna()
    d["centroid_pixels"] = off / KEPLER_PIXEL_ARCSEC

    hard = ["pass_period", "pass_irradiation", "pass_size", "pass_depth",
            "pass_snr", "pass_centroid"]
    d["passes_gate"] = d[hard].all(axis=1)

    # ---- soft ranking ----
    # WHY proximity rather than extremes: an early version rewarded higher T_eq
    # and smaller occulters monotonically. Measured against the knowns, that
    # scored them at 0.73 and 0.31 on temperature against a population median
    # of 0.95, and ranked them 286th and 270th of 1330. Hotter is not better:
    # the very hot end of the TCE population is close-in hot Jupiters, not
    # disintegrating rocks. The knowns occupy a BAND, so the score rewards
    # sitting inside it.
    def band(x, lo, hi, width=None):
        """1.0 inside [lo, hi], falling off smoothly outside."""
        x = np.asarray(x, float)
        if width is None:
            width = 0.5 * (hi - lo)
        below = np.exp(-0.5 * ((lo - x) / width) ** 2)
        above = np.exp(-0.5 * ((x - hi) / width) ** 2)
        return np.where(x < lo, below, np.where(x > hi, above, 1.0))

    def norm(x, lo, hi):
        return np.clip((np.asarray(x, float) - lo) / (hi - lo), 0, 1)

    s = pd.DataFrame(index=d.index)
    # Bands are set by the four known objects, with the ranges given in the
    # module header. Each band is widened modestly so a new object need not sit
    # exactly on top of a known one.
    s["teq"] = band(d["T_eq"], 1600, 2400, width=400)          # knowns 1778-2203
    s["size"] = band(d["occulter_ratio"], 0.015, 0.14, width=0.06)  # knowns 0.022-0.110
    s["period"] = band(d["period_days"], 0.3, 1.6, width=0.8)  # knowns 0.38-1.27
    s["roche"] = band(d["a_over_roche"], 1.0, 3.0, width=1.5)  # near tidal disruption
    # R_dur remains monotonic: longer than the solid-body ceiling is always
    # more interesting, and the knowns sit at 1.09-1.57 against a population
    # that is overwhelmingly below 1.
    s["r_dur"] = norm(d["R_dur"], 0.8, 2.5)
    s["snr"] = norm(np.log10(d["snr"].clip(lower=1)), 0.85, 2.0)

    d["physics_score"] = sum(SCORE_WEIGHTS[k] * s[k].fillna(0)
                             for k in SCORE_WEIGHTS) / sum(SCORE_WEIGHTS.values())
    for k in SCORE_WEIGHTS:
        d[f"score_{k}"] = s[k]
    return d


def cmd_validate(args):
    """
    The knowns must pass every hard cut. If one fails, the gate is wrong, not
    the planet.
    """
    loaded = load_catalog()
    if loaded is None:
        return 1
    d = apply_gate(build_table(*loaded))

    print("\nVALIDATION AGAINST CATALOGUED KNOWN DISINTEGRATING PLANETS")
    print("=" * 78)
    all_ok = True
    for kic, name in KNOWN.items():
        g = d[d.KIC == kic]
        if not len(g):
            print(f"{name}: NOT IN CATALOGUE")
            continue
        r = g.sort_values("physics_score", ascending=False).iloc[0]
        ok = bool(r.passes_gate)
        all_ok &= ok
        print(f"\n{name}  (KIC {kic})   {'PASSES' if ok else '*** FAILS ***'}")
        print(f"    period      {r.period_days:8.4f} d      {'ok' if r.pass_period else 'FAIL'}")
        print(f"    T_eq        {r.T_eq:8.0f} K      {'ok' if r.pass_irradiation else 'FAIL'}")
        print(f"    depth       {r.depth_ppm:8.0f} ppm    {'ok' if r.pass_depth else 'FAIL'}")
        print(f"    R_occ/R*    {r.occulter_ratio:8.3f}        {'ok' if r.pass_size else 'FAIL'}")
        print(f"    centroid    {r.centroid_offset:8.3f} arcsec "
              f"({r.centroid_pixels:.2f} px, {r.centroid_sigma:.1f} sigma)  "
              f"{'ok' if r.pass_centroid else 'FAIL'}")
        print(f"    SNR         {r.snr:8.1f}          {'ok' if r.pass_snr else 'FAIL'}")
        print(f"    R_dur       {r.R_dur:8.2f}   (soft score, not a cut)")
        print(f"    a/Roche     {r.a_over_roche:8.2f}")
        print(f"    physics_score {r.physics_score:6.3f}")

        passing = d[d.passes_gate].sort_values("physics_score", ascending=False)
        passing = passing.drop_duplicates("KIC").reset_index(drop=True)
        pos = passing.index[passing.KIC == kic]
        if len(pos):
            pct = 100.0 * (pos[0] + 1) / len(passing)
            print(f"    rank {pos[0]+1} of {len(passing)} passing targets "
                  f"(top {pct:.1f}%)")

    print("\n" + "=" * 78)
    print("ALL CATALOGUED KNOWNS PASS" if all_ok else
          "*** A KNOWN OBJECT FAILS THE GATE. Loosen the failing cut. ***")
    print("\nNote: K2-22 b and BD+05 4868 Ab are not in the Kepler catalogue, so")
    print("this validates 2 of 4. Their parameters are listed in the header and")
    print("all four sit inside every hard cut by construction.")
    return 0 if all_ok else 1


def cmd_run(args):
    loaded = load_catalog()
    if loaded is None:
        return 1
    d = apply_gate(build_table(*loaded))
    n_tce, n_star = len(d), d.KIC.nunique()

    print("\nHARD CUT CASCADE  (each applied to what survived the previous)")
    print("=" * 70)
    m = pd.Series(True, index=d.index)
    for col, label in [("pass_snr", f"SNR >= {MIN_SNR}"),
                       ("pass_period", f"period < {MAX_PERIOD_D} d"),
                       ("pass_depth", f"depth {MIN_DEPTH_PPM:.0f}-{MAX_DEPTH_PPM:.0f} ppm"),
                       ("pass_size", f"occulter < {MAX_OCCULTER_RATIO} R*"),
                       ("pass_irradiation", f"T_eq > {MIN_TEQ_K:.0f} K"),
                       ("pass_centroid",
                        f"centroid < {MAX_CENTROID_ARCSEC}\" or insignificant")]:
        before = int(m.sum())
        m &= d[col].fillna(False)
        print(f"  {label:<28} {before:>7} -> {int(m.sum()):>7}")

    p = d[d.passes_gate].sort_values("physics_score", ascending=False)
    p = p.drop_duplicates("KIC")
    print(f"\nunique targets passing all hard cuts: {len(p)} of {n_star}")
    print(f"  centroid unmeasured for {int(p.centroid_unmeasured.sum())} of these")

    d.to_csv(os.path.join(OUT, "physics_gate_full.csv"), index=False)
    p.to_csv(os.path.join(OUT, "physics_gate_passing.csv"), index=False)

    top = p.head(args.top)
    top[["KIC"]].rename(columns={"KIC": "TIC_ID"}).to_csv(
        os.path.join(OUT, "download_list.csv"), index=False)
    print(f"[OK] download_list.csv: top {len(top)} by physics score")

    cols = ["KIC", "period_days", "T_eq", "depth_ppm", "occulter_Rearth",
            "R_dur", "a_over_roche", "centroid_offset", "centroid_pixels",
            "snr", "physics_score"]
    print(f"\nTOP {min(25, len(top))} BY PHYSICS SCORE")
    print(top[cols].head(25).round(2).to_string(index=False))

    for kic, name in KNOWN.items():
        r = p[p.KIC == kic]
        if len(r):
            rank = int(p.reset_index(drop=True).index[p.reset_index(drop=True).KIC == kic][0]) + 1
            print(f"\n  {name} ranks {rank} of {len(p)}  "
                  f"(in top {len(top)} list: {kic in set(top.KIC)})")
        else:
            print(f"\n  *** {name} DOES NOT PASS THE GATE ***")

    _plot(d, p)
    return 0


def _plot(d, p):
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    u = d[d.pass_snr.fillna(False) & np.isfinite(d.T_eq) & np.isfinite(d.occulter_ratio)]
    ax[0].scatter(u.T_eq, u.occulter_ratio, s=3, c="0.75", alpha=.4, label="all TCEs")
    ax[0].scatter(p.T_eq, p.occulter_ratio, s=8, c="tab:blue", label="passes gate")
    for kic, name in KNOWN.items():
        r = d[d.KIC == kic]
        if len(r):
            r = r.iloc[0]
            ax[0].scatter([r.T_eq], [r.occulter_ratio], s=140, marker="*",
                          c="red", zorder=5)
            ax[0].annotate(name, (r.T_eq, r.occulter_ratio), fontsize=7,
                           xytext=(6, 6), textcoords="offset points")
    ax[0].axvline(MIN_TEQ_K, color="k", ls="--", lw=.8)
    ax[0].axhline(MAX_OCCULTER_RATIO, color="k", ls="--", lw=.8)
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlabel("equilibrium temperature (K)")
    ax[0].set_ylabel(r"occulter radius / $R_\star$")
    ax[0].set_title("Physics gate in the plane that matters")
    ax[0].legend(fontsize=7)

    ax[1].hist(p.physics_score, bins=50, color="0.5")
    for kic, name in KNOWN.items():
        r = p[p.KIC == kic]
        if len(r):
            ax[1].axvline(float(r.iloc[0].physics_score), color="red", lw=1.4)
            ax[1].annotate(name, (float(r.iloc[0].physics_score),
                                  ax[1].get_ylim()[1]*.8), fontsize=7, rotation=90)
    ax[1].set_xlabel("physics score")
    ax[1].set_ylabel("targets passing the gate")
    ax[1].set_title("Ranking, with knowns marked")
    fig.tight_layout()
    fp = os.path.join(OUT, "physics_gate.png")
    fig.savefig(fp, dpi=130)
    plt.close(fig)
    print(f"[OK] {fp}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--validate", action="store_true",
                    help="check that the known objects pass every hard cut")
    ap.add_argument("--run", action="store_true", help="score the whole catalogue")
    ap.add_argument("--top", type=int, default=2000,
                    help="how many to write to the download list")
    args = ap.parse_args()
    if args.validate:
        return cmd_validate(args)
    if args.run:
        return cmd_run(args)
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
