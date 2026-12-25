#!/usr/bin/env python3
"""
================================================================================
verify_gaia.py
Independent check of the astrometry behind the KIC 5607728 rejection
================================================================================

WHAT IT CHECKS

1. TARGET COORDINATES. The cone searches in difference_imaging.py were
   anchored on tpf.ra / tpf.dec. If those are wrong, every neighbour list is
   wrong too. This prints them so they can be compared against the KIC.

2. THE G = 9.92 COINCIDENCE. Both controls reported a G = 9.92 source at the
   target position. Two unrelated stars agreeing to two decimals is unlikely
   enough to be worth confirming before it goes in a paper.

3. RUWE, AND ITS CORROBORATING STATISTICS. RUWE = 5.10 for KIC 5607728 is the
   basis for withdrawing it. RUWE alone can be inflated by a bright-star
   calibration issue, so this also pulls astrometric_excess_noise,
   ipd_frac_multi_peak, ipd_gof_harmonic_amplitude and the DR3
   non_single_star flag. If those agree, the unresolved-companion reading is
   solid; if RUWE is high and the others are clean, it is weaker.

It also prints an ADQL block to paste into the Gaia archive web interface, so
the result can be reproduced without trusting this script at all.

USAGE
    python3 verify_gaia.py
    (needs the TPFs already cached by difference_imaging.py)
================================================================================
"""

import os
import time

import numpy as np
import pandas as pd

ROOT = os.environ.get("XC_ROOT", "xc_run")
OUT = os.path.join(ROOT, "output")
TPF_CACHE = os.path.join(ROOT, "tpf_cache")

TARGETS = [
    dict(kic=3542116,  t0=1268.17, role="control"),
    dict(kic=11084727, t0=1076.03, role="control"),
    dict(kic=5607728,  t0=630.4,   role="candidate"),
    dict(kic=6294042,  t0=877.1,   role="candidate"),
]

FIELDS = ("source_id, ra, dec, phot_g_mean_mag, bp_rp, parallax, "
          "pmra, pmdec, ruwe, astrometric_excess_noise, "
          "astrometric_excess_noise_sig, ipd_frac_multi_peak, "
          "ipd_gof_harmonic_amplitude, non_single_star")


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def tpf_coords(kic, t0):
    """Read RA/Dec straight from the cached TPF header."""
    import lightkurve as lk
    sr = lk.search_targetpixelfile(f"KIC {kic}", mission="Kepler", exptime=1800)
    for i in range(len(sr)):
        try:
            tpf = sr[i].download(quality_bitmask="default",
                                 download_dir=TPF_CACHE)
        except Exception:
            continue
        if tpf is None:
            continue
        t = np.asarray(tpf.time.value, float)
        if np.nanmin(t) <= t0 <= np.nanmax(t):
            return float(tpf.ra), float(tpf.dec)
    return None, None


def gaia_nearest(ra, dec, radius_as=5.0):
    from astroquery.gaia import Gaia
    adql = (f"SELECT TOP 5 {FIELDS}, "
            f"DISTANCE(POINT({ra}, {dec}), POINT(ra, dec)) * 3600 AS sep "
            f"FROM gaiadr3.gaia_source "
            f"WHERE 1 = CONTAINS(POINT({ra}, {dec}), "
            f"CIRCLE(ra, dec, {radius_as / 3600.0})) ORDER BY sep ASC")
    return Gaia.launch_job(adql).get_results().to_pandas(), adql


def main():
    os.makedirs(OUT, exist_ok=True)
    rows, adqls = [], []

    for spec in TARGETS:
        kic, role = spec["kic"], spec["role"]
        log(f"KIC {kic} [{role}]")
        ra, dec = tpf_coords(kic, spec["t0"])
        if ra is None:
            log("    no cached TPF; run difference_imaging.py first")
            continue
        log(f"    TPF header position  RA {ra:.6f}  Dec {dec:.6f}")

        try:
            df, adql = gaia_nearest(ra, dec)
            adqls.append((kic, adql))
        except Exception as e:
            log(f"    Gaia query failed: {e}")
            continue
        if len(df) == 0:
            log("    no Gaia source within 5 arcsec")
            continue

        g = df.iloc[0]
        log(f"    Gaia DR3 {int(g.source_id)} at {g.sep:.2f}\"")
        log(f"      G = {g.phot_g_mean_mag:.3f}   BP-RP = {g.bp_rp:.3f}   "
            f"parallax = {g.parallax:.3f} mas")
        log(f"      RUWE = {g.ruwe:.3f}")
        log(f"      astrometric_excess_noise = {g.astrometric_excess_noise:.3f} mas "
            f"(sig {g.astrometric_excess_noise_sig:.1f})")
        log(f"      ipd_frac_multi_peak = {g.ipd_frac_multi_peak}%   "
            f"ipd_gof_harmonic_amplitude = {g.ipd_gof_harmonic_amplitude:.3f}")
        log(f"      non_single_star flag = {g.non_single_star}")

        flags = []
        if g.ruwe > 1.4:
            flags.append("RUWE above 1.4")
        if g.astrometric_excess_noise_sig > 2:
            flags.append("significant excess noise")
        if g.ipd_frac_multi_peak > 2:
            flags.append("multi-peak detections")
        if g.non_single_star:
            flags.append("non-single-star flag set")
        log(f"      -> {', '.join(flags) if flags else 'astrometry clean'}")

        r = {k: g[k] for k in ("source_id", "phot_g_mean_mag", "ruwe",
                               "astrometric_excess_noise",
                               "astrometric_excess_noise_sig",
                               "ipd_frac_multi_peak", "non_single_star")}
        r.update(kic=kic, role=role, tpf_ra=ra, tpf_dec=dec, sep_arcsec=g.sep,
                 blend_flags="; ".join(flags) if flags else "clean")
        rows.append(r)

    if not rows:
        return
    df = pd.DataFrame(rows)
    p = os.path.join(OUT, "gaia_verification.csv")
    df.to_csv(p, index=False)
    log(f"\nwrote {p}\n")
    print(df[["kic", "role", "phot_g_mean_mag", "ruwe",
              "astrometric_excess_noise_sig", "ipd_frac_multi_peak",
              "blend_flags"]].to_string(index=False))

    print("\n" + "=" * 74)
    print("TO REPRODUCE WITHOUT THIS SCRIPT")
    print("Go to https://gea.esac.esa.int/archive/ , open the ADQL query tab,")
    print("and paste any of the following. No login is needed.")
    print("=" * 74)
    for kic, adql in adqls:
        print(f"\n-- KIC {kic}\n{adql}")

    print("\n" + "=" * 74)
    print("HOW TO READ IT")
    print("  RUWE > 1.4                  single-star astrometric fit is poor")
    print("  excess_noise_sig > 2        the poor fit is statistically real")
    print("  ipd_frac_multi_peak > 2%    Gaia's own imaging saw two peaks")
    print("  non_single_star != 0        DR3 classified it as multiple")
    print("A high RUWE with all three others clean is weak evidence. A high")
    print("RUWE with any of them also flagged is a strong blend indication.")
    print("=" * 74)


if __name__ == "__main__":
    main()
