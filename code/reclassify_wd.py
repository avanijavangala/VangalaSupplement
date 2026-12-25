#!/usr/bin/env python3
"""
reclassify_wd.py

Fixes a bug in gaia_context.py. That script classified anything with M_G > 10 as
a white dwarf, which is wrong: faint-and-red (late M dwarf) and faint-and-blue
(white dwarf) both satisfy M_G > 10. An M6 dwarf sits at M_G ~ 13, directly on
top of the white dwarf sequence in absolute magnitude alone.

The discriminator is COLOUR. On the Gaia HR diagram the white dwarf sequence
lies roughly 8-10 magnitudes below the main sequence at the same BP-RP, so the
separation has to be a line in (BP-RP, M_G), not a horizontal cut.

This runs entirely offline against gaia_context_raw.csv. No re-query needed.

    python3 reclassify_wd.py
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd

RAW = "gaia_context_raw.csv"
STATS = os.path.join(os.environ.get("RESCUE_OUT", "rescue_output"),
                     "tables", "rescued_statistics.csv")
OUT = "gaia_context_corrected.csv"

# Approximate boundary below which the Gaia HR diagram is dominated by white
# dwarfs. Anything fainter than this line at its colour is a WD candidate.
# This is a practical approximation; cross-match survivors against the
# Gentile Fusillo et al. (2019/2021) Gaia white dwarf catalogue before claiming
# any object is a confirmed WD.
def wd_boundary(bp_rp):
    return 3.25 * np.asarray(bp_rp, float) + 9.625


def pick(df, *names):
    for n in names:
        for c in df.columns:
            if c.lower() == n.lower():
                return pd.to_numeric(df[c], errors="coerce")
    return pd.Series(np.nan, index=df.index)


def main():
    if not os.path.exists(RAW):
        print(f"[FATAL] {RAW} not found. Run gaia_context.py first.")
        return 1

    t = pd.read_csv(RAW, low_memory=False)
    print(f"[INFO] {len(t)} rows from the cached query")

    tic = pick(t, "ID").astype("Int64")
    gmag = pick(t, "GAIAmag", "phot_g_mean_mag")
    bp = pick(t, "gaiabp", "phot_bp_mean_mag", "bpmag")
    rp = pick(t, "gaiarp", "phot_rp_mean_mag", "rpmag")
    plx = pick(t, "plx", "parallax")
    dist = pick(t, "d")
    teff = pick(t, "Teff")
    tmag = pick(t, "Tmag")
    ebv = pick(t, "ebv").fillna(0.0)
    rad = pick(t, "rad")
    contratio = pick(t, "contratio")
    numcont = pick(t, "numcont")

    if bp.notna().sum() == 0 or rp.notna().sum() == 0:
        print("[WARN] no BP/RP columns in the cached query. Falling back to Teff only.")

    d_pc = dist.where(np.isfinite(dist) & (dist > 0), 1000.0 / plx.where(plx > 0))
    with np.errstate(invalid="ignore", divide="ignore"):
        m_g = gmag - (5.0 * np.log10(d_pc) - 5.0)
    m_g_dered = m_g - 2.8 * ebv
    bp_rp = bp - rp
    bp_rp_dered = bp_rp - 1.3 * ebv        # E(BP-RP) ~ 1.3 E(B-V)

    out = pd.DataFrame(dict(
        TIC_ID=tic, Tmag=tmag, GAIAmag=gmag, dist_pc=d_pc,
        M_G=m_g, M_G_dered=m_g_dered, BP_RP=bp_rp, BP_RP_dered=bp_rp_dered,
        Teff=teff, rad=rad, ebv=ebv, contratio=contratio, numcont=numcont,
    ))

    below = out["M_G_dered"] > wd_boundary(out["BP_RP_dered"])
    blue = out["BP_RP_dered"] < 1.5
    hot = out["Teff"] > 5000
    cool = out["Teff"] < 4500
    faint_abs = out["M_G_dered"] > 10

    conditions = [
        # unambiguous: below the WD line and blue
        below & blue,
        # faint and hot, but no usable colour
        faint_abs & out["BP_RP_dered"].isna() & hot,
        # faint, no colour, no temperature -> genuinely unknown, worth a look
        faint_abs & out["BP_RP_dered"].isna() & out["Teff"].isna(),
        # faint and red -> late M dwarf, NOT a white dwarf
        faint_abs & (cool | (out["BP_RP_dered"] > 2.0)),
    ]
    labels = ["WHITE_DWARF_CANDIDATE", "WD_CANDIDATE_NO_COLOUR",
              "UNKNOWN_NEEDS_CHECK", "LATE_M_DWARF"]
    out["wd_class"] = np.select(conditions, labels, default="not_a_WD")

    out["crowded"] = (out["contratio"].fillna(0) > 0.1) | (out["numcont"].fillna(0) > 5)

    if os.path.exists(STATS):
        s = pd.read_csv(STATS)
        cols = [c for c in ("TIC_ID", "status", "period_days", "depth_ppm",
                            "tail_ratio", "delta_bic", "depth_var_sigma",
                            "mean_depth_snr") if c in s.columns]
        out = out.merge(s[cols], on="TIC_ID", how="left")

    out.to_csv(OUT, index=False)
    print(f"[OK] wrote {OUT}\n")

    print("CORRECTED CLASSIFICATION")
    print("-" * 60)
    for k, v in out["wd_class"].value_counts().items():
        print(f"  {k:<26} {v:>6}")

    print("\nCOMPARISON WITH THE BROKEN VERSION")
    print("-" * 60)
    old_wd = int((out["M_G_dered"] > 10).sum())
    new_wd = int(out["wd_class"].isin(
        ["WHITE_DWARF_CANDIDATE", "WD_CANDIDATE_NO_COLOUR"]).sum())
    print(f"  M_G > 10 (the old, wrong cut)      : {old_wd}")
    print(f"  actually below the WD locus        : {new_wd}")
    print(f"  reclassified as late M dwarfs      : "
          f"{int((out['wd_class'] == 'LATE_M_DWARF').sum())}")

    real = out[out["wd_class"].isin(["WHITE_DWARF_CANDIDATE",
                                     "WD_CANDIDATE_NO_COLOUR",
                                     "UNKNOWN_NEEDS_CHECK"])]
    print("\n" + "=" * 72)
    if real.empty:
        print("NO WHITE DWARF CANDIDATES.")
        print()
        print("This is a clean, quotable negative: a TCE-selected sample contains")
        print("no white dwarf hosts, because SPOC target lists are built around")
        print("main-sequence stars. A WD-debris search needs a Gaia-selected")
        print("target list, not a TCE-selected one.")
    else:
        print(f"WHITE DWARF CANDIDATES: {len(real)}")
        print("=" * 72)
        cols = [c for c in ("TIC_ID", "wd_class", "M_G_dered", "BP_RP_dered",
                            "Teff", "Tmag", "dist_pc", "period_days",
                            "depth_ppm", "tail_ratio", "crowded")
                if c in real.columns]
        print(real.sort_values("M_G_dered", ascending=False)[cols]
              .round(3).to_string(index=False))
        real[["TIC_ID"]].to_csv("wd_recache_list.csv", index=False)
        print(f"\n[OK] wrote wd_recache_list.csv ({len(real)} targets)")
        print("\nVerify each against the Gentile Fusillo Gaia white dwarf")
        print("catalogue before claiming any of them is a confirmed WD.")

    # sanity check on the object already killed by hand
    chk = out[out["TIC_ID"] == 377658867]
    if not chk.empty:
        r = chk.iloc[0]
        print(f"\n[CHECK] TIC 377658867: M_G {r['M_G_dered']:.2f}, "
              f"BP-RP {r['BP_RP_dered']:.2f}, class {r['wd_class']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
