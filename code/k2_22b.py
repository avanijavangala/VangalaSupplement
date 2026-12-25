"""
Reviewer item 6.1: retrieve and test K2-22 b.

DATASET: K2 Campaign 1, EPIC 201637175, long cadence (30 min), three independent
reductions of the same photometry (official K2 PDCSAP, K2SFF, EVEREST).

Published ephemeris: P = 0.381078 d (Sanchis-Ojeda et al. 2015), transit depth
variable between 0 and about 1.3 per cent.

The object is run through the identical chain used for the TESS search, with no
target-specific tuning, and the question is whether the search recovers it and
what trailing scale length it returns. The 30-minute cadence is a real limit:
the orbital period is 548 minutes, so there are about 18 samples per orbit
against 415 for a 2-minute TESS target at the same period. That is stated with
the result rather than left for the reader to infer.
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/claude/rev/code")
os.environ.setdefault("VALIDATED_ROOT", "/home/claude/rev/vp")
import minifits  # noqa: E402
import dusttail_rescue as R  # noqa: E402

B = ("/mnt/user-data/uploads/restart_scratch_exoplanet_anomaly_pipeline"
     "/mast_downloads/mast/mastDownload")
SOURCES = [
    ("official K2 PDCSAP", f"{B}/K2/ktwo201637175-c01_lc/ktwo201637175-c01_llc.fits"),
    ("K2SFF", f"{B}/HLSP/hlsp_k2sff_k2_lightcurve_201637175-c01_kepler_v1_llc/"
              "hlsp_k2sff_k2_lightcurve_201637175-c01_kepler_v1_llc.fits"),
    ("EVEREST", f"{B}/HLSP/hlsp_everest_k2_llc_201637175-c01_kepler_v2.0_lc/"
                "hlsp_everest_k2_llc_201637175-c01_kepler_v2.0_lc.fits"),
]
P_PUB = 0.381078
E_GUESS = 1978.1208        # BJD 2456811.1208 in BKJD

# the two objects that set the width bound, measured by this same code
KNOWN_W = {"Kepler-1520 b": 0.0518, "KOI-2700 b": 0.0795}

rows = []
for lab, path in SOURCES:
    print(f"\n=== {lab} ===", flush=True)
    try:
        t, f, e, q, col = minifits.light_curve(path)
    except Exception as exc:
        print(f"   read failed: {exc}", flush=True)
        continue
    ok = np.isfinite(t) & np.isfinite(f) & (f > 0)
    if np.isfinite(q).any():
        ok &= (q == 0) | ~np.isfinite(q)
    t, f = t[ok], f[ok]
    e = e[ok] if np.isfinite(e).any() else None
    o = np.argsort(t)
    t, f = t[o], f[o]
    e = e[o] if e is not None else None
    span = t[-1] - t[0]
    ncyc = span / P_PUB
    print(f"   column {col}, {len(t)} cadences, {span:.1f} d, {ncyc:.0f} orbits, "
          f"~{len(t)/ncyc:.1f} samples per orbit", flush=True)

    E = R.refine_epoch(t, f, P_PUB, E_GUESS)
    try:
        res = R.iterative_detrend_and_fit(t, f, e, P_PUB, E)
    except Exception as exc:
        print(f"   pipeline failed: {exc}", flush=True)
        res = None
    if res is None or res.get("fit") is None:
        print("   no fit returned", flush=True)
        rows.append(dict(source=lab, n=len(t), fit=False))
        continue
    k = res["fit"]
    wl = float(k.get("width_l") or np.nan)
    wr = float(k.get("width_r") or np.nan)
    wmax, wmin = max(wl, wr), min(wl, wr)
    ratio = k.get("tail_ratio")
    dbic = k.get("delta_bic")
    depth = k.get("depth_ppm")
    chanA = (dbic is not None and dbic < -10) and (ratio is not None and ratio > 2.0)
    print(f"   depth {depth:.0f} ppm   ratio {ratio:.2f}   dBIC {dbic:.1f}", flush=True)
    print(f"   widths  leading {wmin:.4f}   trailing {wmax:.4f}  (phase)", flush=True)
    for nm, w in KNOWN_W.items():
        print(f"      trailing / {nm:14s} = {wmax/w:.2f}x", flush=True)
    print(f"   passes Channel A shape criteria: {chanA}", flush=True)
    rows.append(dict(source=lab, n=len(t), fit=True, depth_ppm=depth,
                     tail_ratio=ratio, delta_bic=dbic,
                     width_lead=wmin, width_trail=wmax,
                     ratio_to_k1520=wmax / KNOWN_W["Kepler-1520 b"],
                     ratio_to_koi2700=wmax / KNOWN_W["KOI-2700 b"],
                     passes_channelA=chanA,
                     samples_per_orbit=len(t) / ncyc))

df = pd.DataFrame(rows)
df.to_csv("/home/claude/rev/audit/k2_22b.csv", index=False)
print("\nwrote k2_22b.csv")
print(df.to_string(index=False, float_format=lambda v: f"{v:.5g}"))
