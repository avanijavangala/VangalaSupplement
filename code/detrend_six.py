"""
Item 7.3 -- independent detrending, and the decisive test of the width-runaway
diagnosis.

The claim under test: the fitted "asymmetric tail" is residual stellar/systematic
trend absorbed by the profile fit, because the in-transit mask is driven by the
fitted width and runs away until it covers most of the orbit.

Three arms, changing one thing at a time:

  A  pipeline            PCHIP detrend, mask = centre +/- 4*width, iterated
                         (the published method; results already in
                         candidate_recheck.csv)
  B  fixed mask          PCHIP detrend, mask = |phase| <= 0.10, NOT iterated.
                         Same detrending algorithm as A, so any change isolates
                         the mask choice alone. 0.10 in phase is still 1.26x the
                         widest half-width of either known disintegrating planet
                         (KOI-2700 b, 0.0795), so it cannot clip a real tail.
  C  independent method  running-biweight trend in TIME (robust location,
                         0.5 d window) with the same fixed mask, replacing PCHIP
                         through segment medians entirely. This is the
                         "different detrending method" the reviewer asked for.

If the asymmetry is real it survives B and C. If it is absorbed trend, the
tail ratio collapses and delta_BIC stops preferring the asymmetric model.
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
os.environ.setdefault("VALIDATED_ROOT", "/home/claude/rev/vp")
sys.path.insert(0, "/home/claude/rev/code")
import dusttail_rescue as R  # noqa: E402

FIX_MASK = 0.10          # phase half-width of the fixed in-transit mask
WIN_DAYS = 0.5           # trend window, matching the pipeline's PCHIP window
TICS = [388089437, 270079206, 120660805, 308752235, 381714186, 32925763]
OLD_TICS = [
        389925522, 394596116, 411934455, 441718844]


def biweight_location(x, c=6.0, tol=1e-6, maxiter=10):
    """Tukey biweight location: robust centre, insensitive to in-transit points
    that survive the mask and to outliers the median would still be pulled by."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    m = np.median(x)
    mad = np.median(np.abs(x - m))
    if mad <= 0:
        return float(m)
    for _ in range(maxiter):
        u = (x - m) / (c * mad)
        w = (1 - u ** 2) ** 2
        w[np.abs(u) >= 1] = 0.0
        if w.sum() <= 0:
            break
        m_new = float(np.sum(w * x) / np.sum(w))
        if abs(m_new - m) < tol * max(abs(m), 1e-12):
            m = m_new
            break
        m = m_new
    return float(m)


def biweight_detrend(time, flux, mask_in_transit, window_days=WIN_DAYS):
    """Running biweight trend evaluated on out-of-transit points only, then
    interpolated across the masked windows. Independent of PCHIP and of
    segment medians."""
    time = np.asarray(time, float)
    flux = np.asarray(flux, float)
    oot = (~mask_in_transit) & np.isfinite(flux) & np.isfinite(time)
    if oot.sum() < 50:
        return None
    t_oot, f_oot = time[oot], flux[oot]
    half = 0.5 * window_days
    # evaluate the trend on a regular grid, then interpolate to all cadences
    grid = np.arange(time.min(), time.max() + half, half)
    vals = np.full(grid.size, np.nan)
    lo = np.searchsorted(t_oot, grid - half)
    hi = np.searchsorted(t_oot, grid + half)
    for i, (a, b) in enumerate(zip(lo, hi)):
        if b - a >= 10:
            vals[i] = biweight_location(f_oot[a:b])
    good = np.isfinite(vals)
    if good.sum() < 3:
        return None
    trend = np.interp(time, grid[good], vals[good])
    bad = ~np.isfinite(trend) | (trend == 0)
    if bad.all():
        return None
    out = np.where(bad, np.nan, flux / trend)
    return out


def fit_from(phase, detr, nbins=256):
    c, m, u, n = R.bin_folded(phase, detr, nbins=nbins)
    keep = np.isfinite(m) & (n > 0)
    if keep.sum() < 40:
        return None
    return R.fit_profile_pair(c[keep], m[keep], u[keep])


rows = []
for tic in TICS:
    print(f"[7.3] TIC {tic}", flush=True)
    rec = R.load_cached_target(tic)
    if rec is None:
        rows.append(dict(tic=tic, status="no_cache"))
        continue
    period, epoch = R.period_epoch_for(tic, rec["summary"])
    t, f = np.asarray(rec["time"], float), np.asarray(rec["raw_flux"], float)
    ok = np.isfinite(t) & np.isfinite(f)
    t, f = t[ok], f[ok]
    epoch = R.refine_epoch(t, f, period, epoch)
    ph = R.fold_phase(t, period, epoch)
    fixed = np.abs(ph) <= FIX_MASK

    out = dict(tic=tic, status="ok", period_d=float(period),
               mask_frac_fixed=float(fixed.mean()))

    # --- arm B: same detrender, fixed mask -------------------------------
    try:
        detr_b, _ = R.pchip_detrend_masked(t, f, fixed, window_days=WIN_DAYS)
        fb = fit_from(ph, detr_b) if detr_b is not None else None
    except Exception as exc:  # noqa: BLE001
        fb = None
        out["err_B"] = f"{type(exc).__name__}: {exc}"
    if fb:
        out.update(B_wl=fb.get("width_l"), B_wr=fb.get("width_r"),
                   B_ratio=fb.get("tail_ratio"), B_dbic=fb.get("delta_bic"),
                   B_depth=fb.get("depth_ppm"), B_pref=fb.get("preferred"))

    # --- arm C: independent detrender, fixed mask ------------------------
    try:
        detr_c = biweight_detrend(t, f, fixed)
        fc = fit_from(ph, detr_c) if detr_c is not None else None
    except Exception as exc:  # noqa: BLE001
        fc = None
        out["err_C"] = f"{type(exc).__name__}: {exc}"
    if fc:
        out.update(C_wl=fc.get("width_l"), C_wr=fc.get("width_r"),
                   C_ratio=fc.get("tail_ratio"), C_dbic=fc.get("delta_bic"),
                   C_depth=fc.get("depth_ppm"), C_pref=fc.get("preferred"))

    rows.append(out)

d = pd.DataFrame(rows)

# arm A from the earlier pipeline-faithful run
a = pd.read_csv("/mnt/user-data/uploads/restart_scratch_exoplanet_anomaly_pipeline/workspace/output/tess_measure/tables/rescued_statistics.csv", low_memory=False)
a = a[["TIC_ID", "width_l", "width_r", "tail_ratio", "delta_bic", "depth_ppm"]]
a.columns = ["tic", "A_wl", "A_wr", "A_ratio", "A_dbic", "A_depth"]
d = d.merge(a, on="tic", how="left")

for arm in ("A", "B", "C"):
    if f"{arm}_wl" in d:
        d[f"{arm}_wmax"] = d[[f"{arm}_wl", f"{arm}_wr"]].max(axis=1)
        # the asymmetry channel's own criteria
        d[f"{arm}_asym_pass"] = (d[f"{arm}_dbic"] < -10) & (d[f"{arm}_ratio"] > 2)

d.to_csv("/home/claude/rev/audit/detrend_six.csv", index=False)

pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 60)

print("\n=== WIDE-SIDE WIDTH (phase) ===")
print("  reference: Kepler-1520 b 0.0518   KOI-2700 b 0.0795   validity ceiling 0.30")
print(d[[c for c in ["tic","A_wmax","B_wmax","C_wmax"] if c in d]].to_string(
    index=False, float_format=lambda v: f"{v:.4f}"))

print("\n=== TAIL RATIO ===")
print("  reference: Kepler-1520 b 2.86   KOI-2700 b 7.04   channel needs > 2")
print(d[[c for c in ["tic","A_ratio","B_ratio","C_ratio"] if c in d]].to_string(
    index=False, float_format=lambda v: f"{v:.3f}"))

print("\n=== delta_BIC  (channel needs < -10; positive favours SYMMETRIC) ===")
print(d[[c for c in ["tic","A_dbic","B_dbic","C_dbic"] if c in d]].to_string(
    index=False, float_format=lambda v: f"{v:.2f}"))

print("\n=== ASYMMETRY CHANNEL PASS/FAIL ===")
cols = [c for c in ["tic", "A_asym_pass", "B_asym_pass", "C_asym_pass"] if c in d]
print(d[cols].to_string(index=False))
for arm in ("A", "B", "C"):
    k = f"{arm}_asym_pass"
    if k in d:
        print(f"  arm {arm}: {int(d[k].fillna(False).sum())}/9 pass")

print("\n=== DEPTH (ppm) ===")
print(d[[c for c in ["tic","A_depth","B_depth","C_depth"] if c in d]].to_string(
    index=False, float_format=lambda v: f"{v:.1f}"))

print(f"\nfixed mask |phase| <= {FIX_MASK} covers "
      f"{d.mask_frac_fixed.min():.1%}-{d.mask_frac_fixed.max():.1%} of cadences")
print("wrote /home/claude/rev/audit/detrend_six.csv")
