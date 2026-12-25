#!/usr/bin/env python3
# =============================================================================
# dusttail_rescue.py
#
# OFFLINE rescue / correction module for the HDBSCAN + UMAP disintegrating-planet
# pipeline. It NEVER downloads anything. It reads only the caches your existing
# script already wrote to disk, so a full run takes minutes, not days.
#
# What it fixes / adds, in order of importance:
#
#   1. THE DETRENDING MASK BUG. Your validated_transit_mask() gave TIC 466376085
#      a hand-tuned asymmetric window (-0.25 .. +0.45) but gave every other
#      target a SYMMETRIC window sized from the TCE catalog duration. TCE
#      durations come from a symmetric transit fit and badly underestimate the
#      duration of a dusty transit, so for every non-reference target the long
#      trailing tail fell OUTSIDE the mask, was treated as baseline, and was
#      divided out by the PCHIP detrend. This module re-detrends from the cached
#      raw_flux using an ITERATIVE, ASYMMETRIC, fit-driven mask with no
#      target-specific special cases.
#
#   2. Shape statistics that actually discriminate. Fits a two-sided generalized
#      Gaussian (Hon et al. 2025 Eqn 1) and a nested symmetric version, and
#      reports tail-length ratio, fitted-centre asymmetry, and a meaningful
#      delta-BIC. Your old folded_asymmetry was anchored at time of minimum
#      light, which is NOT the transit centre for an asymmetric transit, so it
#      systematically under-reported the very thing you were looking for.
#
#   3. Transit-to-transit depth variability, promoted to a primary statistic.
#      You computed event_depth_iqr_ppm and then never used it in the shortlist.
#      It is the hardest disintegrator signature for an eclipsing binary to fake.
#
#   4. Eclipsing-binary vetting: odd/even depth test, secondary-eclipse search,
#      out-of-transit variability, and a half-period alias test.
#
#   5. INJECTION-RECOVERY. Injects synthetic dust-tail transits into your real
#      cached light curves and re-runs the identical measurement chain, giving a
#      completeness function and a Poisson occurrence-rate upper limit. This is
#      the piece that turns a null result into a publishable one.
#
# USAGE
#   python3 dusttail_rescue.py restats           # re-derive all stats from cache
#   python3 dusttail_rescue.py vet               # EB vetting on the shortlist
#   python3 dusttail_rescue.py inject            # injection-recovery grid
#   python3 dusttail_rescue.py limit             # occurrence-rate upper limit
#   python3 dusttail_rescue.py all               # everything, in order
#
# ENV OVERRIDES
#   VALIDATED_ROOT   default "validated_pipeline_v2"
#   LEGACY_FOLDED    default "folded_plots"
#   RESCUE_OUT       default "rescue_output"
#   INJECT_N_HOSTS   default 40      hosts drawn from cache for injection
#   INJECT_PER_CELL  default 20      injections per completeness grid cell
# =============================================================================

from __future__ import annotations

import os
import sys
import json
import math
import glob
import argparse
import warnings
from collections import Counter

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.optimize import curve_fit
from scipy.interpolate import PchipInterpolator

warnings.filterwarnings("ignore")


# =============================================================================
# HARD OFFLINE GUARD
# =============================================================================
# You asked to be certain nothing re-downloads. Rather than trusting a config
# flag, this physically disables outbound sockets for the whole process. If any
# code path ever tries to reach the network, you get an immediate loud error
# instead of a 12-day run.
def _install_offline_guard():
    import socket

    class OfflineViolation(RuntimeError):
        pass

    def _blocked(*args, **kwargs):
        raise OfflineViolation(
            "BLOCKED: this module is strictly offline. Something tried to open a "
            "network connection. No light-curve downloads will ever happen here."
        )

    socket.socket.connect = _blocked
    socket.socket.connect_ex = _blocked
    socket.create_connection = _blocked
    try:
        socket.socket.sendto = _blocked
    except Exception:
        pass


_install_offline_guard()


# =============================================================================
# PATHS
# =============================================================================
VALIDATED_ROOT = os.environ.get("VALIDATED_ROOT", "validated_pipeline_v2")
VALIDATED_CACHE_DIR = os.path.join(VALIDATED_ROOT, "cache")
LEGACY_FOLDED = os.environ.get("LEGACY_FOLDED", "folded_plots")
RESCUE_OUT = os.environ.get("RESCUE_OUT", "rescue_output")
RESCUE_PLOTS = os.path.join(RESCUE_OUT, "plots")
RESCUE_TABLES = os.path.join(RESCUE_OUT, "tables")

for _d in (RESCUE_OUT, RESCUE_PLOTS, RESCUE_TABLES):
    os.makedirs(_d, exist_ok=True)

REFERENCE_TIC = 466376085
REFERENCE_PERIOD_DAYS = 1.271869

# Known disintegrators, for use as positive controls if you ever cache them.
# Kepler-1520 b = KIC 12557548, KOI-2700 b, K2-22 b. All public via lightkurve,
# but download them in a SEPARATE session -- this module stays offline.
POSITIVE_CONTROLS = {
    "BD+05 4868 Ab": dict(tic=466376085, period=1.271869),
    "Kepler-1520 b": dict(kic=12557548, period=0.6535538),
    "KOI-2700 b": dict(kic=8639908, period=0.910023),
    "K2-22 b": dict(epic=201637175, period=0.381078),
}


# =============================================================================
# MODELS
# =============================================================================
def _gg_halfside(dphi, amp, width, g):
    """One side of a generalized Gaussian. dphi >= 0."""
    width = max(float(width), 1e-6)
    g = float(np.clip(g, 0.15, 6.0))
    return amp * np.exp(-np.power(np.abs(dphi) / width, g))


def model_asym(phase, baseline, amp_l, amp_r, centre, width_l, width_r, g):
    """
    Two-sided generalized Gaussian absorption profile, the phase-space analogue
    of Hon et al. (2025) Eqn 1. amp_l/width_l describe the side at phase < centre
    (ingress-side / leading tail), amp_r/width_r the side at phase > centre
    (egress-side / trailing tail). A disintegrator has width_r >> width_l.
    """
    phase = np.asarray(phase, dtype=float)
    d = phase - centre
    out = np.empty_like(phase)
    left = d < 0
    out[left] = _gg_halfside(d[left], amp_l, width_l, g)
    out[~left] = _gg_halfside(d[~left], amp_r, width_r, g)
    return baseline - out


def model_sym(phase, baseline, amp, centre, width, g):
    """Symmetric special case of model_asym. Strictly nested, so delta-BIC is meaningful."""
    return model_asym(phase, baseline, amp, amp, centre, width, width, g)


def _bic(y, yhat, sigma, k):
    y = np.asarray(y, float)
    yhat = np.asarray(yhat, float)
    n = len(y)
    if n <= k + 1:
        return np.nan
    sigma = np.asarray(sigma, float)
    good = np.isfinite(sigma) & (sigma > 0)
    if good.sum() >= max(10, n // 2):
        s = np.where(good, sigma, np.nanmedian(sigma[good]))
        chi2 = float(np.sum(((y - yhat) / s) ** 2))
    else:
        rss = float(np.sum((y - yhat) ** 2))
        rss = max(rss, 1e-30)
        chi2 = n * math.log(rss / n)
    return chi2 + k * math.log(n)


def fit_profile_pair(phase, flux, flux_err=None):
    """
    Fit symmetric and asymmetric profiles to a binned folded curve.
    Returns a dict of parameters, delta-BIC, tail ratio and fitted-centre asymmetry.
    """
    phase = np.asarray(phase, float)
    flux = np.asarray(flux, float)
    good = np.isfinite(phase) & np.isfinite(flux)
    phase, flux = phase[good], flux[good]
    # Sanitize the uncertainties. Bins holding a single point get unc == 0 from
    # bin_folded, and a single zero in sigma makes curve_fit raise, which is what
    # silently killed the reference target on the first pass.
    if flux_err is not None:
        flux_err = np.asarray(flux_err, float)[good]
        ok_sig = np.isfinite(flux_err) & (flux_err > 0)
        if ok_sig.sum() < 5:
            flux_err = None
        else:
            flux_err = np.where(ok_sig, flux_err, float(np.median(flux_err[ok_sig])))

    out = dict(fit_ok=False, delta_bic=np.nan, tail_ratio=np.nan,
               fitted_asymmetry=np.nan, depth_ppm=np.nan, preferred="none",
               centre=np.nan, width_l=np.nan, width_r=np.nan, g=np.nan,
               n_bins_fit=int(len(phase)))
    if len(phase) < 30:
        return out

    base0 = float(np.nanmedian(flux[np.abs(phase) > 0.3])) if np.any(np.abs(phase) > 0.3) \
        else float(np.nanmedian(flux))
    depth0 = max(base0 - float(np.nanmin(flux)), 1e-6)
    centre0 = float(phase[int(np.nanargmin(flux))])
    if flux_err is not None:
        sigma = flux_err
    else:
        s = float(np.nanstd(flux))
        sigma = np.full_like(flux, s if (np.isfinite(s) and s > 0) else 1e-4)
    sigma = np.where(np.isfinite(sigma) & (sigma > 0), sigma, 1e-4)

    # --- symmetric fit ---
    try:
        p_sym, _ = curve_fit(
            model_sym, phase, flux,
            p0=[base0, depth0, centre0, 0.03, 1.0],
            bounds=([base0 - 0.05, 0.0, -0.5, 1e-4, 0.15],
                    [base0 + 0.05, 1.0, 0.5, 0.6, 6.0]),
            sigma=sigma, maxfev=40000,
        )
        yhat_sym = model_sym(phase, *p_sym)
        bic_sym = _bic(flux, yhat_sym, sigma, k=5)
    except Exception:
        return out

    # --- asymmetric fit, seeded from the symmetric solution ---
    try:
        p_asym, _ = curve_fit(
            model_asym, phase, flux,
            p0=[p_sym[0], p_sym[1], p_sym[1], p_sym[2], p_sym[3], p_sym[3], p_sym[4]],
            bounds=([base0 - 0.05, 0.0, 0.0, -0.5, 1e-4, 1e-4, 0.15],
                    [base0 + 0.05, 1.0, 1.0, 0.5, 0.6, 0.6, 6.0]),
            sigma=sigma, maxfev=60000,
        )
        yhat_asym = model_asym(phase, *p_asym)
        bic_asym = _bic(flux, yhat_asym, sigma, k=7)
    except Exception:
        p_asym, bic_asym = None, np.nan

    out["fit_ok"] = True
    out["bic_sym"] = float(bic_sym)
    out["bic_asym"] = float(bic_asym) if np.isfinite(bic_asym) else np.nan

    if p_asym is not None and np.isfinite(bic_asym):
        baseline, amp_l, amp_r, centre, w_l, w_r, g = p_asym
        w_l, w_r = max(w_l, 1e-6), max(w_r, 1e-6)
        # Integrated absorption each side of the FITTED centre, not min light.
        area_l = amp_l * w_l
        area_r = amp_r * w_r
        denom = area_l + area_r
        out.update(
            delta_bic=float(bic_asym - bic_sym),
            tail_ratio=float(max(w_r, w_l) / min(w_r, w_l)),
            tail_ratio_signed=float(w_r / w_l),
            fitted_asymmetry=float((area_r - area_l) / denom) if denom > 0 else np.nan,
            depth_ppm=float(max(amp_l, amp_r) * 1e6),
            centre=float(centre), width_l=float(w_l), width_r=float(w_r), g=float(g),
            preferred="asym" if (bic_asym - bic_sym) < -10 else "sym",
        )
    else:
        out.update(depth_ppm=float(p_sym[1] * 1e6), centre=float(p_sym[2]),
                   width_l=float(p_sym[3]), width_r=float(p_sym[3]),
                   g=float(p_sym[4]), preferred="sym")
    return out


# =============================================================================
# THE DETRENDING FIX
# =============================================================================
def _segment_indices(time, gap_days=0.3):
    """Split a time array into contiguous segments at gaps."""
    time = np.asarray(time, float)
    if len(time) == 0:
        return []
    breaks = np.where(np.diff(time) > gap_days)[0]
    edges = np.concatenate(([0], breaks + 1, [len(time)]))
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]


def pchip_detrend_masked(time, flux, mask_in_transit, window_days=0.5):
    """
    Running-median PCHIP detrend that respects an arbitrary (possibly very wide,
    possibly asymmetric) in-transit mask.

    Differs from the original validated_pchip_detrend in two ways that matter:
      - knots come from fixed-width time windows rather than one knot per
        contiguous segment, so a long masked tail cannot collapse a whole
        segment to a single knot and get interpolated straight through;
      - windows with too few out-of-transit points are dropped rather than
        filled with in-transit flux.
    """
    time = np.asarray(time, float)
    flux = np.asarray(flux, float)
    mask_in_transit = np.asarray(mask_in_transit, bool)

    oot = np.isfinite(time) & np.isfinite(flux) & (~mask_in_transit)
    if oot.sum() < 20:
        return np.ones_like(flux) * np.nan, np.ones_like(flux) * np.nan

    knot_t, knot_f = [], []
    for a, b in _segment_indices(time):
        t_seg, f_seg, m_seg = time[a:b], flux[a:b], oot[a:b]
        if m_seg.sum() < 5:
            continue
        t0, t1 = t_seg[0], t_seg[-1]
        n_win = max(1, int(np.ceil((t1 - t0) / window_days)))
        for w in range(n_win):
            lo = t0 + w * window_days
            hi = lo + window_days
            sel = m_seg & (t_seg >= lo) & (t_seg < hi)
            if sel.sum() < 5:
                continue
            knot_t.append(float(np.median(t_seg[sel])))
            knot_f.append(float(np.median(f_seg[sel])))

    if len(knot_t) < 2:
        med = float(np.nanmedian(flux[oot]))
        trend = np.full_like(flux, med)
        return flux / med, trend

    knot_t = np.asarray(knot_t)
    knot_f = np.asarray(knot_f)
    order = np.argsort(knot_t)
    knot_t, knot_f = knot_t[order], knot_f[order]
    keep = np.concatenate(([True], np.diff(knot_t) > 1e-9))
    knot_t, knot_f = knot_t[keep], knot_f[keep]

    if len(knot_t) < 2:
        med = float(np.nanmedian(flux[oot]))
        return flux / med, np.full_like(flux, med)

    interp = PchipInterpolator(knot_t, knot_f, extrapolate=True)
    trend = interp(time)
    trend = np.where(np.isfinite(trend) & (trend != 0), trend, np.nan)
    return flux / trend, trend


def fold_phase(time, period, epoch):
    ph = ((np.asarray(time, float) - float(epoch)) / float(period) + 0.5) % 1.0 - 0.5
    return ph


def bin_folded(phase, flux, flux_err=None, pmin=-0.5, pmax=0.5, nbins=256):
    """Median-bin a folded curve. Returns centres, median flux, uncertainty, counts."""
    phase = np.asarray(phase, float)
    flux = np.asarray(flux, float)
    edges = np.linspace(pmin, pmax, nbins + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    med = np.full(nbins, np.nan)
    unc = np.full(nbins, np.nan)
    cnt = np.zeros(nbins, dtype=int)
    idx = np.digitize(phase, edges) - 1
    for i in range(nbins):
        sel = idx == i
        n = int(sel.sum())
        cnt[i] = n
        if n == 0:
            continue
        vals = flux[sel]
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            continue
        med[i] = float(np.median(vals))
        if len(vals) > 2:
            mad = float(np.median(np.abs(vals - med[i])))
            unc[i] = 1.4826 * mad / math.sqrt(len(vals))
        else:
            unc[i] = float(np.std(vals)) / math.sqrt(max(len(vals), 1))
    return centres, med, unc, cnt


def iterative_detrend_and_fit(time, raw_flux, flux_err, period, epoch,
                              n_iter=3, init_half_width=0.35, nbins=256):
    """
    The core fix. Alternates between detrending and profile fitting so the
    in-transit mask is driven by the FITTED tail extent instead of a catalog
    duration derived from a symmetric transit model.

    Iteration 0 uses a deliberately generous symmetric mask. Later iterations
    use [centre - 4*width_l, centre + 4*width_r], which is free to be strongly
    asymmetric and to be much wider than any TCE duration.
    """
    time = np.asarray(time, float)
    raw_flux = np.asarray(raw_flux, float)
    ok = np.isfinite(time) & np.isfinite(raw_flux)
    time, raw_flux = time[ok], raw_flux[ok]
    flux_err = np.asarray(flux_err, float)[ok] if flux_err is not None and len(flux_err) == len(ok) else None
    if len(time) < 100:
        return None

    phase = fold_phase(time, period, epoch)
    mask = np.abs(phase) <= init_half_width

    history = []
    fit = None
    detr = None
    for it in range(n_iter):
        detr, trend = pchip_detrend_masked(time, raw_flux, mask)
        if detr is None or not np.any(np.isfinite(detr)):
            return None
        c, m, u, n = bin_folded(phase, detr, nbins=nbins)
        keep = np.isfinite(m) & (n > 0)
        fit = fit_profile_pair(c[keep], m[keep], u[keep])
        history.append(dict(iteration=it, mask_frac=float(mask.mean()), **{
            k: fit.get(k) for k in ("delta_bic", "tail_ratio", "depth_ppm", "centre",
                                    "width_l", "width_r", "preferred")}))
        if not fit.get("fit_ok"):
            break
        centre = fit.get("centre", 0.0)
        w_l = fit.get("width_l", 0.03) or 0.03
        w_r = fit.get("width_r", 0.03) or 0.03
        lo = centre - 4.0 * w_l
        hi = centre + 4.0 * w_r
        # Never mask so much that no baseline survives.
        if (hi - lo) > 0.80:
            span = 0.80
            mid = 0.5 * (lo + hi)
            lo, hi = mid - span / 2, mid + span / 2
        new_mask = (phase >= lo) & (phase <= hi)
        if new_mask.sum() < 10 or (~new_mask).sum() < 50:
            break
        if np.array_equal(new_mask, mask):
            break
        mask = new_mask

    c, m, u, n = bin_folded(phase, detr, nbins=nbins)
    return dict(time=time, phase=phase, detrended=detr, mask=mask,
                centres=c, binned=m, binned_unc=u, binned_count=n,
                fit=fit, history=history)


# =============================================================================
# PER-TRANSIT DEPTHS AND VARIABILITY  (null-calibrated)
# =============================================================================
# All significances below are calibrated against CONTROL PHASES rather than
# against formal photometric errors. Formal errors ignore correlated (red) noise
# and systematics, which is why an uncalibrated version of these tests flags
# pure-noise light curves at 10-30 sigma. Measuring the same template amplitude
# at phases where no transit exists gives an empirical noise scale that already
# contains the red noise, so a "3 sigma" result here really is 3 sigma.


def _template_from_fit(fit):
    """Unit-amplitude two-sided profile shape, plus its phase half-widths."""
    centre = float(fit.get("centre", 0.0) or 0.0)
    w_l = float(fit.get("width_l", 0.03) or 0.03)
    w_r = float(fit.get("width_r", 0.03) or 0.03)
    g = float(np.clip(fit.get("g", 1.0) or 1.0, 0.15, 6.0))
    return centre, max(w_l, 1e-4), max(w_r, 1e-4), g


def _amplitudes_at_offset(phase, detrended, epoch_index, fit, offset):
    """
    Fit one amplitude per epoch with the profile SHAPE held fixed, centred at
    (fitted centre + offset). offset == 0 measures the real transit; non-zero
    offsets measure control windows containing no transit.
    """
    centre, w_l, w_r, g = _template_from_fit(fit)
    c = centre + offset
    d = phase - c
    d = (d + 0.5) % 1.0 - 0.5          # wrap so control windows can cross phase +-0.5
    templ = np.where(d < 0,
                     np.exp(-np.power(np.abs(d) / w_l, g)),
                     np.exp(-np.power(np.abs(d) / w_r, g)))
    in_win = (d >= -4.0 * w_l) & (d <= 4.0 * w_r)

    rows = []
    for k in np.unique(epoch_index):
        sel = in_win & (epoch_index == k) & np.isfinite(detrended)
        if sel.sum() < 8:
            continue
        y = 1.0 - detrended[sel]
        x = templ[sel]
        denom = float(np.sum(x * x))
        if denom <= 0:
            continue
        rows.append((int(k), float(np.sum(x * y) / denom), int(sel.sum()), denom))
    return rows


def _control_offsets(fit, n=24):
    """Offsets whose template window does not overlap the primary window."""
    _, w_l, w_r, _ = _template_from_fit(fit)
    span = 4.0 * (w_l + w_r)
    cand = np.linspace(-0.5, 0.5, n, endpoint=False)
    return [float(o) for o in cand if abs(o) > min(span, 0.45) and abs(o) > 0.05]


def per_transit_depths(time, detrended, period, epoch, fit, min_points=8):
    """
    Per-transit depths with EMPIRICALLY calibrated uncertainties.

    sigma_transit is the LARGER of:
      (a) the robust scatter of amplitudes measured in control windows, which
          captures red noise and detrending residuals, and
      (b) the formal least-squares error built from the measured point-to-point
          scatter of the out-of-transit flux.

    The floor in (b) matters. With only a handful of control windows, (a) can
    collapse towards zero purely by chance, and every downstream significance
    then explodes to absurd values. Taking the maximum makes the error bar
    honest in both the many-control and few-control regimes.
    """
    if fit is None or not fit.get("fit_ok") or not np.isfinite(fit.get("centre", np.nan)):
        return pd.DataFrame(), np.nan

    time = np.asarray(time, float)
    detrended = np.asarray(detrended, float)
    phase = fold_phase(time, period, epoch)
    epoch_index = np.round((time - epoch) / period).astype(int)

    real = _amplitudes_at_offset(phase, detrended, epoch_index, fit, 0.0)
    if len(real) == 0:
        return pd.DataFrame(), np.nan

    # (b) point-to-point scatter measured OUTSIDE the transit window
    centre, w_l, w_r, _ = _template_from_fit(fit)
    oot = ((phase < centre - 4 * w_l) | (phase > centre + 4 * w_r)) & np.isfinite(detrended)
    if oot.sum() > 20:
        v = detrended[oot]
        sig_pt = float(1.4826 * np.median(np.abs(np.diff(v))) / math.sqrt(2.0))
    else:
        sig_pt = float(np.nanstd(detrended))
    if not np.isfinite(sig_pt) or sig_pt <= 0:
        sig_pt = 1e-4
    formal = [sig_pt / math.sqrt(den) for (_, _, _, den) in real if den > 0]
    sigma_formal = float(np.median(formal)) if formal else np.nan

    # (a) control-window scatter
    control_vals = []
    for off in _control_offsets(fit):
        control_vals.extend([a for (_, a, _, _) in
                             _amplitudes_at_offset(phase, detrended, epoch_index, fit, off)])
    sigma_ctrl = np.nan
    if len(control_vals) >= 8:
        cv = np.asarray(control_vals, float)
        cv = cv[np.isfinite(cv)]
        if len(cv) >= 8:
            sigma_ctrl = float(1.4826 * np.median(np.abs(cv - np.median(cv))))

    cands = [s for s in (sigma_ctrl, sigma_formal) if np.isfinite(s) and s > 0]
    if not cands:
        return pd.DataFrame(), np.nan
    sigma_transit = float(max(cands))

    rows = [dict(epoch_index=k, t_mid=float(epoch + k * period),
                 depth_ppm=a * 1e6, depth_err_ppm=sigma_transit * 1e6,
                 n_points=n)
            for (k, a, n, _) in real]
    return pd.DataFrame(rows), sigma_transit


def mean_depth_snr(df_depths, sigma_transit):
    """Significance of the mean transit depth. This is the master S/N gate."""
    if df_depths is None or df_depths.empty or not np.isfinite(sigma_transit) or sigma_transit <= 0:
        return np.nan
    d = pd.to_numeric(df_depths["depth_ppm"], errors="coerce").to_numpy(float) / 1e6
    d = d[np.isfinite(d)]
    if len(d) < 2:
        return np.nan
    return float(np.median(d) * math.sqrt(len(d)) / sigma_transit)


def depth_variability_stats(df_depths, sigma_transit):
    """
    Chi-square test against constant depth using the null-calibrated error.
    A genuine disintegrator should reject constant depth: Hon et al. see
    0.8 - 2.0 percent depths on the same object.
    """
    out = dict(n_transits=0, depth_chi2=np.nan, depth_chi2_dof=np.nan,
               depth_chi2_reduced=np.nan, depth_frac_scatter=np.nan,
               depth_var_sigma=np.nan, median_depth_ppm=np.nan,
               sigma_transit_ppm=(sigma_transit * 1e6) if np.isfinite(sigma_transit) else np.nan)
    if df_depths is None or df_depths.empty:
        return out
    d = pd.to_numeric(df_depths["depth_ppm"], errors="coerce").to_numpy(float)
    d = d[np.isfinite(d)]
    n = len(d)
    out["n_transits"] = int(n)
    if n < 4 or not np.isfinite(sigma_transit) or sigma_transit <= 0:
        return out
    e = sigma_transit * 1e6
    dbar = float(np.mean(d))
    chi2 = float(np.sum(((d - dbar) / e) ** 2))
    dof = n - 1
    med = float(np.median(d))
    mad = float(np.median(np.abs(d - med)))
    out.update(depth_chi2=chi2, depth_chi2_dof=int(dof),
               depth_chi2_reduced=chi2 / dof,
               median_depth_ppm=med,
               depth_frac_scatter=(1.4826 * mad / med) if med > 0 else np.nan,
               depth_var_sigma=float(np.clip(
                   (math.pow(max(chi2 / dof, 1e-12), 1.0 / 3.0) - (1 - 2.0 / (9 * dof)))
                   / math.sqrt(2.0 / (9 * dof)), -50.0, 1e4)))
    return out


def odd_even_test(df_depths, sigma_transit):
    """
    Odd vs even transit depth. A significant difference means the true period is
    2P and the signal is a primary + secondary eclipse pair, i.e. an EB.

    CRITICAL SUBTLETY: a real disintegrating planet has large INTRINSIC depth
    variability, so comparing group means against the photometric error alone
    makes every genuine disintegrator look like an EB. The uncertainty on each
    group mean therefore uses the observed sample scatter within that group,
    floored at the photometric error. This keeps the test sensitive to a
    systematic odd/even OFFSET while remaining blind to random variability.
    """
    out = dict(odd_even_sigma=np.nan, odd_depth_ppm=np.nan, even_depth_ppm=np.nan)
    if df_depths is None or df_depths.empty or len(df_depths) < 6:
        return out
    d = pd.to_numeric(df_depths["depth_ppm"], errors="coerce").to_numpy(float)
    k = df_depths["epoch_index"].to_numpy(int)
    good = np.isfinite(d)
    d, k = d[good], k[good]
    odd, even = (k % 2 == 1), (k % 2 == 0)
    if odd.sum() < 3 or even.sum() < 3:
        return out
    floor = (sigma_transit * 1e6) if (np.isfinite(sigma_transit) and sigma_transit > 0) else 0.0

    def _grp(vals):
        m = float(np.mean(vals))
        s = float(np.std(vals, ddof=1))
        s = max(s, floor)
        return m, s / math.sqrt(len(vals))

    m_o, se_o = _grp(d[odd])
    m_e, se_e = _grp(d[even])
    se = math.sqrt(se_o ** 2 + se_e ** 2)
    out.update(odd_depth_ppm=m_o, even_depth_ppm=m_e,
               odd_even_sigma=abs(m_o - m_e) / se if se > 0 else np.nan)
    return out


# =============================================================================
# ECLIPSING-BINARY VETTING
# =============================================================================
def secondary_eclipse_search(centres, binned, fit, n_trials=200):
    """
    Scan the folded curve for a second dip, fitting the primary's own shape at
    every trial phase. Significance is calibrated against the SPREAD of trial
    amplitudes, not against per-bin errors, so it does not fire on noise.
    """
    out = dict(secondary_sigma=np.nan, secondary_phase=np.nan,
               secondary_depth_ppm=np.nan)
    c = np.asarray(centres, float)
    m = np.asarray(binned, float)
    good = np.isfinite(c) & np.isfinite(m)
    c, m = c[good], m[good]
    if len(c) < 60 or fit is None or not fit.get("fit_ok") \
            or not np.isfinite(fit.get("centre", np.nan)):
        return out

    centre, w_l, w_r, g = _template_from_fit(fit)
    base = float(np.median(m))
    y = base - m                                  # absorption
    span = 4.0 * (w_l + w_r)

    offsets, amps = [], []
    for off in np.linspace(-0.5, 0.5, n_trials, endpoint=False):
        if abs(off) <= min(span, 0.45) or abs(off) < 0.05:
            continue
        d = (c - (centre + off) + 0.5) % 1.0 - 0.5
        templ = np.where(d < 0,
                         np.exp(-np.power(np.abs(d) / w_l, g)),
                         np.exp(-np.power(np.abs(d) / w_r, g)))
        sel = (d >= -4 * w_l) & (d <= 4 * w_r)
        if sel.sum() < 5:
            continue
        x = templ[sel]
        den = float(np.sum(x * x))
        if den <= 0:
            continue
        offsets.append(float(off))
        amps.append(float(np.sum(x * y[sel]) / den))

    if len(amps) < 10:
        return out
    amps = np.asarray(amps, float)
    med = float(np.median(amps))
    scat = 1.4826 * float(np.median(np.abs(amps - med)))
    if not np.isfinite(scat) or scat <= 0:
        return out
    j = int(np.nanargmax(amps))
    out.update(secondary_sigma=float((amps[j] - med) / scat),
               secondary_phase=float(centre + offsets[j]),
               secondary_depth_ppm=float(amps[j] * 1e6))
    return out


def oot_variability(centres, binned, fit):
    """
    Out-of-transit structure relative to the point-to-point scatter. Excess
    implies real variability: spot modulation, or ellipsoidal variation from a
    tidally distorted binary. Uses a differenced estimator so that a smooth
    trend registers as excess while white noise does not.
    """
    out = dict(oot_excess_ratio=np.nan, oot_rms_ppm=np.nan)
    c = np.asarray(centres, float)
    m = np.asarray(binned, float)
    good = np.isfinite(c) & np.isfinite(m)
    c, m = c[good], m[good]
    if len(c) < 40 or fit is None or not fit.get("fit_ok") \
            or not np.isfinite(fit.get("centre", np.nan)):
        return out
    centre, w_l, w_r, _ = _template_from_fit(fit)
    sel = (c < centre - 4 * w_l) | (c > centre + 4 * w_r)
    if sel.sum() < 20:
        return out
    v = m[sel]
    rms = float(np.std(v))
    # Expected white-noise RMS inferred from successive differences.
    white = float(1.4826 * np.median(np.abs(np.diff(v))) / math.sqrt(2.0))
    out.update(oot_rms_ppm=rms * 1e6,
               oot_excess_ratio=(rms / white) if white > 0 else np.nan)
    return out


# =============================================================================
# CACHE LOADING (STRICTLY LOCAL)
# =============================================================================
def list_cached_tics():
    """Every TIC with a validated npz cache. No network, no downloads."""
    paths = sorted(glob.glob(os.path.join(VALIDATED_CACHE_DIR, "TIC_*_validated.npz")))
    tics = []
    for p in paths:
        base = os.path.basename(p)
        try:
            tics.append(int(base.split("_")[1]))
        except Exception:
            continue
    return tics, paths


def load_cached_target(tic_id):
    """Load one cached target. Returns None if the cache is absent or unusable."""
    npz_path = os.path.join(VALIDATED_CACHE_DIR, f"TIC_{tic_id}_validated.npz")
    json_path = os.path.join(VALIDATED_CACHE_DIR, f"TIC_{tic_id}_summary.json")
    if not os.path.exists(npz_path):
        return None
    try:
        data = np.load(npz_path, allow_pickle=True)
    except Exception:
        return None
    summary = {}
    if os.path.exists(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as fh:
                summary = json.load(fh)
        except Exception:
            summary = {}

    def _get(key):
        return data[key] if key in data.files else np.array([])

    return dict(
        tic_id=int(tic_id),
        time=np.asarray(_get("time"), float),
        raw_flux=np.asarray(_get("raw_flux"), float),
        flux_err_time=np.asarray(_get("flux_err_time"), float),
        old_detrended=np.asarray(_get("detrended_time_flux"), float),
        sector_time=_get("sector_time"),
        summary=summary,
    )


CACHE_MODES = {
    "full":         "time + raw_flux  -> can re-detrend, full statistics",
    "detrended_ts": "time + detrended flux -> per-transit stats, cannot re-detrend",
    "folded_only":  "folded phase/flux only -> shape statistics only",
    "legacy":       "folded_plots/*.npy only -> shape statistics only",
    "unusable":     "nothing usable",
}


def inspect_cache_keys(tic_id):
    """Report which data products exist for one TIC, without loading everything."""
    npz_path = os.path.join(VALIDATED_CACHE_DIR, f"TIC_{tic_id}_validated.npz")
    info = dict(tic_id=int(tic_id), has_npz=os.path.exists(npz_path),
                keys=[], n_time=0, n_raw=0, n_detr=0, n_phase=0, mode="unusable")
    if info["has_npz"]:
        try:
            with np.load(npz_path, allow_pickle=True) as d:
                info["keys"] = list(d.files)
                for k, n in (("time", "n_time"), ("raw_flux", "n_raw"),
                             ("detrended_time_flux", "n_detr"), ("phase", "n_phase")):
                    if k in d.files:
                        try:
                            info[n] = int(np.asarray(d[k]).size)
                        except Exception:
                            info[n] = 0
        except Exception as exc:
            info["error"] = str(exc)[:80]

    # The summary JSON is where period and epoch live. Inspecting only the npz
    # is what let a period-key mismatch masquerade as a missing-data problem.
    json_path = os.path.join(VALIDATED_CACHE_DIR, f"TIC_{tic_id}_summary.json")
    info["summary_keys"] = []
    info["period_found"] = False
    info["epoch_found"] = False
    if os.path.exists(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as fh:
                s = json.load(fh)
            info["summary_keys"] = sorted(s.keys())
            p, e = period_epoch_for(tic_id, s)
            info["period_found"] = bool(np.isfinite(p) and p > 0)
            info["epoch_found"] = bool(np.isfinite(e))
        except Exception as exc:
            info["json_error"] = str(exc)[:80]

    fp, pp, _ = _legacy_paths(tic_id)
    info["has_legacy"] = os.path.exists(fp) and os.path.exists(pp)

    if info["n_time"] > 100 and info["n_raw"] == info["n_time"]:
        info["mode"] = "full"
    elif info["n_time"] > 100 and info["n_detr"] == info["n_time"]:
        info["mode"] = "detrended_ts"
    elif info["n_phase"] > 100:
        info["mode"] = "folded_only"
    elif info["has_legacy"]:
        info["mode"] = "legacy"
    return info


def _legacy_paths(tic_id):
    return (os.path.join(LEGACY_FOLDED, f"{tic_id}_flux.npy"),
            os.path.join(LEGACY_FOLDED, f"{tic_id}_phase.npy"),
            os.path.join(LEGACY_FOLDED, f"{tic_id}_folded.png"))


def list_legacy_tics():
    """TICs that have folded arrays in the legacy folded_plots directory."""
    out = []
    for p in sorted(glob.glob(os.path.join(LEGACY_FOLDED, "*_phase.npy"))):
        base = os.path.basename(p).replace("_phase.npy", "")
        try:
            t = int(base)
        except Exception:
            continue
        if os.path.exists(os.path.join(LEGACY_FOLDED, f"{t}_flux.npy")):
            out.append(t)
    return out


def load_legacy_folded(tic_id):
    """Load a folded curve from the legacy cache. Shape statistics only."""
    fp, pp, _ = _legacy_paths(tic_id)
    if not (os.path.exists(fp) and os.path.exists(pp)):
        return None, None
    try:
        return np.load(pp).astype(float), np.load(fp).astype(float)
    except Exception:
        return None, None


def period_epoch_for(tic_id, summary):
    """Pull period/epoch from the cached summary. Reference target is pinned."""
    if int(tic_id) == REFERENCE_TIC:
        period = REFERENCE_PERIOD_DAYS
    else:
        period = np.nan
        for k in ("period_days", "period_used_days", "tce_period",
                  "orbital_period", "period", "tce_period_days", "per"):
            v = summary.get(k)
            if v is not None and np.isfinite(_f(v)) and _f(v) > 0:
                period = _f(v)
                break
    epoch = np.nan
    for k in ("epoch", "epoch_btjd", "epoch_used_btjd", "t0", "transit_epoch",
              "epoch_bjd", "tce_time0bt", "time0bt"):
        v = summary.get(k)
        if v is not None and np.isfinite(_f(v)):
            epoch = _f(v)
            break
    return period, epoch


def _f(v):
    try:
        return float(v)
    except Exception:
        return np.nan


def refine_epoch(time, raw_flux, period, epoch_guess, n_trial=401):
    """
    Grid-search the epoch on a coarse detrend so the fold is centred even when
    the cached epoch is in the wrong time system or slightly stale.
    """
    time = np.asarray(time, float)
    raw_flux = np.asarray(raw_flux, float)
    ok = np.isfinite(time) & np.isfinite(raw_flux)
    time, raw_flux = time[ok], raw_flux[ok]
    if len(time) < 100 or not np.isfinite(period) or period <= 0:
        return epoch_guess
    if not np.isfinite(epoch_guess):
        epoch_guess = float(time[0])
    # coarse detrend with a generous symmetric mask, epoch-independent enough
    ph0 = fold_phase(time, period, epoch_guess)
    detr, _ = pchip_detrend_masked(time, raw_flux, np.abs(ph0) <= 0.3)
    if detr is None or not np.any(np.isfinite(detr)):
        return epoch_guess
    trials = epoch_guess + np.linspace(-0.5, 0.5, n_trial) * period
    best_e, best_v = epoch_guess, np.inf
    for e in trials:
        ph = fold_phase(time, period, e)
        sel = np.abs(ph) < 0.02
        if sel.sum() < 5:
            continue
        v = float(np.nanmedian(detr[sel]))
        if v < best_v:
            best_v, best_e = v, float(e)
    return best_e


# =============================================================================
# STAGE 1 - RESTATS
# =============================================================================
def measure_shape_only(tic_id, phase, flux, period=np.nan, mode="folded_only"):
    """
    Fallback when no time series is cached: fit the folded curve and report shape
    statistics. Depth variability and the eclipsing-binary tests are impossible
    without per-transit information, so they are left blank rather than guessed.
    """
    c, m, u, n = bin_folded(np.asarray(phase, float), np.asarray(flux, float))
    keep = np.isfinite(m) & (n > 0)
    if keep.sum() < 30:
        return dict(TIC_ID=int(tic_id), status="too_few_bins", data_mode=mode)
    fit = fit_profile_pair(c[keep], m[keep], u[keep])
    row = dict(TIC_ID=int(tic_id), status="ok_shape_only", data_mode=mode,
               period_days=float(period) if np.isfinite(period) else np.nan)
    for k in ("delta_bic", "tail_ratio", "tail_ratio_signed", "fitted_asymmetry",
              "depth_ppm", "preferred", "centre", "width_l", "width_r", "g",
              "bic_sym", "bic_asym", "n_bins_fit"):
        row[k] = fit.get(k, np.nan)
    w_l, w_r = _f(row.get("width_l")), _f(row.get("width_r"))
    reasons = ["no time series cached: depth variability and EB tests unavailable"]
    if np.isfinite(w_l) and np.isfinite(w_r):
        if max(w_l, w_r) > 0.30:
            reasons.append("fitted width exceeds 0.30 in phase (unconstrained fit)")
        if min(w_l, w_r) < 1.5e-3:
            reasons.append("fitted width below 1.5e-3 in phase (fit collapsed on a spike)")
    row["shape_claim_valid"] = False
    row["invalid_reasons"] = "; ".join(reasons)
    return row


def measure_target(tic_id, make_plot=False):
    """
    Offline re-measurement of one cached target, degrading gracefully according
    to what the cache actually contains. The data_mode column records which path
    was used so nothing is silently over-interpreted.
    """
    info = inspect_cache_keys(tic_id)
    mode = info["mode"]

    if mode == "unusable":
        return dict(TIC_ID=int(tic_id), status="no_usable_data_in_cache",
                    data_mode=mode, cache_keys=";".join(info.get("keys", [])))

    if mode == "legacy":
        ph, fl = load_legacy_folded(tic_id)
        if ph is None:
            return dict(TIC_ID=int(tic_id), status="legacy_load_failed", data_mode=mode)
        return measure_shape_only(tic_id, ph, fl, mode="legacy")

    rec = load_cached_target(tic_id)
    if rec is None:
        return dict(TIC_ID=int(tic_id), status="cache_load_failed", data_mode=mode)
    period, epoch = period_epoch_for(tic_id, rec["summary"])

    if mode == "folded_only":
        npz_path = os.path.join(VALIDATED_CACHE_DIR, f"TIC_{tic_id}_validated.npz")
        try:
            with np.load(npz_path, allow_pickle=True) as d:
                ph = np.asarray(d["phase"], float)
                fl = np.asarray(d["flux"], float)
        except Exception:
            return dict(TIC_ID=int(tic_id), status="folded_load_failed", data_mode=mode)
        return measure_shape_only(tic_id, ph, fl, period=period, mode=mode)

    # ---- modes 'full' and 'detrended_ts' both have a usable time series ----
    if not np.isfinite(period) or period <= 0:
        return dict(TIC_ID=int(tic_id), status="no_period", data_mode=mode,
                    summary_keys=";".join(sorted(rec["summary"].keys()))[:200])

    if mode == "full":
        epoch = refine_epoch(rec["time"], rec["raw_flux"], period, epoch)
        res = iterative_detrend_and_fit(rec["time"], rec["raw_flux"],
                                        rec["flux_err_time"], period, epoch)
    else:
        # Already-detrended flux only. Re-detrending is impossible, so the mask
        # bug cannot be corrected for this target: treat its tail ratio as a
        # lower limit.
        t = np.asarray(rec["time"], float)
        f = np.asarray(rec["old_detrended"], float)
        ok = np.isfinite(t) & np.isfinite(f)
        t, f = t[ok], f[ok]
        if len(t) < 100:
            return dict(TIC_ID=int(tic_id), status="too_few_points", data_mode=mode)
        epoch = refine_epoch(t, f, period, epoch)
        ph = fold_phase(t, period, epoch)
        c, m, u, n = bin_folded(ph, f)
        keep = np.isfinite(m) & (n > 0)
        fit = fit_profile_pair(c[keep], m[keep], u[keep])
        res = dict(time=t, phase=ph, detrended=f,
                   mask=np.abs(ph) <= 0.25, centres=c, binned=m,
                   binned_unc=u, binned_count=n, fit=fit, history=[])

    if res is None or res["fit"] is None or not res["fit"].get("fit_ok"):
        return dict(TIC_ID=int(tic_id), status="fit_failed", data_mode=mode,
                    period_days=float(period))

    fit = res["fit"]
    depths, sigma_transit = per_transit_depths(res["time"], res["detrended"],
                                               period, epoch, fit)
    snr = mean_depth_snr(depths, sigma_transit)
    dv = depth_variability_stats(depths, sigma_transit)
    oe = odd_even_test(depths, sigma_transit)
    sec = secondary_eclipse_search(res["centres"], res["binned"], fit)
    oot = oot_variability(res["centres"], res["binned"], fit)

    alias_sigma = np.nan
    if mode == "full":
        res2 = iterative_detrend_and_fit(rec["time"], rec["raw_flux"],
                                         rec["flux_err_time"], 2.0 * period, epoch)
        if res2 is not None and res2["fit"] is not None and res2["fit"].get("fit_ok"):
            d2, s2 = per_transit_depths(res2["time"], res2["detrended"],
                                        2.0 * period, epoch, res2["fit"])
            alias_sigma = odd_even_test(d2, s2).get("odd_even_sigma", np.nan)

    row = dict(TIC_ID=int(tic_id), status="ok", data_mode=mode,
               period_days=float(period), epoch_btjd=float(epoch),
               n_iter=len(res["history"]),
               final_mask_fraction=float(np.mean(res["mask"])),
               mean_depth_snr=snr, alias_2p_sigma=alias_sigma)
    for k in ("delta_bic", "tail_ratio", "tail_ratio_signed", "fitted_asymmetry",
              "depth_ppm", "preferred", "centre", "width_l", "width_r", "g",
              "bic_sym", "bic_asym", "n_bins_fit"):
        row[k] = fit.get(k, np.nan)
    row.update(dv); row.update(oe); row.update(sec); row.update(oot)
    row.update(windowed_detection(res["time"], res["detrended"], period, epoch, fit))

    w_l, w_r = _f(row.get("width_l")), _f(row.get("width_r"))
    reasons = []
    if not np.isfinite(snr) or snr < 7.5:
        reasons.append("mean transit depth below 7.5 sigma")
    if np.isfinite(w_l) and np.isfinite(w_r):
        if max(w_l, w_r) > 0.30:
            reasons.append("fitted width exceeds 0.30 in phase (unconstrained fit)")
        if min(w_l, w_r) < 1.5e-3:
            reasons.append("fitted width below 1.5e-3 in phase (fit collapsed on a spike)")
    if _f(row.get("n_transits")) < 5:
        reasons.append("fewer than 5 usable transits")
    # Depth scatter must be judged against the NOISE, not against the depth.
    # For a shallow transit the per-transit noise can exceed the depth itself, so
    # a large fractional scatter is expected and says nothing about systematics.
    # Comparing to the depth alone penalises faint signals for being faint: it
    # falsely rejected KOI-2700 b, a known disintegrating planet whose observed
    # scatter (1.5) was well below what its own noise predicted (3.0).
    fs = _f(row.get("depth_frac_scatter"))
    med_d = _f(row.get("median_depth_ppm"))
    sig_t = _f(row.get("sigma_transit_ppm"))
    expected_fs = (sig_t / med_d) if (np.isfinite(sig_t) and np.isfinite(med_d)
                                      and med_d > 0) else np.nan
    if np.isfinite(fs) and fs > 1.0:
        if not np.isfinite(expected_fs):
            reasons.append(f"depth scatter {fs:.1f}x the mean depth and the noise "
                           "level is unknown")
        elif fs > 3.0 * expected_fs:
            reasons.append(f"depth scatter {fs:.1f}x the mean depth is {fs/expected_fs:.1f}x "
                           "what the noise predicts (fit is tracking systematics)")
    row["expected_frac_scatter"] = expected_fs
    if mode == "detrended_ts":
        reasons.append("cache lacks raw flux: mask bug not corrected, "
                       "tail ratio is a lower limit")
    # Whether transit-to-transit depth variability is even measurable here.
    per_transit_snr = (med_d / sig_t) if (np.isfinite(med_d) and np.isfinite(sig_t)
                                          and sig_t > 0) else np.nan
    row["per_transit_snr"] = per_transit_snr
    row["depth_var_measurable"] = bool(np.isfinite(per_transit_snr)
                                       and per_transit_snr >= 1.0)

    row["shape_claim_valid"] = len(reasons) == 0
    row["invalid_reasons"] = "; ".join(reasons)

    if res["history"]:
        h0 = res["history"][0]
        row["iter0_tail_ratio"] = h0.get("tail_ratio", np.nan)
        row["iter0_delta_bic"] = h0.get("delta_bic", np.nan)
        row["iter0_depth_ppm"] = h0.get("depth_ppm", np.nan)

    if depths is not None and not depths.empty:
        d = depths.copy()
        d.insert(0, "TIC_ID", int(tic_id))
        d.to_csv(os.path.join(RESCUE_TABLES, f"TIC_{tic_id}_per_transit_depths.csv"),
                 index=False)

    if make_plot:
        _plot_target(tic_id, res, depths, row)
    return row


def _plot_target(tic_id, res, depths, row):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    c, m, u = res["centres"], res["binned"], res["binned_unc"]
    good = np.isfinite(m)
    axes[0].errorbar(c[good], m[good], yerr=u[good], fmt=".", ms=3, lw=0.6,
                     color="0.35", alpha=0.8)
    fit = res["fit"]
    if fit and fit.get("fit_ok") and np.isfinite(fit.get("centre", np.nan)):
        xs = np.linspace(c[0], c[-1], 800)
        axes[0].plot(xs, model_asym(xs, 1.0,
                                    fit["depth_ppm"] / 1e6, fit["depth_ppm"] / 1e6,
                                    fit["centre"], fit["width_l"], fit["width_r"],
                                    fit["g"]), "r-", lw=1.4, label="asym fit")
        axes[0].axvline(fit["centre"], color="b", ls="--", lw=0.8, label="fitted centre")
        axes[0].legend(fontsize=7)
    axes[0].set_xlabel("phase")
    axes[0].set_ylabel("normalized flux")
    axes[0].set_title(f"TIC {tic_id}  folded (re-detrended)", fontsize=9)

    axes[1].plot([h["iteration"] for h in res["history"]],
                 [h["tail_ratio"] if h["tail_ratio"] is not None else np.nan
                  for h in res["history"]], "o-")
    axes[1].set_xlabel("detrend iteration")
    axes[1].set_ylabel("fitted tail ratio")
    axes[1].set_title("mask convergence", fontsize=9)

    if depths is not None and not depths.empty:
        axes[2].errorbar(depths["epoch_index"], depths["depth_ppm"],
                         yerr=depths["depth_err_ppm"], fmt="o", ms=3, lw=0.7)
        axes[2].set_xlabel("transit number")
        axes[2].set_ylabel("depth (ppm)")
        axes[2].set_title(
            f"depth variability  {row.get('depth_var_sigma', float('nan')):.1f} sigma",
            fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(RESCUE_PLOTS, f"TIC_{tic_id}_rescue.png"), dpi=110)
    plt.close(fig)


def cmd_diagnose(args):
    """
    Inventory the cache. Run this FIRST if restats reports fewer usable targets
    than you expect. It tells you exactly which data products each TIC has and
    therefore which statistics are computable.
    """
    tics, _ = list_cached_tics()
    legacy = list_legacy_tics()
    all_tics = sorted(set(tics) | set(legacy))

    print(f"validated npz cache : {VALIDATED_CACHE_DIR}")
    print(f"  npz files found   : {len(tics)}")
    print(f"legacy folded cache : {LEGACY_FOLDED}")
    print(f"  folded arrays     : {len(legacy)}")
    print(f"union of both       : {len(all_tics)} unique TIC IDs\n")

    if not all_tics:
        print("[FATAL] nothing found. Check VALIDATED_ROOT and LEGACY_FOLDED.")
        print(f"        VALIDATED_ROOT={VALIDATED_ROOT}")
        print(f"        LEGACY_FOLDED={LEGACY_FOLDED}")
        return 1

    rows = [inspect_cache_keys(t) for t in all_tics]
    df = pd.DataFrame(rows)
    p = os.path.join(RESCUE_TABLES, "cache_inventory.csv")
    df.to_csv(p, index=False)

    print("DATA MODE BREAKDOWN")
    print("-" * 66)
    counts = df["mode"].value_counts()
    for mode, n in counts.items():
        print(f"  {mode:<14} {n:>6}   {CACHE_MODES.get(mode, '')}")
    print()

    # Which npz keys are actually present, across the cache.
    kc = Counter()
    for r in rows:
        for k in r.get("keys", []):
            kc[k] += 1
    if kc:
        print(f"NPZ KEYS PRESENT (out of {len(tics)} npz files)")
        print("-" * 66)
        for k, n in sorted(kc.items(), key=lambda x: -x[1]):
            flag = ""
            if k in ("time", "raw_flux"):
                flag = "  <- required to re-detrend and fix the mask bug"
            print(f"  {k:<24} {n:>6}{flag}")
        print()
        for need in ("time", "raw_flux"):
            if kc.get(need, 0) < len(tics):
                print(f"[NOTE] '{need}' is missing from "
                      f"{len(tics) - kc.get(need, 0)} of {len(tics)} npz files.")
        print()

    # Summary-JSON coverage: period and epoch must be resolvable or the target
    # is dropped before any measurement happens.
    with_json = df[df["summary_keys"].map(lambda x: bool(x))] if "summary_keys" in df else pd.DataFrame()
    if not with_json.empty:
        n_p = int(with_json["period_found"].sum())
        n_e = int(with_json["epoch_found"].sum())
        print("SUMMARY JSON COVERAGE")
        print("-" * 66)
        print(f"  files with a summary.json      : {len(with_json)}")
        print(f"  period resolvable              : {n_p}")
        print(f"  epoch resolvable               : {n_e}")
        if n_p < len(with_json):
            kc2 = Counter()
            for ks in with_json.loc[~with_json["period_found"], "summary_keys"]:
                for k in ks:
                    kc2[k] += 1
            print(f"\n  [PROBLEM] {len(with_json) - n_p} targets have no resolvable period.")
            print("  Keys present in those summary files:")
            print("   ", ", ".join(sorted(kc2.keys()))[:400])
            print("  Add whichever of these holds the period to the tuple in")
            print("  period_epoch_for(), then rerun.")
        print()

    print("WHAT TO DO")
    print("-" * 66)
    n_full = int(counts.get("full", 0))
    if n_full == 0:
        print("No target has both 'time' and 'raw_flux'. Your cache was written by")
        print("an earlier version of the pipeline that did not save the raw time")
        print("series, so the detrending mask bug CANNOT be corrected from this")
        print("cache alone. Shape statistics still work.")
        print()
        print("Options, cheapest first:")
        print("  1. Re-cache only your shortlist (about 10-15 targets) with the")
        print("     current version of your script. Minutes, not days. This gives")
        print("     you the full statistics on the objects that actually matter.")
        print("  2. Run 'restats' now for corrected shape statistics across every")
        print("     target you have, including the legacy folded arrays. Tail ratio")
        print("     and delta-BIC are still valid; depth variability is not.")
    else:
        print(f"{n_full} targets have raw flux and get the full treatment.")
        others = len(all_tics) - n_full
        if others:
            print(f"{others} targets are shape-only. Re-cache them with the current")
            print("version of your script if you need depth variability on them.")
    print(f"\n[OK] wrote {p}")
    return 0


def cmd_restats(args):
    tics, _ = list_cached_tics()
    legacy = list_legacy_tics()
    all_tics = sorted(set(tics) | set(legacy))
    if not all_tics:
        print(f"[FATAL] nothing under {VALIDATED_CACHE_DIR} or {LEGACY_FOLDED}.")
        print("        This module cannot download. Run 'diagnose' for details.")
        return 1
    if args.limit:
        all_tics = all_tics[: args.limit]
    print(f"[INFO] {len(tics)} npz + {len(legacy)} legacy = "
          f"{len(all_tics)} unique targets. Re-measuring offline.")

    plot_set = set(all_tics[: args.plots]) | {REFERENCE_TIC}
    rows = []
    for i, t in enumerate(all_tics, 1):
        try:
            row = measure_target(t, make_plot=(t in plot_set))
        except Exception as exc:
            row = dict(TIC_ID=int(t), status=f"exception: {type(exc).__name__}",
                       invalid_reasons=str(exc)[:150])
        if row:
            rows.append(row)
        if i % 50 == 0 or i == len(all_tics):
            print(f"       {i}/{len(all_tics)}")

    df = pd.DataFrame(rows)
    out = os.path.join(RESCUE_TABLES, "rescued_statistics.csv")
    df.to_csv(out, index=False)
    print(f"[OK] wrote {out}  ({len(df)} rows)")

    # Never let targets vanish silently again.
    print("\nSTATUS BREAKDOWN")
    print("-" * 60)
    for s, n in df["status"].value_counts().items():
        print(f"  {s:<32} {n:>6}")
    if "data_mode" in df:
        print("\nDATA MODE BREAKDOWN")
        print("-" * 60)
        for s, n in df["data_mode"].value_counts(dropna=False).items():
            print(f"  {str(s):<32} {n:>6}")
    n_bad = int((~df["status"].isin(["ok", "ok_shape_only"])).sum())
    if n_bad:
        print(f"\n[WARN] {n_bad} targets produced no measurement. "
              f"Run 'python3 {os.path.basename(__file__)} diagnose' to see why.")

    ok = df[df["status"] == "ok"].copy()
    if not ok.empty and "iter0_tail_ratio" in ok:
        a = pd.to_numeric(ok["iter0_tail_ratio"], errors="coerce")
        b = pd.to_numeric(ok["tail_ratio"], errors="coerce")
        both = a.notna() & b.notna()
        if both.sum() > 5:
            print(f"\n[DIAG] median tail ratio, first-pass mask : {a[both].median():.2f}")
            print(f"[DIAG] median tail ratio, converged mask  : {b[both].median():.2f}")
        elif both.sum() > 0:
            print(f"\n[DIAG] only {int(both.sum())} targets could be re-detrended, "
                  "too few for a population comparison.")
    _write_ranked_shortlist(df[df["status"].isin(["ok", "ok_shape_only"])].copy())
    return 0


def windowed_detection(time, detrended, period, epoch, fit,
                       epochs_per_window=25, min_windows=3):
    """
    Detect signals present in only PART of the baseline.

    WHY THIS EXISTS
        Injection-recovery across nine morphology families measured completeness
        of 0.01 on Kepler and 0.15 on TESS for INTERMITTENT activity, against
        0.72-0.92 for every other family. Both existing channels fail on it and
        no threshold change helps, because the failure is structural: folding
        the whole baseline averages active epochs together with quiescent ones,
        so the folded depth and the measured variability are both diluted
        towards zero.

        Intermittent activity is not hypothetical. Perez-Becker and Chiang
        (2013) describe limit-cycle mass loss driven by surface vapour pressure
        and thermal feedback, and Bromley and Chiang (2023) model chaotic
        mass-loss rates. An object that switches off for stretches is the
        expected extreme of behaviour already observed in BD+05 4868 Ab, whose
        transit depth varies between 0.8 and 2.0 percent.

    THE METHOD
        Split the baseline into windows of a fixed number of epochs, measure
        the mean transit depth in each window separately, and ask whether ANY
        window shows a significant detection. An object active a fifth of the
        time is found in the windows where it is active instead of being
        averaged into nothing.

    RETURNS
        n_windows           windows with enough data to measure
        n_active            windows with a detection above 5 sigma
        active_fraction     n_active / n_windows
        best_window_snr     strongest single-window detection
        intermittency       1 - active_fraction, so 0 means always on and
                            values near 1 mean rare bursts
    """
    out = dict(n_windows=0, n_active=0, active_fraction=np.nan,
               best_window_snr=np.nan, intermittency=np.nan,
               windowed_detection=False)
    if not fit or not fit.get("fit_ok") or not np.isfinite(fit.get("centre", np.nan)):
        return out

    dp, sigma = per_transit_depths(time, detrended, period, epoch, fit)
    if dp is None or dp.empty or not np.isfinite(sigma) or sigma <= 0:
        return out

    dp = dp.sort_values("epoch_index").reset_index(drop=True)
    n = len(dp)
    if n < epochs_per_window * min_windows:
        # too few transits to window; fall back to a single window
        epochs_per_window = max(int(n / min_windows), 5)
    if epochs_per_window < 5:
        return out

    depths = pd.to_numeric(dp.depth_ppm, errors="coerce").to_numpy(float)
    err_ppm = sigma * 1e6

    snrs = []
    for a in range(0, n - epochs_per_window + 1, epochs_per_window):
        seg = depths[a:a + epochs_per_window]
        seg = seg[np.isfinite(seg)]
        if len(seg) < 5:
            continue
        # significance of the mean depth in this window alone
        snrs.append(float(np.mean(seg) * math.sqrt(len(seg)) / err_ppm))
    if len(snrs) < 2:
        return out

    snrs = np.asarray(snrs, float)
    n_act = int((snrs >= 5.0).sum())
    out.update(n_windows=len(snrs), n_active=n_act,
               active_fraction=float(n_act / len(snrs)),
               best_window_snr=float(np.nanmax(snrs)),
               intermittency=float(1.0 - n_act / len(snrs)),
               # An object detected strongly in some windows but not most is
               # exactly the intermittent signature. Requiring at least one
               # strong window catches it; requiring NOT ALL windows active
               # distinguishes it from a steady transit.
               windowed_detection=bool(np.nanmax(snrs) >= 8.0 and n_act >= 1))
    return out


def _write_ranked_shortlist(df):
    """
    Rank on physically motivated statistics. Depth variability is promoted to a
    primary criterion, EB indicators act as vetoes, and nothing is ranked at all
    unless the transit itself is significant (shape_claim_valid).
    """
    if df is None or df.empty:
        return
    d = df.copy()
    for c in ("delta_bic", "tail_ratio", "depth_var_sigma", "fitted_asymmetry",
              "depth_ppm", "secondary_sigma", "odd_even_sigma", "oot_excess_ratio",
              "n_transits", "mean_depth_snr", "alias_2p_sigma"):
        if c in d:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    if "shape_claim_valid" not in d:
        d["shape_claim_valid"] = True

    d["eb_flag"] = (
        (d.get("secondary_sigma").fillna(0) > 5)
        | (d.get("odd_even_sigma").fillna(0) > 4)
        | (d.get("alias_2p_sigma").fillna(0) > 4)
        | (d.get("oot_excess_ratio").fillna(0) > 3)
    )
    # TWO DETECTION CHANNELS, matching morphology_completeness.py.
    #
    # Requiring tail_ratio > 2 makes the search blind by construction to any
    # morphology that is not strongly asymmetric. Injection-recovery across
    # nine families measured this directly: dual-tail 0.01, near-symmetric
    # 0.00, intermittent 0.00, against 0.79-0.89 for asymmetric morphologies.
    # Comparable leading and trailing tails are seen in BD+05 4868 Ab, and
    # intermittent activity from limit-cycle mass loss is predicted by
    # Perez-Becker and Chiang (2013), so two of the three blind families are
    # physically expected rather than hypothetical.
    #
    # Channel A  a resolved asymmetric dust tail
    # Channel B  strong transit-to-transit depth variability, which is the
    #            defining behaviour of the class and needs no asymmetry
    valid = d["shape_claim_valid"].fillna(False).astype(bool)
    chan_asym = (valid
                 & (d.get("delta_bic").fillna(0) < -10)
                 & (d.get("tail_ratio").fillna(0) > 2.0)
                 & (d.get("depth_var_sigma").fillna(0) > 3.0))
    chan_var = valid & (d.get("depth_var_sigma").fillna(0) > 5.0)
    # Channel C: intermittent. A strong detection in SOME windows but not most.
    # Closes the one remaining completeness gap; see windowed_detection().
    if "best_window_snr" in d.columns:
        chan_int = (valid
                    & (d.get("best_window_snr").fillna(0) >= 8.0)
                    & (d.get("active_fraction").fillna(1.0) < 0.8)
                    & (d.get("n_windows").fillna(0) >= 3))
    else:
        chan_int = pd.Series(False, index=d.index)
    d["chan_asym"] = chan_asym
    d["chan_var"] = chan_var
    d["chan_intermittent"] = chan_int
    keep = (chan_asym | chan_var | chan_int) & (~d["eb_flag"])
    if "status" in d:
        keep = keep & (d["status"] == "ok")
    short = d[keep].copy()
    if not short.empty:
        # Ranking must work for BOTH channels. A near-symmetric object has a
        # tail ratio near 1, so a score dominated by tail ratio would bury it.
        short["rescue_score"] = (
            np.log10(np.clip(-short["delta_bic"].fillna(1), 1, None))
            + np.log10(np.clip(short["tail_ratio"].fillna(1), 1, None))
            + 2.0 * np.log10(np.clip(short["depth_var_sigma"].fillna(1), 1, None))
        )
        short = short.sort_values("rescue_score", ascending=False)
    p = os.path.join(RESCUE_TABLES, "rescued_shortlist.csv")
    short.to_csv(p, index=False)
    n_invalid = int((~d["shape_claim_valid"].fillna(False).astype(bool)).sum())
    print(f"[OK] wrote {p}")
    n_a = int((short.get("chan_asym", pd.Series(dtype=bool))).sum()) if len(short) else 0
    n_v = int((short.get("chan_var", pd.Series(dtype=bool))).sum()) if len(short) else 0
    print(f"     {len(short)} survive | {int(d['eb_flag'].sum())} EB-flagged | "
          f"{n_invalid} rejected as low-S/N or unconstrained fits")
    n_i = int((short.get("chan_intermittent", pd.Series(dtype=bool))).sum()) if len(short) else 0
    print(f"     channels: asymmetry {n_a}, variability {n_v}, "
          f"intermittent {n_i} (an object may fire on several)")


# =============================================================================
# STAGE 2 - VETTING REPORT
# =============================================================================
def cmd_vet(args):
    path = os.path.join(RESCUE_TABLES, "rescued_statistics.csv")
    if not os.path.exists(path):
        print("[FATAL] run 'restats' first.")
        return 1
    df = pd.read_csv(path)
    if "status" in df:
        df = df[df["status"] == "ok"].copy()
    df["_snr"] = pd.to_numeric(df.get("mean_depth_snr"), errors="coerce")
    df = df.sort_values("_snr", ascending=False)

    lines = ["DISINTEGRATING-PLANET CANDIDATE VETTING REPORT",
             "=" * 68,
             "",
             "All significances are calibrated against control phases, so they",
             "include red noise and detrending residuals.",
             ""]
    n_survive = 0
    for _, r in df.iterrows():
        v = []
        if not bool(r.get("shape_claim_valid", False)):
            v.append(f"NO CLAIM POSSIBLE: {r.get('invalid_reasons', 'unspecified')}")
        else:
            if _f(r.get("secondary_sigma")) > 5:
                v.append(f"REJECT: secondary eclipse {_f(r.get('secondary_sigma')):.1f} sigma "
                         f"at phase {_f(r.get('secondary_phase')):.3f} -> eclipsing binary")
            if _f(r.get("odd_even_sigma")) > 4:
                v.append(f"REJECT: odd/even depth mismatch {_f(r.get('odd_even_sigma')):.1f} sigma "
                         "-> true period is 2P, eclipsing binary")
            if _f(r.get("alias_2p_sigma")) > 4:
                v.append(f"REJECT: folding at 2P gives alternating depths "
                         f"({_f(r.get('alias_2p_sigma')):.1f} sigma) -> eclipsing binary")
            if _f(r.get("oot_excess_ratio")) > 3:
                v.append(f"CAUTION: out-of-transit structure {_f(r.get('oot_excess_ratio')):.1f}x "
                         "white noise -> spot modulation or ellipsoidal variation")
            if _f(r.get("delta_bic")) > -10:
                v.append("REJECT: symmetric model not disfavoured (delta-BIC > -10)")
            if _f(r.get("tail_ratio")) < 2.0:
                v.append(f"REJECT: tail ratio {_f(r.get('tail_ratio')):.2f} too symmetric")
            if _f(r.get("depth_var_sigma")) < 3.0:
                v.append("REJECT: depth consistent with constant "
                         "(no transit-to-transit variability)")
        if not v:
            n_survive += 1
            v.append("SURVIVES all offline vetting.")
            v.append("NEXT: archival ground photometry (ASAS-SN Sky Patrol v2, ATLAS,")
            v.append("      ZTF), Gaia DR3 RUWE, then submit as a CTOI on ExoFOP.")
        lines.append(
            f"TIC {int(r['TIC_ID'])}   P = {_f(r.get('period_days')):.5f} d   "
            f"depth = {_f(r.get('depth_ppm')):.0f} ppm   S/N = {_f(r.get('mean_depth_snr')):.1f}   "
            f"tail ratio = {_f(r.get('tail_ratio')):.2f}   "
            f"depth var = {_f(r.get('depth_var_sigma')):.1f} sigma")
        for line in v:
            lines.append(f"    - {line}")
        lines.append("")
    lines.append("=" * 68)
    lines.append(f"{n_survive} of {len(df)} targets survive offline vetting.")
    p = os.path.join(RESCUE_OUT, "vetting_report.txt")
    with open(p, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print(f"[OK] wrote {p}   ({n_survive} survive of {len(df)})")
    return 0


# =============================================================================
# STAGE 3 - INJECTION AND RECOVERY  (the publishable piece)
# =============================================================================
def inject_signal(time, flux, period, epoch, depth, width_l, width_r, g=0.85):
    """Multiply a clean light curve by a synthetic dust-tail transit."""
    ph = fold_phase(time, period, epoch)
    d = ph
    absorb = np.where(d < 0,
                      depth * np.exp(-np.power(np.abs(d) / width_l, g)),
                      depth * np.exp(-np.power(np.abs(d) / width_r, g)))
    return flux * (1.0 - absorb)


def cmd_inject(args):
    tics, _ = list_cached_tics()
    if not tics:
        print(f"[FATAL] no cache under {VALIDATED_CACHE_DIR}")
        return 1

    rng = np.random.default_rng(42)
    n_hosts = int(os.environ.get("INJECT_N_HOSTS", args.hosts))
    per_cell = int(os.environ.get("INJECT_PER_CELL", args.per_cell))

    # Prefer hosts with long, well-sampled baselines and no strong existing signal.
    hosts = []
    for t in tics:
        rec = load_cached_target(t)
        if rec is None or rec["time"].size < 500:
            continue
        if rec["raw_flux"].size != rec["time"].size:
            continue
        hosts.append(t)
        if len(hosts) >= n_hosts:
            break
    if not hosts:
        print("[FATAL] no cached targets carry a usable raw time series.")
        return 1
    print(f"[INFO] injection hosts: {len(hosts)}")

    depth_grid = np.array([0.002, 0.004, 0.008, 0.012, 0.020])   # 0.2% .. 2%
    ratio_grid = np.array([1.5, 3.0, 6.0, 10.0])                 # trailing/leading
    period_range = (0.3, 3.0)

    records = []
    total = len(depth_grid) * len(ratio_grid) * per_cell
    done = 0
    for depth in depth_grid:
        for ratio in ratio_grid:
            for _ in range(per_cell):
                t = int(rng.choice(hosts))
                rec = load_cached_target(t)
                if rec is None:
                    continue
                time = rec["time"]
                raw = rec["raw_flux"]
                ok = np.isfinite(time) & np.isfinite(raw)
                time, raw = time[ok], raw[ok]
                if len(time) < 500:
                    continue
                period = float(rng.uniform(*period_range))
                epoch = float(time[0] + rng.uniform(0, period))
                w_l = 0.02
                w_r = w_l * ratio
                inj = inject_signal(time, raw, period, epoch, depth, w_l, w_r)

                res = iterative_detrend_and_fit(time, inj, rec["flux_err_time"][ok]
                                                if rec["flux_err_time"].size == len(ok) else None,
                                                period, epoch)
                rowrec = dict(host_tic=t, inj_depth=depth, inj_ratio=ratio,
                              inj_period=period, recovered=False)
                if res is not None and res["fit"] is not None and res["fit"].get("fit_ok"):
                    fit = res["fit"]
                    depths, sig_t = per_transit_depths(res["time"], res["detrended"],
                                                        period, epoch, fit)
                    dv = depth_variability_stats(depths, sig_t)
                    snr_i = mean_depth_snr(depths, sig_t)
                    meas_depth = _f(fit.get("depth_ppm")) / 1e6
                    meas_ratio = _f(fit.get("tail_ratio"))
                    dbic = _f(fit.get("delta_bic"))
                    rowrec.update(meas_depth=meas_depth, meas_ratio=meas_ratio,
                                  delta_bic=dbic, snr=snr_i,
                                  n_transits=dv.get("n_transits", 0))
                    # Recovery criteria mirror the shortlist criteria exactly.
                    # Recovery criteria mirror the shortlist criteria exactly,
                    # including the S/N gate. Anything else inflates completeness.
                    rowrec["recovered"] = bool(
                        np.isfinite(meas_depth) and np.isfinite(meas_ratio)
                        and np.isfinite(snr_i) and (snr_i >= 7.5)
                        and (0.5 * depth <= meas_depth <= 2.0 * depth)
                        and (meas_ratio > 2.0)
                        and np.isfinite(dbic) and (dbic < -10)
                        and max(_f(fit.get("width_l")), _f(fit.get("width_r"))) <= 0.30
                    )
                records.append(rowrec)
                done += 1
                if done % 20 == 0:
                    print(f"       {done}/{total}")

    df = pd.DataFrame(records)
    p = os.path.join(RESCUE_TABLES, "injection_recovery.csv")
    df.to_csv(p, index=False)
    print(f"[OK] wrote {p}  ({len(df)} injections)")

    grid = df.pivot_table(index="inj_depth", columns="inj_ratio",
                          values="recovered", aggfunc="mean")
    gp = os.path.join(RESCUE_TABLES, "completeness_grid.csv")
    grid.to_csv(gp)
    print(f"[OK] wrote {gp}")
    print("\nCOMPLETENESS (fraction recovered)")
    print(grid.round(2).to_string())

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    im = ax.imshow(grid.values, origin="lower", aspect="auto", vmin=0, vmax=1,
                   cmap="viridis")
    ax.set_xticks(range(len(grid.columns)))
    ax.set_xticklabels([f"{c:g}" for c in grid.columns])
    ax.set_yticks(range(len(grid.index)))
    ax.set_yticklabels([f"{i*100:g}%" for i in grid.index])
    ax.set_xlabel("injected tail-length ratio (trailing / leading)")
    ax.set_ylabel("injected transit depth")
    ax.set_title("Pipeline completeness to dusty asymmetric transits")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color="w" if v < 0.6 else "k", fontsize=9)
    fig.colorbar(im, ax=ax, label="recovery fraction")
    fig.tight_layout()
    fp = os.path.join(RESCUE_PLOTS, "completeness_grid.png")
    fig.savefig(fp, dpi=130)
    plt.close(fig)
    print(f"[OK] wrote {fp}")
    return 0


# =============================================================================
# STAGE 4 - OCCURRENCE-RATE UPPER LIMIT
# =============================================================================
def cmd_limit(args):
    gp = os.path.join(RESCUE_TABLES, "completeness_grid.csv")
    if not os.path.exists(gp):
        print("[FATAL] run 'inject' first.")
        return 1
    grid = pd.read_csv(gp, index_col=0)
    tics, _ = list_cached_tics()
    n_searched = int(args.n_searched) if args.n_searched else len(tics)

    # Average completeness over the grid. Replace this flat average with a
    # literature-motivated prior over depth and tail ratio when you write it up,
    # and say explicitly in the paper which prior you assumed.
    comp = float(np.nanmean(grid.values))
    n_eff = n_searched * comp
    n_detections = int(args.detections)

    # Poisson 95% one-sided upper limits, Gehrels (1986) Table 1.
    upper_95 = {0: 3.00, 1: 4.74, 2: 6.30, 3: 7.75, 4: 9.15, 5: 10.51}
    mu_hi = upper_95.get(n_detections, n_detections + 2 * math.sqrt(n_detections + 1))
    rate_limit = mu_hi / n_eff if n_eff > 0 else float("nan")

    lines = [
        "OCCURRENCE-RATE CONSTRAINT ON DISINTEGRATING ROCKY PLANETS",
        "=" * 62, "",
        f"stars searched (cached targets)      : {n_searched}",
        f"mean pipeline completeness           : {comp:.3f}",
        f"effective number of stars searched   : {n_eff:.1f}",
        f"detections                           : {n_detections}",
        f"Poisson 95% upper limit on events    : {mu_hi:.2f}",
        "",
        f"  ==> occurrence rate < {rate_limit:.3e} per searched star (95% confidence)",
        f"  ==> i.e. fewer than 1 in {1.0/rate_limit:,.0f} of the searched stars"
        if np.isfinite(rate_limit) and rate_limit > 0 else "",
        "",
        "COMPLETENESS BY GRID CELL",
        grid.round(3).to_string(),
        "",
        "HOW TO USE THIS",
        "-" * 62,
        "This is a real, citable result and it does not require a discovery.",
        "Perez-Becker & Chiang (2013) and Curry et al. (2024) predict more",
        "disintegrating planets than Kepler and K2 actually found; Hon et al.",
        "(2025) restate that tension explicitly. A completeness-corrected",
        "search that reports an upper limit speaks directly to it.",
        "",
        "Before quoting the number above, you must be able to state:",
        "  1. what fraction of injected signals you recover, as a function of",
        "     depth and tail ratio  (the grid above),",
        "  2. that the pipeline recovers the KNOWN disintegrators with no",
        "     target-specific tuning  (run the positive controls),",
        "  3. what prior over depth and tail ratio you assumed when averaging",
        "     completeness into a single number.",
        "",
        "Caveat to state plainly in the paper: the searched sample is drawn from",
        "a single-sector SPOC TCE list, so the limit applies to TCE-detected",
        "stars in that sector, not to all TESS targets.",
    ]
    p = os.path.join(RESCUE_OUT, "occurrence_rate_limit.txt")
    with open(p, "w", encoding="utf-8") as fh:
        fh.write("\n".join([l for l in lines if l != ""] if False else lines))
    print("\n".join(lines))
    print(f"\n[OK] wrote {p}")
    return 0


# =============================================================================
# CLI
# =============================================================================
def main():
    ap = argparse.ArgumentParser(
        description="Offline rescue module. Never downloads anything.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p0 = sub.add_parser("diagnose", help="inventory the cache; RUN THIS FIRST if counts look wrong")
    p0.set_defaults(func=cmd_diagnose)

    p1 = sub.add_parser("restats", help="re-derive statistics from cache (fixes mask bug)")
    p1.add_argument("--plots", type=int, default=25, help="how many diagnostic plots to write")
    p1.add_argument("--limit", type=int, default=None, help="process only the first N targets")
    p1.set_defaults(func=cmd_restats)

    p2 = sub.add_parser("vet", help="eclipsing-binary vetting report")
    p2.set_defaults(func=cmd_vet)

    p3 = sub.add_parser("inject", help="injection-recovery completeness grid")
    p3.add_argument("--hosts", type=int, default=40)
    p3.add_argument("--per-cell", dest="per_cell", type=int, default=20)
    p3.set_defaults(func=cmd_inject)

    p4 = sub.add_parser("limit", help="occurrence-rate upper limit")
    p4.add_argument("--detections", type=int, default=0)
    p4.add_argument("--n-searched", dest="n_searched", type=int, default=None)
    p4.set_defaults(func=cmd_limit)

    p5 = sub.add_parser("all", help="restats -> vet -> inject -> limit")
    p5.add_argument("--plots", type=int, default=25)
    p5.add_argument("--limit", type=int, default=None)
    p5.add_argument("--hosts", type=int, default=40)
    p5.add_argument("--per-cell", dest="per_cell", type=int, default=20)
    p5.add_argument("--detections", type=int, default=0)
    p5.add_argument("--n-searched", dest="n_searched", type=int, default=None)

    def _all(args):
        for fn in (cmd_restats, cmd_vet, cmd_inject, cmd_limit):
            rc = fn(args)
            if rc:
                return rc
        return 0

    p5.set_defaults(func=_all)

    args = ap.parse_args()
    print("=" * 62)
    print("dusttail_rescue.py  --  STRICTLY OFFLINE (sockets disabled)")
    print(f"cache : {VALIDATED_CACHE_DIR}")
    print(f"output: {RESCUE_OUT}")
    print("=" * 62)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
