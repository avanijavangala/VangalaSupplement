#!/usr/bin/env python3
"""
================================================================================
extended_injection.py
Completeness for morphologies NOT represented in the known population
================================================================================

THE GAP THIS CLOSES
    The original injection-recovery in this project injected one morphology: a
    trailing dust tail with a leading edge, parameterised by depth and
    tail-length ratio, modelled on the four known objects. Measured completeness
    was 57-100%.

    That number describes sensitivity to signals that look like what we already
    know. It says nothing about the variants most likely to be undiscovered,
    because a search tuned on four objects is least sensitive to the fifth if
    the fifth looks different.

    This module injects morphologies the known population does not span:

        trailing-dominant     the known case, as a baseline
        leading-dominant      dust pushed ahead of the planet; the mirror image
        dual-tail             comparable leading and trailing tails
        near-symmetric        a compact dust cloud with little tail structure
        intermittent          dust production switches on and off between epochs
        depth-variable        extreme orbit-to-orbit depth changes
        tail-evolving         tail length drifting across the baseline
        period-drifting       orbital period changing slowly

    The result is a completeness table with one row per morphology. Where
    completeness collapses, the search is blind, and saying so precisely is
    more useful than a single averaged number.

WHAT TO DO WITH THE OUTPUT
    Report completeness per morphology, not as a single average. A statement
    like "we are 80% complete to trailing-tail morphologies and 15% complete to
    leading-dominant ones" is a real characterisation of a null result. A single
    "82% complete" is misleading if it was measured on one morphology.

USAGE
    VALIDATED_ROOT=dps_cache python3 extended_injection.py --per-cell 40

Offline. Injects into real cached light curves.
================================================================================
"""

from __future__ import annotations

import os
import sys
import math
import argparse
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dusttail_rescue as R

OUT = os.environ.get("EXTINJ_OUT", "extended_injection_output")
os.makedirs(OUT, exist_ok=True)
SEED = 42

# Detection criteria must MIRROR the search exactly. Anything looser inflates
# completeness and invalidates the resulting limit.
MIN_SNR = 7.5
MIN_TAIL_RATIO = 2.0
MAX_DELTA_BIC = -10.0
MIN_DEPTH_VAR_SIGMA = 3.0
WIDTH_MAX_PHASE = 0.30


# =============================================================================
# MORPHOLOGIES
# =============================================================================
def profile(phase, epoch_index, depth, morphology, rng):
    """
    Absorption profile as a function of orbital phase.

    Each morphology returns absorption in [0, 1]. epoch_index allows
    orbit-to-orbit variation for the intermittent and variable cases.
    """
    ph = np.asarray(phase, float)
    g = 0.85          # generalized-Gaussian exponent, from the published fits

    def gg(d, w):
        return np.exp(-np.power(np.abs(d) / max(w, 1e-6), g))

    if morphology == "trailing_dominant":
        # the known case: short leading edge, long trailing tail
        wl, wr = 0.02, 0.02 * 6
        return depth * np.where(ph < 0, gg(ph, wl), gg(ph, wr))

    if morphology == "leading_dominant":
        # mirror image: dust pushed ahead of the planet. Physically this
        # requires low beta grains that fall into faster inner orbits. No known
        # object is dominated this way, which is exactly why it matters.
        wl, wr = 0.02 * 6, 0.02
        return depth * np.where(ph < 0, gg(ph, wl), gg(ph, wr))

    if morphology == "dual_tail":
        # comparable tails both directions; the folded profile is far more
        # symmetric and a tail-ratio cut will struggle
        w = 0.02 * 3
        return depth * gg(ph, w)

    if morphology == "near_symmetric":
        # a compact cloud with little tail structure: nearly a planet transit,
        # distinguished only by depth variability
        w = 0.025
        return depth * gg(ph, w)

    if morphology == "intermittent":
        # dust production switches off for stretches of orbits
        on = (np.sin(epoch_index / 37.0) > -0.3)
        wl, wr = 0.02, 0.02 * 6
        base = depth * np.where(ph < 0, gg(ph, wl), gg(ph, wr))
        return base * (1.0 if on else 0.05)

    if morphology == "depth_variable":
        # extreme orbit-to-orbit depth swings, beyond the known 0.8-2.0%
        scale = float(np.clip(1.0 + 0.8 * rng.normal(), 0.05, 3.0))
        wl, wr = 0.02, 0.02 * 6
        return depth * scale * np.where(ph < 0, gg(ph, wl), gg(ph, wr))

    if morphology == "tail_evolving":
        # tail length drifts across the baseline
        frac = (epoch_index % 2000) / 2000.0
        wl, wr = 0.02, 0.02 * (2 + 8 * frac)
        return depth * np.where(ph < 0, gg(ph, wl), gg(ph, wr))

    raise ValueError(morphology)


MORPHOLOGIES = ["trailing_dominant", "leading_dominant", "dual_tail",
                "near_symmetric", "intermittent", "depth_variable",
                "tail_evolving"]

DEPTHS = np.array([0.002, 0.005, 0.012])


# =============================================================================
# INJECTION
# =============================================================================
def inject_and_recover(tic, morphology, depth, rng, period_drift=False):
    rec = R.load_cached_target(tic)
    if rec is None or rec["time"].size < 2000:
        return None
    t = np.asarray(rec["time"], float)
    f = np.asarray(rec["raw_flux"], float)
    e = rec["flux_err_time"]
    ok = np.isfinite(t) & np.isfinite(f)
    t, f = t[ok], f[ok]
    e = np.asarray(e, float)[ok] if e is not None and len(e) == len(ok) else None

    P = float(rng.uniform(0.3, 2.5))
    E = float(t[0] + rng.uniform(0, P))

    if period_drift:
        # period changing by a part in 10^4 over the baseline, which is enough
        # to smear a fold badly across four years
        span = t[-1] - t[0]
        P_eff = P * (1 + 1e-4 * (t - t[0]) / span)
        ph = ((t - E) / P_eff + 0.5) % 1.0 - 0.5
        ep = np.round((t - E) / P).astype(int)
    else:
        ph = R.fold_phase(t, P, E)
        ep = np.round((t - E) / P).astype(int)

    ab = np.zeros_like(t)
    for k in np.unique(ep):
        s = ep == k
        ab[s] = profile(ph[s], int(k), depth, morphology, rng)
    injected = f * (1.0 - np.clip(ab, 0, 0.95))

    res = R.iterative_detrend_and_fit(t, injected, e, P, E)
    out = dict(tic=tic, morphology=morphology, inj_depth=depth,
               period=P, recovered=False)
    if res is None or res["fit"] is None or not res["fit"].get("fit_ok"):
        return out
    fit = res["fit"]
    dp, sig = R.per_transit_depths(res["time"], res["detrended"], P, E, fit)
    ds = R.depth_variability_stats(dp, sig)
    snr = (float(np.median(dp.depth_ppm)) / 1e6 * math.sqrt(len(dp)) / sig
           if len(dp) >= 2 and np.isfinite(sig) and sig > 0 else np.nan)
    md = fit.get("depth_ppm", np.nan) / 1e6
    mr = fit.get("tail_ratio", np.nan)
    db = fit.get("delta_bic", np.nan)
    dv = ds.get("depth_var_sigma", np.nan)

    out.update(meas_depth=md, meas_tail_ratio=mr, delta_bic=db,
               depth_var_sigma=dv, snr=snr, n_transits=ds.get("n_transits", 0))
    out["recovered"] = bool(
        np.isfinite(md) and np.isfinite(mr) and np.isfinite(snr)
        and snr >= MIN_SNR
        and 0.4 * depth <= md <= 2.5 * depth
        and mr >= MIN_TAIL_RATIO
        and np.isfinite(db) and db <= MAX_DELTA_BIC
        and np.isfinite(dv) and dv >= MIN_DEPTH_VAR_SIGMA
        and max(fit.get("width_l", 9), fit.get("width_r", 9)) <= WIDTH_MAX_PHASE)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cell", dest="per_cell", type=int, default=30)
    ap.add_argument("--hosts", type=int, default=60)
    args = ap.parse_args()

    tics, _ = R.list_cached_tics()
    rng = np.random.default_rng(SEED)
    hosts = []
    for t in tics:
        rec = R.load_cached_target(t)
        if rec is not None and rec["time"].size >= 2000:
            hosts.append(t)
        if len(hosts) >= args.hosts:
            break
    if not hosts:
        print(f"[FATAL] no usable hosts in {R.VALIDATED_CACHE_DIR}")
        return 1
    print(f"[INFO] {len(hosts)} injection hosts, {len(MORPHOLOGIES)} morphologies, "
          f"{len(DEPTHS)} depths, {args.per_cell} per cell")
    total = len(MORPHOLOGIES) * len(DEPTHS) * args.per_cell
    print(f"[INFO] {total} injections\n")

    rows, n = [], 0
    for morph in MORPHOLOGIES:
        for dep in DEPTHS:
            for _ in range(args.per_cell):
                r = inject_and_recover(int(rng.choice(hosts)), morph, dep, rng)
                if r:
                    rows.append(r)
                n += 1
                if n % 50 == 0:
                    print(f"       {n}/{total}")
    # period drift, injected only on the known morphology so the effect is
    # attributable to the drift rather than to the shape
    for dep in DEPTHS:
        for _ in range(args.per_cell):
            r = inject_and_recover(int(rng.choice(hosts)), "trailing_dominant",
                                   dep, rng, period_drift=True)
            if r:
                r["morphology"] = "period_drifting"
                rows.append(r)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "extended_injection.csv"), index=False)

    grid = df.pivot_table(index="morphology", columns="inj_depth",
                          values="recovered", aggfunc="mean")
    grid["mean"] = grid.mean(axis=1)
    grid = grid.sort_values("mean", ascending=False)
    grid.to_csv(os.path.join(OUT, "completeness_by_morphology.csv"))

    print("\n" + "=" * 72)
    print("COMPLETENESS BY MORPHOLOGY  (fraction recovered)")
    print("=" * 72)
    print(grid.round(3).to_string())

    base = float(grid.loc["trailing_dominant", "mean"]) if "trailing_dominant" in grid.index else np.nan
    print("\nRELATIVE TO THE KNOWN MORPHOLOGY")
    print("-" * 72)
    for m in grid.index:
        v = float(grid.loc[m, "mean"])
        rel = v / base if (np.isfinite(base) and base > 0) else np.nan
        note = ""
        if v < 0.1:
            note = "   <- effectively BLIND to this morphology"
        elif v < 0.4:
            note = "   <- badly incomplete"
        print(f"  {m:<22} {v:.3f}   ({rel:.2f}x the known case){note}")

    print(f"""
HOW TO REPORT THIS
{'-' * 72}
Do not average these into a single completeness number. The correct statement
names the morphology:

    "We are {base:.0%} complete to trailing-tail morphologies resembling the
     known population, and less complete to other geometries, with measured
     values given per morphology."

Any morphology below about 0.4 is a regime in which this search would probably
have missed a real object. That is the honest scope of the null result, and it
is a more useful contribution than a single averaged figure.
""")

    fig, ax = plt.subplots(figsize=(8, 4.6))
    y = np.arange(len(grid))
    ax.barh(y, grid["mean"], color=["tab:green" if v >= .6 else
                                     "tab:orange" if v >= .3 else "tab:red"
                                     for v in grid["mean"]])
    ax.set_yticks(y)
    ax.set_yticklabels(grid.index, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("recovery fraction")
    ax.set_xlim(0, 1)
    ax.axvline(0.4, color="k", ls="--", lw=.8)
    ax.set_title("Completeness by injected morphology")
    fig.tight_layout()
    p = os.path.join(OUT, "completeness_by_morphology.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    print(f"[OK] {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
