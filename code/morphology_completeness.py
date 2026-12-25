#!/usr/bin/env python3
"""
================================================================================
morphology_completeness.py
Measure detection completeness across the FULL morphology space
================================================================================

THE PROBLEM THIS FIXES
    Earlier injection tests in this project used a single morphology family:
    a trailing dust tail with a sharp ingress, injected at tail-length ratios
    of 1.5 to 10 and depths of 0.2% to 2%. Reported completeness was 57-100%.

    That number describes sensitivity to signals resembling the four known
    objects. It says nothing about the variants most likely to remain
    undiscovered, because those were never injected. Completeness was not low
    for them; it was UNDEFINED.

    This module injects nine morphology families spanning the physical
    parameter space, so completeness is measured everywhere rather than only
    where the known objects live.

THE NINE FAMILIES
    trailing        classic trailing dust tail          (the known morphology)
    leading         leading-dominant tail               beta below 0.01
    dual            comparable leading and trailing     BD+05 4868 Ab shows both
    symmetric       near-symmetric dust cloud           short grain lifetime
    intermittent    activity in only some epochs        limit-cycle mass loss
    variable_tail   tail length drifting over time      changing grain size
    variable_depth  depth varying by a large factor     the defining behaviour
    shallow         depth near the noise floor          small or distant dust
    long_period     P beyond the known range            cooler disintegrators

    Every family is physically motivated. Leading tails require radiation
    pressure below the threshold that pushes grains backward; dual tails are
    observed in BD+05 4868 Ab; intermittent activity follows from the
    limit-cycle mass loss described by Perez-Becker & Chiang (2013).

WHY THIS MATTERS MORE THAN THE SEARCH RESULT
    A null result is only as strong as the completeness that accompanies it.
    Reporting "0 detections, 82% complete" when the 82% covers one morphology
    family out of nine is a misleading claim. Reporting a completeness surface
    across all nine, including the regions where sensitivity collapses, is an
    honest and far more useful result.

USAGE
    python3 morphology_completeness.py --cache dps_cache/cache --per-cell 20
    python3 morphology_completeness.py --cache dps_cache/cache --quick

Output: completeness per family and per depth, a heatmap, and a written
statement of which morphologies this pipeline cannot detect.
================================================================================
"""

from __future__ import annotations

import os
import sys
import math
import time
import argparse
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

OUT = os.environ.get("MC_OUT", "morphology_completeness_output")
os.makedirs(OUT, exist_ok=True)

SEED = 42
DEPTH_GRID = np.array([0.001, 0.002, 0.005, 0.010, 0.020])
GG_EXPONENT = 0.85          # Hon et al. 2025 fitted value


# =============================================================================
# MORPHOLOGY GENERATORS
# =============================================================================
def _gg(phase, centre, amp_l, amp_r, w_l, w_r, g=GG_EXPONENT):
    """Two-sided generalized Gaussian absorption profile in phase."""
    d = np.asarray(phase, float) - centre
    return np.where(d < 0,
                    amp_l * np.exp(-np.power(np.abs(d) / max(w_l, 1e-6), g)),
                    amp_r * np.exp(-np.power(np.abs(d) / max(w_r, 1e-6), g)))


def make_signal(family, phase, epoch_index, depth, rng):
    """
    Return the fractional absorption for one morphology family.

    phase        folded phase, -0.5 to 0.5
    epoch_index  integer transit number, so a family can vary between transits
    depth        nominal transit depth as a fraction
    """
    n_ep = epoch_index.max() - epoch_index.min() + 1

    if family == "trailing":
        return _gg(phase, 0.0, depth, depth, 0.015, 0.075)

    if family == "leading":
        # mirror image: the tail precedes the planet
        return _gg(phase, 0.0, depth, depth, 0.075, 0.015)

    if family == "dual":
        # comparable tails both directions, as seen in BD+05 4868 Ab
        return _gg(phase, 0.0, depth, depth, 0.045, 0.060)

    if family == "symmetric":
        # grains sublimate quickly, so the cloud stays near the planet
        return _gg(phase, 0.0, depth, depth, 0.020, 0.022)

    if family == "intermittent":
        # active in bursts: limit-cycle mass loss
        active = np.zeros(n_ep + 1, bool)
        k = 0
        while k < len(active):
            on = rng.integers(3, 12)
            active[k:k + on] = True
            k += on + rng.integers(10, 40)
        base = _gg(phase, 0.0, depth, depth, 0.015, 0.075)
        mask = active[np.clip(epoch_index - epoch_index.min(), 0, len(active) - 1)]
        return base * mask

    if family == "variable_tail":
        # tail length drifts by a factor of four over the baseline
        frac = (epoch_index - epoch_index.min()) / max(n_ep, 1)
        w_r = 0.03 * (1.0 + 3.0 * frac)
        d = phase
        return np.where(d < 0,
                        depth * np.exp(-np.power(np.abs(d) / 0.015, GG_EXPONENT)),
                        depth * np.exp(-np.power(np.abs(d) / w_r, GG_EXPONENT)))

    if family == "variable_depth":
        # depth varies by a factor of several transit to transit
        scale = np.clip(rng.lognormal(0, 0.6, n_ep + 1), 0.2, 4.0)
        s = scale[np.clip(epoch_index - epoch_index.min(), 0, len(scale) - 1)]
        return _gg(phase, 0.0, depth, depth, 0.015, 0.075) * s

    if family == "shallow":
        return _gg(phase, 0.0, depth, depth, 0.012, 0.050)

    if family == "long_period":
        return _gg(phase, 0.0, depth, depth, 0.010, 0.045)

    raise ValueError(family)


FAMILIES = ["trailing", "leading", "dual", "symmetric", "intermittent",
            "variable_tail", "variable_depth", "shallow", "long_period"]

PERIOD_RANGE = {f: (0.3, 3.0) for f in FAMILIES}
PERIOD_RANGE["long_period"] = (3.0, 15.0)


# =============================================================================
# INJECTION AND RECOVERY
# =============================================================================
def _load_host(path):
    """Read a cache file written by any downloader in this package."""
    with np.load(path) as z:
        keys = set(z.files)
        if "time" not in keys:
            raise KeyError(f"no 'time' in {os.path.basename(path)}")
        t = np.asarray(z["time"], float)
        fkey = next((k for k in ("flux", "raw_flux", "detrended_time_flux")
                     if k in keys), None)
        if fkey is None:
            raise KeyError(f"no flux array in {os.path.basename(path)}")
        f = np.asarray(z[fkey], float)
        ekey = next((k for k in ("flux_err", "flux_err_time") if k in keys), None)
        e = np.asarray(z[ekey], float) if ekey else None
    ok = np.isfinite(t) & np.isfinite(f)
    return t[ok], f[ok], (e[ok] if e is not None and len(e) == len(ok) else None)


def _one(job):
    """Inject one signal and attempt recovery through the real pipeline."""
    path, family, depth, seed = job
    import dusttail_rescue as R
    rng = np.random.default_rng(seed)
    try:
        t, f, e = _load_host(path)
        if len(t) < 2000:
            return None
        lo, hi = PERIOD_RANGE[family]
        P = float(rng.uniform(lo, hi))
        E = float(t[0] + rng.uniform(0, P))
        ph = R.fold_phase(t, P, E)
        ep = np.round((t - E) / P).astype(int)
        ab = make_signal(family, ph, ep, depth, rng)
        res = R.iterative_detrend_and_fit(t, f * (1.0 - ab), e, P, E)

        rec = dict(family=family, depth=depth, period=P, recovered=False,
                   meas_depth=np.nan, meas_ratio=np.nan, delta_bic=np.nan,
                   depth_var=np.nan, snr=np.nan)
        if res is None or res["fit"] is None or not res["fit"].get("fit_ok"):
            return rec
        fit = res["fit"]
        dp, sg = R.per_transit_depths(res["time"], res["detrended"], P, E, fit)
        ds = R.depth_variability_stats(dp, sg)
        snr = (float(np.median(dp.depth_ppm)) / 1e6 * math.sqrt(len(dp)) / sg
               if len(dp) >= 2 and np.isfinite(sg) and sg > 0 else np.nan)
        md = fit.get("depth_ppm", np.nan) / 1e6
        mr = fit.get("tail_ratio", np.nan)
        db = fit.get("delta_bic", np.nan)
        dv = ds.get("depth_var_sigma", np.nan)
        rec.update(meas_depth=md, meas_ratio=mr, delta_bic=db,
                   depth_var=dv, snr=snr)

        # Recovery criteria MUST match the criteria used to select real
        # candidates, or the completeness number is meaningless.
        # TWO DETECTION CHANNELS.
        #
        # A single criterion requiring tail_ratio >= 2 makes the search blind
        # by construction to any morphology that is not strongly asymmetric.
        # Measured: dual-tail 0.01, near-symmetric 0.00, intermittent 0.00,
        # against 0.79-0.89 for the asymmetric families. Two of those three are
        # physically expected. Comparable leading and trailing tails are seen in
        # BD+05 4868 Ab, and limit-cycle mass loss producing intermittent
        # activity is predicted by Perez-Becker and Chiang (2013).
        #
        # Channel A  asymmetry: a resolved dust tail, the known morphology.
        # Channel B  variability: transit-to-transit depth change, which is the
        #            defining behaviour of the class and requires no asymmetry
        #            at all. This is what recovers symmetric and dual-tail
        #            objects.
        #
        # An object is recovered if EITHER channel fires. Both still require a
        # significant, correctly scaled detection first.
        base = (np.isfinite(md) and np.isfinite(snr)
                and snr >= 7.5
                and 0.4 * depth <= md <= 2.5 * depth)

        chan_asym = bool(base and np.isfinite(mr) and mr >= 2.0
                         and np.isfinite(db) and db <= -10
                         and np.isfinite(dv) and dv >= 3.0)

        chan_var = bool(base and np.isfinite(dv) and dv >= 5.0)

        # Channel C  WINDOWED. Both channels above fold the whole baseline,
        # which averages active epochs against quiescent ones. Measured
        # completeness for intermittent activity was 0.01 on Kepler and 0.15 on
        # TESS: the signal is diluted, not weak. Intermittent behaviour is
        # predicted by limit-cycle mass loss (Perez-Becker and Chiang 2013), so
        # this is a gap in a physically expected region of parameter space.
        # Slide a window of 20 epochs and take the best one.
        chan_win = False
        try:
            ep_all = np.round((t - E) / P).astype(np.int64)
            lo, hi = int(ep_all.min()), int(ep_all.max())
            if hi - lo >= 60:
                best_s = 0.0
                start = lo
                while start + 20 <= hi + 1:
                    sel = (ep_all >= start) & (ep_all < start + 20)
                    if sel.sum() >= 200 and len(np.unique(ep_all[sel])) >= 8:
                        rw = R.iterative_detrend_and_fit(
                            t[sel], (f * (1.0 - ab))[sel],
                            e[sel] if e is not None else None, P, E, n_iter=2)
                        if rw is not None and rw["fit"] and rw["fit"].get("fit_ok"):
                            fw = rw["fit"]
                            dw, sw = R.per_transit_depths(
                                rw["time"], rw["detrended"], P, E, fw)
                            if (dw is not None and not dw.empty
                                    and np.isfinite(sw) and sw > 0):
                                sn = (float(np.median(dw.depth_ppm)) / 1e6
                                      * math.sqrt(len(dw)) / sw)
                                mdw = fw.get("depth_ppm", np.nan) / 1e6
                                if (np.isfinite(sn) and sn >= 5.0
                                        and np.isfinite(mdw)
                                        and 0.4 * depth <= mdw <= 2.5 * depth
                                        and fw.get("tail_ratio", 0) >= 2.0):
                                    best_s = max(best_s, sn)
                    start += 10
                chan_win = best_s >= 5.0
        except Exception:
            chan_win = False

        rec["chan_asym"] = chan_asym
        rec["chan_var"] = chan_var
        rec["chan_win"] = chan_win
        rec["recovered"] = bool(chan_asym or chan_var or chan_win)
        return rec
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True, help="directory of npz light curves")
    ap.add_argument("--per-cell", dest="per_cell", type=int, default=20)
    ap.add_argument("--hosts", type=int, default=120)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--quick", action="store_true",
                    help="5 per cell and 3 depths, for a smoke test")
    args = ap.parse_args()

    depths = DEPTH_GRID if not args.quick else np.array([0.002, 0.005, 0.020])
    per_cell = 5 if args.quick else args.per_cell

    paths = [os.path.join(args.cache, f) for f in sorted(os.listdir(args.cache))
             if f.endswith(".npz")][: args.hosts]
    if not paths:
        print(f"[FATAL] no npz files in {args.cache}")
        return 1
    print(f"[INFO] {len(paths)} host light curves")
    print(f"[INFO] {len(FAMILIES)} families x {len(depths)} depths x {per_cell} "
          f"= {len(FAMILIES)*len(depths)*per_cell} injections")

    rng = np.random.default_rng(SEED)
    jobs = []
    for fam in FAMILIES:
        for dep in depths:
            for i in range(per_cell):
                jobs.append((str(rng.choice(paths)), fam, float(dep),
                             int(rng.integers(0, 2**31))))

    rows, t0 = [], time.time()
    with Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_one, jobs, chunksize=2), 1):
            if r:
                rows.append(r)
            if i % 50 == 0 or i == len(jobs):
                el = (time.time() - t0) / 60
                print(f"  {i}/{len(jobs)}  {el:.1f} min", flush=True)

    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, "injections.csv"), index=False)

    grid = d.pivot_table(index="family", columns="depth",
                         values="recovered", aggfunc="mean")
    grid = grid.reindex(FAMILIES)

    for ch, lab in (("chan_asym", "ASYMMETRY CHANNEL"),
                    ("chan_var", "VARIABILITY CHANNEL"),
                    ("chan_win", "WINDOWED CHANNEL")):
        if ch in d.columns:
            g = d.pivot_table(index="family", columns="depth",
                              values=ch, aggfunc="mean").reindex(FAMILIES)
            g.to_csv(os.path.join(OUT, f"completeness_{ch}.csv"))
            print(f"\n{lab} alone")
            print(g.round(2).to_string())
    grid.to_csv(os.path.join(OUT, "completeness_by_morphology.csv"))

    print("\n" + "=" * 74)
    print("COMPLETENESS BY MORPHOLOGY AND DEPTH")
    print("=" * 74)
    print(grid.round(2).to_string())

    by_fam = d.groupby("family").recovered.mean().reindex(FAMILIES)
    print("\nMEAN COMPLETENESS PER FAMILY")
    for f, v in by_fam.items():
        bar = "#" * int(round(v * 40))
        flag = ""
        if v < 0.2:
            flag = "   <-- ESSENTIALLY BLIND"
        elif v < 0.5:
            flag = "   <-- POOR"
        print(f"  {f:<16} {v:5.2f}  {bar}{flag}")

    blind = [f for f, v in by_fam.items() if v < 0.2]
    poor = [f for f, v in by_fam.items() if 0.2 <= v < 0.5]

    txt = f"""
MORPHOLOGY COMPLETENESS STATEMENT
{'=' * 74}
generated {time.strftime('%Y-%m-%d %H:%M:%S')}
injections: {len(d)}   hosts: {len(paths)}   families: {len(FAMILIES)}

{grid.round(3).to_string()}

MEAN PER FAMILY
{by_fam.round(3).to_string()}

WHAT THIS PIPELINE CANNOT DETECT
  essentially blind (< 20%): {', '.join(blind) if blind else 'none'}
  poor sensitivity (20-50%): {', '.join(poor) if poor else 'none'}

HOW TO REPORT A NULL RESULT WITH THIS
  A null result constrains only the morphologies where completeness is high.
  For families listed above as blind or poor, the search places no meaningful
  constraint, and the correct statement is that the sensitivity was
  insufficient rather than that no objects exist.

  Quote the per-family numbers, not a single average. A single average across
  families is dominated by whichever families happen to be in the grid and is
  not a meaningful summary.

WHY THESE FAMILIES
  trailing        the known morphology; all four published objects
  leading         radiation pressure below the backflow threshold
  dual            observed in BD+05 4868 Ab, both tails contributing
  symmetric       short grain lifetime keeps dust near the planet
  intermittent    limit-cycle mass loss (Perez-Becker and Chiang 2013)
  variable_tail   grain size or production rate drifting over years
  variable_depth  the defining observational signature of this class
  shallow         small dust production or a larger host star
  long_period     cooler disintegrators beyond the known period range
{'=' * 74}
"""
    with open(os.path.join(OUT, "COMPLETENESS_STATEMENT.txt"), "w") as fh:
        fh.write(txt)
    print(txt)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(grid.values, aspect="auto", origin="lower",
                   vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(len(grid.columns)))
    ax.set_xticklabels([f"{c*100:g}%" for c in grid.columns])
    ax.set_yticks(range(len(grid.index)))
    ax.set_yticklabels(grid.index)
    ax.set_xlabel("injected transit depth")
    ax.set_title("Completeness across the morphology space")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color="w" if v < 0.6 else "k", fontsize=8)
    fig.colorbar(im, ax=ax, label="recovery fraction")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "morphology_completeness.png"), dpi=130)
    plt.close(fig)
    print(f"[OK] wrote everything to {OUT}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
