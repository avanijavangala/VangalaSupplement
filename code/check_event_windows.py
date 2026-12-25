#!/usr/bin/env python3
"""
================================================================================
check_event_windows.py
Is the dip actually inside the in-event window?
================================================================================

WHY THIS EXISTS
    difference_imaging.py builds its in-event frame set from t0 + IN_LO*tau to
    t0 + IN_HI*tau, where t0 comes from the matched filter. A matched filter
    locks onto the INGRESS, but the deepest part of a sharp-ingress,
    exponential-egress profile arrives afterwards. If the window is misplaced,
    the "out-of-event" baseline can contain the dip while the "in-event"
    frames catch the recovery. The difference image then inverts sign and
    produces a stable, high-significance, entirely meaningless offset.

    KIC 11084727 returned 4.04, 4.05 and 4.05 arcsec at three different
    baselines with S/N of 38, 25 and 30 - agreement to 0.01 arcsec across
    independent frame sets. That is not noise, and its difference image shows
    a NEGATIVE lobe of -250 at the star, meaning the star got brighter during
    the in-event window. A transit cannot do that. Misplacement can.

WHAT IT DOES
    For each target, plots summed aperture flux around t0 with the in-event
    and baseline windows shaded, and reports where the minimum actually falls.
    No new downloads: it reuses the TPFs difference_imaging.py cached.

USAGE
    python3 check_event_windows.py

READING THE OUTPUT
    "dip inside window"      the windows are right; the localisation failure
                             is real and the negative result stands
    "dip OUTSIDE window"     the windows are wrong; fix t0 or IN_LO/IN_HI and
                             rerun the localisation before concluding anything
    "no clear dip"           the event is not visible in the aperture sum at
                             all, which is itself worth knowing
================================================================================
"""

import os
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.environ.get("XC_ROOT", "xc_run")
OUT = os.path.join(ROOT, "output")
PLOTS = os.path.join(OUT, "plots")
TPF_CACHE = os.path.join(ROOT, "tpf_cache")

IN_LO, IN_HI = -0.5, 2.0          # must match difference_imaging.py
GUARD_HOURS = 2.0
BASELINE_HOURS = 12.0
SPAN_D = 1.5                      # plotting window either side of t0

TARGETS = [
    dict(kic=3542116,  t0=1268.17, tau=0.25, role="control"),
    dict(kic=11084727, t0=1076.03, tau=0.25, role="control"),
    dict(kic=5607728,  t0=630.4,   tau=0.25, role="candidate"),
    dict(kic=6294042,  t0=877.1,   tau=0.25, role="candidate"),
]


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def load(kic, t0):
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
            return tpf
    return None


def main():
    for d in (ROOT, OUT, PLOTS):
        os.makedirs(d, exist_ok=True)

    fig, axes = plt.subplots(len(TARGETS), 1, figsize=(11, 3.0 * len(TARGETS)))
    rows = []

    for ax, spec in zip(np.atleast_1d(axes), TARGETS):
        kic, t0, tau = spec["kic"], spec["t0"], spec["tau"]
        log(f"KIC {kic} [{spec['role']}]")
        tpf = load(kic, t0)
        if tpf is None:
            log("    no cached TPF; run difference_imaging.py first")
            continue

        t = np.asarray(tpf.time.value, float)
        cube = np.asarray(tpf.flux.value, float)
        good = np.isfinite(cube).mean(axis=0) > 0.9
        f = np.nansum(np.where(good, cube, np.nan), axis=(1, 2))

        near = (t > t0 - SPAN_D) & (t < t0 + SPAN_D) & np.isfinite(f)
        if near.sum() < 20:
            log("    too few cadences near t0")
            continue
        tn, fn = t[near], f[near]

        ev_lo, ev_hi = t0 + IN_LO * tau, t0 + IN_HI * tau
        g, b = GUARD_HOURS / 24.0, BASELINE_HOURS / 24.0
        base_m = (((tn >= ev_lo - g - b) & (tn < ev_lo - g)) |
                  ((tn > ev_hi + g) & (tn <= ev_hi + g + b)))
        norm = np.nanmedian(fn[base_m]) if base_m.sum() > 5 else np.nanmedian(fn)
        y = fn / norm

        j = int(np.nanargmin(y))
        t_min, depth_ppm = tn[j], (1.0 - y[j]) * 1e6
        scatter_ppm = 1.4826 * np.nanmedian(np.abs(np.diff(y))) / np.sqrt(2) * 1e6
        inside = ev_lo <= t_min <= ev_hi

        if depth_ppm < 3 * scatter_ppm:
            verdict = "no clear dip in the aperture sum"
        elif inside:
            verdict = "dip inside window"
        else:
            verdict = (f"dip OUTSIDE window by "
                       f"{min(abs(t_min-ev_lo), abs(t_min-ev_hi))*24:.1f} h")

        log(f"    minimum at BKJD {t_min:.3f} ({(t_min-t0)*24:+.1f} h from t0), "
            f"depth {depth_ppm:.0f} ppm, point scatter {scatter_ppm:.0f} ppm")
        log(f"    window is {ev_lo:.3f} to {ev_hi:.3f}  ->  {verdict}")

        rows.append(dict(kic=kic, role=spec["role"], t0=t0,
                         t_min=t_min, offset_hours=(t_min - t0) * 24,
                         depth_ppm=depth_ppm, scatter_ppm=scatter_ppm,
                         window_lo=ev_lo, window_hi=ev_hi, verdict=verdict))

        ax.plot(tn, y, ".", ms=2.5, color="0.35")
        ax.axvspan(ev_lo, ev_hi, color="tab:red", alpha=0.22,
                   label="in-event window")
        for lo, hi in [(ev_lo - g - b, ev_lo - g), (ev_hi + g, ev_hi + g + b)]:
            ax.axvspan(lo, hi, color="tab:blue", alpha=0.15)
        ax.axvline(t0, color="k", ls="--", lw=1, label="t0 (matched filter)")
        ax.axvline(t_min, color="tab:green", ls=":", lw=1.5, label="flux minimum")
        ax.set_title(f"KIC {kic} ({spec['role']}) - {verdict}", fontsize=10)
        ax.set_ylabel("norm. aperture flux")
        ax.legend(fontsize=7, loc="lower left")

    np.atleast_1d(axes)[-1].set_xlabel("BKJD")
    fig.tight_layout()
    p = os.path.join(PLOTS, "event_window_check.png")
    fig.savefig(p, dpi=140)
    log(f"wrote {p}")

    if rows:
        df = pd.DataFrame(rows)
        q = os.path.join(OUT, "event_window_check.csv")
        df.to_csv(q, index=False)
        log(f"wrote {q}\n")
        print(df[["kic", "role", "offset_hours", "depth_ppm",
                  "scatter_ppm", "verdict"]].to_string(index=False))


if __name__ == "__main__":
    main()
