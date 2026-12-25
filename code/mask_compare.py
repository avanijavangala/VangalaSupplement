"""
Reviewer items 1.2, 1.3, 1.4.

Two pipelines, identical except for how the in-transit mask is chosen.

  Mask A (iterative)  mask is re-derived each iteration from the fitted
                      ASYMMETRIC profile:  [c - 4 w_l, c + 4 w_r]
  Mask B (fixed)      mask is derived once from a SYMMETRIC fit to the same
                      iteration-0 binned curve, as a catalogue transit
                      duration is:  |phi - c| <= k * FWHM_sym

Both start from the identical iteration-0 state (generous |phi| <= 0.35 mask),
so the only variable is whether the mask tracks the asymmetry or not.
Nothing about the injected signal is given to either mask.

Injections go in at a period incommensurate with the host's own TCE period,
so the host's real signal is incoherent for both pipelines equally.
"""
import sys, os, json, math, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("VALIDATED_ROOT", "/home/claude/rev/vp")
import dusttail_rescue as R

K_FIXED = 1.5          # fixed mask half-width in units of symmetric FWHM
N_ITER  = 3
NBINS   = 256


def _binned(phase, flux, err):
    c, m, u, n = R.bin_folded(phase, flux, err, nbins=NBINS)
    k = np.isfinite(c) & np.isfinite(m) & np.isfinite(u) & (u > 0) & (n > 0)
    return c[k], m[k], u[k]


def iteration0(time, flux, err, period, epoch):
    """Shared starting point: generous mask, detrend, fold, bin, fit."""
    ph = R.fold_phase(time, period, epoch)
    mask = np.abs(ph) <= 0.35
    detr, _trend = R.pchip_detrend_masked(time, flux, mask)
    if detr is None:
        return None
    c, m, u = _binned(ph, detr, err)
    if len(c) < 32:
        return None
    return dict(phase=ph, detr=detr, c=c, m=m, u=u, fit=R.fit_profile_pair(c, m, u))


def run_mask_A(time, flux, err, period, epoch):
    """The paper's iterative, asymmetry-driven mask."""
    s = iteration0(time, flux, err, period, epoch)
    if s is None:
        return None
    fit = s["fit"]
    for _ in range(N_ITER - 1):
        if not fit.get("fit_ok"):
            break
        c0 = fit.get("centre", 0.0)
        wl = max(fit.get("width_l", 0.03) or 0.03, 1e-4)
        wr = max(fit.get("width_r", 0.03) or 0.03, 1e-4)
        ph = s["phase"]
        mask = (ph > c0 - 4 * wl) & (ph < c0 + 4 * wr)
        detr, _trend = R.pchip_detrend_masked(time, flux, mask)
        if detr is None:
            break
        c, m, u = _binned(ph, detr, err)
        if len(c) < 32:
            break
        fit = R.fit_profile_pair(c, m, u)
    return fit


def run_mask_B(time, flux, err, period, epoch):
    """Fixed mask sized once from a SYMMETRIC fit, as a catalogue duration is."""
    s = iteration0(time, flux, err, period, epoch)
    if s is None:
        return None
    f0 = s["fit"]
    # symmetric-equivalent width from the shared iteration-0 curve
    wl = max(f0.get("width_l", 0.03) or 0.03, 1e-4)
    wr = max(f0.get("width_r", 0.03) or 0.03, 1e-4)
    g = f0.get("g", 1.0) or 1.0
    w_sym = 0.5 * (wl + wr)
    fwhm = 2.0 * w_sym * (math.log(2.0) ** (1.0 / max(g, 0.15)))
    c0 = f0.get("centre", 0.0)
    ph = s["phase"]
    half = max(K_FIXED * fwhm, 1e-3)
    mask = np.abs(ph - c0) <= half
    detr, _trend = R.pchip_detrend_masked(time, flux, mask)
    if detr is None:
        return None
    c, m, u = _binned(ph, detr, err)
    if len(c) < 32:
        return None
    return R.fit_profile_pair(c, m, u)


def inject(time, flux, period, epoch, depth, wl, wr, g):
    ph = R.fold_phase(time, period, epoch)
    absorb = np.where(ph < 0,
                      depth * np.exp(-np.abs(ph / wl) ** g),
                      depth * np.exp(-np.abs(ph / wr) ** g))
    return flux * (1.0 - absorb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hosts", nargs="*", default=None)
    ap.add_argument("--depths", nargs="*", type=float,
                    default=[200., 400., 800., 1600., 3200.])
    ap.add_argument("--ratios", nargs="*", type=float, default=[2., 4., 8.])
    ap.add_argument("--wl", type=float, default=0.010)
    ap.add_argument("--g", type=float, default=1.0)
    ap.add_argument("--pmult", type=float, default=1.37)
    ap.add_argument("--out", default="mask_compare_results.json")
    a = ap.parse_args()

    import glob
    hosts = a.hosts or sorted(os.path.basename(p)[1:-4]
                              for p in glob.glob(os.path.join(
                                  os.path.dirname(os.path.abspath(__file__)),
                                  "cache", "T[0-9]*.npz")))
    recs = []
    for tic in hosts:
        try:
            rec = R.load_cached_target(tic)
            P, E = R.period_epoch_for(tic, rec["summary"])
            Pi = P * a.pmult                      # incommensurate injection period
            t = np.asarray(rec["time"], float)
            f0 = np.asarray(rec["raw_flux"], float)
            er = np.asarray(rec["flux_err_time"], float)
        except Exception as e:
            print(f"  {tic}: load failed ({type(e).__name__})", flush=True)
            continue

        # ---- null (no injection) at the same period, for false-alarm calibration
        for label, fn in (("A", run_mask_A), ("B", run_mask_B)):
            fit = fn(t, f0, er, Pi, E)
            if fit:
                recs.append(dict(tic=tic, mask=label, kind="null", depth=0.0,
                                 inj_ratio=0.0,
                                 ratio=fit.get("tail_ratio"),
                                 dbic=fit.get("delta_bic"),
                                 depth_out=fit.get("depth_ppm")))
        # ---- injections
        for d in a.depths:
            for rr in a.ratios:
                wl, wr = a.wl, a.wl * rr
                fi = inject(t, f0, Pi, E, d / 1e6, wl, wr, a.g)
                for label, fn in (("A", run_mask_A), ("B", run_mask_B)):
                    fit = fn(t, fi, er, Pi, E)
                    if fit:
                        recs.append(dict(tic=tic, mask=label, kind="inj",
                                         depth=d, inj_ratio=rr,
                                         ratio=fit.get("tail_ratio"),
                                         dbic=fit.get("delta_bic"),
                                         depth_out=fit.get("depth_ppm")))
        done = sum(1 for r in recs if r["tic"] == tic)
        print(f"  {tic}: {done} runs", flush=True)
        json.dump(recs, open(a.out, "w"))
    json.dump(recs, open(a.out, "w"))
    print(f"\nwrote {a.out}  ({len(recs)} rows)")


if __name__ == "__main__":
    main()
