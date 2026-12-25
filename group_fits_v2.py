"""
Reviewer item 4.3: real uncertainties on the per-group depth and asymmetry.

DATASET: TESS branch, the two objects of Table 7.

A first version of the per-group figure carried error bars obtained by scaling
the pooled uncertainty by the square root of the cadence ratio. That is an
assumption, not a measurement, and the observed group-to-group scatter exceeded
it, so those bars were withdrawn.

Here each group is detrended and binned once, and the profile fit is then
repeated over Monte Carlo realisations of the binned folded light curve drawn
from the per-bin photometric uncertainties. The reported interval is the 16th
to 84th percentile of the resulting distribution, which is a measurement.
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

sys.path.insert(0, "/home/claude/rev/code")
os.environ.setdefault("VALIDATED_ROOT", "/home/claude/rev/vp")
import dusttail_rescue as R  # noqa: E402

TWO = [441718844, 389915411]
GAP_DAYS = 20.0
MIN_GROUP_CAD = 3000
NMC = 300
RNG = np.random.default_rng(20261129)


def gg(phase, centre, depth, w_l, w_r, g=2.0):
    d = phase - centre
    w = np.where(d < 0, w_l, w_r)
    return depth * np.exp(-np.power(np.abs(d) / np.maximum(w, 1e-6), g))


def _chi2(r):
    return float(np.sum(r ** 2))


def fit_profile(c, y, u):
    """Asymmetric (6-par) and symmetric (5-par) fits on the same binned curve.

    Returns depth, ratio, wl, wr and dBIC = BIC_asym - BIC_sym, so every
    quantity in one row comes from one detrend and one fit."""
    n = len(c)

    def ra(q):
        return (gg(c, q[0], q[1], q[2], q[3]) - y) / u
    fa = least_squares(ra, [0.0, float(np.nanmax(y)), 0.03, 0.15],
                       bounds=([-0.2, 0, 1e-3, 1e-3], [0.2, 1, 0.35, 0.35]),
                       max_nfev=400)
    centre, depth, wl, wr = fa.x
    ratio = max(wl, wr) / max(min(wl, wr), 1e-6)

    def rsym(q):
        return (gg(c, q[0], q[1], q[2], q[2]) - y) / u
    fs = least_squares(rsym, [0.0, float(np.nanmax(y)), 0.08],
                       bounds=([-0.2, 0, 1e-3], [0.2, 1, 0.35]),
                       max_nfev=400)
    dbic = (_chi2(ra(fa.x)) + 4 * np.log(n)) - (_chi2(rsym(fs.x)) + 3 * np.log(n))
    return depth, ratio, wl, wr, float(dbic)


rows = []
for tic in TWO:
    print(f"[4.3] TIC {tic}", flush=True)
    rec = R.load_cached_target(tic)
    P, E = R.period_epoch_for(tic, rec["summary"])
    t = np.asarray(rec["time"], float)
    f = np.asarray(rec["raw_flux"], float)
    e = rec.get("flux_err_time")
    ok = np.isfinite(t) & np.isfinite(f)
    t, f = t[ok], f[ok]
    e = np.asarray(e, float)[ok] if e is not None else None
    o = np.argsort(t)
    t, f = t[o], f[o]
    e = e[o] if e is not None else None
    E = R.refine_epoch(t, f, P, E)

    brk = np.where(np.diff(t) > GAP_DAYS)[0]
    edges = [0, *(brk + 1), len(t)]
    groups = [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)
              if edges[i + 1] - edges[i] >= MIN_GROUP_CAD]

    for gi, (a, b) in enumerate(groups, start=1):
        tt, ff = t[a:b], f[a:b]
        ee = e[a:b] if e is not None else None
        ph = R.fold_phase(tt, P, E)
        try:
            detr, _ = R.pchip_detrend_masked(tt, ff, np.abs(ph) <= 0.10,
                                             window_days=0.5)
            c, m, u, nb = R.bin_folded(ph, detr)
        except Exception as exc:
            print(f"   g{gi}: detrend failed: {exc}", flush=True)
            continue
        k = np.isfinite(m) & np.isfinite(u) & (nb > 0) & (u > 0)
        c, m, u = c[k], m[k], u[k]
        if len(c) < 40:
            continue
        cont = np.nanmedian(m[np.abs(c) > 0.3])
        y = cont - m
        d0, r0, wl0, wr0, b0 = fit_profile(c, y, u)

        ds, rl_, bs = [], [], []
        for _ in range(NMC):
            yy = y + RNG.normal(0.0, u)
            try:
                dd, rt, _, _, bb = fit_profile(c, yy, u)
            except Exception:
                continue
            ds.append(dd)
            rl_.append(rt)
            bs.append(bb)
        ds, rs, bs = np.array(ds), np.array(rl_), np.array(bs)
        dl, dh = np.percentile(ds, [16, 84]) * 1e6
        rl, rh = np.percentile(rs, [16, 84])
        bl, bh = np.percentile(bs, [16, 84])
        frac10 = float(np.mean(bs < -10.0))
        rows.append(dict(tic=tic, group=gi, n_cad=int(b - a),
                         t0=float(tt[0]), t1=float(tt[-1]),
                         depth_ppm=d0 * 1e6, depth_lo=dl, depth_hi=dh,
                         ratio=r0, ratio_med=float(np.median(rs)),
                         ratio_lo=rl, ratio_hi=rh, wl=wl0, wr=wr0,
                         dbic=b0, dbic_med=float(np.median(bs)),
                         dbic_lo=bl, dbic_hi=bh, frac_dbic_lt_m10=frac10,
                         n_bins=int(len(c)), n_mc=int(len(ds))))
        print(f"   g{gi}: depth {d0*1e6:7.0f} [{dl:.0f},{dh:.0f}]  "
              f"ratio {r0:7.2f} [{rl:.2f},{rh:.2f}]  "
              f"dBIC {b0:8.1f} [{bl:.1f},{bh:.1f}]  f(<-10)={frac10:.2f}",
              flush=True)

df = pd.DataFrame(rows)
df.to_csv("/home/claude/rev/audit/group_fits_v2.csv", index=False)
print("\nwrote group_fits_v2.csv")
print(df.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
