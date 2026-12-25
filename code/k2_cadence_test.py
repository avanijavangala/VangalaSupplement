"""
Control for item 6.1: is K2-22 b's non-recovery caused by the 30-minute cadence?

K2 Campaign 1 long cadence gives about 17 samples per orbit at P = 0.381 d,
against 415 for a 2-minute TESS target at the same period. If that sampling
alone destroys a measurable tail-length ratio, the non-recovery of K2-22 b says
nothing about the search criteria.

Test: take the measured folded profiles of the two known objects, whose ratios
this pipeline returns as 2.86 and 7.04 from their own data, resample them onto
the phase sampling K2-22 b actually has, add Gaussian noise at K2-22 b's
measured per-point scatter reduced by the number of orbits folded, and refit.
If the recovered ratios stay above the Channel A threshold of 2.0, the sampling
is adequate and K2-22 b's non-recovery is a property of the criterion.
"""
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

PROFILES = {"Kepler-1520 b": ("/home/claude/rev/data/profile_12557548.npz", 2.86),
            "KOI-2700 b": ("/home/claude/rev/data/profile_8639908.npz", 7.04)}
N_SAMP = 17          # samples per orbit in K2 C1 at P = 0.381 d
N_ORBIT = 210        # orbits folded
DEPTH_PPM = 4763     # K2-22 b measured depth, K2SFF
SCATTER_PPM = 693     # measured from first differences of the K2SFF photometry
NTRIAL = 400
RNG = np.random.default_rng(20261129)


def load(path):
    z = np.load(path)
    ph = np.asarray(z["centres"], float)
    fl = np.asarray(z["binned"], float)
    ok = np.isfinite(ph) & np.isfinite(fl)
    ph, fl = ph[ok], fl[ok]
    cont = np.median(fl[np.abs(ph) > 0.30])
    a = np.clip(cont - fl, 0, None)
    a /= np.nanmax(a)
    o = np.argsort(ph)
    return ph[o], a[o]


def gg(phase, centre, depth, w_l, w_r, g=2.0):
    d = phase - centre
    w = np.where(d < 0, w_l, w_r)
    return depth * np.exp(-np.power(np.abs(d) / np.maximum(w, 1e-6), g))


def fit_ratio(c, y, u):
    def resid(q):
        return (gg(c, q[0], q[1], q[2], q[3]) - y) / u
    f = least_squares(resid, [0.0, float(np.nanmax(y)), 0.03, 0.08],
                      bounds=([-0.2, 0, 1e-3, 1e-3], [0.2, 1, 0.35, 0.35]),
                      max_nfev=400)
    _, _, wl, wr = f.x
    return max(wl, wr) / max(min(wl, wr), 1e-6)


# phase grid K2-22 b actually has, and the noise on each folded bin
edges = np.linspace(-0.5, 0.5, N_SAMP + 1)
centres = 0.5 * (edges[:-1] + edges[1:])
sigma_bin = (SCATTER_PPM * 1e-6) / np.sqrt(N_ORBIT / N_SAMP)
print(f"K2-22 b sampling: {N_SAMP} phase bins, {N_ORBIT} orbits folded")
print(f"per-point scatter {SCATTER_PPM} ppm -> per-bin sigma {sigma_bin*1e6:.0f} ppm")
print(f"injected depth {DEPTH_PPM} ppm -> per-bin S/N {DEPTH_PPM/(sigma_bin*1e6):.1f}")
print()

rows = []
for name, (path, true_ratio) in PROFILES.items():
    ph, a = load(path)
    # smear to the 30-minute integration, then sample on K2-22 b's grid
    model = np.array([
        a[(ph >= edges[i]) & (ph < edges[i + 1])].mean()
        if ((ph >= edges[i]) & (ph < edges[i + 1])).any() else 0.0
        for i in range(N_SAMP)])
    y0 = model * DEPTH_PPM * 1e-6
    out = []
    for _ in range(NTRIAL):
        y = y0 + RNG.normal(0.0, sigma_bin, N_SAMP)
        try:
            out.append(fit_ratio(centres, y, np.full(N_SAMP, sigma_bin)))
        except Exception:
            pass
    out = np.array(out)
    frac = float((out > 2.0).mean())
    lo, med, hi = np.percentile(out, [16, 50, 84])
    rows.append(dict(profile=name, true_ratio=true_ratio, median_recovered=med,
                     p16=lo, p84=hi, frac_above_2=frac, ntrial=len(out)))
    print(f"{name:15s} true ratio {true_ratio:5.2f}  ->  recovered "
          f"{med:6.2f} [{lo:.2f}, {hi:.2f}]   above 2.0 in {frac:.0%} of trials")

df = pd.DataFrame(rows)
df.to_csv("/home/claude/rev/audit/k2_cadence_test.csv", index=False)
print("\nwrote k2_cadence_test.csv")
