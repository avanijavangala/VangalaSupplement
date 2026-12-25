"""
Items 9.6 and 4.4.

Figure 3 (9.6)  Regenerated extinction profile for TIC 441718844 from the
                corrected fit. Phase-unit abscissa, fitted reference phase
                marked and labelled with its value, and a second panel placing
                the fitted trailing scale length against the two known
                disintegrating planets measured with identical code.

Figure 8 (4.4)  Pass/fail exemplars for the independent-detrending test.
                TIC 441718844 keeps its asymmetry under all three arms;
                TIC 357097676 loses it entirely, the symmetric model winning
                under both the fixed mask and the independent detrender.

Colours are the Okabe-Ito colourblind-safe set and every series also carries a
distinct line style, so identity is never conveyed by colour alone and the
figures survive greyscale printing.
"""
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
os.environ["VALIDATED_ROOT"] = "/home/claude/rev"
sys.path.insert(0, "/home/claude/rev")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
from scipy.optimize import curve_fit     # noqa: E402
import dusttail_rescue as R              # noqa: E402

FIX_MASK = 0.10
WIN_DAYS = 0.5

OK = {"blue": "#0173B2", "orange": "#DE8F05", "green": "#029E73",
      "ink": "#1A1A1A", "grey": "#6E6E6E", "faint": "#C4C4C4"}

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300,
    "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 9,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
    "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "axes.edgecolor": OK["grey"], "axes.labelcolor": OK["ink"],
    "text.color": OK["ink"], "xtick.color": OK["grey"], "ytick.color": OK["grey"],
    "axes.grid": False, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.facecolor": "white",
})


# ----------------------------------------------------------------- detrending
def biweight_location(x, c=6.0, tol=1e-6, maxiter=10):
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
        mn = float(np.sum(w * x) / np.sum(w))
        if abs(mn - m) < tol * max(abs(m), 1e-12):
            m = mn
            break
        m = mn
    return float(m)


def biweight_detrend(time, flux, mask_in_transit, window_days=WIN_DAYS):
    time = np.asarray(time, float)
    flux = np.asarray(flux, float)
    oot = (~mask_in_transit) & np.isfinite(flux) & np.isfinite(time)
    if oot.sum() < 50:
        return None
    t_oot, f_oot = time[oot], flux[oot]
    half = 0.5 * window_days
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
    return np.where(bad, np.nan, flux / trend)


# ---------------------------------------------------------------------- fitting
def refit_params(phase, flux, flux_err=None):
    """Reproduce fit_profile_pair exactly but keep the parameter vectors, so the
    model curves can be drawn. Same p0, bounds and sigma handling as the
    pipeline."""
    phase = np.asarray(phase, float)
    flux = np.asarray(flux, float)
    good = np.isfinite(phase) & np.isfinite(flux)
    phase, flux = phase[good], flux[good]
    if flux_err is not None:
        flux_err = np.asarray(flux_err, float)[good]
        ok = np.isfinite(flux_err) & (flux_err > 0)
        flux_err = (None if ok.sum() < 5
                    else np.where(ok, flux_err, float(np.median(flux_err[ok]))))
    base0 = (float(np.nanmedian(flux[np.abs(phase) > 0.3]))
             if np.any(np.abs(phase) > 0.3) else float(np.nanmedian(flux)))
    depth0 = max(base0 - float(np.nanmin(flux)), 1e-6)
    centre0 = float(phase[int(np.nanargmin(flux))])
    if flux_err is not None:
        sigma = flux_err
    else:
        s = float(np.nanstd(flux))
        sigma = np.full_like(flux, s if (np.isfinite(s) and s > 0) else 1e-4)
    sigma = np.where(np.isfinite(sigma) & (sigma > 0), sigma, 1e-4)

    p_sym, _ = curve_fit(
        R.model_sym, phase, flux, p0=[base0, depth0, centre0, 0.03, 1.0],
        bounds=([base0 - 0.05, 0.0, -0.5, 1e-4, 0.15],
                [base0 + 0.05, 1.0, 0.5, 0.6, 6.0]),
        sigma=sigma, maxfev=40000)
    p_asym, _ = curve_fit(
        R.model_asym, phase, flux,
        p0=[p_sym[0], p_sym[1], p_sym[1], p_sym[2], p_sym[3], p_sym[3], p_sym[4]],
        bounds=([base0 - 0.05, 0.0, 0.0, -0.5, 1e-4, 1e-4, 0.15],
                [base0 + 0.05, 1.0, 1.0, 0.5, 0.6, 0.6, 6.0]),
        sigma=sigma, maxfev=60000)
    return p_sym, p_asym


def binned_fit(phase, detr):
    c, m, u, n = R.bin_folded(phase, detr)
    k = np.isfinite(m) & (n > 0)
    fit = R.fit_profile_pair(c[k], m[k], u[k])
    ps, pa = refit_params(c[k], m[k], u[k])
    return dict(c=c, m=m, u=u, n=n, k=k, fit=fit, p_sym=ps, p_asym=pa)


def arms(tic):
    """Binned profile, pipeline fit and parameter vectors for each arm."""
    rec = R.load_cached_target(tic)
    period, epoch = R.period_epoch_for(tic, rec["summary"])
    t, f = np.asarray(rec["time"], float), np.asarray(rec["raw_flux"], float)
    ok = np.isfinite(t) & np.isfinite(f)
    t, f = t[ok], f[ok]
    epoch = R.refine_epoch(t, f, period, epoch)
    ph = R.fold_phase(t, period, epoch)
    fixed = np.abs(ph) <= FIX_MASK
    out = {"period": float(period)}

    res = R.iterative_detrend_and_fit(t, f, rec["flux_err_time"], period, epoch)
    out["A"] = binned_fit(ph, res["detrended"])
    db, _ = R.pchip_detrend_masked(t, f, fixed, window_days=WIN_DAYS)
    out["B"] = binned_fit(ph, db)
    out["C"] = binned_fit(ph, biweight_detrend(t, f, fixed))
    return out


def sym_y(p, x):
    return R.model_sym(x, *p) - 1.0


def asym_y(p, x):
    return R.model_asym(x, *p) - 1.0


print("[fig] measuring TIC 441718844", flush=True)
a844 = arms(441718844)
print("[fig] measuring TIC 357097676", flush=True)
a676 = arms(357097676)

# consistency check: refit must reproduce the pipeline's derived quantities
for tag, dat in (("441718844", a844), ("357097676", a676)):
    for arm in "ABC":
        d = dat[arm]
        wl, wr = d["p_asym"][4], d["p_asym"][5]
        got = max(wl, wr) / min(wl, wr)
        exp = d["fit"]["tail_ratio"]
        flag = "ok" if abs(got - exp) / exp < 0.02 else "MISMATCH"
        print(f"  check {tag} arm {arm}: refit ratio {got:.3f} vs "
              f"pipeline {exp:.3f}  [{flag}]", flush=True)

# ===================== FIGURE 3 (item 9.6) ==============================
d = a844["A"]
fit, c, m, u, k = d["fit"], d["c"], d["m"], d["u"], d["k"]
phi0 = float(d["p_asym"][3])
wl, wr = float(d["p_asym"][4]), float(d["p_asym"][5])

fig, ax = plt.subplots(1, 2, figsize=(7.3, 3.0))

A = ax[0]
xlim = (phi0 - 0.40, phi0 + 0.40)
A.errorbar(c[k], 1e6 * (m[k] - 1.0), yerr=1e6 * u[k], fmt="o", ms=2.0,
           mfc=OK["ink"], mec="none", ecolor=OK["faint"], elinewidth=0.5,
           zorder=2)
xx = np.linspace(*xlim, 1400)
A.plot(xx, 1e6 * asym_y(d["p_asym"], xx), "-", lw=1.6, color=OK["blue"],
       zorder=4)
A.plot(xx, 1e6 * sym_y(d["p_sym"], xx), "--", lw=1.2, color=OK["orange"],
       zorder=3)
A.axvline(phi0, ls=":", lw=1.0, color=OK["grey"], zorder=1)
A.axhline(0, lw=0.5, color=OK["faint"], zorder=0)

# reserve clean space below the data for the scale-length annotations
ydat = 1e6 * (m[k] - 1.0)
lo, hi = float(np.nanmin(ydat)), float(np.nanmax(ydat))
span = hi - lo
y1 = lo - 0.17 * span          # leading scale-length arrow
y2 = lo - 0.37 * span          # trailing scale-length arrow
A.set_ylim(lo - 0.62 * span, hi + 0.20 * span)

# reference phase, marked at the top of the vertical line
A.text(phi0 - 0.014, hi + 0.12 * span, rf"$\varphi_0={phi0:+.4f}$",
       fontsize=7.5, color=OK["grey"], ha="right", va="center")

A.annotate("", xy=(phi0 - wl, y1), xytext=(phi0, y1),
           arrowprops=dict(arrowstyle="<->", lw=0.9, color=OK["blue"]))
A.text(phi0 - wl - 0.012, y1, rf"$x_{{\rm f}}={wl:.4f}$",
       ha="right", va="center", fontsize=7, color=OK["blue"])
A.annotate("", xy=(phi0, y2), xytext=(phi0 + wr, y2),
           arrowprops=dict(arrowstyle="<->", lw=0.9, color=OK["blue"]))
A.text(phi0 + wr + 0.012, y2, rf"$x_{{\rm b}}={wr:.4f}$",
       ha="left", va="center", fontsize=7, color=OK["blue"])

# direct curve labels, so no legend box is needed
xr = phi0 + 0.355
A.text(xr, lo - 0.06 * span, "asymmetric (6 par.)",
       ha="right", va="top", fontsize=7.5, color=OK["blue"])
A.text(xr, hi + 0.05 * span, "symmetric (5 par.)",
       ha="right", va="bottom", fontsize=7.5, color=OK["orange"])

A.text(0.025, 0.025,
       rf"$x_{{\rm b}}/x_{{\rm f}}={fit['tail_ratio']:.2f}$,  "
       rf"$\Delta\mathrm{{BIC}}={fit['delta_bic']:+.0f}$",
       transform=A.transAxes, fontsize=7.5, va="bottom", color=OK["ink"])
A.set_xlim(*xlim)
A.set_xlabel("orbital phase")
A.set_ylabel("relative flux  (ppm)")
A.set_title("(a)  TIC 441718844, corrected fit", loc="left")

B = ax[1]
for name, tid, col, ls in (("Kepler-1520 b", 12557548, OK["green"], "-."),
                           ("KOI-2700 b", 8639908, OK["orange"], "--")):
    z = np.load(f"/home/claude/rev/profile_{tid}.npz", allow_pickle=True)
    cc, mm, uu = z["centres"], z["binned"], z["unc"]
    kk = np.isfinite(mm)
    _ps, pa = refit_params(cc[kk], mm[kk], uu[kk])
    cen, w_l, w_r = float(pa[3]), float(pa[4]), float(pa[5])
    xx = np.linspace(cen - 0.40, cen + 0.40, 1400)
    y = asym_y(pa, xx)
    B.plot(xx - cen, y / abs(y.min()), ls, lw=1.5, color=col,
           label=rf"{name}  ($x_{{\rm b}}={max(w_l, w_r):.4f}$)")

xx = np.linspace(*xlim, 1400)
y = asym_y(d["p_asym"], xx)
B.plot(xx - phi0, y / abs(y.min()), "-", lw=2.0, color=OK["blue"],
       label=rf"TIC 441718844  ($x_{{\rm b}}={wr:.4f}$)")
B.axhline(0, lw=0.5, color=OK["faint"], zorder=0)
B.axvline(0, ls=":", lw=0.8, color=OK["grey"], zorder=0)
B.set_xlim(-0.38, 0.38)
B.set_ylim(-1.68, 0.26)
B.set_xlabel(r"orbital phase relative to $\varphi_0$")
B.set_ylabel("profile, normalised to unit depth")
B.set_title("(b)  against the known population", loc="left")
B.legend(loc="lower left", handlelength=2.2, borderaxespad=0.4)

fig.tight_layout()
fig.savefig("/home/claude/rev/Figure3_revised.png")
fig.savefig("/home/claude/rev/Figure3_revised.pdf")
plt.close(fig)
print("[fig] Figure3_revised written", flush=True)

# ===================== FIGURE 8 (item 4.4) ==============================
fig, ax = plt.subplots(1, 2, figsize=(7.3, 3.1))
style = {"A": ("-", OK["blue"], "A  published (iterated mask)"),
         "B": ("--", OK["orange"], r"B  fixed mask $|\varphi|\leq0.10$"),
         "C": (":", OK["green"], "C  independent detrender")}

for axis, (tic, dat, verdict) in zip(
        ax, [(441718844, a844, "asymmetry survives all three"),
             (357097676, a676, "asymmetry does not survive")]):
    f0 = float(dat["A"]["p_asym"][3])
    dA = dat["A"]
    axis.errorbar(dA["c"][dA["k"]] - f0, 1e6 * (dA["m"][dA["k"]] - 1.0),
                  yerr=1e6 * dA["u"][dA["k"]], fmt="o", ms=1.8,
                  mfc=OK["faint"], mec="none", ecolor=OK["faint"],
                  elinewidth=0.4, zorder=1)
    xx = np.linspace(f0 - 0.40, f0 + 0.40, 1400)
    for arm in "ABC":
        ls, col, lab = style[arm]
        dd = dat[arm]
        db = dd["fit"]["delta_bic"]
        pref = "asymmetric" if db < -10 else "symmetric"
        p = dd["p_asym"] if db < -10 else dd["p_sym"]
        y = asym_y(p, xx) if db < -10 else sym_y(p, xx)
        axis.plot(xx - f0, 1e6 * y, ls, lw=1.5, color=col, zorder=3,
                  label=(rf"{lab}" "\n"
                         rf"   $\Delta$BIC $={db:+.1f}$, "
                         rf"$x_{{\rm b}}/x_{{\rm f}}={dd['fit']['tail_ratio']:.2f}$"
                         rf" → {pref}"))
    axis.axhline(0, lw=0.5, color=OK["faint"], zorder=0)
    axis.axvline(0, ls=":", lw=0.8, color=OK["grey"], zorder=0)
    axis.set_xlim(-0.38, 0.38)
    axis.set_xlabel(r"orbital phase relative to $\varphi_0$")
    axis.set_ylabel("relative flux  (ppm)")
    axis.set_title(f"TIC {tic} — {verdict}", loc="left")
    axis.legend(loc="lower right", handlelength=2.2, labelspacing=0.7)

fig.tight_layout()
fig.savefig("/home/claude/rev/Figure8_exemplars.png")
fig.savefig("/home/claude/rev/Figure8_exemplars.pdf")
plt.close(fig)
print("[fig] Figure8_exemplars written", flush=True)
