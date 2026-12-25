"""
Reviewer item 7.9.

DATASET: TESS branch, the two objects of Table 7.

The reviewer's point is that a circular grazing transit with symmetric limb
darkening is V-shaped but symmetric, so it cannot by itself produce the observed
asymmetry. This script tests that quantitatively rather than conceding it in prose.

A quadratic limb-darkened transit is computed by direct numerical integration of
the stellar intensity over the occulted area, so no external transit package is
needed and the grazing regime (b near 1 + p) is handled without approximation:

    I(mu) = 1 - u1 (1 - mu) - u2 (1 - mu)^2 ,   mu = sqrt(1 - r^2)

Free parameters: p = Rp/R*, impact parameter b, phase offset, and a flux offset.
a/R* is fixed at the catalogue value. Limb-darkening coefficients are fixed at
values appropriate to the host effective temperature.

Three models are compared on the identical binned folded light curve:
    symmetric generalized Gaussian   (the pipeline's null)
    two-sided generalized Gaussian   (the pipeline's dust-tail model)
    limb-darkened grazing transit    (the reviewer's alternative)
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

sys.path.insert(0, "/home/claude/rev/code")
os.environ.setdefault("VALIDATED_ROOT", "/home/claude/rev/vp")
import dusttail_rescue as R  # noqa: E402

TARGETS = {
    441718844: dict(a_over_R=3.90, teff=4023),
    389915411: dict(a_over_R=3.49, teff=4422),
}
NGRID = 160          # integration grid across the planet disk


def limb_coeffs(teff):
    """Quadratic limb-darkening for the TESS band, K dwarfs."""
    if teff < 4200:
        return 0.52, 0.19
    if teff < 4800:
        return 0.48, 0.21
    return 0.44, 0.23


def occulted_fraction(z, p, u1, u2):
    """
    Fraction of total stellar flux blocked by a disk of radius p (stellar radii)
    whose centre is at projected distance z. Direct 2-D quadrature.
    """
    z = np.atleast_1d(np.asarray(z, float))
    # total flux of a quadratically limb-darkened disk
    total = np.pi * (1.0 - u1 / 3.0 - u2 / 6.0)
    out = np.zeros_like(z)
    # grid over the planet disk, centred on the planet
    g = np.linspace(-p, p, NGRID)
    gx, gy = np.meshgrid(g, g, indexing="ij")
    inside_planet = (gx ** 2 + gy ** 2) <= p ** 2
    da = (2.0 * p / (NGRID - 1)) ** 2
    gx_in, gy_in = gx[inside_planet], gy[inside_planet]
    for i, zi in enumerate(z):
        if zi >= 1.0 + p:
            continue
        rx = gx_in + zi
        rr2 = rx ** 2 + gy_in ** 2
        on_star = rr2 < 1.0
        if not on_star.any():
            continue
        mu = np.sqrt(1.0 - rr2[on_star])
        inten = 1.0 - u1 * (1.0 - mu) - u2 * (1.0 - mu) ** 2
        out[i] = inten.sum() * da
    return out / total


def grazing_curve(phase, p, b, dphi, a_over_R, u1, u2):
    ph = phase - dphi
    x = a_over_R * np.sin(2.0 * np.pi * ph)
    y = b * np.cos(2.0 * np.pi * ph)
    z = np.sqrt(x ** 2 + y ** 2)
    # only the near side transits
    far = np.cos(2.0 * np.pi * ph) < 0
    f = occulted_fraction(z, p, u1, u2)
    f[far] = 0.0
    return f


def gg(phase, centre, depth, w_l, w_r, g=2.0):
    d = phase - centre
    w = np.where(d < 0, w_l, w_r)
    return depth * np.exp(-np.power(np.abs(d) / np.maximum(w, 1e-6), g))


def bic(resid, unc, k):
    chi2 = float(np.sum((resid / unc) ** 2))
    n = len(resid)
    return chi2 + k * np.log(n), chi2


rows = []
for tic, meta in TARGETS.items():
    print(f"[7.9] TIC {tic}", flush=True)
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

    res = R.iterative_detrend_and_fit(t, f, e, P, E)
    ph = R.fold_phase(t, P, E)
    detr, _ = R.pchip_detrend_masked(t, f, np.abs(ph) <= 0.10, window_days=0.5)
    c, m, u, nb = R.bin_folded(ph, detr)
    k = np.isfinite(m) & np.isfinite(u) & (nb > 0) & (u > 0)
    c, m, u = c[k], m[k], u[k]
    y = 1.0 - m / np.nanmedian(m[np.abs(c) > 0.3])   # absorption, positive in transit
    n = len(c)
    u1, u2 = limb_coeffs(meta["teff"])
    print(f"   {n} bins, a/R* = {meta['a_over_R']}, u1,u2 = {u1},{u2}", flush=True)

    # ---- symmetric generalized Gaussian (3 free: centre, depth, width)
    def r_sym(q):
        return (gg(c, q[0], q[1], q[2], q[2]) - y) / u
    s0 = [0.0, float(np.nanmax(y)), 0.05]
    fs = least_squares(r_sym, s0, bounds=([-0.2, 0, 1e-3], [0.2, 1, 0.3]))
    bic_sym, chi_sym = bic(fs.fun * u, u, 3)

    # ---- two-sided generalized Gaussian (4 free)
    def r_asym(q):
        return (gg(c, q[0], q[1], q[2], q[3]) - y) / u
    a0 = [0.0, float(np.nanmax(y)), 0.03, 0.15]
    fa = least_squares(r_asym, a0, bounds=([-0.2, 0, 1e-3, 1e-3], [0.2, 1, 0.3, 0.35]))
    bic_asym, chi_asym = bic(fa.fun * u, u, 4)

    # ---- limb-darkened transit, two variants, both physical (no free scale)
    #   (a) unconstrained impact parameter
    #   (b) genuinely grazing: the planet disk overlaps the stellar limb, b > 1 - p
    def r_tr(q):
        p_, b_, dphi_ = q
        return (grazing_curve(c, p_, b_, dphi_, meta["a_over_R"], u1, u2) - y) / u

    def fit_transit(b_lo, b_hi, grazing):
        best_ = None
        for b_init in np.linspace(max(b_lo, 0.0) + 1e-3, min(b_hi, 1.4), 6):
            for p_init in (0.01, 0.02, 0.05, 0.10, 0.20, 0.35):
                if grazing and (b_init <= 1.0 - p_init):
                    continue
                try:
                    f_ = least_squares(
                        r_tr, [p_init, b_init, 0.0],
                        bounds=([1e-3, b_lo, -0.15], [0.6, b_hi, 0.15]),
                        max_nfev=600)
                except Exception:
                    continue
                if grazing and (f_.x[1] <= 1.0 - f_.x[0]):
                    continue
                if best_ is None or f_.cost < best_.cost:
                    best_ = f_
        return best_

    f_free = fit_transit(0.0, 1.4, grazing=False)
    f_graz = fit_transit(0.55, 1.4, grazing=True)
    bic_free, chi_free = bic(f_free.fun * u, u, 3)
    bic_graz, chi_graz = bic(f_graz.fun * u, u, 3)
    p_fit, b_fit, dphi_fit = f_graz.x
    pf_free, bf_free, dphif_free = f_free.x
    sc_fit = 1.0

    # residual asymmetry left by the grazing fit
    resid = y - grazing_curve(c, p_fit, b_fit, dphi_fit,
                              meta["a_over_R"], u1, u2)
    inn = np.abs(c - dphi_fit) < 0.25
    lead = resid[inn & (c < dphi_fit)]
    trail = resid[inn & (c > dphi_fit)]
    asym_resid = float(np.nansum(trail) - np.nansum(lead))
    asym_sig = asym_resid / float(np.sqrt(np.nansum(u[inn] ** 2)))

    print(f"   BIC  symmetric-GG {bic_sym:9.1f}   dust-tail {bic_asym:9.1f}   "
          f"transit(free b) {bic_free:9.1f}   transit(grazing) {bic_graz:9.1f}", flush=True)
    print(f"   free-b best fit : p={pf_free:.4f}  b={bf_free:.4f}", flush=True)
    print(f"   grazing best fit: p={p_fit:.4f}  b={b_fit:.4f}  "
          f"(b+p={b_fit+p_fit:.3f})", flush=True)
    print(f"   residual trailing-minus-leading after the grazing fit: "
          f"{asym_sig:.1f} sigma", flush=True)

    rows.append(dict(tic=tic, n_bins=n, u1=u1, u2=u2, a_over_R=meta["a_over_R"],
                     bic_symmetric=bic_sym, bic_dusttail=bic_asym,
                     bic_transit_freeb=bic_free, bic_transit_grazing=bic_graz,
                     free_p=pf_free, free_b=bf_free,
                     dbic_dusttail_minus_grazing=bic_asym - bic_graz,
                     dbic_dusttail_minus_freeb=bic_asym - bic_free,
                     dbic_dusttail_minus_symmetric=bic_asym - bic_sym,
                     graz_p=p_fit, graz_b=b_fit, graz_bplusp=b_fit + p_fit,
                     grazing_resid_asym_sigma=asym_sig))

df = pd.DataFrame(rows)
df.to_csv("/home/claude/rev/audit/grazing_model.csv", index=False)
print("\nwrote grazing_model.csv")
print(df.to_string(index=False, float_format=lambda v: f"{v:.5g}"))
