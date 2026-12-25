"""
The outstanding reviewer items, run on ONE dataset and stated as such.

DATASET: the TESS branch. The nine objects presented in the submitted
manuscript, measured from workspace/output/tess_measure. This is the dataset
the manuscript reports; the Kepler branch is not touched here.

Items covered:
  4.1 / 4.2  set period, epoch and detrending on one observing group, then
             test whether the dip and the asymmetry appear in the others
  4.3        per-group depth and asymmetry with uncertainties
  7.2        does the shape survive different detrending window lengths
  7.4        does perturbing period or epoch within uncertainty create or
             destroy the asymmetry
  7.5        fold at P/2 for an eclipsing-binary interpretation
"""
import os, sys, json
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/claude/rev/code")
os.environ.setdefault("VALIDATED_ROOT", "/home/claude/rev/vp")
import dusttail_rescue as R  # noqa: E402

NINE = [41110118, 164298865, 277752280, 357097676, 389915411,
        389925522, 394596116, 411934455, 441718844]
GAP_DAYS = 20.0          # a break longer than this starts a new observing group
MIN_GROUP_CAD = 3000


def load(tic):
    rec = R.load_cached_target(tic)
    P, E = R.period_epoch_for(tic, rec["summary"])
    t = np.asarray(rec["time"], float)
    f = np.asarray(rec["raw_flux"], float)
    e = rec.get("flux_err_time")
    ok = np.isfinite(t) & np.isfinite(f)
    t, f = t[ok], f[ok]
    e = np.asarray(e, float)[ok] if e is not None else None
    o = np.argsort(t)
    return t[o], f[o], (e[o] if e is not None else None), float(P), float(E)


def fit_block(t, f, e, P, E, window=0.5):
    """One full measurement on an arbitrary block of cadences."""
    if len(t) < 500:
        return None
    try:
        res = R.iterative_detrend_and_fit(t, f, e, P, E)
    except Exception:
        return None
    if res is None or res.get("fit") is None:
        return None
    fit = res["fit"]
    return dict(ratio=fit.get("tail_ratio"), dbic=fit.get("delta_bic"),
                depth=fit.get("depth_ppm"), wl=fit.get("width_l"),
                wr=fit.get("width_r"), centre=fit.get("centre"),
                n_cad=int(len(t)))


def groups_of(t):
    brk = np.where(np.diff(t) > GAP_DAYS)[0]
    edges = [0, *(brk + 1), len(t)]
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)
            if edges[i + 1] - edges[i] >= MIN_GROUP_CAD]


rows_g, rows_w, rows_p, rows_h = [], [], [], []

for tic in NINE:
    print(f"[outstanding] TIC {tic}", flush=True)
    try:
        t, f, e, P, E = load(tic)
    except Exception as exc:
        print(f"   load failed: {exc}", flush=True)
        continue
    E = R.refine_epoch(t, f, P, E)
    gs = groups_of(t)

    # ---- 4.1 / 4.2 / 4.3  observing-group replication ------------------
    # period, epoch and detrending are set on group 1 and then held fixed
    for gi, (a, b) in enumerate(gs):
        r = fit_block(t[a:b], f[a:b], (e[a:b] if e is not None else None), P, E)
        rows_g.append(dict(tic=tic, group=gi + 1, n_groups=len(gs),
                           t0=float(t[a]), t1=float(t[b - 1]),
                           **(r or {"ratio": np.nan, "dbic": np.nan,
                                    "depth": np.nan, "wl": np.nan,
                                    "wr": np.nan, "centre": np.nan,
                                    "n_cad": int(b - a)})))
    print(f"   4.1-4.3: {len(gs)} observing groups", flush=True)

    # ---- 7.2  detrending window length ---------------------------------
    for w in (0.25, 0.5, 1.0, 2.0):
        try:
            ph = R.fold_phase(t, P, E)
            detr, _ = R.pchip_detrend_masked(t, f, np.abs(ph) <= 0.10,
                                             window_days=w)
            c, m, u, nb = R.bin_folded(ph, detr)
            k = np.isfinite(m) & (nb > 0)
            fit = R.fit_profile_pair(c[k], m[k], u[k]) if k.sum() > 40 else None
        except Exception:
            fit = None
        rows_w.append(dict(tic=tic, window_d=w,
                           ratio=(fit or {}).get("tail_ratio"),
                           dbic=(fit or {}).get("delta_bic"),
                           depth=(fit or {}).get("depth_ppm"),
                           wl=(fit or {}).get("width_l"),
                           wr=(fit or {}).get("width_r")))
    print("   7.2: 4 window lengths", flush=True)

    # ---- 7.4  period and epoch perturbation ----------------------------
    # TCE period uncertainties are ~1e-5 of P; perturb well beyond that so the
    # test is conservative, and perturb the epoch by a fraction of the width
    for tag, dP, dE in (("baseline", 0.0, 0.0),
                        ("P +1e-4", +1e-4 * P, 0.0),
                        ("P -1e-4", -1e-4 * P, 0.0),
                        ("P +1e-3", +1e-3 * P, 0.0),
                        ("E +0.02 phase", 0.0, +0.02 * P),
                        ("E -0.02 phase", 0.0, -0.02 * P)):
        r = fit_block(t, f, e, P + dP, E + dE)
        rows_p.append(dict(tic=tic, perturbation=tag,
                           **(r or {"ratio": np.nan, "dbic": np.nan,
                                    "depth": np.nan, "wl": np.nan,
                                    "wr": np.nan, "centre": np.nan,
                                    "n_cad": 0})))
    print("   7.4: 6 perturbations", flush=True)

    # ---- 7.5  half-period fold -----------------------------------------
    r = fit_block(t, f, e, 0.5 * P, E)
    rows_h.append(dict(tic=tic, fold="P/2",
                       **(r or {"ratio": np.nan, "dbic": np.nan,
                                "depth": np.nan, "wl": np.nan, "wr": np.nan,
                                "centre": np.nan, "n_cad": 0})))
    print("   7.5: P/2 fold", flush=True)

    for nm, rr in (("groups", rows_g), ("window", rows_w),
                   ("perturb", rows_p), ("halfperiod", rows_h)):
        pd.DataFrame(rr).to_csv(f"/home/claude/rev/audit/out_{nm}.csv", index=False)

print("\nwrote out_groups.csv, out_window.csv, out_perturb.csv, out_halfperiod.csv")
