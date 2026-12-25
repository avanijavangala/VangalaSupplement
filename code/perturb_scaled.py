"""
Reviewer item 7.4, done properly.

DATASET: the TESS branch, the nine objects presented in the submitted manuscript.

The first pass perturbed the period by a fixed 1e-4 relative. For an object with
3,000 observed cycles that accumulates 0.3 in phase over the baseline, which
destroys any fold regardless of whether the signal is real, so it cannot answer
the reviewer's question.

The catalogue carries no period uncertainty, so the perturbation is scaled here
to the accumulated phase drift it produces over the actual observing baseline:

    drift = (dP / P) * (T_span / P)

and dP is chosen per object so that drift is a stated fraction of the fitted
transit width. A period good enough to produce the reported fold must be good to
better than drift ~ width; drift = 0.1 * width is therefore comfortably inside
any uncertainty consistent with the detection itself.

Epoch perturbations are scaled the same way, as a fraction of the fitted width
rather than of the period.
"""
import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/claude/rev/code")
os.environ.setdefault("VALIDATED_ROOT", "/home/claude/rev/vp")
import dusttail_rescue as R  # noqa: E402

NINE = [41110118, 164298865, 277752280, 357097676, 389915411,
        389925522, 394596116, 411934455, 441718844]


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


def fit(t, f, e, P, E):
    try:
        res = R.iterative_detrend_and_fit(t, f, e, P, E)
    except Exception:
        return None
    if res is None or res.get("fit") is None:
        return None
    k = res["fit"]
    return dict(ratio=k.get("tail_ratio"), dbic=k.get("delta_bic"),
                depth=k.get("depth_ppm"),
                width=max(float(k.get("width_l") or np.nan),
                          float(k.get("width_r") or np.nan)))


rows = []
for tic in NINE:
    print(f"[7.4] TIC {tic}", flush=True)
    t, f, e, P, E = load(tic)
    E = R.refine_epoch(t, f, P, E)
    base = fit(t, f, e, P, E)
    if base is None:
        print("   baseline fit failed", flush=True)
        continue
    span = float(t[-1] - t[0])
    ncyc = span / P
    w = base["width"]                       # fitted width, in phase
    # dP such that accumulated drift over the baseline equals frac * w
    def dP_for(frac):
        return frac * w * P / ncyc
    print(f"   span={span:.1f} d  cycles={ncyc:.0f}  width={w:.4f}  "
          f"dP(0.1w)={dP_for(0.1):.3e} d", flush=True)

    tests = [("baseline", 0.0, 0.0, 0.0)]
    for frac in (0.1, 0.3, 1.0):
        tests.append((f"P: drift {frac:g}w", +dP_for(frac), 0.0, frac))
        tests.append((f"P: drift -{frac:g}w", -dP_for(frac), 0.0, frac))
    for frac in (0.1, 0.3, 1.0):
        tests.append((f"E shift {frac:g}w", 0.0, +frac * w * P, frac))

    for tag, dP, dE, frac in tests:
        r = fit(t, f, e, P + dP, E + dE)
        rows.append(dict(tic=tic, test=tag, frac=frac, P=P, span_d=span,
                         n_cycles=ncyc, width_base=w, dP=dP, dE=dE,
                         **(r or {"ratio": np.nan, "dbic": np.nan,
                                  "depth": np.nan, "width": np.nan})))
        pd.DataFrame(rows).to_csv("/home/claude/rev/audit/out_perturb_scaled.csv",
                                  index=False)

print("\nwrote out_perturb_scaled.csv")
