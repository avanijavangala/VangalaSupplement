"""
Reviewer item 9.3 — how well is the tail-length ratio actually determined?

Successive drafts of the manuscript quoted 8.54, 8.41 and 7.61 for
TIC 441718844, and re-measurement with epoch refinement gives 8.46. Treating
any of those as a determined value assumes the fit pins the ratio tightly.
This tests that assumption directly.

Method: take the binned folded profile and its per-bin uncertainties, draw
N realisations by perturbing each bin independently by its own uncertainty,
refit the two-sided generalized Gaussian to each realisation, and report the
distribution of the recovered tail-length ratio.

This is photometric uncertainty only. It is a LOWER bound on the true
uncertainty, because it holds the detrending, the mask and the epoch fixed;
the three-arm test in detrend_independent.py shows the method dependence on
top of this.
"""
import sys, os, json, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("VALIDATED_ROOT", "/home/claude/rev/vp")
import dusttail_rescue as R          # noqa: E402

NINE = [41110118, 164298865, 277752280, 357097676, 389915411,
        389925522, 394596116, 411934455, 441718844]


def profile_of(tic):
    rec = R.load_cached_target(tic)
    P, E = R.period_epoch_for(tic, rec["summary"])
    t = np.asarray(rec["time"], float)
    f = np.asarray(rec["raw_flux"], float)
    e = rec.get("flux_err_time")
    ok = np.isfinite(t) & np.isfinite(f)
    t, f = t[ok], f[ok]
    e = np.asarray(e, float)[ok] if e is not None else None
    E = R.refine_epoch(t, f, P, E)
    res = R.iterative_detrend_and_fit(t, f, e, P, E)
    if res is None:
        return None
    c, m, u, n = R.bin_folded(R.fold_phase(t, P, E), res["detrended"])
    k = np.isfinite(m) & np.isfinite(u) & (u > 0) & (n > 0)
    return c[k], m[k], u[k], res["fit"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ndraw", type=int, default=2000)
    ap.add_argument("--tics", nargs="*", type=int, default=NINE)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="mc_shape_results.json")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    out = {}
    for tic in a.tics:
        print(f"[mc] TIC {tic}", flush=True)
        try:
            prof = profile_of(tic)
        except Exception as exc:                       # noqa: BLE001
            print(f"   failed: {type(exc).__name__}: {exc}", flush=True)
            continue
        if prof is None:
            continue
        c, m, u, fit0 = prof
        ratios, dbics, depths, wmaxs = [], [], [], []
        for _ in range(a.ndraw):
            mm = m + rng.normal(0.0, u)
            try:
                f = R.fit_profile_pair(c, mm, u)
            except Exception:                           # noqa: BLE001
                continue
            r, db = f.get("tail_ratio"), f.get("delta_bic")
            if r is None or not np.isfinite(r):
                continue
            ratios.append(float(r))
            dbics.append(float(db) if db is not None else np.nan)
            depths.append(float(f.get("depth_ppm", np.nan)))
            wl, wr = f.get("width_l"), f.get("width_r")
            if wl and wr:
                wmaxs.append(float(max(wl, wr)))

        ratios = np.array(ratios)
        if ratios.size < 50:
            print("   too few successful refits", flush=True)
            continue
        q = lambda arr, p: float(np.percentile(arr, p))      # noqa: E731
        out[str(tic)] = dict(
            point=float(fit0.get("tail_ratio", np.nan)),
            n=int(ratios.size),
            ratio_med=q(ratios, 50), ratio_16=q(ratios, 16), ratio_84=q(ratios, 84),
            ratio_2p5=q(ratios, 2.5), ratio_97p5=q(ratios, 97.5),
            frac_above_2=float(np.mean(ratios > 2.0)),
            dbic_med=float(np.nanmedian(dbics)),
            frac_dbic_lt_m10=float(np.mean(np.array(dbics) < -10)),
            depth_med=float(np.nanmedian(depths)),
            depth_16=q(np.array(depths)[np.isfinite(depths)], 16),
            depth_84=q(np.array(depths)[np.isfinite(depths)], 84),
            wmax_med=(q(np.array(wmaxs), 50) if wmaxs else None),
        )
        o = out[str(tic)]
        print(f"   point {o['point']:.2f}   68% [{o['ratio_16']:.2f}, "
              f"{o['ratio_84']:.2f}]   95% [{o['ratio_2p5']:.2f}, "
              f"{o['ratio_97p5']:.2f}]   P(ratio>2)={o['frac_above_2']:.3f}",
              flush=True)
        json.dump(out, open(a.out, "w"), indent=2)

    json.dump(out, open(a.out, "w"), indent=2)
    print("\n=== tail-length ratio, photometric uncertainty only ===")
    print(f"{'TIC':>10s} {'point':>7s} {'median':>7s} {'68% interval':>18s} "
          f"{'P(>2)':>7s} {'P(dBIC<-10)':>12s}")
    for tic, o in out.items():
        print(f"{tic:>10s} {o['point']:7.2f} {o['ratio_med']:7.2f} "
              f"  [{o['ratio_16']:6.2f}, {o['ratio_84']:6.2f}] "
              f"{o['frac_above_2']:7.3f} {o['frac_dbic_lt_m10']:12.3f}")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
