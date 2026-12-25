"""
Reviewer item 1.4 — does the iterative mask manufacture asymmetry?

Injects SYMMETRIC, constant-depth transits (w_l == w_r) into real TESS
photometry at a period incommensurate with the host's own TCE period, then
runs both masks. Any recovered signal that passes the asymmetry channel is by
construction a false asymmetry, because nothing asymmetric was injected.

Reported: the fraction of symmetric injections that pass the joint cut
(delta_BIC < -10 AND tail ratio > 2) under each mask, with Wilson intervals,
and the full distribution of recovered ratio and delta_BIC.

This is the denominator the paper needs: the rate at which real targets are
flagged is only meaningful against the rate at which a known-symmetric signal
is flagged by the same machinery.
"""
import sys, os, json, glob, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("VALIDATED_ROOT", "/home/claude/rev/vp")
import dusttail_rescue as R          # noqa: E402
import mask_compare as MC            # noqa: E402

DBIC_CUT, RATIO_CUT = -10.0, 2.0


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depths", nargs="*", type=float,
                    default=[200., 400., 800., 1600., 3200.])
    # symmetric widths spanning the real population (Kepler-1520 b 0.052,
    # KOI-2700 b 0.080) and a little either side
    ap.add_argument("--widths", nargs="*", type=float,
                    default=[0.015, 0.030, 0.050, 0.080])
    ap.add_argument("--pmult", type=float, default=1.6180339887)
    ap.add_argument("--g", type=float, default=1.0)
    ap.add_argument("--out", default="mask_symm_results.json")
    a = ap.parse_args()

    hosts = sorted(os.path.basename(p)[1:-4] for p in glob.glob(
        os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "cache", "T[0-9]*.npz")))
    recs = []
    for tic in hosts:
        try:
            rec = R.load_cached_target(tic)
            P, E = R.period_epoch_for(tic, rec["summary"])
            t = np.asarray(rec["time"], float)
            f0 = np.asarray(rec["raw_flux"], float)
            er = np.asarray(rec["flux_err_time"], float)
        except Exception as e:
            print(f"  {tic}: load failed ({type(e).__name__})", flush=True)
            continue
        Pi = P * a.pmult
        for d in a.depths:
            for w in a.widths:
                fi = MC.inject(t, f0, Pi, E, d / 1e6, w, w, a.g)   # w_l == w_r
                for label, fn in (("A", MC.run_mask_A), ("B", MC.run_mask_B)):
                    fit = fn(t, fi, er, Pi, E)
                    if not fit:
                        continue
                    ratio = fit.get("tail_ratio")
                    dbic = fit.get("delta_bic")
                    recs.append(dict(
                        tic=tic, mask=label, depth=d, width=w,
                        ratio=ratio, dbic=dbic,
                        depth_out=fit.get("depth_ppm"),
                        wl=fit.get("width_l"), wr=fit.get("width_r"),
                        false_asym=bool(ratio is not None and dbic is not None
                                        and dbic < DBIC_CUT
                                        and ratio > RATIO_CUT)))
        print(f"  {tic}: {sum(1 for r in recs if r['tic']==tic)} runs", flush=True)
        json.dump(recs, open(a.out, "w"))

    json.dump(recs, open(a.out, "w"))

    import pandas as pd
    d = pd.DataFrame(recs)
    print("\n=== FALSE-ASYMMETRY RATE on symmetric injections ===")
    print(f"(joint cut: delta_BIC < {DBIC_CUT} AND ratio > {RATIO_CUT})\n")
    for label in ("A", "B"):
        s = d[d["mask"] == label]
        k, n = int(s.false_asym.sum()), len(s)
        lo, hi = wilson(k, n)
        print(f"  mask {label}: {k}/{n} = {k/max(n,1):.4f}  "
              f"95% CI [{lo:.4f}, {hi:.4f}]")
    print("\n=== by injected depth ===")
    print(d.pivot_table(index="depth", columns="mask", values="false_asym",
                        aggfunc="mean").round(4).to_string())
    print("\n=== recovered tail ratio on symmetric input (should be ~1) ===")
    print(d.groupby("mask")["ratio"].describe()[
        ["count", "25%", "50%", "75%", "max"]].round(3).to_string())
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
