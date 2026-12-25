"""
Reviewer item 5.4 — signals generated independently of the fitted model.

The pipeline fits a two-sided generalized Gaussian. If the injections are also
generalized Gaussians, recovery is measured under a matched model and is
optimistic. This injects three dust-tail profiles whose functional forms are
NOT the fitted one:

  sublim     truncated quadratic rise and fall, a sharp-edged cloud with no
             exponential wing at all
  powerlaw   (1 + d/L)^-2.5 trailing density, the falloff expected when grain
             number density declines with distance behind the planet
  comatail   Gaussian coma centred on the planet plus a pure exponential tail,
             the two-component structure usually drawn for these objects

Each is injected at the depths the real objects actually have, and recovered
through the real pipeline. The difference between this recovery and the
matched-model recovery is the optimism in the published completeness.
"""
import sys, os, json, glob, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("VALIDATED_ROOT", "/home/claude/rev/vp")
import dusttail_rescue as R          # noqa: E402
import mask_compare as MC            # noqa: E402

LEAD = 0.004          # sharp leading edge, common to all three families
DBIC_CUT, RATIO_CUT = -10.0, 2.0


def prof_sublim(ph, depth, L):
    """Truncated quadratic: no exponential wing anywhere."""
    a = np.zeros_like(ph)
    lead = (ph < 0) & (ph > -LEAD)
    a[lead] = depth * (1.0 - (ph[lead] / LEAD) ** 2)
    tail = (ph >= 0) & (ph < L)
    a[tail] = depth * (1.0 - (ph[tail] / L) ** 2)
    return a


def prof_powerlaw(ph, depth, L):
    """(1 + d/L)^-2.5 trailing density."""
    a = np.zeros_like(ph)
    lead = (ph < 0) & (ph > -LEAD)
    a[lead] = depth * (1.0 - (ph[lead] / LEAD) ** 2)
    tail = ph >= 0
    a[tail] = depth * (1.0 + ph[tail] / L) ** -2.5
    return a


def prof_comatail(ph, depth, L):
    """Gaussian coma + exponential tail, two components."""
    coma = 0.45 * depth * np.exp(-0.5 * (ph / (0.35 * L)) ** 2)
    tail = np.where(ph >= 0, 0.55 * depth * np.exp(-ph / L), 0.0)
    return coma + tail


FAMILIES = {"sublim": prof_sublim,
            "powerlaw": prof_powerlaw,
            "comatail": prof_comatail}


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
    ap.add_argument("--scales", nargs="*", type=float, default=[0.02, 0.05, 0.08])
    ap.add_argument("--pmult", type=float, default=1.6180339887)
    ap.add_argument("--out", default="mask_physical_results.json")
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
        ph = R.fold_phase(t, Pi, E)
        for fam, fn_prof in FAMILIES.items():
            for d in a.depths:
                for L in a.scales:
                    fi = f0 * (1.0 - fn_prof(ph, d / 1e6, L))
                    for label, fn in (("A", MC.run_mask_A), ("B", MC.run_mask_B)):
                        fit = fn(t, fi, er, Pi, E)
                        if not fit:
                            continue
                        ratio, dbic = fit.get("tail_ratio"), fit.get("delta_bic")
                        recs.append(dict(
                            tic=tic, family=fam, mask=label, depth=d, scale=L,
                            ratio=ratio, dbic=dbic,
                            depth_out=fit.get("depth_ppm"),
                            wl=fit.get("width_l"), wr=fit.get("width_r"),
                            recovered=bool(ratio is not None and dbic is not None
                                           and dbic < DBIC_CUT
                                           and ratio > RATIO_CUT)))
        print(f"  {tic}: {sum(1 for r in recs if r['tic']==tic)} runs", flush=True)
        json.dump(recs, open(a.out, "w"))

    json.dump(recs, open(a.out, "w"))

    import pandas as pd
    d = pd.DataFrame(recs)
    print("\n=== RECOVERY under a MISMATCHED model (asymmetry channel) ===")
    for fam in FAMILIES:
        s = d[(d.family == fam) & (d["mask"] == "A")]
        k, n = int(s.recovered.sum()), len(s)
        lo, hi = wilson(k, n)
        print(f"  {fam:10s} {k:4d}/{n:4d} = {k/max(n,1):.3f}  "
              f"95% CI [{lo:.3f}, {hi:.3f}]")
    print("\n=== by depth, mask A ===")
    print(d[d["mask"] == "A"].pivot_table(index="depth", columns="family",
                                          values="recovered",
                                          aggfunc="mean").round(3).to_string())
    print("\n=== recovered scale lengths (compare: real objects 0.052, 0.080) ===")
    d["wmax"] = d[["wl", "wr"]].max(axis=1)
    print(d[d["mask"] == "A"].groupby("family")["wmax"].describe()[
        ["count", "25%", "50%", "75%"]].round(4).to_string())
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
