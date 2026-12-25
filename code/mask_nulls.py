"""
Extra false-alarm calibration for reviewer item 1.2.

Runs both masks on real photometry with NO injected signal, at several trial
periods per host that are incommensurate with the host's own TCE period.
Any detection is by construction a false alarm, so the detection rate as a
function of threshold is the false-alarm rate for that mask.
"""
import sys, os, json, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("VALIDATED_ROOT", "/home/claude/rev/vp")
import dusttail_rescue as R
import mask_compare as MC

# irrational-ish multipliers, chosen to avoid low-order resonance with P
MULTS = [0.6180339887, 1.6180339887, 2.4142135624, 3.3027756377,
         0.7320508076, 1.7320508076, 2.2360679775, 2.7182818285]

out = []
hosts = sorted(os.path.basename(p)[1:-4]
               for p in glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                               "cache", "T[0-9]*.npz")))
for tic in hosts:
    try:
        rec = R.load_cached_target(tic)
        P, E = R.period_epoch_for(tic, rec["summary"])
        t = np.asarray(rec["time"], float)
        f = np.asarray(rec["raw_flux"], float)
        er = np.asarray(rec["flux_err_time"], float)
    except Exception as e:
        print(f"  {tic}: load failed ({type(e).__name__})", flush=True)
        continue
    n = 0
    for mult in MULTS:
        Pi = P * mult
        if Pi < 0.15 or Pi > 12.0:
            continue
        for label, fn in (("A", MC.run_mask_A), ("B", MC.run_mask_B)):
            try:
                fit = fn(t, f, er, Pi, E)
            except Exception:
                fit = None
            if fit and fit.get("tail_ratio") is not None:
                out.append(dict(tic=tic, mask=label, kind="null", depth=0.0,
                                inj_ratio=0.0, pmult=mult,
                                ratio=fit.get("tail_ratio"),
                                dbic=fit.get("delta_bic"),
                                depth_out=fit.get("depth_ppm")))
                n += 1
    print(f"  {tic}: {n} null runs", flush=True)
    json.dump(out, open("mask_nulls_results.json", "w"))
json.dump(out, open("mask_nulls_results.json", "w"))
print(f"\nwrote mask_nulls_results.json ({len(out)} rows)")
