"""
Reviewer item 5.6: freeze thresholds on development data before evaluating
held-out injections.

DATASET: the TESS injection grid, 900 injections over nine morphology families
and five depths (out_tess/injections.csv).

Protocol:
  1. Split the injections into a development half and an evaluation half,
     stratified by family and depth so both halves cover the grid evenly.
  2. On the DEVELOPMENT half only, scan the two Channel A thresholds
     (delta-BIC and tail-length ratio) and choose the pair that maximises
     recovery of the asymmetric families subject to a false-asymmetry rate of
     at most 5 per cent on the near-symmetric family, which stands in for an
     ordinary transit.
  3. Freeze that pair. Report recovery and false-asymmetry rate on the
     EVALUATION half, which was not used to choose anything.

The published thresholds (delta-BIC < -10, ratio > 2.0) are reported alongside,
evaluated on the same held-out half, so the two can be compared on equal terms.
"""
import numpy as np
import pandas as pd

INJ = "/home/claude/comp/out_tess/injections.csv"
SEED = 20261129
ASYM = ["trailing", "leading", "variable_tail", "variable_depth", "shallow"]
FALSE = ["symmetric"]
FAR_BUDGET = 0.05


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


d = pd.read_csv(INJ)
for c in ["delta_bic", "meas_ratio", "depth_var", "snr", "depth"]:
    d[c] = pd.to_numeric(d[c], errors="coerce")

rng = np.random.default_rng(SEED)
d["half"] = ""
for (fam, dep), idx in d.groupby(["family", "depth"]).groups.items():
    idx = np.array(list(idx))
    rng.shuffle(idx)
    cut = len(idx) // 2
    d.loc[idx[:cut], "half"] = "dev"
    d.loc[idx[cut:], "half"] = "eval"

print(f"injections: {len(d)}   dev: {int((d.half=='dev').sum())}   "
      f"eval: {int((d.half=='eval').sum())}")
print(f"asymmetric families: {ASYM}")
print(f"false-asymmetry family: {FALSE}   budget: {FAR_BUDGET:.0%}")
print()


def passes(sub, bic_t, ratio_t):
    return (sub.delta_bic < bic_t) & (sub.meas_ratio > ratio_t)


dev = d[d.half == "dev"]
dev_a = dev[dev.family.isin(ASYM)]
dev_f = dev[dev.family.isin(FALSE)]

best = None
for bic_t in [-5, -8, -10, -15, -20, -30, -50, -80, -120]:
    for ratio_t in [1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0]:
        tpr = float(passes(dev_a, bic_t, ratio_t).mean())
        far = float(passes(dev_f, bic_t, ratio_t).mean())
        if far <= FAR_BUDGET and (best is None or tpr > best[0]):
            best = (tpr, bic_t, ratio_t, far)

if best is None:
    raise SystemExit("no threshold pair met the false-alarm budget on development data")

tpr_dev, BIC_T, RATIO_T, far_dev = best
print("THRESHOLDS CHOSEN ON THE DEVELOPMENT HALF, THEN FROZEN")
print(f"   delta-BIC < {BIC_T}   tail-length ratio > {RATIO_T}")
print(f"   development recovery {tpr_dev:.3f}, development false-asymmetry {far_dev:.3f}")
print()

ev = d[d.half == "eval"]
ev_a = ev[ev.family.isin(ASYM)]
ev_f = ev[ev.family.isin(FALSE)]

rows = []
for lab, bt, rt in [("frozen (chosen on dev)", BIC_T, RATIO_T),
                    ("published (-10, 2.0)", -10, 2.0)]:
    k = int(passes(ev_a, bt, rt).sum()); n = len(ev_a)
    lo, hi = wilson(k, n)
    kf = int(passes(ev_f, bt, rt).sum()); nf = len(ev_f)
    flo, fhi = wilson(kf, nf)
    rows.append(dict(thresholds=lab, dbic=bt, ratio=rt,
                     recovery=f"{k}/{n} = {k/n:.3f} [{lo:.2f},{hi:.2f}]",
                     false_asymmetry=f"{kf}/{nf} = {kf/nf:.3f} [{flo:.2f},{fhi:.2f}]"))
res = pd.DataFrame(rows)
print("EVALUATED ON THE HELD-OUT HALF (used for nothing else)")
print(res.to_string(index=False))
print()

print("Held-out recovery by depth, frozen thresholds, trailing morphology only:")
for dep in sorted(d.depth.unique()):
    s = ev[(ev.family == "trailing") & (ev.depth == dep)]
    k, n = int(passes(s, BIC_T, RATIO_T).sum()), len(s)
    lo, hi = wilson(k, n)
    print(f"   {int(dep*1e6):5d} ppm   {k}/{n} = {k/n:.2f} [{lo:.2f},{hi:.2f}]")

res.to_csv("/home/claude/rev/audit/frozen_thresholds.csv", index=False)
d[["family", "depth", "half", "delta_bic", "meas_ratio"]].to_csv(
    "/home/claude/rev/audit/frozen_split.csv", index=False)
print("\nwrote frozen_thresholds.csv and frozen_split.csv")
