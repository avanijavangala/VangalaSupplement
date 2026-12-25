"""
Full pipeline-faithful re-measurement of the nine candidate hosts, plus the
item-8.3 blend bound.

Two things are produced:

(a) Channel reconstruction. Each host is re-measured with the pipeline's own
    measure_target() -- which refines the epoch, runs the iterative
    detrend-and-fit, the per-transit depth statistics, the odd/even and
    secondary-eclipse tests, the 2P alias test and the windowed detection --
    and the three detection channels and the EB veto are then applied exactly
    as _write_ranked_shortlist() applies them. This says which channel admitted
    each host and whether it still survives on re-measurement.

(b) Blend bound. The TIC contamination ratio C from ExoFOP is converted into
    the fraction of total aperture flux contributed by catalogued neighbours,
    f_c = C/(1+C). A neighbour contributing flux fraction f and eclipsing to
    its own fractional depth d_n produces an observed dip d_obs = f*d_n, so the
    shallowest eclipse that can reproduce the observation is

        d_n,min = d_obs / f_c = d_obs * (1+C)/C

    Attributing the entire catalogued contaminating flux to one eclipsing
    neighbour is the most permissive case for the blend hypothesis. The blend
    is excluded only if d_n,min > 1.
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
os.environ["VALIDATED_ROOT"] = "/home/claude/rev"
sys.path.insert(0, "/home/claude/rev")
import dusttail_rescue as R  # noqa: E402

CONTAM = {
    441718844: 0.030604, 164298865: 0.083038, 389925522: 0.128158,
    411934455: 0.126218, 41110118:  0.078946, 277752280: 0.004257,
    357097676: 0.027685, 394596116: 0.126578, 389915411: 0.027918,
}
TMAG = {
    441718844: 11.9166, 164298865: 10.4685, 389925522: 10.9846,
    411934455: 10.9568, 41110118:  11.7897, 277752280: 10.3511,
    357097676: 12.0248, 394596116: 11.4846, 389915411: 12.8482,
}

rows = []
for tic in sorted(CONTAM):
    print(f"[measure] TIC {tic}", flush=True)
    try:
        row = R.measure_target(tic, make_plot=False)
    except Exception as exc:  # noqa: BLE001
        row = dict(TIC_ID=tic, status=f"error: {type(exc).__name__}: {exc}")
    rows.append(row)

d = pd.DataFrame(rows)
d["TIC_ID"] = d["TIC_ID"].astype(int)

for c in ("delta_bic", "tail_ratio", "depth_var_sigma", "depth_ppm",
          "secondary_sigma", "odd_even_sigma", "oot_excess_ratio",
          "n_transits", "mean_depth_snr", "alias_2p_sigma",
          "best_window_snr", "active_fraction", "n_windows",
          "per_transit_snr", "median_depth_ppm", "sigma_transit_ppm"):
    if c in d:
        d[c] = pd.to_numeric(d[c], errors="coerce")

if "shape_claim_valid" not in d:
    d["shape_claim_valid"] = True

# ---- channel logic, copied from _write_ranked_shortlist ------------------
d["eb_flag"] = (
    (d.get("secondary_sigma", pd.Series(dtype=float)).fillna(0) > 5)
    | (d.get("odd_even_sigma", pd.Series(dtype=float)).fillna(0) > 4)
    | (d.get("alias_2p_sigma", pd.Series(dtype=float)).fillna(0) > 4)
    | (d.get("oot_excess_ratio", pd.Series(dtype=float)).fillna(0) > 3)
)
valid = d["shape_claim_valid"].fillna(False).astype(bool)
d["chan_asym"] = (valid
                  & (d.get("delta_bic").fillna(0) < -10)
                  & (d.get("tail_ratio").fillna(0) > 2.0)
                  & (d.get("depth_var_sigma").fillna(0) > 3.0))
d["chan_var"] = valid & (d.get("depth_var_sigma").fillna(0) > 5.0)
if "best_window_snr" in d.columns:
    d["chan_int"] = (valid
                     & (d.get("best_window_snr").fillna(0) >= 8.0)
                     & (d.get("active_fraction").fillna(1.0) < 0.8)
                     & (d.get("n_windows").fillna(0) >= 3))
else:
    d["chan_int"] = pd.Series(False, index=d.index)
d["survives"] = ((d["chan_asym"] | d["chan_var"] | d["chan_int"])
                 & (~d["eb_flag"]) & (d["status"] == "ok"))

# ---- blend bound ---------------------------------------------------------
d["contam_ratio"] = d["TIC_ID"].map(CONTAM)
d["tmag"] = d["TIC_ID"].map(TMAG)
d["f_neighbour"] = d["contam_ratio"] / (1.0 + d["contam_ratio"])
d["d_obs_frac"] = d["depth_ppm"] * 1e-6
d["d_neighbour_req_pct"] = 100.0 * d["d_obs_frac"] / d["f_neighbour"]
d["blend_excluded"] = d["d_neighbour_req_pct"] > 100.0

d.to_csv("/home/claude/rev/candidate_recheck.csv", index=False)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)

print("\n=== CHANNEL RECONSTRUCTION ===")
ch = ["TIC_ID", "status", "data_mode", "mean_depth_snr", "n_transits",
      "delta_bic", "tail_ratio", "depth_var_sigma", "per_transit_snr",
      "chan_asym", "chan_var", "chan_int", "eb_flag", "survives"]
print(d[[c for c in ch if c in d]].to_string(
    index=False, float_format=lambda v: f"{v:.4g}"))

print("\n=== EB VETO DETAIL ===")
eb = ["TIC_ID", "secondary_sigma", "odd_even_sigma", "alias_2p_sigma",
      "oot_excess_ratio", "eb_flag"]
print(d[[c for c in eb if c in d]].to_string(
    index=False, float_format=lambda v: f"{v:.4g}"))

print("\n=== ITEM 8.3  BLEND BOUND ===")
bl = ["TIC_ID", "tmag", "contam_ratio", "f_neighbour", "depth_ppm",
      "d_neighbour_req_pct", "blend_excluded"]
print(d[[c for c in bl if c in d]].to_string(
    index=False, float_format=lambda v: f"{v:.4g}"))

ok = d[d["status"] == "ok"]
print(f"\nmeasured ok: {len(ok)}/{len(d)}")
print(f"survive re-measurement under the pipeline's own channels: "
      f"{int(d['survives'].sum())}/{len(d)}")
if len(ok):
    r = ok["d_neighbour_req_pct"].dropna()
    if len(r):
        print(f"required neighbour eclipse depth: min {r.min():.3g}%  "
              f"median {r.median():.3g}%  max {r.max():.3g}%")
    print(f"hosts where a blend is arithmetically excluded: "
          f"{int(ok['blend_excluded'].fillna(False).sum())}")

with open("/home/claude/rev/candidate_recheck_summary.json", "w") as fh:
    json.dump({
        "n_measured_ok": int(len(ok)),
        "n_survive": int(d["survives"].sum()),
        "n_blend_excluded": int(ok["blend_excluded"].fillna(False).sum()),
        "per_target": d[[c for c in
                         ["TIC_ID", "status", "depth_ppm", "delta_bic",
                          "tail_ratio", "depth_var_sigma", "per_transit_snr",
                          "mean_depth_snr", "n_transits", "eb_flag",
                          "chan_asym", "chan_var", "chan_int", "survives",
                          "contam_ratio", "d_neighbour_req_pct",
                          "blend_excluded"] if c in d]
                       ].to_dict(orient="records"),
    }, fh, indent=2, default=str)
print("\nwrote candidate_recheck.csv and candidate_recheck_summary.json")
