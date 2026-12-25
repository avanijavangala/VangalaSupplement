"""
Item 8.3 -- quantitative blend bound for the nine candidate hosts.

For each host:
  1. Re-measure the folded dip depth from the cached light curve using the
     pipeline's own iterative detrend-and-fit (dusttail_rescue), so the depth
     used in the blend arithmetic is the pipeline's depth, not a transcription.
  2. Convert the ExoFOP TIC contamination ratio into the fraction of total
     aperture flux contributed by catalogued neighbours.
  3. Compute the eclipse depth a neighbour would need in order to produce the
     observed dip, and state whether that is astrophysically ordinary.

Blend arithmetic
----------------
TIC contamination ratio is defined as  C = F_neighbours / F_target  inside the
photometric aperture.  Hence the fraction of the TOTAL aperture flux coming
from neighbours is

    f_c = C / (1 + C)

If a neighbour contributing a flux fraction f of the total undergoes an
eclipse of its own fractional depth d_n, the dip seen in the blended aperture
light curve is

    d_obs = f * d_n     =>     d_n = d_obs / f

Taking f = f_c (i.e. attributing the whole catalogued contaminating flux to a
single eclipsing neighbour) gives the SHALLOWEST eclipse that can reproduce
the observation, i.e. the most permissive case for the blend hypothesis:

    d_n,min = d_obs * (1 + C) / C

A blend is excluded only if d_n,min > 1 (the neighbour would have to vanish
entirely and still not be deep enough).  Anything of order a percent is an
entirely ordinary eclipsing binary.
"""
import json
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/claude/rev")
os.environ["VALIDATED_ROOT"] = "/home/claude/rev"
import dusttail_rescue as R  # noqa: E402

# ExoFOP TIC contamination ratios, read off the pages supplied by the author.
CONTAM = {
    441718844: 0.030604,
    164298865: 0.083038,
    389925522: 0.128158,
    411934455: 0.126218,
    41110118:  0.078946,
    277752280: 0.004257,
    357097676: 0.027685,
    394596116: 0.126578,
    389915411: 0.027918,
}

# ExoFOP TESS magnitudes, for the record / Table 7 audit.
TMAG = {
    441718844: 11.9166,
    164298865: 10.4685,
    389925522: 10.9846,
    411934455: 10.9568,
    41110118:  11.7897,
    277752280: 10.3511,
    357097676: 12.0248,
    394596116: 11.4846,
    389915411: 12.8482,
}

rows = []
for tic in CONTAM:
    rec = {"tic": tic, "contam_ratio": CONTAM[tic], "tmag": TMAG[tic]}
    try:
        cached = R.load_cached_target(tic)
        if cached is None:
            rec["status"] = "no_cache"
            rows.append(rec)
            continue
        summary = cached.get("summary", {}) if isinstance(cached, dict) else {}
        period, epoch = R.period_epoch_for(tic, summary)
        res = R.iterative_detrend_and_fit(
            cached["time"], cached["raw_flux"], cached.get("flux_err"),
            period, epoch,
        )
        if res is None or res.get("fit") is None:
            rec["status"] = "fit_failed"
            rows.append(rec)
            continue
        fit = res["fit"]
        rec.update(
            status="ok",
            period_d=float(period),
            depth_ppm=float(fit.get("depth_ppm", np.nan)),
            tail_ratio=float(fit.get("tail_ratio", np.nan)),
            delta_bic=float(fit.get("delta_bic", np.nan)),
            preferred=fit.get("preferred"),
            width_l=float(fit.get("width_l", np.nan)),
            width_r=float(fit.get("width_r", np.nan)),
        )
    except Exception as exc:  # noqa: BLE001
        rec["status"] = f"error: {type(exc).__name__}: {exc}"
    rows.append(rec)

df = pd.DataFrame(rows)

# --- blend arithmetic -------------------------------------------------------
C = df["contam_ratio"]
df["f_neighbour"] = C / (1.0 + C)                    # fraction of total flux
df["d_obs_frac"] = df.get("depth_ppm", np.nan) * 1e-6
df["d_neighbour_req"] = df["d_obs_frac"] / df["f_neighbour"]
df["d_neighbour_req_pct"] = df["d_neighbour_req"] * 100.0
df["blend_excluded"] = df["d_neighbour_req"] > 1.0

cols = ["tic", "status", "tmag", "contam_ratio", "f_neighbour", "period_d",
        "depth_ppm", "tail_ratio", "delta_bic", "d_neighbour_req_pct",
        "blend_excluded"]
cols = [c for c in cols if c in df.columns]
out = df[cols].sort_values("tic")

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)
print(out.to_string(index=False, float_format=lambda v: f"{v:.6g}"))

df.to_csv("/home/claude/rev/blend_bound.csv", index=False)
print("\nwrote /home/claude/rev/blend_bound.csv")

ok = df[df["status"] == "ok"]
if len(ok):
    print(f"\nmeasured {len(ok)}/{len(df)} hosts")
    print(f"required neighbour eclipse depth: "
          f"min {ok['d_neighbour_req_pct'].min():.3g}%  "
          f"median {ok['d_neighbour_req_pct'].median():.3g}%  "
          f"max {ok['d_neighbour_req_pct'].max():.3g}%")
    print(f"hosts where a blend is arithmetically EXCLUDED "
          f"(required depth > 100%): {int(ok['blend_excluded'].sum())}")
