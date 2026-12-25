"""Consolidated ExoFOP record for the nine candidate hosts, as supplied by the
author from the ExoFOP target pages (TIC v8.2, retrieved 2026-11-28).

Every value here is transcribed from an ExoFOP page and is citable. Columns
with None were blank on the page -- notably logg, mass, distance and luminosity
for TIC 41110118 and TIC 277752280, which matters because a TIC-derived
equilibrium temperature cannot be computed for those two from TIC data alone.
"""
import pandas as pd

REC = [
    # tic,        contam,    tmag,    teff,  teff_e,   rstar,   rstar_e,   logg,    mass,     dist,    gaia_dr3,             n_near, dr2_ne_dr3
    (441718844, 0.030604, 11.9166, 4023.00, 121.776, 0.640811, 0.065300, 4.62395, 0.630000,  99.3613, 1650560952670647296,  8, False),
    (164298865, 0.083038, 10.4685, 3945.00, 157.000, 0.619189, 0.018491, 4.63508, 0.603470,  50.5738, 6127872390891687424, None, False),
    (389925522, 0.128158, 10.9846, 4200.00, 122.657, 0.639466, 0.058251, 4.64598, 0.660000,  72.3442, 4656805959854095488, None, False),
    (411934455, 0.126218, 10.9568, 4563.00, 127.826, 1.002100, 0.076327, 4.29358, 0.720000, 135.6510, 3390473399943390848, None, False),
    (41110118,  0.078946, 11.7897, 4542.00, 175.000, 0.744620, 0.084279,    None,     None,     None, 5278581395956991488, None, False),
    (277752280, 0.004257, 10.3511, 4779.00, 178.000, 0.795705, 0.093933,    None,     None,     None, 6399157020821297024, None, False),
    (357097676, 0.027685, 12.0248, 3945.00, 157.000, 0.623593, 0.018423, 4.63140, 0.606926, 102.8180, 2149236548710013440, None, True),
    (394596116, 0.126578, 11.4846, 4327.83, 115.265, 0.672666, 0.055015, 4.61498, 0.680000, 103.4310, 6392726393923657728, None, False),
    (389915411, 0.027918, 12.8482, 4422.00, 129.961, 0.712050, 0.060442, 4.57315, 0.692000, 213.6070, 2151363416514816000, 11, False),
]

COLS = ["tic", "contam_ratio", "tmag", "teff_k", "teff_err", "rstar_rsun",
        "rstar_err", "logg", "mass_msun", "dist_pc", "gaia_dr3_source_id",
        "n_tic_within_1arcmin", "dr2_id_differs_from_dr3"]

df = pd.DataFrame(REC, columns=COLS)

# Every one of the nine: no TOI, no CTOI, no planet parameters, no stellar
# companions, no imaging, no spectroscopy, no time-series, no uploaded files.
for c in ("n_tois", "n_ctois", "n_planet_params", "n_stellar_companions",
          "n_imaging", "n_spectroscopy", "n_time_series", "n_files"):
    df[c] = 0

df.to_csv("/home/claude/rev/exofop_nine.csv", index=False)

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)
print(df[["tic", "tmag", "contam_ratio", "teff_k", "rstar_rsun", "logg",
          "mass_msun", "dist_pc"]].to_string(
    index=False, float_format=lambda v: f"{v:.6g}"))

print("\n--- host T_eff span of the nine ---")
print(f"min {df.teff_k.min():.0f} K   max {df.teff_k.max():.0f} K")
print(f"proposed window 3900-4800 K brackets this span with "
      f"{df.teff_k.min()-3900:.0f} K and {4800-df.teff_k.max():.0f} K to spare")

print("\n--- contamination ---")
print(f"median {df.contam_ratio.median():.4f}   "
      f"max {df.contam_ratio.max():.4f} (TIC {int(df.loc[df.contam_ratio.idxmax(),'tic'])})   "
      f"min {df.contam_ratio.min():.4f} (TIC {int(df.loc[df.contam_ratio.idxmin(),'tic'])})")
print(f"hosts with >7% contaminating flux: "
      f"{int((df.contam_ratio > 0.07).sum())}/9")

print("\n--- incomplete TIC entries (no logg/mass/distance) ---")
miss = df[df.logg.isna()]
print(", ".join(f"TIC {int(t)}" for t in miss.tic) if len(miss) else "none")

print("\nwrote /home/claude/rev/exofop_nine.csv")
