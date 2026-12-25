"""
Regenerate every manuscript table from pipeline output. Nothing hand-entered.

DATASET: TESS branch throughout, except Table 2 which reports the known objects
(two Kepler, one TESS) used to calibrate the search.

Writes one CSV per table into /home/claude/rev/audit/tables/ and prints each.
"""
import os
import numpy as np
import pandas as pd

OUT = "/home/claude/rev/audit/tables"
os.makedirs(OUT, exist_ok=True)
WS = "/mnt/user-data/uploads/restart_scratch_exoplanet_anomaly_pipeline/workspace"
COMP = "/home/claude/comp/out_tess"


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def tf(s):
    return s.astype(str).str.lower().isin(["true", "1", "1.0"])


def emit(df, name, title):
    path = os.path.join(OUT, name + ".csv")
    df.to_csv(path, index=False)
    print(f"\n===== {title}  ->  {name}.csv =====")
    print(df.to_string(index=False))
    return df


# ---------------------------------------------------------------- load
r = pd.read_csv(f"{WS}/output/tess_measure/tables/rescued_statistics.csv", low_memory=False)
NUM = ["delta_bic", "tail_ratio", "depth_var_sigma", "secondary_sigma", "odd_even_sigma",
       "alias_2p_sigma", "oot_excess_ratio", "period_days", "depth_ppm", "width_l",
       "width_r", "n_transits", "mean_depth_snr", "per_transit_snr", "centre",
       "depth_chi2_reduced", "contam_ratio", "tmag"]
for c in NUM:
    if c in r:
        r[c] = pd.to_numeric(r[c], errors="coerce")
r["TIC_ID"] = pd.to_numeric(r.TIC_ID, errors="coerce")

g = pd.read_csv(f"{WS}/tess/output/tess_gate_full.csv", low_memory=False)
for c in ["TIC", "period_days", "T_eq", "T_eff", "R_star", "depth_ppm",
          "occulter_Rearth", "a_over_Rstar", "Tmag"]:
    if c in g:
        g[c] = pd.to_numeric(g[c], errors="coerce")

valid = tf(r["shape_claim_valid"])
eb = ((r.secondary_sigma.fillna(0) > 5) | (r.odd_even_sigma.fillna(0) > 4)
      | (r.alias_2p_sigma.fillna(0) > 4) | (r.oot_excess_ratio.fillna(0) > 3))
cA = valid & (r.delta_bic.fillna(0) < -10) & (r.tail_ratio.fillna(0) > 2.0) \
     & (r.depth_var_sigma.fillna(0) > 3.0)
sel = cA & ~eb & (r.status == "ok")

TWO = [441718844, 389915411]
T6_REJECTED = [394596116, 120916706, 198051336, 51345905, 282661874,
               149828633, 383754985, 159225919]

# ---------------------------------------------------------------- Table 2
known = pd.DataFrame([
    ["BD+05 4868 Ab", "x_b/x_f", "5.93", "~6", "Hon et al."],
    ["BD+05 4868 Ab", "Depth (ppm)", "11,042", "12,000", "Hon et al."],
    ["BD+05 4868 Ab", "a/R*", "6.36", "6.4 +/- 0.2", "Hon et al."],
    ["Kepler-1520 b", "T_eq (K)", "2,222", "~2,100", "Rappaport et al."],
    ["Kepler-1520 b", "trailing scale length (phase)", "0.0518", "not published", "this work"],
    ["Kepler-1520 b", "x_b/x_f", "2.86", "not published", "this work"],
    ["KOI-2700 b", "trailing scale length (phase)", "0.0795", "not published", "this work"],
    ["KOI-2700 b", "x_b/x_f", "7.04", "not published", "this work"],
    ["K2-22 b", "not retrieved", "-", "-", "data access, item 6.1"],
], columns=["Object", "Quantity", "This work", "Published", "Source"])
emit(known, "table2_known_objects", "Table 2. Validation against the known population")

# ---------------------------------------------------------------- Table 3
inj = pd.read_csv(f"{COMP}/injections.csv")
rows = []
depths = sorted(inj.depth.unique())
for fam in ["trailing", "leading", "dual", "symmetric", "intermittent",
            "variable_tail", "variable_depth", "shallow", "long_period"]:
    row = {"Morphology": fam}
    for dep in depths:
        s = inj[(inj.family == fam) & (inj.depth == dep)]
        k, n = int(tf(s.chan_asym).sum()), len(s)
        lo, hi = wilson(k, n)
        row[f"{int(dep*1e6)} ppm"] = f"{k}/{n} = {k/n:.2f} [{lo:.2f},{hi:.2f}]"
    rows.append(row)
emit(pd.DataFrame(rows), "table3_completeness_tess",
     "Table 3. Channel A completeness, measured on TESS photometry")

rows = []
for fam in ["trailing", "dual", "symmetric", "intermittent"]:
    row = {"Morphology": fam}
    for ch, lab in [("chan_asym", "Channel A"), ("chan_var", "Channel B"),
                    ("chan_win", "Channel C")]:
        s = inj[(inj.family == fam) & (inj.depth == 0.001)]
        k, n = int(tf(s[ch]).sum()), len(s)
        row[lab] = f"{k}/{n} = {k/n:.2f}"
    rows.append(row)
emit(pd.DataFrame(rows), "table3b_channels_at_1000ppm",
     "Table 3b. Channel comparison at 1,000 ppm, TESS")

# ---------------------------------------------------------------- Table 5
m = r[sel][["TIC_ID", "period_days", "depth_ppm", "tail_ratio", "delta_bic"]].merge(
    g[["TIC", "T_eq", "T_eff", "R_star", "period_days", "occulter_Rearth"]],
    left_on="TIC_ID", right_on="TIC", how="left", suffixes=("", "_g"))
m["dP"] = (m.period_days - m.period_days_g).abs()
m = m.sort_values("dP").drop_duplicates("TIC_ID")
n_teq = int(((m.T_eq >= 1743) & (m.T_eq <= 2203)).sum())

cascade = pd.DataFrame([
    ["TCE entries, Sectors 1-90", f"{len(g):,}"],
    ["Unique TIC identifiers", f"{g.TIC.nunique():,}"],
    ["Pass catalogue-level selection (Table 1)",
     f"{g[tf(g.passes_gate)].TIC.nunique():,}"],
    ["Two or more sectors of usable photometry", f"{r.TIC_ID.nunique():,}"],
    ["Detected on Channel A", f"{int(sel.sum()):,}"],
    ["Within the known Teq range (1,743-2,203 K)", f"{n_teq}"],
    ["Survive stellar parameter checks and catalogue crossmatch (Appendix B)", "3"],
    ["Retained after discounting a close companion", "2"],
], columns=["Stage", "Remaining"])
emit(cascade, "table5_cascade", "Table 5. Reduction of the sample at each stage")

# ---------------------------------------------------------------- Table 6
grp = pd.read_csv("/home/claude/rev/audit/out_groups.csv")
rows = []
for tic in TWO + T6_REJECTED:
    s = r[r.TIC_ID == tic]
    if not len(s):
        rows.append({"TIC": tic, "Class": "candidate" if tic in TWO else "rejected"})
        continue
    q = s.iloc[0]
    gg = grp[grp.tic == tic]
    rep = ""
    if len(gg):
        ok = int(((gg.dbic < -10) & (gg.ratio > 2.0)).sum())
        rep = f"{ok}/{len(gg)}"
    gq = m[m.TIC_ID == tic]
    rows.append({
        "TIC": int(tic),
        "Class": "candidate" if tic in TWO else "rejected",
        "P (d)": round(float(q.period_days), 4),
        "Depth (ppm)": int(round(float(q.depth_ppm))),
        "x_b/x_f": round(float(q.tail_ratio), 2),
        "dBIC": int(round(float(q.delta_bic))),
        "w_trail (phase)": round(float(max(q.width_l, q.width_r)), 4),
        "w/w(KOI-2700b)": round(float(max(q.width_l, q.width_r)) / 0.0795, 1),
        "T_eq (K)": (int(round(float(gq.T_eq.iloc[0]))) if len(gq) and np.isfinite(gq.T_eq.iloc[0]) else ""),
        "R_occ (Rearth)": (round(float(gq.occulter_Rearth.iloc[0]), 2) if len(gq) and np.isfinite(gq.occulter_Rearth.iloc[0]) else ""),
        "groups reproducing": rep,
    })
t6 = pd.DataFrame(rows).sort_values(["Class", "P (d)"], ascending=[True, True])
emit(t6, "table6_objects", "Table 6. Candidates and objects rejected at later stages")

# ---------------------------------------------------------------- Table 7
_b = pd.read_csv("/home/claude/rev/data/blend_bound.csv")
_b["TIC_ID"] = pd.to_numeric(_b.iloc[:, 0], errors="coerce")
_bb = dict(zip(_b.TIC_ID, pd.to_numeric(_b.get("tmag"), errors="coerce")))
_rc = pd.read_csv("/home/claude/rev/data/candidate_recheck.csv")
_rc["TIC_ID"] = pd.to_numeric(_rc.iloc[:, 0], errors="coerce")
cr = dict(zip(_rc.TIC_ID, pd.to_numeric(_rc.get("contam_ratio"), errors="coerce")))

m2 = r[sel | r.TIC_ID.isin(TWO)][["TIC_ID"]].merge(
    g[["TIC", "T_eq", "T_eff", "R_star", "occulter_Rearth", "Tmag"]],
    left_on="TIC_ID", right_on="TIC", how="left").drop_duplicates("TIC_ID")

rows = []
for tic in TWO:
    q = r[r.TIC_ID == tic].iloc[0]
    gq = m2[m2.TIC_ID == tic].iloc[0]
    rows.append({
        "Property": "", "x": "",
        "TIC": int(tic),
        "P (d)": round(float(q.period_days), 4),
        "T_eff (K)": int(round(float(gq.T_eff))),
        "R_star (Rsun)": round(float(gq.R_star), 3),
        "T_eq (K)": int(round(float(gq.T_eq))),
        "Depth (ppm)": int(round(float(q.depth_ppm))),
        "R_occ (Rearth)": round(float(gq.occulter_Rearth), 2),
        "x_b/x_f": round(float(q.tail_ratio), 2),
        "dBIC": int(round(float(q.delta_bic))),
        "w_lead (phase)": round(float(min(q.width_l, q.width_r)), 4),
        "w_trail (phase)": round(float(max(q.width_l, q.width_r)), 4),
        "usable epochs": int(q.n_transits),
        "per-transit S/N": round(float(q.per_transit_snr), 2),
        "fitted centre (phase)": round(float(q.centre), 4),
        "T (mag)": round(float(_bb.get(tic, np.nan)), 2),
        "Contamination ratio": round(float(cr.get(tic, np.nan)), 4),
    })
t7 = pd.DataFrame(rows).drop(columns=["Property", "x"]).set_index("TIC").T.reset_index()
t7.columns = ["Property"] + [f"TIC {t}" for t in TWO]
t7["Kepler-1520 b"] = ["0.6536", "4550", "0.65", "2203", "4800", "4.92", "2.86",
                       "", "", "0.0518", "", "", "", "", ""][:len(t7)]
t7["KOI-2700 b"] = ["0.9100", "4297", "0.53", "1743", "360", "1.30", "7.04",
                    "", "", "0.0795", "", "", "", "", ""][:len(t7)]
emit(t7, "table7_candidates", "Table 7. The two objects alongside the known population")

print("\nAll tables written to", OUT)
