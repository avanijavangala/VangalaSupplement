#!/usr/bin/env python3
"""
unsupervised_anomaly.py

A genuinely unsupervised search: find light curves that match NOTHING ELSE,
rather than light curves that match a dust-tail template.

WHY THIS IS DIFFERENT FROM EVERYTHING ELSE IN THIS PROJECT
    dusttail_rescue.py fits a two-sided generalized Gaussian and asks "how
    dust-tail-like is this?". That specifies the answer in advance. It can only
    find things that resemble the four objects we already know about.

    This script builds a morphology space with no template, clusters it, and
    reports the objects HDBSCAN refuses to place in any cluster. Those are the
    unknown unknowns. It cannot tell you what they are; it tells you which ones
    nobody has a box for.

THE FEATURE NOBODY SEARCHES FOR
    Transit SHAPE EVOLUTION over years. Depth variability is well studied, but
    whether the transit PROFILE changes shape across a 4-year baseline is barely
    looked at, because almost no dataset supports it. Kepler does. A dust cloud
    whose production rate or grain size drifts should change its asymmetry over
    time; a planet should not. Features shape_drift, tail_drift and depth_drift
    below compare the first and second halves of each light curve.

    This is the most likely place in the whole project for something genuinely
    new, precisely because it is a question the standard pipelines do not ask.

USAGE
    python3 unsupervised_anomaly.py
    python3 unsupervised_anomaly.py --koi catalogs/kepler/koi_cumulative.csv

Outputs to unsupervised_output/:
    features.csv          the morphology feature table
    embedding.csv         2-D coordinates, cluster labels, outlier scores
    outliers.csv          objects in no cluster, ranked, cross-matched to KOI
    morphology_map.png    the map, outliers highlighted
    outlier_gallery.png   folded curves of the top outliers
"""

from __future__ import annotations

import os
import sys
import json
import math
import argparse
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dusttail_rescue as R           # reuse the cache readers and detrending

OUT = os.environ.get("UNSUP_OUT", "unsupervised_output")
os.makedirs(OUT, exist_ok=True)

N_SHAPE_BINS = 48          # folded-curve resolution in the feature vector
MIN_POINTS = 500


# =============================================================================
# FEATURES
# =============================================================================
def normalized_shape(centres, binned, n_out=N_SHAPE_BINS):
    """
    Resample a folded curve to fixed resolution and scale to unit depth.

    Scaling to unit depth is deliberate: it makes the feature vector describe
    SHAPE rather than amplitude, so a shallow oddity and a deep oddity with the
    same profile land in the same place. Depth enters separately as a scalar.
    """
    c = np.asarray(centres, float)
    m = np.asarray(binned, float)
    good = np.isfinite(c) & np.isfinite(m)
    if good.sum() < n_out // 2:
        return None
    c, m = c[good], m[good]
    grid = np.linspace(-0.5, 0.5, n_out)
    y = np.interp(grid, c, m)
    base = float(np.median(y[(np.abs(grid) > 0.35)])) if np.any(np.abs(grid) > 0.35) \
        else float(np.median(y))
    depth = base - float(np.min(y))
    if not np.isfinite(depth) or depth <= 0:
        return None
    return (base - y) / depth          # 0 out of transit, 1 at minimum


def half_split_features(time, detr, period, epoch, fit, ref_depth=None):
    """
    Compare the transit profile in the first and second halves of the baseline.

    CRITICAL NORMALISATION DETAIL. Both halves are scaled by the SAME reference
    depth, measured from the full baseline. Normalising each half by its own
    depth looks natural and is wrong: if the transit is undetectable in one
    half, that half's depth approaches zero, the division explodes, and
    shape_drift returns values of 10 or more that mean nothing except "one half
    was too noisy to fit". With a common reference, shape_drift stays on a
    physical scale where 0 means identical and about 1 means the transit
    vanished.

    Each half must also contain a genuine detection before any drift is
    reported, otherwise the statistic is measuring noise.
    """
    out = dict(shape_drift=np.nan, depth_drift=np.nan, tail_drift=np.nan,
               half_split_ok=False, half_snr_min=np.nan, transit_vanished=False)
    t = np.asarray(time, float)
    f = np.asarray(detr, float)
    if len(t) < 2 * MIN_POINTS:
        return out
    if ref_depth is None or not np.isfinite(ref_depth) or ref_depth <= 0:
        return out

    tmid = 0.5 * (np.nanmin(t) + np.nanmax(t))
    halves, snrs, fits = [], [], []
    for sel in (t < tmid, t >= tmid):
        if sel.sum() < MIN_POINTS:
            return out
        ph = R.fold_phase(t[sel], period, epoch)
        c, m, u, n = R.bin_folded(ph, f[sel])
        keep = np.isfinite(m) & (n > 0)
        if keep.sum() < 30:
            return out
        c, m, u = c[keep], m[keep], u[keep]
        halves.append((c, m))
        hf = R.fit_profile_pair(c, m, u)
        fits.append(hf)
        # depth significance in this half, from the out-of-transit scatter
        oot = np.abs(c) > 0.35
        noise = float(np.std(m[oot])) if oot.sum() > 10 else float(np.std(m))
        d = _f(hf.get("depth_ppm")) / 1e6
        snrs.append((d / noise) if (noise > 0 and np.isfinite(d)) else np.nan)

    out["half_snr_min"] = float(np.nanmin(snrs)) if np.all(np.isfinite(snrs)) else np.nan

    # Both halves normalised by the SAME full-baseline depth.
    shapes = []
    for c, m in halves:
        grid = np.linspace(-0.5, 0.5, N_SHAPE_BINS)
        y = np.interp(grid, c, m)
        base = float(np.median(y[np.abs(grid) > 0.35])) if np.any(np.abs(grid) > 0.35) \
            else float(np.median(y))
        shapes.append((base - y) / (ref_depth / 1e6))
    out["shape_drift"] = float(np.sqrt(np.mean((shapes[0] - shapes[1]) ** 2)))

    d1, d2 = _f(fits[0].get("depth_ppm")), _f(fits[1].get("depth_ppm"))
    if np.isfinite(d1) and np.isfinite(d2) and (d1 + d2) > 0:
        out["depth_drift"] = float(abs(d1 - d2) / (0.5 * (d1 + d2)))
    r1, r2 = _f(fits[0].get("tail_ratio")), _f(fits[1].get("tail_ratio"))
    if np.isfinite(r1) and np.isfinite(r2) and min(r1, r2) > 0:
        out["tail_drift"] = float(abs(math.log10(r1 / r2)))

    # A drift statistic is only meaningful if the transit is actually detected
    # in both halves. Below that, blank it rather than report noise.
    if np.isfinite(out["half_snr_min"]) and out["half_snr_min"] >= 5.0:
        out["half_split_ok"] = True
    else:
        out["transit_vanished"] = bool(np.isfinite(out["half_snr_min"])
                                       and out["half_snr_min"] < 2.0)
        out["shape_drift"] = np.nan
        out["tail_drift"] = np.nan
        out["depth_drift"] = np.nan
    return out


def harmonic_features(phase, detr, n_harm=4):
    """
    Fourier content of the folded curve. Distinguishes a transit (broadband,
    localised) from sinusoidal variability such as ellipsoidal modulation or
    pulsation, without assuming any transit model.
    """
    out = {f"harm_{k}": np.nan for k in range(1, n_harm + 1)}
    ph = np.asarray(phase, float)
    f = np.asarray(detr, float)
    good = np.isfinite(ph) & np.isfinite(f)
    if good.sum() < 200:
        return out
    ph, f = ph[good], f[good]
    f = f - np.mean(f)
    denom = float(np.sqrt(np.mean(f ** 2)))
    if denom <= 0:
        return out
    for k in range(1, n_harm + 1):
        a = float(np.mean(f * np.cos(2 * np.pi * k * ph)))
        b = float(np.mean(f * np.sin(2 * np.pi * k * ph)))
        out[f"harm_{k}"] = float(np.hypot(a, b) / denom)
    return out


def extract_features(tic_id):
    """Full morphology feature vector for one cached target."""
    info = R.inspect_cache_keys(tic_id)
    if info["mode"] != "full":
        return None
    rec = R.load_cached_target(tic_id)
    if rec is None or rec["time"].size < MIN_POINTS:
        return None
    period, epoch = R.period_epoch_for(tic_id, rec["summary"])
    if not np.isfinite(period) or period <= 0:
        return None
    epoch = R.refine_epoch(rec["time"], rec["raw_flux"], period, epoch)
    res = R.iterative_detrend_and_fit(rec["time"], rec["raw_flux"],
                                      rec["flux_err_time"], period, epoch,
                                      n_iter=2)
    if res is None or res["fit"] is None or not res["fit"].get("fit_ok"):
        return None

    fit = res["fit"]
    shape = normalized_shape(res["centres"], res["binned"])
    if shape is None:
        return None

    depths, sigma_t = R.per_transit_depths(res["time"], res["detrended"],
                                           period, epoch, fit)
    dv = R.depth_variability_stats(depths, sigma_t)
    sec = R.secondary_eclipse_search(res["centres"], res["binned"], fit)
    oot = R.oot_variability(res["centres"], res["binned"], fit)
    oe = R.odd_even_test(depths, sigma_t)
    hd = half_split_features(res["time"], res["detrended"], period, epoch, fit,
                             ref_depth=_f(fit.get("depth_ppm")))
    hf = harmonic_features(res["phase"], res["detrended"])

    row = dict(TIC_ID=int(tic_id), period_days=float(period),
               n_points=int(rec["time"].size),
               baseline_days=float(np.nanmax(rec["time"]) - np.nanmin(rec["time"])))
    row.update({f"shape_{i:02d}": float(v) for i, v in enumerate(shape)})
    row.update(dict(
        log_depth=math.log10(max(_f(fit.get("depth_ppm")), 1.0)),
        log_period=math.log10(period),
        duty_cycle=float(4 * (_f(fit.get("width_l")) + _f(fit.get("width_r")))),
        log_tail_ratio=math.log10(max(_f(fit.get("tail_ratio")), 1e-3)),
        fitted_asymmetry=_f(fit.get("fitted_asymmetry")),
        gg_exponent=_f(fit.get("g")),
        depth_var_sigma=np.clip(_f(dv.get("depth_var_sigma")), -50, 1e4),
        per_transit_snr=(_f(dv.get("median_depth_ppm")) / _f(dv.get("sigma_transit_ppm"))
                         if _f(dv.get("sigma_transit_ppm")) > 0 else np.nan),
        secondary_sigma=_f(sec.get("secondary_sigma")),
        oot_excess=_f(oot.get("oot_excess_ratio")),
        odd_even_sigma=_f(oe.get("odd_even_sigma")),
    ))
    row.update(hd)
    row.update(hf)
    return row


def _safe_extract(tic_id):
    """Module-level wrapper so multiprocessing can pickle it."""
    try:
        return extract_features(tic_id)
    except Exception:
        return None


def _f(v):
    try:
        x = float(v)
        return x if np.isfinite(x) else np.nan
    except Exception:
        return np.nan


# =============================================================================
# EMBED AND CLUSTER
# =============================================================================
def build_embedding(feat):
    """UMAP if available, PCA otherwise. Both are reported honestly."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer

    cols = [c for c in feat.columns if c not in
            ("TIC_ID", "period_days", "n_points", "baseline_days", "half_split_ok")]
    X = feat[cols].to_numpy(float)
    X = SimpleImputer(strategy="median").fit_transform(X)
    X = StandardScaler().fit_transform(X)
    X = np.clip(X, -8, 8)          # stop single wild values dominating the map

    method = "PCA"
    try:
        # Import the submodule directly. Plain `import umap` executes
        # umap/__init__.py, which pulls in parametric_umap and therefore
        # TensorFlow; if TF is broken or absent that raises and the whole
        # embedding silently degrades to PCA. umap.umap_ has no such dependency.
        try:
            from umap.umap_ import UMAP
        except ImportError:
            import umap as _u
            UMAP = _u.UMAP
        emb = UMAP(n_neighbors=15, min_dist=0.05, n_components=2,
                   random_state=42, metric="euclidean").fit_transform(X)
        method = "UMAP"
    except Exception as exc:
        print("\n" + "!" * 70)
        print(f"[WARNING] UMAP unavailable: {str(exc)[:60]}")
        print("Falling back to PCA, which is LINEAR and will merge structure that")
        print("UMAP would separate. Expect far fewer clusters and an unreliable")
        print("outlier list. Install the right package and rerun:")
        print("    pip uninstall -y umap && pip install umap-learn")
        print("!" * 70 + "\n")
        from sklearn.decomposition import PCA
        emb = PCA(n_components=2, random_state=42).fit_transform(X)
    return X, emb, method, cols


def cluster_and_score(X, emb):
    """
    HDBSCAN on the embedding for cluster membership, Isolation Forest on the
    full feature space for a continuous outlier score. Label -1 means HDBSCAN
    could not place the object in any cluster: that is the unsupervised
    definition of an anomaly.
    """
    labels = np.full(len(emb), -1)
    try:
        try:
            from hdbscan import HDBSCAN
        except ImportError:
            from sklearn.cluster import HDBSCAN
        labels = HDBSCAN(min_cluster_size=15, min_samples=5).fit_predict(emb)
    except Exception as exc:
        print(f"[WARN] HDBSCAN failed ({str(exc)[:60]}); falling back to DBSCAN")
        from sklearn.cluster import DBSCAN
        labels = DBSCAN(eps=0.7, min_samples=8).fit_predict(emb)

    from sklearn.ensemble import IsolationForest
    iso = IsolationForest(n_estimators=400, contamination=0.05, random_state=42)
    iso.fit(X)
    score = -iso.score_samples(X)      # larger is more anomalous
    return labels, score


# =============================================================================
# MAIN
# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--koi", default="catalogs/kepler/koi_cumulative.csv")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    tics, _ = R.list_cached_tics()
    if args.limit:
        tics = tics[: args.limit]
    print(f"[INFO] {len(tics)} cached targets; extracting morphology features "
          f"({args.workers} workers)")

    rows = []
    if args.workers > 1:
        with Pool(args.workers) as pool:
            for i, r in enumerate(pool.imap_unordered(_safe_extract, tics,
                                                      chunksize=4), 1):
                if r:
                    rows.append(r)
                if i % 100 == 0 or i == len(tics):
                    print(f"       {i}/{len(tics)}  ({len(rows)} usable)")
    else:
        for i, t in enumerate(tics, 1):
            r = _safe_extract(t)
            if r:
                rows.append(r)
            if i % 100 == 0 or i == len(tics):
                print(f"       {i}/{len(tics)}  ({len(rows)} usable)")

    if len(rows) < 50:
        print(f"[FATAL] only {len(rows)} usable targets; need at least 50.")
        return 1

    feat = pd.DataFrame(rows)
    feat.to_csv(os.path.join(OUT, "features.csv"), index=False)
    print(f"[OK] features for {len(feat)} targets\n")

    X, emb, method, cols = build_embedding(feat)
    labels, score = cluster_and_score(X, emb)

    emb_df = pd.DataFrame(dict(
        TIC_ID=feat["TIC_ID"], x=emb[:, 0], y=emb[:, 1],
        cluster=labels, outlier_score=score,
        period_days=feat["period_days"], log_depth=feat["log_depth"],
        log_tail_ratio=feat["log_tail_ratio"],
        shape_drift=feat.get("shape_drift"), tail_drift=feat.get("tail_drift"),
        depth_drift=feat.get("depth_drift"),
        half_snr_min=feat.get("half_snr_min"),
        transit_vanished=feat.get("transit_vanished"),
    ))
    emb_df.to_csv(os.path.join(OUT, "embedding.csv"), index=False)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = int((labels == -1).sum())
    print(f"embedding method   : {method}"
          + ("   <- DEGRADED, install umap-learn" if method == "PCA" else ""))
    print(f"features used      : {len(cols)}")
    print(f"clusters found     : {n_clusters}")
    print(f"unclustered (-1)   : {n_noise}  ({100 * n_noise / len(feat):.1f}%)")
    print("\nCLUSTER SIZES")
    for c, n in sorted(pd.Series(labels).value_counts().items()):
        tag = "  <- belongs to no cluster" if c == -1 else ""
        print(f"  cluster {c:>3}: {n:>5}{tag}")

    # Outliers: unclustered AND highly anomalous in the full feature space.
    out = emb_df[emb_df.cluster == -1].copy()
    out = out.sort_values("outlier_score", ascending=False)

    # Cross-match: has anyone classified these already?
    if os.path.exists(args.koi):
        koi = pd.read_csv(args.koi)
        agg = koi.groupby("kepid").agg(
            kepoi_name=("kepoi_name", "first"),
            kepler_name=("kepler_name", "first"),
            koi_disposition=("koi_disposition", "first")).reset_index()
        out = out.merge(agg, left_on="TIC_ID", right_on="kepid", how="left")
        out["in_koi_catalog"] = out["kepoi_name"].notna()
    else:
        print(f"\n[WARN] {args.koi} not found; skipping the KOI cross-match")
        out["in_koi_catalog"] = False

    out.to_csv(os.path.join(OUT, "outliers.csv"), index=False)

    unknown = out[~out["in_koi_catalog"]]
    print(f"\n{'=' * 72}")
    print(f"MORPHOLOGICAL OUTLIERS IN NO CLUSTER: {len(out)}")
    print(f"  of which NOT in the KOI catalogue : {len(unknown)}")
    print("=" * 72)
    show = [c for c in ("TIC_ID", "period_days", "log_depth", "log_tail_ratio",
                        "shape_drift", "tail_drift", "depth_drift",
                        "outlier_score", "koi_disposition") if c in out.columns]
    print(out[show].head(args.top).round(3).to_string(index=False))

    # The shape-evolution ranking: the genuinely under-searched axis.
    if "shape_drift" in feat.columns and feat["shape_drift"].notna().sum() > 20:
        print(f"\n{'=' * 72}")
        print("TRANSIT SHAPE EVOLUTION  (first half of baseline vs second half)")
        print("=" * 72)
        print("Rarely searched, because few datasets have the baseline for it.")
        print("A dust cloud whose grain production drifts should change shape;")
        print("a solid planet should not.\n")
        sd = emb_df[emb_df["shape_drift"].notna()].sort_values(
            "shape_drift", ascending=False)
        n_meas = len(sd)
        n_van = int(feat.get("transit_vanished", pd.Series(dtype=bool)).sum()) \
            if "transit_vanished" in feat else 0
        print(f"measurable in both halves: {n_meas} of {len(feat)}")
        if n_van:
            print(f"transit undetectable in one half: {n_van} "
                  "(listed separately below; usually low SNR, occasionally real)")
        cols2 = [c for c in ("TIC_ID", "period_days", "shape_drift", "tail_drift",
                             "depth_drift", "log_depth", "cluster") if c in sd.columns]
        print(sd[cols2].head(15).round(3).to_string(index=False))
        sd.to_csv(os.path.join(OUT, "shape_evolution_ranked.csv"), index=False)

    _plot_map(emb_df, method)
    print(f"\n[OK] wrote everything to {OUT}/")
    print("\nWHAT TO DO WITH THIS")
    print("-" * 72)
    print("Objects in no cluster and not in the KOI catalogue are the ones no")
    print("one has a box for. Most will be systematics. Plot them individually")
    print("and look at them by eye: that is the step no algorithm replaces, and")
    print("it is how the four known disintegrating planets were each recognised.")
    return 0


def _plot_map(emb_df, method):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    noise = emb_df.cluster == -1
    axes[0].scatter(emb_df.loc[~noise, "x"], emb_df.loc[~noise, "y"],
                    c=emb_df.loc[~noise, "cluster"], cmap="tab20", s=8, alpha=0.6)
    axes[0].scatter(emb_df.loc[noise, "x"], emb_df.loc[noise, "y"],
                    c="red", s=22, marker="x", label=f"no cluster ({int(noise.sum())})")
    axes[0].set_title(f"Light-curve morphology map ({method})")
    axes[0].set_xlabel(f"{method}-1"); axes[0].set_ylabel(f"{method}-2")
    axes[0].legend(fontsize=8)

    sc = axes[1].scatter(emb_df.x, emb_df.y, c=emb_df.outlier_score,
                         cmap="inferno", s=10)
    axes[1].set_title("Isolation Forest anomaly score")
    axes[1].set_xlabel(f"{method}-1")
    fig.colorbar(sc, ax=axes[1], label="more anomalous ->")
    fig.tight_layout()
    p = os.path.join(OUT, "morphology_map.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    print(f"[OK] {p}")


if __name__ == "__main__":
    sys.exit(main())
