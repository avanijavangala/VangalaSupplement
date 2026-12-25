#!/usr/bin/env python3
"""
cache_controls.py

Downloads the three known disintegrating planets that are NOT in TESS and writes
them into the same npz format dusttail_rescue.py reads. Your existing pipeline
hardcodes mission="TESS" in validated_download_collection, so it cannot fetch
these; this is the one small piece that has to bypass it.

    Kepler-1520 b   KIC 12557548     P = 0.6535538 d
    KOI-2700 b      KIC 8639908      P = 0.9100258 d
    K2-22 b         EPIC 201637175   P = 0.3810695 d

Together with BD+05 4868 Ab (TIC 466376085), already in your cache, these are the
complete known population. Recovering all four with no target-specific tuning is
what makes a null result defensible: it demonstrates the search would have found
a disintegrating planet had one been present.

This is a SMALL download, three targets. Not the 12-day problem.

    python3 cache_controls.py
    python3 dusttail_rescue.py restats --plots 10
    python3 dusttail_rescue.py vet

Then read the vetting report for the three control IDs. All three should show a
high tail ratio and strong depth variability. Note that these are much shallower
than BD+05 4868 Ab (transit depths of ~0.5% or less rather than 1.2%), so they
are the harder end of the detection problem and the more informative test.
"""

from __future__ import annotations

import os
import json
import numpy as np

VALIDATED_ROOT = os.environ.get("VALIDATED_ROOT", "validated_pipeline_v2")
CACHE = os.path.join(VALIDATED_ROOT, "cache")
os.makedirs(CACHE, exist_ok=True)

# The cache filenames use a TIC_<id> convention. For these Kepler/K2 objects the
# id is the KIC or EPIC number, not a TIC. It is only a label for bookkeeping.
CONTROLS = [
    dict(label=12557548,  target="KIC 12557548",   mission="Kepler",
         period=0.6535538,  name="Kepler-1520 b"),
    dict(label=8639908,   target="KIC 8639908",    mission="Kepler",
         period=0.9100258,  name="KOI-2700 b"),
    dict(label=201637175, target="EPIC 201637175", mission="K2",
         period=0.3810695,  name="K2-22 b"),
]


# Some HLSP products returned by a bare search are not usable light curves and
# make download_all() fail for the whole target. K2VARCAT is a variability
# catalogue, not photometry, and it is what broke the K2-22 b download.
BAD_AUTHORS = {"K2VARCAT", "K2SC"}

# Preferred product families, in order. Restricting the author avoids pulling
# every HLSP at once, which is both slow and fragile.
AUTHOR_ORDER = {
    "Kepler": ["Kepler", None],
    "K2": ["K2", "K2SFF", "EVEREST", None],
}


def _list_products(target, mission):
    """Show what actually exists for this target. Useful when a download fails."""
    from lightkurve import search_lightcurve
    try:
        res = search_lightcurve(target, mission=mission)
    except Exception as exc:
        print(f"   search failed: {exc}")
        return
    if len(res) == 0:
        print("   no products found at all")
        return
    tbl = res.table
    auth = tbl["author"] if "author" in tbl.colnames else ["?"] * len(tbl)
    from collections import Counter
    print("   available products:", dict(Counter([str(a) for a in auth])))


def fetch(spec):
    """
    Download light curves one product at a time, tolerating individual failures.

    download_all() is all-or-nothing: a single bad product kills the target. Here
    each product is fetched separately and failures are skipped, so one broken
    HLSP cannot cost you the whole object.
    """
    from lightkurve import search_lightcurve, LightCurveCollection

    errors = []
    for author in AUTHOR_ORDER.get(spec["mission"], [None]):
        try:
            kwargs = {"mission": spec["mission"]}
            if author is not None:
                kwargs["author"] = author
            res = search_lightcurve(spec["target"], **kwargs)
        except Exception as exc:
            errors.append(f"search author={author}: {str(exc)[:80]}")
            continue
        if len(res) == 0:
            continue

        good = []
        for i in range(len(res)):
            one = res[i]
            try:
                a = str(one.table["author"][0]) if "author" in one.table.colnames else ""
            except Exception:
                a = ""
            if a.upper() in BAD_AUTHORS:
                continue
            try:
                lc = one.download()
                if lc is not None and len(lc) > 0:
                    good.append(lc)
            except Exception as exc:
                errors.append(f"product {i} ({a}): {str(exc)[:60]}")
                continue

        if good:
            print(f"   author={author or 'any'}: {len(good)}/{len(res)} products downloaded")
            return LightCurveCollection(good)

    print("   nothing usable. diagnostics:")
    _list_products(spec["target"], spec["mission"])
    for e in errors[:6]:
        print(f"     - {e}")
    raise RuntimeError(f"no usable light curves for {spec['target']}")


def to_arrays(coll):
    """
    Normalise each segment by its own median, then concatenate.

    Done manually rather than via stitch() because stitch() can fail on mixed
    product families, and because per-segment normalisation is what keeps
    quarter-to-quarter offsets from dominating the folded curve.
    """
    ts, fs, es = [], [], []
    for lc in coll:
        try:
            t = np.asarray(lc.time.value, dtype=float)
            f = np.asarray(lc.flux.value, dtype=float)
            try:
                e = np.asarray(lc.flux_err.value, dtype=float)
            except Exception:
                e = np.full_like(f, np.nan)
        except Exception:
            continue
        ok = np.isfinite(t) & np.isfinite(f)
        if ok.sum() < 50:
            continue
        t, f, e = t[ok], f[ok], e[ok]
        med = float(np.nanmedian(f))
        if not np.isfinite(med) or med == 0:
            continue
        ts.append(t); fs.append(f / med); es.append(e / med)

    if not ts:
        return np.array([]), np.array([]), np.array([])
    t = np.concatenate(ts); f = np.concatenate(fs); e = np.concatenate(es)
    order = np.argsort(t)
    return t[order], f[order], e[order]


def write_cache(label, t, f, e, period, name):
    npz = os.path.join(CACHE, f"TIC_{label}_validated.npz")
    js = os.path.join(CACHE, f"TIC_{label}_summary.json")
    n = len(t)
    np.savez_compressed(
        npz,
        time=t, raw_flux=f, trend=np.ones(n), detrended_time_flux=f,
        flux_err_time=e, sector_time=np.zeros(n),
        phase=np.zeros(n), flux=f, flux_err=e, sector=np.array([0]),
        local_centers=np.zeros(256), local_flux=np.zeros(256),
        local_unc=np.zeros(256), local_count=np.zeros(256),
        vector=np.zeros(256),
    )
    with open(js, "w", encoding="utf-8") as fh:
        json.dump({"TIC_ID": int(label), "object_name": name,
                   "period_days": float(period), "epoch": float(t[0]),
                   "n_points": int(n), "control_target": True}, fh, indent=2)
    return npz


def main():
    print(f"writing into {CACHE}\n")
    ok = 0
    for spec in CONTROLS:
        print(f"[{spec['name']}]  {spec['target']}  P = {spec['period']} d")
        try:
            coll = fetch(spec)
            t, f, e = to_arrays(coll)
            if len(t) < 500:
                print(f"   only {len(t)} usable points, skipping\n")
                continue
            p = write_cache(spec["label"], t, f, e, spec["period"], spec["name"])
            span = float(np.nanmax(t) - np.nanmin(t))
            print(f"   {len(t)} points, {span:.1f} d baseline")
            print(f"   wrote {os.path.basename(p)}\n")
            ok += 1
        except Exception as exc:
            print(f"   FAILED: {exc}\n")

    print(f"{ok}/3 controls cached.\n")
    if ok:
        print("Next:")
        print("  python3 dusttail_rescue.py restats --plots 10")
        print("  python3 dusttail_rescue.py vet")
        print()
        print("Then look up these ids in the vetting report:")
        for s in CONTROLS:
            print(f"  {s['label']:<12} {s['name']}")
        print()
        print("What you want to see: a high tail ratio and strong depth")
        print("variability on each, with no target-specific tuning anywhere.")
        print("Anything you fail to recover defines the edge of your")
        print("sensitivity, which is a result in itself rather than a setback.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
