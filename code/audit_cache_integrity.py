#!/usr/bin/env python3
"""
audit_cache_integrity.py

Two offline checks, prompted by a contradiction in the last run: the download
reported "No data found" for all six targets, yet the npz cache grew from 11 to
17 files and all 17 measured as 'ok'.

CHECK 1 - what is actually inside the six new npz files?
    If the download failed, they should not contain a usable time series. If
    they do contain one, where did it come from?

CHECK 2 - are any folded arrays in folded_plots byte-identical to each other?
    This is the important one. If the original pipeline ever failed to download
    a target and saved the PREVIOUS target's arrays under the new TIC's
    filename, then some fraction of the 1,377 legacy curves are attributed to
    the wrong star. Every downstream statistic for those targets would be
    measuring one object while labelling it another.

    Duplicates are not proof of that bug, and a few can happen innocently, but
    a large duplicate fraction means the legacy sample cannot be trusted
    without repair.

    python3 audit_cache_integrity.py
"""

from __future__ import annotations

import os
import sys
import glob
import hashlib
from collections import defaultdict

import numpy as np

CACHE = os.path.join(os.environ.get("VALIDATED_ROOT", "validated_pipeline_v2"), "cache")
LEGACY = os.environ.get("LEGACY_FOLDED", "folded_plots")

SUSPECT = [71302293, 848444810, 902478194, 914254660, 765723055, 952481596]


def check_new_npz():
    print("=" * 70)
    print("CHECK 1  -  contents of the six targets whose download reported failure")
    print("=" * 70)
    any_found = False
    for t in SUSPECT:
        p = os.path.join(CACHE, f"TIC_{t}_validated.npz")
        if not os.path.exists(p):
            print(f"  TIC {t:<12} no npz written  <- consistent with a failed download")
            continue
        any_found = True
        try:
            with np.load(p, allow_pickle=True) as d:
                keys = set(d.files)
                tm = np.asarray(d["time"]) if "time" in keys else np.array([])
                fl = np.asarray(d["raw_flux"]) if "raw_flux" in keys else np.array([])
                finite = int(np.isfinite(fl).sum()) if fl.size else 0
                span = (float(np.nanmax(tm)) - float(np.nanmin(tm))) if tm.size else 0.0
                print(f"  TIC {t:<12} n_time={tm.size:<7} finite_flux={finite:<7} "
                      f"span={span:8.2f} d")
                if tm.size and finite:
                    print(f"      time range: {np.nanmin(tm):.3f} to {np.nanmax(tm):.3f} BTJD")
        except Exception as exc:
            print(f"  TIC {t:<12} unreadable: {str(exc)[:60]}")
    if not any_found:
        print("\n  None of the six were written. The npz count going 11 -> 17 then")
        print("  came from something else; check the cache directory listing.")
    print()


def hash_array(path):
    try:
        a = np.load(path)
    except Exception:
        return None, 0
    a = np.asarray(a, dtype=np.float64)
    return hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest(), a.size


def check_duplicates():
    print("=" * 70)
    print("CHECK 2  -  duplicate folded arrays in the legacy cache")
    print("=" * 70)
    files = sorted(glob.glob(os.path.join(LEGACY, "*_flux.npy")))
    if not files:
        print(f"  no *_flux.npy under {LEGACY}")
        return
    print(f"  hashing {len(files)} flux arrays ...")

    groups = defaultdict(list)
    sizes = {}
    for f in files:
        base = os.path.basename(f).replace("_flux.npy", "")
        h, n = hash_array(f)
        if h is None:
            continue
        groups[h].append(base)
        sizes[base] = n

    dupes = {h: v for h, v in groups.items() if len(v) > 1}
    n_in_dupes = sum(len(v) for v in dupes.values())

    print(f"\n  unique flux arrays        : {len(groups)}")
    print(f"  duplicate groups          : {len(dupes)}")
    print(f"  files sharing an array    : {n_in_dupes} "
          f"({100.0 * n_in_dupes / max(len(files), 1):.1f}% of the legacy cache)")

    if dupes:
        print("\n  LARGEST DUPLICATE GROUPS")
        for h, v in sorted(dupes.items(), key=lambda x: -len(x[1]))[:10]:
            shown = ", ".join(v[:8]) + (" ..." if len(v) > 8 else "")
            print(f"    {len(v):>4} files identical: {shown}")

        for t in SUSPECT:
            for h, v in dupes.items():
                if str(t) in v:
                    others = [x for x in v if x != str(t)]
                    print(f"\n  [!] TIC {t} shares its curve with: "
                          f"{', '.join(others[:6])}")
                    break

    print("\n  INTERPRETATION")
    print("  " + "-" * 66)
    frac = 100.0 * n_in_dupes / max(len(files), 1)
    if frac < 1:
        print("  Essentially no duplication. The legacy arrays look individually")
        print("  sourced, so the 'No data found' result is about MAST products")
        print("  changing or the search author list, not about data integrity.")
    elif frac < 10:
        print("  Some duplication. Check whether the duplicated TICs are ones")
        print("  that failed to download, which would indicate stale arrays")
        print("  being saved under the wrong TIC.")
    else:
        print("  HEAVY duplication. A large share of the legacy cache is not")
        print("  independent data. Any statistic computed across the 1,377")
        print("  targets, including the tail-ratio distribution and the white")
        print("  dwarf candidate list, has to be treated as unreliable until")
        print("  this is understood. Do not report results from the legacy")
        print("  sample until the duplicated TICs are identified and excluded.")
    print()


def main():
    print()
    check_new_npz()
    check_duplicates()
    print("=" * 70)
    print("Paste this whole output back.")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
