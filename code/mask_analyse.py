"""Analysis for reviewer items 1.2 and 1.3."""
import json, sys, math
import numpy as np

RES = sys.argv[1] if len(sys.argv) > 1 else "mask_compare_results.json"
d = [r for r in json.load(open(RES))
     if r.get("ratio") is not None and r.get("dbic") is not None
     and np.isfinite(r["ratio"]) and np.isfinite(r["dbic"])]

nulls = {m: [r for r in d if r["kind"] == "null" and r["mask"] == m] for m in "AB"}
inj   = {m: [r for r in d if r["kind"] == "inj"  and r["mask"] == m] for m in "AB"}
print(f"nulls: A={len(nulls['A'])} B={len(nulls['B'])}   "
      f"injections: A={len(inj['A'])} B={len(inj['B'])}\n")

def detects(rows, rthr, bthr=-10.0):
    return [r for r in rows if r["ratio"] >= rthr and r["dbic"] <= bthr]

# ---------- item 1.2: recovery at MATCHED false-alarm rate ----------
print("=" * 74)
print("ITEM 1.2  recovery at matched false-alarm rate")
print("=" * 74)
grid = np.arange(2.0, 30.01, 0.25)
far = {m: [(t, len(detects(nulls[m], t)) / max(len(nulls[m]), 1)) for t in grid] for m in "AB"}

targets = [0.20, 0.10, 0.05, 0.0]
for want in targets:
    thr = {}
    for m in "AB":
        ok = [t for t, f in far[m] if f <= want + 1e-9]
        thr[m] = min(ok) if ok else None
    if thr["A"] is None or thr["B"] is None:
        print(f"\n  target FAR <= {want:.0%}: not reachable on this null sample")
        continue
    print(f"\n  target false-alarm rate <= {want:.0%}   "
          f"-> ratio threshold  A >= {thr['A']:.2f}   B >= {thr['B']:.2f}")
    print(f"      {'depth ppm':>10}{'  mask A recovery':>20}{'  mask B recovery':>20}{'   A-B':>9}")
    for dp in sorted({r["depth"] for r in inj["A"]}):
        line = {}
        for m in "AB":
            rows = [r for r in inj[m] if r["depth"] == dp]
            line[m] = len(detects(rows, thr[m])) / len(rows) if rows else float("nan")
        print(f"      {dp:>10.0f}{line['A']:>20.2f}{line['B']:>20.2f}{line['A']-line['B']:>9.2f}")
    tot = {}
    for m in "AB":
        tot[m] = len(detects(inj[m], thr[m])) / len(inj[m])
    print(f"      {'ALL':>10}{tot['A']:>20.2f}{tot['B']:>20.2f}{tot['A']-tot['B']:>9.2f}")

# ---------- item 1.3: does the iterative mask preserve weak tails ----------
print("\n" + "=" * 74)
print("ITEM 1.3  recovered tail ratio among detections (median)")
print("=" * 74)
print(f"{'inj ratio':>10}{'depth ppm':>11}{'  N_A':>6}{'  med A':>9}{'  N_B':>6}{'  med B':>9}"
      f"{'   A/inj':>9}{'   B/inj':>9}")
for rr in sorted({r["inj_ratio"] for r in inj["A"]}):
    for dp in sorted({r["depth"] for r in inj["A"]}):
        cell = {}
        for m in "AB":
            rows = [r for r in inj[m] if r["inj_ratio"] == rr and r["depth"] == dp]
            cell[m] = [r["ratio"] for r in detects(rows, 2.0)]
        if not cell["A"] and not cell["B"]:
            continue
        mA = np.median(cell["A"]) if cell["A"] else float("nan")
        mB = np.median(cell["B"]) if cell["B"] else float("nan")
        print(f"{rr:>10.0f}{dp:>11.0f}{len(cell['A']):>6}{mA:>9.2f}{len(cell['B']):>6}{mB:>9.2f}"
              f"{mA/rr:>9.2f}{mB/rr:>9.2f}")

print("\nPooled over depth >= 800 ppm (where fits are constrained):")
print(f"{'inj ratio':>10}{'  N_A':>6}{'  med A':>9}{'  N_B':>6}{'  med B':>9}{'   A/inj':>9}{'   B/inj':>9}")
for rr in sorted({r["inj_ratio"] for r in inj["A"]}):
    cell = {}
    for m in "AB":
        rows = [r for r in inj[m] if r["inj_ratio"] == rr and r["depth"] >= 800]
        cell[m] = [r["ratio"] for r in detects(rows, 2.0)]
    mA = np.median(cell["A"]) if cell["A"] else float("nan")
    mB = np.median(cell["B"]) if cell["B"] else float("nan")
    print(f"{rr:>10.0f}{len(cell['A']):>6}{mA:>9.2f}{len(cell['B']):>6}{mB:>9.2f}"
          f"{mA/rr:>9.2f}{mB/rr:>9.2f}")
