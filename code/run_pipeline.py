#!/usr/bin/env python3
"""
================================================================================
run_pipeline.py
Single entry point for every search
================================================================================

Run everything through this. It resolves paths, so you never have to be in a
particular directory or remember which environment variable a script wants.

    python scripts/run_pipeline.py status          what is done, what is next
    python scripts/run_pipeline.py <stage>         run one stage
    python scripts/run_pipeline.py kepler-tce      run a whole track

All work goes under ./workspace, which is created automatically.

TRACKS
    kepler-tce     the completed search: physics gate, download, measure, vet
    kepler-nontce  180,000 stars with no TCE, using the template-free search
    tess           the largest available sample
    whitedwarf     Gaia-selected white dwarfs, transiting debris
    exocomet       aperiodic single events in quiet stars

RECOMMENDED ORDER ON A NEW MACHINE
    1. bash setup.sh
    2. python scripts/run_pipeline.py selftest
    3. python scripts/run_pipeline.py completeness    what can you detect
    4. python scripts/run_pipeline.py status          then pick a track
================================================================================
"""

from __future__ import annotations

import os
import sys
import glob
import time
import argparse
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
WORK = os.environ.get("PIPELINE_WORKSPACE", os.path.join(BASE, "workspace"))

CATALOGS = os.path.join(WORK, "catalogs")
KEPLER_CAT = os.path.join(CATALOGS, "kepler")
CACHE_TCE = os.path.join(WORK, "kepler_tce", "cache")
CACHE_NONTCE = os.path.join(WORK, "kepler_nontce", "cache")
CACHE_TESS = os.path.join(WORK, "tess", "cache")
CACHE_WD = os.path.join(WORK, "whitedwarf", "cache")
CACHE_COMET = os.path.join(WORK, "exocomet", "cache")
OUTPUT = os.path.join(WORK, "output")

for _d in (WORK, CATALOGS, KEPLER_CAT, OUTPUT,
           CACHE_TCE, CACHE_NONTCE, CACHE_TESS, CACHE_WD, CACHE_COMET):
    os.makedirs(_d, exist_ok=True)


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def run(script, args=None, env=None, cwd=None):
    cmd = [sys.executable, os.path.join(HERE, script)] + (args or [])
    e = dict(os.environ)
    e.update(env or {})
    e["PYTHONPATH"] = HERE + os.pathsep + e.get("PYTHONPATH", "")
    log("running: " + " ".join(os.path.basename(c) for c in cmd[:2])
        + (" " + " ".join(args) if args else ""))
    return subprocess.call(cmd, env=e, cwd=cwd or WORK)


def n_npz(d):
    return len(glob.glob(os.path.join(d, "*.npz")))


def have(p):
    return os.path.exists(p) and os.path.getsize(p) > 10000


# =============================================================================
# STAGES
# =============================================================================
def s_selftest(a):
    return subprocess.call([sys.executable, os.path.join(HERE, "selftest.py")])


def s_catalogs(a):
    """Kepler DR25 TCE, stellar and KOI tables. About 300 MB."""
    import pandas as pd
    jobs = [("kepler_dr25_tce.csv",
             "https://exoplanetarchive.ipac.caltech.edu/cgi-bin/nstedAPI/"
             "nph-nstedAPI?table=q1_q17_dr25_tce&format=csv", 10000),
            ("dr25_stellar.csv",
             "https://exoplanetarchive.ipac.caltech.edu/cgi-bin/nstedAPI/"
             "nph-nstedAPI?table=q1_q17_dr25_stellar&select=kepid,teff,logg,"
             "radius,mass,dens,feh,kepmag,ra,dec&format=csv", 100000),
            ("koi_cumulative.csv",
             "https://exoplanetarchive.ipac.caltech.edu/cgi-bin/nstedAPI/"
             "nph-nstedAPI?table=cumulative&select=kepid,kepoi_name,kepler_name,"
             "koi_disposition,koi_period,koi_prad&format=csv", 1000)]
    for fname, url, minrows in jobs:
        p = os.path.join(KEPLER_CAT, fname)
        if have(p):
            log(f"{fname}: cached")
            continue
        log(f"{fname}: downloading")
        try:
            d = pd.read_csv(url, comment="#", low_memory=False)
            # WHY the row check: the archive returns error documents with HTTP
            # 200, which pandas parses into a small junk table without raising.
            if len(d) < minrows:
                raise RuntimeError(f"{len(d)} rows, expected >= {minrows}; "
                                   "likely an error document")
            d.to_csv(p, index=False)
            log(f"  {len(d)} rows")
        except Exception as exc:
            log(f"  FAILED: {str(exc)[:140]}")
            log(f"  fetch manually:  curl -L -o {p} '{url}'")
            return 1
    return 0


def s_gate(a):
    """Physics gate. Validates against the knowns first and stops if one fails."""
    env = {"PG_CAT": KEPLER_CAT, "PG_OUT": os.path.join(OUTPUT, "physics_gate")}
    rc = run("physics_gate.py", ["--validate"], env=env)
    if rc != 0:
        log("A KNOWN OBJECT FAILED THE GATE. Not proceeding.")
        log("A gate that rejects a known planet cannot support any null result.")
        return rc
    return run("physics_gate.py", ["--run", "--top", "999999"], env=env)


def s_download_tce(a):
    lst = os.path.join(OUTPUT, "physics_gate", "download_list.csv")
    if not os.path.exists(lst):
        log("run the gate stage first")
        return 1
    return run("kepler_download.py",
               ["--list", lst,
                "--catalog", os.path.join(KEPLER_CAT, "kepler_dr25_tce.csv"),
                "--out", CACHE_TCE, "--workers", str(a.workers)])


def s_measure(a):
    root = os.path.dirname(a.cache or CACHE_TCE)
    return (run("dusttail_rescue.py", ["restats", "--plots", "60"],
                env={"VALIDATED_ROOT": root, "RESCUE_OUT": os.path.join(OUTPUT, "measure")})
            or run("dusttail_rescue.py", ["vet"],
                   env={"VALIDATED_ROOT": root, "RESCUE_OUT": os.path.join(OUTPUT, "measure")}))


def s_completeness(a):
    """Completeness across nine morphology families. No downloads."""
    cache = a.cache or CACHE_TCE
    if n_npz(cache) < 20:
        log(f"need at least 20 light curves in {cache}; run a download first")
        return 1
    return run("morphology_completeness.py",
               ["--cache", cache, "--per-cell", str(a.per_cell),
                "--workers", str(a.workers)],
               env={"MC_OUT": os.path.join(OUTPUT, "completeness")})


def s_variability(a):
    """Template-free search: periodic signals whose shape does not repeat."""
    cache = a.cache or CACHE_TCE
    args = ["--cache", cache, "--workers", str(a.workers)]
    if a.validate:
        args.append("--validate")
    if a.limit:
        args += ["--limit", str(a.limit)]
    if getattr(a, "n_periods", None):
        args += ["--n-periods", str(a.n_periods)]
    return run("variability_search.py", args,
               env={"VS_OUT": os.path.join(OUTPUT, "variability")})


def s_nontce_sample(a):
    return run("kepler_nontce_sample.py", ["--n", str(a.n or 180000)],
               env={"KNT_CAT": KEPLER_CAT, "KNT_OUT": OUTPUT})


def s_download_nontce(a):
    lst = os.path.join(OUTPUT, "kepler_nontce_list.csv")
    if not os.path.exists(lst):
        log("run nontce-sample first")
        return 1
    return run("kepler_download.py",
               ["--list", lst, "--no-period", "--out", CACHE_NONTCE,
                "--workers", str(a.workers)])


def s_tess_catalogs(a):
    return run("tess_search.py", ["catalogs", "--first", "1", "--last", "90"],
               env={"TESS_ROOT": os.path.join(WORK, "tess")})


def s_tess_gate(a):
    return run("tess_search.py", ["gate"],
               env={"TESS_ROOT": os.path.join(WORK, "tess")})


def s_tess_download(a):
    return run("tess_search.py", ["download", "--workers", str(a.workers)],
               env={"TESS_ROOT": os.path.join(WORK, "tess")})


def s_wd(a):
    root = os.path.join(WORK, "whitedwarf")
    for st in ("catalog", "select", "download", "search"):
        args = [st]
        if st in ("download", "search"):
            args += ["--workers", str(a.workers)]
        rc = run("whitedwarf_search.py", args, env={"WD_ROOT": root})
        if rc:
            return rc
    return 0


def s_exocomet(a):
    root = os.path.join(WORK, "exocomet")
    for st in ("catalogs", "sample", "controls", "download", "search",
               "vet", "report"):
        args = [st]
        if st in ("download", "search"):
            args += ["--workers", str(a.workers)]
        rc = run("exocomet_search_pipeline.py", args, env={"XC_ROOT": root})
        if rc:
            return rc
    return 0


def s_status(a):
    def mark(b):
        return "done" if b else "--"
    cat_ok = all(have(os.path.join(KEPLER_CAT, f)) for f in
                 ("kepler_dr25_tce.csv", "dr25_stellar.csv", "koi_cumulative.csv"))
    gate_ok = os.path.exists(os.path.join(OUTPUT, "physics_gate", "download_list.csv"))
    comp_ok = os.path.exists(os.path.join(OUTPUT, "completeness",
                                          "COMPLETENESS_STATEMENT.txt"))

    print(f"""
==============================================================
 PIPELINE STATUS
 workspace: {WORK}
==============================================================

 SETUP
   Kepler catalogues                     {mark(cat_ok)}
   physics gate                          {mark(gate_ok)}
   morphology completeness measured      {mark(comp_ok)}

 LIGHT CURVES CACHED
   Kepler TCE                            {n_npz(CACHE_TCE):>8}
   Kepler non-TCE                        {n_npz(CACHE_NONTCE):>8}
   TESS                                  {n_npz(CACHE_TESS):>8}
   white dwarfs                          {n_npz(CACHE_WD):>8}
   exocomet quiet sample                 {n_npz(CACHE_COMET):>8}

 EXPECTED YIELD at an occurrence rate of 1.5e-05 per star
   1,000 stars    0.015 objects
   10,000 stars   0.15
   100,000 stars  1.5     <- first sample where detection is likely
   200,000 stars  3.0
""")
    if not cat_ok:
        print(" NEXT:  python scripts/run_pipeline.py catalogs")
    elif not gate_ok:
        print(" NEXT:  python scripts/run_pipeline.py gate")
    elif n_npz(CACHE_TCE) < 100:
        print(" NEXT:  python scripts/run_pipeline.py download-tce")
    elif not comp_ok:
        print(" NEXT:  python scripts/run_pipeline.py completeness")
        print("        measures what this pipeline can and cannot detect,")
        print("        which bounds every null result you report")
    else:
        print(" Kepler TCE track is complete. Scale up:")
        print("   python scripts/run_pipeline.py kepler-nontce")
        print("   python scripts/run_pipeline.py tess")
        print("   python scripts/run_pipeline.py whitedwarf")
    print()
    return 0


# =============================================================================
TRACKS = {
    "kepler-tce": ["catalogs", "gate", "download-tce", "measure", "completeness"],
    "kepler-nontce": ["catalogs", "nontce-sample", "download-nontce"],
    "tess": ["tess-catalogs", "tess-gate", "tess-download"],
    "whitedwarf": ["whitedwarf"],
    "exocomet": ["exocomet"],
}

STAGES = {
    "selftest": s_selftest, "status": s_status, "catalogs": s_catalogs,
    "gate": s_gate, "download-tce": s_download_tce, "measure": s_measure,
    "completeness": s_completeness, "variability": s_variability,
    "nontce-sample": s_nontce_sample, "download-nontce": s_download_nontce,
    "tess-catalogs": s_tess_catalogs, "tess-gate": s_tess_gate,
    "tess-download": s_tess_download, "whitedwarf": s_wd, "exocomet": s_exocomet,
}


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=sorted(set(STAGES) | set(TRACKS)))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--cache", default=None, help="override the light-curve cache")
    ap.add_argument("--per-cell", dest="per_cell", type=int, default=20)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--n-periods", dest="n_periods", type=int, default=None)
    a = ap.parse_args()

    if a.stage in TRACKS:
        for st in TRACKS[a.stage]:
            log(f"=== {st} ===")
            rc = STAGES[st](a)
            if rc:
                log(f"stage '{st}' failed; stopping")
                return rc
        return 0
    return STAGES[a.stage](a)


if __name__ == "__main__":
    sys.exit(main())
