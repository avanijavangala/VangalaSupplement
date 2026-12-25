#!/usr/bin/env python3
"""
selftest.py

Verify the installation and the science, before anything long is started.

Runs in about a minute and needs no network and no data. It checks that every
dependency imports, that every script parses, and that the core scientific
routines give the right answers on synthetic signals whose truth is known.

    python scripts/selftest.py

A failure here means a later run would produce wrong numbers silently, which is
the failure mode this whole project is built to avoid.
"""

from __future__ import annotations

import os
import sys
import glob
import math
import tempfile
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

PASS, FAIL = "  PASS", "  FAIL"
results = []


def check(name, fn):
    try:
        ok, detail = fn()
    except Exception as exc:
        ok, detail = False, f"{type(exc).__name__}: {exc}"
        if os.environ.get("SELFTEST_VERBOSE"):
            traceback.print_exc()
    results.append((name, ok, detail))
    print(f"{PASS if ok else FAIL}  {name}" + (f"   [{detail}]" if detail else ""))
    return ok


# =============================================================================
def t_imports():
    import numpy, pandas, scipy, matplotlib          # noqa: F401
    return True, f"numpy {numpy.__version__}, pandas {pandas.__version__}"


def t_astro():
    import lightkurve, astroquery                    # noqa: F401
    return True, f"lightkurve {lightkurve.__version__}"


def t_ml():
    import sklearn
    msg = f"sklearn {sklearn.__version__}"
    try:
        # WHY the submodule import: `import umap` executes umap/__init__.py,
        # which pulls in parametric_umap and therefore TensorFlow. If TF is
        # broken or absent that raises, and an earlier version of this project
        # silently degraded to PCA, changing the clustering conclusions.
        from umap.umap_ import UMAP                   # noqa: F401
        msg += ", umap OK"
    except Exception as exc:
        msg += f", umap UNAVAILABLE ({str(exc)[:40]})"
    try:
        import hdbscan                                # noqa: F401
        msg += ", hdbscan OK"
    except Exception:
        try:
            from sklearn.cluster import HDBSCAN       # noqa: F401
            msg += ", hdbscan via sklearn"
        except Exception:
            msg += ", hdbscan MISSING"
    return True, msg


def t_parse():
    import ast
    bad = []
    for f in sorted(glob.glob(os.path.join(HERE, "*.py"))):
        try:
            ast.parse(open(f).read())
        except SyntaxError as e:
            bad.append(f"{os.path.basename(f)}:{e.lineno}")
    return (not bad), (f"{len(glob.glob(os.path.join(HERE,'*.py')))} scripts"
                       if not bad else ", ".join(bad))


# =============================================================================
def _synth(period=0.6535, depth=0.005, mode="constant", seed=3, days=1400):
    """Synthetic light curve with a known dust-tail signal."""
    import numpy as np
    rng = np.random.default_rng(seed)
    t = np.arange(0, days, 0.0204) + 120.0
    ph = ((t - 120.1) / period + 0.5) % 1.0 - 0.5
    k = np.round((t - 120.1) / period).astype(int)
    if mode == "constant":
        sc = np.ones(len(t))
    elif mode == "variable":
        u = np.unique(k)
        s = dict(zip(u, np.clip(rng.lognormal(0, 0.7, len(u)), 0.2, 4.0)))
        sc = np.array([s[q] for q in k])
    else:
        raise ValueError(mode)
    ab = np.where(ph < 0,
                  depth * np.exp(-np.abs(ph / 0.015) ** 0.85),
                  depth * np.exp(-np.abs(ph / 0.075) ** 0.85)) * sc
    trend = 1 + 0.003 * np.sin(2 * np.pi * t / 23.0)
    return t, trend * (1 - ab) + rng.normal(0, 2e-4, len(t))


def t_asymmetry_fit():
    """A two-sided fit must recover an injected tail ratio of about 5."""
    import numpy as np
    import dusttail_rescue as R
    t, f = _synth()
    res = R.iterative_detrend_and_fit(t, f, None, 0.6535, 120.1)
    if res is None or not res["fit"].get("fit_ok"):
        return False, "fit failed"
    tr = res["fit"]["tail_ratio"]
    # injected widths are 0.015 and 0.075, a true ratio of 5
    return (2.5 < tr < 9.0), f"tail ratio {tr:.2f}, injected 5.0"


def t_symmetric_rejected():
    """A symmetric transit must NOT be reported as asymmetric."""
    import numpy as np
    import dusttail_rescue as R
    rng = np.random.default_rng(7)
    t = np.arange(0, 1400, 0.0204) + 120.0
    ph = ((t - 120.1) / 2.3 + 0.5) % 1.0 - 0.5
    ab = 0.004 * np.exp(-np.abs(ph / 0.02) ** 0.85)
    f = (1 + 0.003 * np.sin(2 * np.pi * t / 23.0)) * (1 - ab) + rng.normal(0, 2e-4, len(t))
    res = R.iterative_detrend_and_fit(t, f, None, 2.3, 120.1)
    if res is None or not res["fit"].get("fit_ok"):
        return False, "fit failed"
    tr = res["fit"]["tail_ratio"]
    return (tr < 1.6), f"tail ratio {tr:.2f}, should be near 1"


def t_nonrepetition():
    """
    The template-free statistic must separate constant from variable transits.

    This is the core of variability_search.py. An earlier version compared the
    first half of the baseline against the second half and gave 1.39 versus
    1.38: no discrimination, because per-transit variation averages out within
    each half. The per-transit version must give a large separation.
    """
    import variability_search as V
    t1, f1 = _synth(mode="constant")
    t2, f2 = _synth(mode="variable")
    _, y1 = V.detrend(t1, f1)
    _, y2 = V.detrend(t2, f2)
    tt1, _ = V.detrend(t1, f1)
    tt2, _ = V.detrend(t2, f2)
    D1, _, _ = V.nonrepeat_statistic(tt1, y1, 0.6535)
    D2, _, _ = V.nonrepeat_statistic(tt2, y2, 0.6535)
    ok = (D1 < 4.0) and (D2 > 3.0 * D1)
    return ok, f"constant D={D1:.2f}, variable D={D2:.2f}"


def t_divergence_guard():
    """
    Per-transit depths must be refused when the fold period is wrong.

    WHY: the amplitude is sum(T*y)/sum(T*T). At a wrong period sum(T*T) becomes
    tiny and the amplitude diverges. This produced depths with exponents of 1e6
    and 1e163 in earlier runs, inflating variability scores and pushing pure
    noise to the top of a candidate shortlist.
    """
    import numpy as np
    import dusttail_rescue as R
    rng = np.random.default_rng(11)
    t = np.arange(0, 1400, 0.0204) + 120.0
    f = 1 + rng.normal(0, 0.008, len(t))          # pure noise
    res = R.iterative_detrend_and_fit(t, f, None, 0.73, 120.1)
    if res is None or not res["fit"].get("fit_ok"):
        return True, "fit refused outright"
    dp, sg = R.per_transit_depths(res["time"], res["detrended"], 0.73, 120.1, res["fit"])
    if dp is None or dp.empty:
        return True, "depths refused"
    mx = float(dp.depth_ppm.abs().max())
    return (mx < 1e6), f"max |depth| {mx:.3g} ppm, must stay below 1e6"


def t_physics_gate_math():
    """The duration ceiling and equilibrium temperature must match the knowns."""
    import numpy as np
    G, MS, RS, DAY = 6.6743e-11, 1.98847e30, 6.957e8, 86400.0
    # BD+05 4868 Ab: M=0.70, R=0.69, P=1.271869 -> published a/R* = 6.4
    a = np.cbrt(G * 0.70 * MS * (1.271869 * DAY) ** 2 / (4 * np.pi ** 2))
    aR = a / (0.69 * RS)
    # Kepler-1520 b -> published T_eq about 2100 K
    a2 = np.cbrt(G * 0.67 * MS * (0.6535538 * DAY) ** 2 / (4 * np.pi ** 2))
    teq = 4550 * math.sqrt(1.0 / (a2 / (0.65 * RS)))
    ok = (6.0 < aR < 6.8) and (1900 < teq < 2400)
    return ok, f"a/R*={aR:.2f} (pub 6.4), T_eq={teq:.0f} K (pub ~2100)"


def t_morphology_families():
    """Every injection family must produce a finite, correctly scaled signal."""
    import numpy as np
    import morphology_completeness as M
    rng = np.random.default_rng(5)
    ph = np.linspace(-0.5, 0.5, 4000)
    ep = np.repeat(np.arange(40), 100)
    bad = []
    for fam in M.FAMILIES:
        s = M.make_signal(fam, ph, ep, 0.005, rng)
        if not np.all(np.isfinite(s)) or float(np.max(s)) > 0.05 or float(np.max(s)) <= 0:
            bad.append(fam)
    return (not bad), (f"{len(M.FAMILIES)} families ok" if not bad
                       else "bad: " + ", ".join(bad))


def t_filename_conventions():
    """
    Every downloader's naming convention must be parseable by every searcher.

    WHY: kepler_download.py writes TIC_<id>_validated.npz while other stages
    write K<id>.npz or T<id>.npz. A prefix-matching bug meant "TIC_" matched
    the single-character "T" rule first, leaving "IC_12557548", and the
    validation stage reported that the known objects were not in the cache
    when they were sitting right there.
    """
    import variability_search as V
    cases = {"TIC_12557548_validated.npz": 12557548,
             "K12557548.npz": 12557548,
             "T466376085.npz": 466376085,
             "G4295806720.npz": 4295806720,
             "KIC_8639908.npz": 8639908}
    bad = [n for n, want in cases.items() if V._id_from_path(n) != want]
    return (not bad), (f"{len(cases)} conventions ok" if not bad
                       else "failed: " + ", ".join(bad))


def t_npz_roundtrip():
    """A cache file written by the downloader must be readable by the measurer."""
    import numpy as np
    import dusttail_rescue as R
    t, f = _synth()
    with tempfile.TemporaryDirectory() as td:
        cd = os.path.join(td, "cache")
        os.makedirs(cd)
        np.savez_compressed(os.path.join(cd, "TIC_999_validated.npz"),
                            time=t, raw_flux=f.astype(np.float32),
                            flux_err_time=np.full(len(t), 2e-4, np.float32),
                            sector_time=np.zeros(len(t), np.int16),
                            trend=np.ones(len(t), np.float32),
                            detrended_time_flux=f.astype(np.float32))
        import json
        json.dump({"period_days": 0.6535, "epoch": 120.1},
                  open(os.path.join(cd, "TIC_999_summary.json"), "w"))
        old = R.VALIDATED_CACHE_DIR
        R.VALIDATED_CACHE_DIR = cd
        try:
            info = R.inspect_cache_keys(999)
            ok = (info["mode"] == "full") and info["period_found"]
            return ok, f"mode={info['mode']}, period_found={info['period_found']}"
        finally:
            R.VALIDATED_CACHE_DIR = old


# =============================================================================
def main():
    print("=" * 66)
    print(" SELF TEST")
    print("=" * 66)
    print("\nENVIRONMENT")
    env = [check("core libraries", t_imports),
           check("astronomy libraries", t_astro),
           check("machine learning libraries", t_ml),
           check("all scripts parse", t_parse)]

    print("\nSCIENCE")
    sci = [check("asymmetric fit recovers injected tail ratio", t_asymmetry_fit),
           check("symmetric transit is not called asymmetric", t_symmetric_rejected),
           check("non-repetition statistic separates variable transits", t_nonrepetition),
           check("divergence guard rejects wrong-period fits", t_divergence_guard),
           check("physics gate reproduces published a/R* and T_eq", t_physics_gate_math),
           check("all nine morphology families generate cleanly", t_morphology_families),
           check("cache format round-trips between scripts", t_npz_roundtrip),
           check("all filename conventions parse", t_filename_conventions)]

    n_ok = sum(1 for _, ok, _ in results if ok)
    print("\n" + "=" * 66)
    print(f" {n_ok} of {len(results)} checks passed")
    print("=" * 66)
    if all(env) and all(sci):
        print("\nEverything works. Next:\n"
              "    python scripts/run_pipeline.py status\n")
        return 0
    if not all(env):
        print("\nENVIRONMENT problem. Re-run:  bash setup.sh")
    if not all(sci):
        print("\nSCIENCE problem. Do NOT run a search: results would be wrong.")
        print("Re-run with SELFTEST_VERBOSE=1 for tracebacks.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
