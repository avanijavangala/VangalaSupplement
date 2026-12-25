"""
Reviewer item 5.4, empirical half.

DATASET: TESS photometry (the search sample), injected with the MEASURED folded
profiles of the two known disintegrating planets rather than with signals drawn
from the fitting model's own family.

The analytic half of 5.4 is already done (sublimation, power-law and coma-plus-tail
profiles, mask_physical.py). This closes the half the reviewer asked for explicitly:
"empirical profiles". The injected shapes are Kepler-1520 b and KOI-2700 b as this
pipeline measured them, rescaled to a target depth and injected into real TESS
light curves, then recovered through the identical chain.

If recovery on these is comparable to recovery on the analytic trailing family, the
completeness grid is not an artefact of injecting and fitting the same functional
form. If it is much lower, the grid overstates sensitivity to real objects.
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/claude/comp/code")
import morphology_completeness as MC  # noqa: E402

PROFILES = {
    "empirical_k1520": "/home/claude/rev/data/profile_12557548.npz",
    "empirical_koi2700": "/home/claude/rev/data/profile_8639908.npz",
}
CACHE = "/home/claude/comp/cache"
DEPTHS = [0.0002, 0.0004, 0.001, 0.002, 0.005]
PER_CELL = 20
OUT = "/home/claude/comp/out_empirical"


def load_profile(path):
    """Return (phase, unit-depth absorption) for a measured folded profile."""
    z = np.load(path)
    ph = np.asarray(z["centres"], float)
    fl = np.asarray(z["binned"], float)
    ok = np.isfinite(ph) & np.isfinite(fl)
    ph, fl = ph[ok], fl[ok]
    # continuum from the out-of-transit half of the fold
    oot = np.abs(ph) > 0.30
    cont = np.median(fl[oot]) if oot.sum() > 10 else np.median(fl)
    absorp = cont - fl                      # positive in transit
    peak = np.nanmax(absorp)
    if not np.isfinite(peak) or peak <= 0:
        raise RuntimeError("profile has no positive absorption")
    absorp = np.clip(absorp / peak, 0.0, None)   # unit peak depth
    o = np.argsort(ph)
    return ph[o], absorp[o]


EMP = {k: load_profile(v) for k, v in PROFILES.items()}
for k, (ph, a) in EMP.items():
    w = float(np.trapezoid(a, ph)) if hasattr(np, "trapezoid") else float(np.trapz(a, ph))
    print(f"[profile] {k}: {len(ph)} bins, equivalent width {w:.5f} in phase", flush=True)

_orig_make_signal = MC.make_signal


def make_signal(family, phase, epoch_index, depth, rng):
    if family in EMP:
        ph, a = EMP[family]
        return depth * np.interp(phase, ph, a, left=0.0, right=0.0)
    return _orig_make_signal(family, phase, epoch_index, depth, rng)


MC.make_signal = make_signal
MC.FAMILIES = list(EMP.keys())
MC.PERIOD_RANGE = {f: (0.3, 3.0) for f in MC.FAMILIES}

os.makedirs(OUT, exist_ok=True)
os.environ["MC_OUT"] = OUT
MC.OUT = OUT
sys.argv = ["morphology_completeness.py",
            "--cache", CACHE,
            "--per-cell", str(PER_CELL)]
print(f"[run] {len(MC.FAMILIES)} empirical families x {len(DEPTHS)} depths x "
      f"{PER_CELL} = {len(MC.FAMILIES)*len(DEPTHS)*PER_CELL} injections", flush=True)
MC.main()
print("[done] wrote", OUT)
