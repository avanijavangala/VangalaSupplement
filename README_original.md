# Transit-asymmetry search of TESS Threshold Crossing Events — code and data

Deposit accompanying the revised manuscript. Everything needed to reproduce the
revision's numbers and figures is here. **Read `CORRECTIONS.md` first**: it lists
the errors found in the submitted version, including the withdrawal of the
candidate list.

## Layout

```
code/
  dusttail_rescue.py        the measurement pipeline under test (unmodified)
  candidate_recheck.py      re-measures the nine hosts and reconstructs the
                            three detection channels and the EB veto exactly as
                            the pipeline applies them
  detrend_independent.py    three-arm detrending test (published / fixed mask /
                            independent biweight detrender)
  blend_bound.py            required neighbour eclipse depth from the TIC
                            contamination ratio
  gaia_dr3.py               Gaia DR3 astrometric and blend diagnostics
  exofop_nine.py            consolidated ExoFOP record for the nine hosts
  make_figures.py           revised Figure 3 and the pass/fail exemplar figure
data/
  candidate_recheck.csv     full measurement row per host, all statistics
  detrend_independent.csv   widths, tail ratios and ΔBIC for all three arms
  gaia_dr3.csv              RUWE, excess noise, IPD multi-peak, BP/RP excess
  blend_bound.csv           blend arithmetic per host
  exofop_nine.csv           ExoFOP/TIC v8.2 stellar parameters, retrieved 2026-11-28
  profile_12557548.npz      binned folded profile, Kepler-1520 b
  profile_8639908.npz       binned folded profile, KOI-2700 b
  *.log                     console output of the two long runs
figures/
  Figure3_revised.{png,pdf}     item 9.6
  Figure8_exemplars.{png,pdf}   item 4.4
```

## Running it

Python 3.10+, with `numpy`, `scipy`, `pandas` and `matplotlib`.

The pipeline locates its light-curve cache through the `VALIDATED_ROOT`
environment variable and expects `$VALIDATED_ROOT/cache/TIC_<id>_validated.npz`
plus a matching `TIC_<id>_summary.json` holding the period and epoch. Set it to
the directory holding that cache:

```
export VALIDATED_ROOT=/path/to/cache_parent
python3 candidate_recheck.py        # ~15 min for nine hosts
python3 detrend_independent.py      # ~10 min
python3 blend_bound.py
python3 gaia_dr3.py
python3 exofop_nine.py
python3 make_figures.py
```

`candidate_recheck.py` and `detrend_independent.py` are the slow ones: each host
is detrended and fitted several times, and the 2P alias test doubles the work.

The light-curve cache itself is **not** included — it is derived from public
TESS SPOC products and is large. The TIC identifiers, periods and epochs needed
to rebuild it are in `data/candidate_recheck.csv`.

## Reproducibility notes

- `make_figures.py` refits the profiles locally in order to keep the parameter
  vectors, which `fit_profile_pair` does not return. It prints a check that the
  refit reproduces the pipeline's tail ratio for every host and arm; all agree
  to the printed precision.
- Gaia values were retrieved from the ARI Heidelberg TAP mirror on 2026-11-28
  because the ESAC archive was offline for DR4 preparation. The query is in
  `gaia_dr3.py`'s docstring and returns identical rows against ESAC.
- ExoFOP values are TIC v8.2 as served on 2026-11-28.
- `dusttail_rescue.py` is included unmodified so that the errors described in
  `CORRECTIONS.md` can be verified against the code that produced them.
