# Supplementary material

Vangala, "Calibrating a Transit-Asymmetry Search Against Known Disintegrating Planets"

Supplied in answer to reviewer comment 9.7: the code, thresholds and per-target
selection results needed to reproduce the analysis. The manuscript, reviewer
reply, figures and captions are **not** included here; the standalone files
submitted alongside this archive are the submission copies.

## Which file backs which published result

| Published result | File |
|---|---|
| Table 1, catalogue-level selection | `code/dusttail_rescue.py`, catalogue-selection block |
| Table 2, reproduction of published values | `audit/tables/table2_known_objects.csv` |
| Table 3, known objects and both signals | `data/candidate_recheck.csv` |
| **Table 4, Kepler completeness grid** | **not included — see Scope below** |
| Table 5, TESS Channel A grid | `audit/completeness_chan_asym.csv` (grid), `audit/tess_injections.csv` (per-injection) |
| Table 6, channel response on 2,592 real Kepler targets | **not included — see Scope below** |
| Table 7, selection cascade | `audit/tess_shortlist_reconstructed.csv`, `audit/tess_stage6.csv` — see Cascade below |
| Table 9 and Figure 8, per-group fits | `audit/group_fits_v2.csv`, produced by `group_fits_v2.py` |
| Table 11, vetting criteria that reject a known planet | partly: `audit/kepler_widthcut_characterised.csv` and `audit/kepler_width_survivors.csv` back the trailing-width entry only — see Scope below |
| Empirical-template result, 33/99 vs 5/100 | `audit/empirical_injections.csv` |
| Figure 9 annotations | survey measurement table, not reproduced here; see the figure caption |

`audit/completeness_by_morphology.csv` is the TESS any-channel grid. It is
**not** Table 4 and **not** Table 5, and it is retained only because other
scripts read it. `audit/tables/table3b_channels_at_1000ppm.csv` is a TESS
injection grid at 1,000 ppm by morphology and channel; it is **not** Table 6,
which reports channel retention on real Kepler targets with no injected signal.

## Cascade: what can and cannot be checked here

`audit/tess_shortlist_reconstructed.csv` holds 5,403 measured targets with the
full statistic set. Applying Channel A as equation (7) defines it returns
exactly the 262 of Table 7:

```python
import pandas as pd
d = pd.read_csv("audit/tess_shortlist_reconstructed.csv", low_memory=False)
ca = (d.shape_claim_valid.fillna(False).astype(bool)
      & (d.delta_bic.fillna(0) < -10)
      & (d.tail_ratio.fillna(0) > 2.0)
      & (d.depth_var_sigma.fillna(0) > 3.0))
print(int(ca.sum()))        # 262
```

`audit/tess_stage6.csv` holds the 36 of those 262 that fall inside the
temperature range quoted in Table 7, with T_eq, T_eff and R_star per target.
That range is a descriptive count and was not applied as a cut.

**The 262 to 3 step cannot be re-derived from this archive alone.** It applies
stellar-parameter, occulter-radius, transit-count and catalogue checks, stated
in executable form in the Appendix, which read TIC and Gaia DR3 columns that
are not bundled here. Those catalogues are public, and the thresholds are
stated, so the step is specified rather than demonstrated. The final reduction
from 3 to 2 discounts a close companion and is described in Section 3.4.

## Scope: what is not here

- **Table 4, the Kepler completeness grid.** It comes from the original
  pipeline run, whose per-injection output is not part of this archive. Only
  the TESS grids can be recomputed from what is supplied. Table 4 is used in
  the paper solely to make the point that completeness does not transfer
  between missions; the TESS grid of Table 5 is what the search relies on.
- **Table 6**, channel response on 2,592 real Kepler targets with no injected
  signal. From the original pipeline run; the per-target output is not here.
- **Table 11, except its trailing-width entry.** The width cut is backed by
  `audit/kepler_widthcut_characterised.csv` and `audit/kepler_width_survivors.csv`.
  The secondary-eclipse, odd-even, alias and out-of-transit entries come from
  the original run and are outside this archive.
- **Figure 9's annotations**, which come from the survey measurement table.
- **The light-curve cache.** See Running below.

## Three per-group files are present. Only one backs the paper.

`audit/group_fits_v2.csv`, produced by `group_fits_v2.py`, is the file the
paper uses. Each observing group is detrended, binned and fitted once, with the
asymmetric and symmetric profiles compared on that same binned curve, so the
depth, the tail-length ratio and the delta-BIC in a row share one detrend and
one fit. It gives 2 of 4 groups for TIC 441718844 and 2 of 3 for TIC 389915411.

Retained and **superseded**:

- `audit/out_groups.csv` — per-group fits from a globally detrended pass.
- `audit/group_uncertainties.csv` — per-group Monte Carlo intervals, no
  symmetric comparison.

An earlier version of this work combined depths and ratios from the second with
delta-BIC values from the first. Those passes do not correspond, and the
combination produced the 3-of-4 and 1-of-3 counts reported earlier, now
withdrawn. Recomputing either superseded file will not reproduce Table 9. That
is intended, and these files are kept so the change is auditable rather than
invisible.

## Running

The bundled CSVs can be inspected with no setup, and the headline counts can be
confirmed directly:

```bash
python3 - <<'PY'
import pandas as pd
d = pd.read_csv("audit/empirical_injections.csv")
for fam, g in d.groupby("family"):
    v = g.chan_asym.dropna()
    print(fam, int(v.sum()), "/", len(v))
# empirical_k1520 5 / 100 ; empirical_koi2700 33 / 99
PY
```

**Re-running the pipeline requires setup this archive does not provide.** The
scripts carry absolute paths from the machine they were run on, and the
injection and group-fitting scripts read a cache of TESS light curves that is
too large to include. To re-run:

1. Edit the path constants at the top of each script (`WS`, `VALIDATED_ROOT`,
   and the `/home/claude/...` output paths) to point at a local working
   directory.
2. Rebuild the cache. `code/dusttail_rescue.py` provides
   `load_cached_target(tic)`; the targets needed are the TIC identifiers in
   `audit/tess_shortlist_reconstructed.csv`, retrievable from MAST with
   `lightkurve` at 2-minute cadence, TESS-SPOC. The two objects needed for
   `group_fits_v2.py` alone are TIC 441718844 and TIC 389915411.
3. Then: `python3 group_fits_v2.py` writes `audit/group_fits_v2.csv`, and
   `python3 fig_groups.py` writes Figure 8 from it.

Dependencies: numpy, scipy, pandas, matplotlib, lightkurve, astropy.

## Corrections

`CORRECTIONS.md` lists every error found during revision and names the script
that reproduces each one.
