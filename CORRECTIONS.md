# CORRECTIONS

Errors found in the submitted manuscript, and in the first draft of the response to
review, listed so that anyone using this code or these numbers knows what was wrong and
how it was found. Each entry names the correction, the evidence, and the file that
reproduces it.

Nothing in this list was caught before submission. Several were material to the central
claim, and **the candidate list has been withdrawn**. Items 12 to 16 come from a full
pipeline audit carried out before resubmission, prompted by the fact that every earlier
stage of the revision had found a further error.

---

## 1. The candidate list is withdrawn

No object in the submitted list is defensible as a disintegrating planet. Of the nine
presented, three lose their asymmetry under an independent detrending method, two are
flagged by Gaia DR3 as astrometrically multiple, and the remaining four have trailing
scale lengths 2.6 to 3.3 times the widest known object of the class.

Applying corrected criteria returns six different objects, none of them among the nine,
and every one is independently explained — see item 15.

Reproduce: `candidate_recheck.py`, `detrend_independent.py`, `detrend_six.py`.

## 2. No upper bound was placed on the fitted tail width

`WIDTH_MAX_PHASE = 0.30`. Measured with the same code, Kepler-1520 b has a trailing
scale length of 0.0518 in phase and KOI-2700 b 0.0795. The ceiling was 3.8 times the
widest real object. All nine presented candidates sit between 0.116 and 0.285.

**The tail-length ratio never discriminated.** The real objects are at 2.86 and 7.04,
inside the candidates' range of 2.3 to 8.6. The discriminating quantity is absolute
width. A broader tail covers more bins, so BIC improvement grows with width, and a
selection ranked on BIC with no width bound climbs away from the known population.

Reproduce: `make_figures.py` prints both known-object fits.

## 3. The depth-variability statistic is non-functional

Reduced chi-square from 8.94 to 7.5e43 across the nine, one value clipped at the code's
1e4 ceiling, all nine passing Channel B trivially. Per-transit S/N is 0.32 to 5.4 and
below 1 for four hosts. Every transit-to-transit variability claim is withdrawn.

Reproduce: `candidate_recheck.csv`, column `depth_chi2_reduced`.

## 4. The ranking function is majority-driven by that statistic

`rescue_score = log10(-dBIC) + log10(tail_ratio) + 2.0*log10(depth_var_sigma)`

The third term contributed a median 64 per cent of the score (range 53 to 78), and the
top-ranked candidate ranked first because its chi-square was the most extreme.

## 5. Equation 7 does not match the implemented criterion

The code computes `max(w_l, w_r) / min(w_l, w_r)`, non-directional. Equation 7 gave the
directional form. Channel A also required `depth_var_sigma > 3`, which Equation 7 omitted
and which item 3 now removes.

## 6. The in-transit mask is driven by the fitted width

Mask is `centre ± 4·width`, recomputed from the fit it supports. For eight of the nine
the requested span exceeded the full orbit and was truncated by a 0.80 cap, leaving
39 to 55 per cent of the data as baseline. A three-arm test (published method / fixed
mask / independent biweight detrender) shows three of the nine lose their asymmetry
entirely, and all six of the corrected candidates do.

Reproduce: `detrend_independent.py`, `detrend_six.py`.

## 7. Difference-image centroid offsets were available and not checked

SPOC `tce_ditco_*` and `tce_dicco_*` columns were in the files the search already read.
Seven of eight candidates show offsets above 15 arcsec in a coherent direction.

## 8. Gaia diagnostics, and a vetting metric that pointed the wrong way

Three of the nine are flagged: RUWE 20.9 with multiple image peaks in 69 per cent of scan
windows, RUWE 3.55 with 36 per cent, and one with no five-parameter solution at all.

**The object with the cleanest TIC contamination ratio in the sample is the most badly
blended object in it.** The contamination ratio is built from catalogued neighbours and
is blind to a companion too close to hold its own entry.

Reproduce: `gaia_dr3.py`.

## 9. A blend is excluded for none of the candidates

Attributing all catalogued contaminating flux to one eclipsing neighbour, the shallowest
eclipse reproducing each dip is 0.204 to 8.75 per cent, median 1.22. All ordinary.

Reproduce: `blend_bound.py`.

## 10. Tables 6 and 7 contained transcription errors

Every row disagreed with the pipeline output. All tables are now generated
programmatically. The tail ratio is not determined to the quoted precision: successive
drafts gave 8.54, 8.41 and 7.61, re-measurement gives 8.46, and a Monte Carlo over
per-bin photometric uncertainty gives a 68 per cent interval of 2.37 to 10.48. Depth is
similarly method-dependent, 402 / 346 / 333 ppm across three detrending arms.

Reproduce: `mc_shape.py`.

## 11. A post-hoc stellar-temperature window was drafted and rejected

A host-temperature window of 3,900 to 4,800 K was proposed during revision to replace the
non-existent ceiling of item 14. The nine hosts span 3,945 to 4,779 K, so the window was
a description of the survivors with 45 K and 21 K of padding. It was rejected and never
reached the manuscript. Declared because it was nearly committed. The width criterion of
item 2 is retained because it is calibrated on objects outside the candidate set.

---

## Items 12 to 16: found in the pre-resubmission audit

## 12. Completeness was measured on Kepler and applied to a TESS search

Re-measured on 66 TESS hosts through the identical chain, trailing-morphology
completeness is lower by factors of 1.6 to 2.6 at the three shared depths:

| depth | TESS | published grid | ratio |
|---|---|---|---|
| 1,000 ppm | 0.35 | 0.895 | 2.56 |
| 2,000 ppm | 0.55 | 0.850 | 1.55 |
| 5,000 ppm | 0.60 | 0.950 | 1.58 |

The published values match a Kepler prediction built from measured Kepler noise (73.8 at
1,000 ppm) and not a TESS one (15 to 23). The grid's own cache directory is now empty and
no log records which cache was used; the data settles it.

Every completeness figure in the submitted version is withdrawn.

Reproduce: `morphology_completeness.py --cache <tess cache>`; `out_tess/`.

## 13. Solar-default stellar parameters were used as measurements

The SPOC TCE files carry a provenance string per stellar parameter — `tce_steff_prov`,
`tce_sradius_prov` — whose value is literally `Solar` where the parameter is a default,
with uncertainty exactly 0.0. **`tess_search.py` never reads any provenance column.**
32,620 catalogue rows across 7,402 TICs carry T_eff = 5,780 K with R = 1.0 Rsun, and
1,729 of the 17,127 measured targets are affected. For those, the equilibrium temperature
is an assumption and the gate's temperature criterion carried no information.

## 14. The 2,203 K "upper temperature cutoff" does not exist

It is Kepler-1520 b's equilibrium temperature computed by the pipeline's own validation
routine (`selftest.py`, `t_physics_gate_math`), which returns 2,202.8 K. Section 3.4 took
a positive-control reference value and described it as a selection threshold.

Separately, the cascade now reproduces fully: Channel A alone gives 506, with the EB veto
and status filter 262, and that set below approximately 1,950 K gives exactly 38. An
exhaustive scan at 25 K steps shows 1,950 K is the only threshold yielding 38. **Of the
nine objects presented, only three fall inside the 38; both headline objects lie above
the bound.** The paper reported a cascade and then presented candidates it excludes.

## 15. No cross-match against the TOI or CTOI catalogue

The Kepler branch checks `koi_disposition`. The TESS branch checks nothing: the only
occurrence of the TOI catalogue anywhere in the code is output text advising the user to
*submit* a candidate to it. The corrected selection returns six objects:

| TIC | what it is |
|---|---|
| 381714186 | **TOI-1839; TOI-1839 b is a confirmed planet**, 2.27 R_Earth, 7.1 M_Earth, period matching the measurement to six figures. The pipeline gave it a tail ratio of 10.15. |
| 388089437 | **TOI-2546, a double-lined spectroscopic binary** (SB2), composite spectrum |
| 32925763 | **TOI-2352**, catalogued planet candidate, V-shaped |
| 270079206 | contamination ratio **1.473** — more contaminating flux than target flux |
| 120660805 | contamination ratio **2.550** — 72 per cent of aperture flux from neighbours |
| 308752235 | T_eq **4,111 K**, above any dust survival temperature |

A confirmed, ordinary sub-Neptune emerging as the most dust-tail-like object in a
17,127-target search is a false positive established with certainty rather than inferred.

## 16. The declared positive control was absent and the run continued

`tess_search.py` lines 95-96 declare `CONTROL_TIC = 466376085` (BD+05 4868 Ab) as "the
positive control for this sample". Lines 233-239 check for it, find it absent, log *"not
in these sectors"*, and proceed. The logged reason is wrong: the object carries no SPOC
TCE, so no sector coverage would place it in a TCE sample.

**No known object of this class is in the searched sample.** Kepler-1520 b and KOI-2700 b
are Kepler targets, K2-22 b is K2, BD+05 4868 Ab has no TCE. The gate holds 63,471
distinct TICs and the measured set 17,127; none contains a known object.

Thresholds calibrated on one mission, completeness measured on another, applied to a
third, with nothing inside the searched data whose correct answer was known. This is why
item 2 went undetected, and it applies to any TCE-based search for this class.

---

## What is clean

The tuple-unpacking bug class is clean across all 27 pipeline scripts: every call site of
every tuple-returning function unpacks correctly. All 27 scripts parse. `selftest.py`
passes 11 of 12, the failure being a missing optional dependency in the audit container.

One caveat on `selftest.py`: its tolerances are wide enough to hide real bias. The
tail-ratio test injects 5.0 and accepts anything in (2.5, 9.0); it recovers 3.22. The
fitted tail ratio runs 35 to 45 per cent low, consistently, and the self-test is built to
pass that.

## Outstanding at time of deposit

Injection runs for reviewer items 1.2, 1.3, 1.4, 5.4, 5.9 and 7.7 are being re-executed
on TESS after items 12 and 6; earlier figures are withdrawn rather than carried forward.
K2-22 b has not been retrieved. The per-observing-group replication test, trend-window
variation, period and epoch perturbation, the P/2 fold and the difference-image
combination have not been performed.
