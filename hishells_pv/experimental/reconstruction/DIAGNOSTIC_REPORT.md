# Deterministic reconstruction feasibility diagnostic — 2026-09-13

> Historical diagnostic. The later [multi-galaxy audit](MULTIGALAXY_AUDIT.md)
> supersedes the expansion-first recommendation below: geometry/cavity
> consistency comes first, and expansion is optional supporting evidence.

## Decision

Prioritize a deterministic reconstruction with an explicit expansion model.
The current complete-link implementation is a candidate grouping heuristic,
not a validated physical reconstruction. The tests below do not establish that
an LLM is necessary, or that either method is accurate on observed galaxies.
The current production pipeline and reconstruction algorithm were not changed.

## Reproduction

```sh
python -m hishells_pv.experimental.reconstruction.stress_test
python -m hishells_pv.experimental.reconstruction.expansion_diagnostic
python -m pytest -q
```

All 27 repository tests passed after adding the diagnostic scripts and six
tests for their metric calculations and algebraic fit. Performance failures in
the stress experiment are reported measurements, not assertions hidden behind
passing unit tests.

## Existing grouping method: 1,000 synthetic scenes

Each condition uses seeds 0–99 with unchanged default reconstruction settings.
Truth is kept outside the payload. Exact recovery requires every predicted
membership set to equal a truth set, with no missing groups or extra candidates.
This strict membership criterion is not shell-level spatial IoU or a population
precision/recall estimate. The chosen condition frequencies are artificial.

| Condition | Scenes with exact recovery / 100 | Observed behavior |
| --- | ---: | --- |
| Isolated shell plus distant singleton | 100 | Correct group and abstention |
| Two well-separated shells | 100 | Correct separation |
| Two small shells 0.35 kpc apart | 0 | One false merge in every scene |
| Same-sky narrow groups separated by 10 km/s | 0 | One false merge in every scene |
| Offset chords across a radius-1-kpc shell | 0 | Incomplete recovery; 31 scenes fragmented |
| Multiple components from the same cut per shell | 0 | Fragmentation in every scene |
| Only one detected cut | 0 | Abstention by design; sensitivity ceiling |
| Correlated parallel false detections | 0 | One false candidate in every scene |
| Widely separated false detections | 100 | Correctly no candidates |
| Shell centroids with 0.25-kpc Gaussian scatter | 38 | Missing members and fragmentation |

Median per-scene grouping runtimes ranged from about 0.005 to 0.355 ms on this
machine, excluding schema validation and Python startup. These scenes contain
at most eight detections; they say nothing about full-galaxy scaling. The code
builds all pairs and repeatedly evaluates candidate cluster merges, so the
earlier description of a sparse graph was inaccurate.

Root causes identified in the source:

- Absolute spatial and velocity gates ignore shell scale and measurement error.
- Velocity-interval IoU is computed but not used in gating or scoring.
- A distinct-cut ID is treated as independent support even for correlated cuts.
- The one-component-per-cut rule cannot represent separated branches/fragments
  of one shell in a single PV slice. Independent support should count unique
  cuts even when several components from a cut are assigned to one shell.
- A centroid/extent record discards the position–velocity curvature. Whether an
  extra component is noise or part of a shell cannot always be decided from
  these summaries. This information loss affects both deterministic and LLM
  approaches.

## Uniform expansion: a separate physical fit diagnostic

For a thin spherical shell with radius R, intrinsic radial expansion u, sky
center (x0,y0), and line-of-sight center velocity v0:

    ((x-x0)^2 + (y-y0)^2)/R^2 + (v-v0)^2/u^2 = 1

Uniform intrinsic expansion does not mean uniform observed velocity along a
cut. At cut offset b and along-cut coordinate s, the branches follow
v = v0 +/- u*sqrt(1-(s^2+b^2)/R^2). Each shell has its own expansion speed.
This ideal model neglects rotation gradients, beam/channel response, thickness,
asymmetry, and incomplete visibility; these require explicit treatment later.

The experiment uses R=0.6 kpc, u=12 km/s, center=(0.1,-0.2,100), four cut
angles/offsets, 5-pc Gaussian positional noise, and 0.3-km/s velocity noise.
An algebraic least-squares fit estimates all five physical parameters from
three cuts. The fourth is withheld. It fits wall points, not CNN-filled masks.
No truth parameters are passed to the fitting function.

A paired negative control shuffles velocities within each cut while preserving
the exact position and velocity marginals. This preserves per-cut means, ranges,
and bounding boxes but destroys the position–velocity relationship. These are
deliberately constructed nulls, not a realistic model of all HI contaminants.

| Measurement | Uniform expansion, 100 seeds | Velocity-scrambled, 100 seeds |
| --- | ---: | ---: |
| Nonphysical/invalid fits | 0 | 40 |
| Median withheld-cut residual | 0.027381 | 0.601784 |
| Runs with withheld-cut residual < 0.1 | 100 | 0 |
| Median fractional radius error | 0.006581 | 0.357069 |
| Median fractional expansion-speed error | 0.004518 | 1.716151 |

Residual is median(abs(q-1)), where q is the left side of the surface equation.
The 0.1 cutoff is illustrative and uncalibrated. Medians for scrambled data
exclude the 40 invalid fits; invalid fits never pass the cutoff. Their parameter
errors are measured relative to the parent shell and have no physical meaning
as shell estimates. Low recovery errors for data generated from the fitted model
establish numerical feasibility only, not astronomical accuracy.

Existing `pv/label_pv.py` already uses a sqrt(1-rho^2) velocity envelope for
Type 2/3 labels, but paints its interior. Fitting every foreground pixel as a
wall point would therefore be wrong. A future adapter must extract reliable
boundaries or compare forward-modelled filled masks to the probability maps.
Type 1 labels use a separate cavity band and should not be required to show
resolved expansion. Synthetic masks created by the same labelling formula
cannot provide independent scientific confirmation of that formula.

## Real-data readiness

All 19 configured THINGS cube links resolve. An archived component file was
found at:

`runs/pv_unet_standardized_5kpc_200kms_20260521_015917/candidate_components_threshold_0p075.json`

It contains 17,188 components across eight galaxies: 16,029 catalog-standardized,
553 deployment-grid, and 606 random-background components. There are 6,799
validation and 10,389 test rows, but those row split labels do not establish
galaxy-held-out independence. Its run differs from the shipped clean physical
baseline. It has not been used to claim blind reconstruction accuracy.

## Next decisive experiment

1. Freeze the existing detector and verify its galaxy/shell training provenance.
   Select development and held-out galaxies accordingly; retrain the detector
   with galaxy separation if necessary for an unseen-galaxy claim.
2. Run blind cuts and preserve physical (x,y,v), validity, CNN probabilities,
   contours/envelopes, cut geometry, and beam/channel uncertainties. Retain all
   relevant components; keep catalog truth in a separate evaluation table.
3. Use permissive spatial/velocity grouping to propose candidates, then jointly
   fit their projected expansion signatures. Count distinct cuts for support,
   allow multiple branches within one cut, and test nearby multi-shell fits.
4. Tune fit acceptance, splitting, and deduplication only on development data.
   Compare the fixed grouping heuristic and physical fit on identical detections.
5. Evaluate shell precision/recall/F1, false merging, fragmentation, center/radius
   and velocity/expansion errors against catalog plus blinded adjudication.
   Report results by shell type and by resolution; catalogue nonmatches need
   review rather than automatically being treated as physical false positives.
6. Reserve the LLM comparison for the same locked inputs and evaluation, if the
   physical baseline leaves meaningful residual errors. A reasonable proposed
   go/no-go margin is at least five absolute shell-F1 points or a 20% reduction
   in merge/fragment errors at matched recall, with uncertainty assessed by
   resampling galaxies. These margins require scientific agreement before use.

The physical interpretation follows the ideal expanding-shell picture; actual
THINGS holes span diverse morphologies and are affected by shear. See Bagetakos
et al., [The Fine-Scale Structure of the neutral Interstellar Medium in nearby
Galaxies](https://arxiv.org/abs/1008.1845).
