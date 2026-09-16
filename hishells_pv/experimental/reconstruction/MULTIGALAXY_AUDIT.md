# Dense baseline extension and type-aware follow-up — 2026-09-14

## Scope and user constraint

This completes the next two frozen baseline galaxy tests and an initial Holmberg
II failure audit. It does **not** implement or establish an improved detector.
The existing main pipeline, CNN checkpoint, extraction settings, and scientific
reconstruction rules remain unchanged. Experiment scripts and outputs are local
under `runs/reconstruction_multigalaxy_v1/`.

Expansion is supporting evidence when observable, not a universal acceptance
gate. Candidate existence and measurable expansion must be separate decisions.
Neither a closed PV ellipse nor two visible velocity branches is required for
every cavity. A candidate's catalog type must never be supplied to inference;
catalog types are used only for evaluation stratification.

## Frozen tests

NGC 3184 and NGC 7793 each received 2,048 newly generated blind cuts: 256 random
centers, all eight galaxy-frame orientations, seed 20260913. The source grid has
nominal 0.09-kpc spacing and a 20,000-cut cap; the final sample is **not** complete
0.09-kpc coverage. This repeats the Holmberg II sampling recipe with the existing
shared 5-kpc x 200-km/s, 96 x 256 PV sampler. Selection does not read catalogs or
labels. All new cuts obtained local velocity from the cube-derived moment-1 map.

CNN probability threshold remains 0.075; extraction uses four-connectivity,
minimum four valid pixels, and removes padded/unobserved regions. Reconstruction
retains spatial tolerance 0.6 kpc, velocity tolerance 30 km/s, minimum extent
ratio 0.45, pair score 0.55, and minimum two distinct cuts. The existing run-local
cached scheduler is reused without changing these rules.

| Galaxy | Catalog | Covered by >=2 cuts | Matches | Candidates | Unmatched | Catalog recall | Catalog precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DDO 53 (previous) | 3 | 3 | 2 | 35 | 33 | 66.7% | 5.71% |
| Holmberg II (previous) | 40 | 40 | 27 | 488 | 461 | 67.5% | 5.53% |
| NGC 3184 (new) | 40 | 24 | 12 | 412 | 400 | 30.0% | 2.91% |
| NGC 7793 (new) | 27 | 25 | 17 | 538 | 521 | 63.0% | 3.16% |

NGC 3184 coverage-conditioned recall is 12/24 = 50%; NGC 7793 is 17/25 = 68%.
The same cut budget clearly does not provide equal physical coverage. Sixteen
NGC 3184 entries and two NGC 7793 entries fail the two-cut coverage criterion.
That criterion itself is only geometric observability, not a sensitivity or
independent-information guarantee.

Recovery by catalog type (matches / entries):

| Galaxy | Type 1 | Type 2 | Type 3 |
| --- | ---: | ---: | ---: |
| DDO 53 | 1/1 | 1/1 | 0/1 |
| Holmberg II | 19/26 | 2/5 | 6/9 |
| NGC 3184 | 10/35 | 2/5 | none cataloged |
| NGC 7793 | 8/16 | 6/8 | 3/3 |

These small, heterogeneous denominators and unequal coverage preclude strong
type-specific performance claims. NGC 3184 is an especially useful reminder
that a closed two-branch expansion signature cannot be the universal target:
its local catalog contains 35 Type 1 and five Type 2 entries, with no Type 3.

The two new runs together produce 29 matches among 950 candidates: catalog
precision 3.05%, whole-catalog recall 43.28%, and F1 5.70%. Neither the original
nor the extended results support calling this a satisfactory end-to-end finder.
The counts are supported one-to-one catalog correspondences, not independently
verified physical reconstructions. Unmatched candidates remain unclassified;
they may include spurious detections, fragments, duplicates, and uncataloged
objects. Geometric matching without candidate-member cut support would count
16 and 21 matches; those weaker counts are not the recovery result.

Matching retains the previous center, radius-ratio, velocity-center, and
candidate-member-cut support gates. No expansion-fit diagnostic is used to
accept/reject candidates. Nevertheless, evaluation is not completely agnostic
to kinematics: Type 2/3 coverage uses the catalog expansion envelope, and the
velocity-center gate uses the catalog Vexp entry or two model bins. Type 1
coverage uses a fixed 10-km/s cavity half-band. These assumptions, catalog
uncertainties, and the legacy FELO-HEL velocity convention need an explicit
evaluation sensitivity audit before publication. Do not silently loosen gates
to improve the reported recovery count.

## Initial Holmberg II audit

### Quantitative diagnostics

- Of 461 unmatched candidates, 86 lie within one catalog major radius of some
  catalog center, 236 between one and three radii, and 139 beyond three radii.
  This uses the minimum normalized sky separation across catalog entries and
  ignores velocity. It is **not** a duplicate/false-positive classification.
- Only 18 candidates draw all support from a single sampling center; all 18 are
  unmatched. Removing this weakness alone would not solve the excess. Another
  191 candidates use two distinct centers, of which 187 are unmatched. Different
  centers can still probe highly correlated material within one beam.
- Nineteen catalog entries have multiple geometrically eligible candidates.
  This motivates duplicate/fragmentation investigation, but does not establish
  that all those candidates represent the same object.

For each of the 13 missed catalog entries, count candidates remaining after the
fixed gates in the order center -> velocity -> radius -> supporting cuts:

| First gate leaving no eligible candidate | Catalog IDs | Count |
| --- | --- | ---: |
| Center | 7 | 1 |
| Velocity, after center | 27 | 1 |
| Radius, after center and velocity | 5, 21, 26, 30, 31, 36, 40 | 7 |
| Supporting cuts, after geometry | 14, 22, 25, 28 | 4 |

This decomposition is gate-order dependent, not an independent causal attribution.
Six of the seven radius-stage misses have only overlarge candidates after the
center/velocity gates. Catalog 40 instead has an undersized remaining candidate
(radius ratio 0.41). Examples: catalog 5's candidate has radius ratio 2.22;
catalog 30's is 2.02. Both fall outside the frozen 0.5–2 ratio range. This
motivates better size estimation and uncertainty handling, not tuning the
matching boundary around particular test objects.

### PV inspection

The audit renders all 13 misses, selecting each shell's covered cut with maximum
integrated CNN probability inside its catalog evaluation envelope. It also
renders 12 unmatched candidates: four randomly selected from each of the three
positional distance groups, seed 20260914. Each unmatched candidate uses its
highest-mean-probability member cut. These are intentionally informative views,
not an unbiased pixel sample or independent physical validation.

Seven PNG sheets show raw PV intensity, CNN probabilities with a fixed 0–1
scale, the 0.075 contour, and, for misses, the catalog evaluation envelope.
Raw intensities are contrast-scaled per displayed window; brightness is not
comparable between panels, and these figures are not S/N measurements.

Inspection shows several failure modes worth testing:

- Strong CNN regions can be broader than the catalog envelope (e.g. misses 5,
  21, 26, 31, 36). Some regions bridge neighboring depressions. A high CNN score
  does not ensure that one component represents one physical cavity.
- Miss 7 has relatively weak, one-sided CNN evidence in the selected cut. A
  universal two-branch requirement would be inappropriate for such a Type 2
  case.
- Some unmatched examples retain cavity-like depressions in their selected raw
  cuts, including candidates far from catalog centers. These cannot honestly be
  labeled noise or new discoveries from a single selected PV view.
- Some selected components touch the PV window boundary. Their measured extent
  can be censored rather than a complete size measurement.

This is an initial inspection, not a completed expert classification of all 461
unmatched candidates. Multi-cut and channel-map/cube review, with matched-shell
controls and blinded assessment, remains necessary. No conclusion here changes
any candidate's label or the reported metrics.

## Type-aware next comparison: proposed, not implemented

1. **Geometry-first reconstruction.** Fit a common sky footprint and a coherent
   local velocity interval across cuts. Use each cut's actual offset and angle;
   a chord length is not automatically a shell diameter. Treat censored extents
   as incomplete observations. Start with simple circular/elliptical footprints
   and robust residuals rather than requiring an expanding surface.
2. **Evidence-aware consolidation.** Compare overlapping candidate hypotheses
   using shared spatial/velocity support and whether a single footprint can
   explain their combined observations. Allow compatible fragments/branches
   from the same cut, counting that cut once. Do not merge merely because
   centroids are close, or discard distinct overlapping shells by center alone.
3. **Independent confirmation.** Test predictions on cuts separated in sampling
   location/angle and, when feasible, distinct resolution elements. Assess raw
   HI context, cavity contrast, and partial boundary support; do not reject
   cavities simply because their centers have low intensity or rims are open.
4. **Optional kinematic evidence.** Compare cavity-only, partial-branch, and
   two-branch expansion hypotheses with a local velocity gradient/nuisance
   model. Report expansion as measured, unresolved, or not supported. A missing
   measurable expansion must not automatically reject a coherent cavity.
5. **Controlled ablation.** Compare frozen baseline, consolidation alone,
   geometry-first reconstruction, then geometry plus optional expansion
   evidence. Report shell precision/recall, duplicate/fragmentation diagnostics,
   radius errors, and performance by catalog type. An improvement that only
   keeps easy expanding Type 3 shells is not a general solution.

Choose/tune inference thresholds and model-selection rules on development
galaxies such as the original validation set, not on the four inspected test
galaxies. These historical test galaxies remain exploratory evaluation data;
they are no longer pristine holdouts. No retraining was performed in this batch.

## Runtime, verification, and artifacts

Generation took 17.5 s for NGC 3184 and 17.8 s for NGC 7793. CNN inference took
71.0 s total for 4,096 cuts on CPU, excluding model loading. Extraction took
8.43/8.87 s and cached reconstruction 6.76/10.30 s respectively, excluding
catalog evaluation and output serialization. These are local exploratory
timings, not controlled hardware benchmarks.

The targeted reconstruction/evidence/evaluation and scheduler-equivalence suite
passed 106 tests. Artifact checks verify 2,048 cuts and 256 centers per new
galaxy, no catalog-centered generation, identical checkpoint/extraction/gates,
and unique one-to-one match assignments.

Reproduction from the repository root:

```sh
python -m hishells_pv.experimental.reconstruction.recipes.generate_samples \
  --galaxies ngc_3184 ngc_7793 --output runs/reconstruction_multigalaxy_v1/data
python hishells_pv/experimental/reconstruction/cache_real_predictions.py \
  --data-root runs/reconstruction_multigalaxy_v1/data \
  --model artifacts/models/hi_shell_pv_unet_clean_physical_baseline.keras \
  --output runs/reconstruction_multigalaxy_v1/predictions
python -m hishells_pv.experimental.reconstruction.recipes.cached_schedule \
  --cache runs/reconstruction_multigalaxy_v1/predictions \
  --output runs/reconstruction_multigalaxy_v1/results
python -m hishells_pv.experimental.reconstruction.recipes.audit_hoii \
  --run-root runs/reconstruction_hoii_dense_v1 \
  --output runs/reconstruction_multigalaxy_v1/audit_hoii
```

These run recipes intentionally refuse to overwrite existing output directories.
Use a fresh run root/output path for repeats. The original run copies and generated artifacts are ignored by Git; preserve
them separately when archiving the experiment. Portable recipe copies now ship
under `hishells_pv/experimental/reconstruction/recipes/`; use the commands above
and the [collaborator guide](../COLLABORATOR_GUIDE.md). Run the CNN caching step
with a working TensorFlow environment if separate from the astronomy environment.

Completed machine-readable results: `runs/reconstruction_multigalaxy_v1/results/summary.json`.
Per-galaxy folders contain matches, metrics, coverage, CNN contact, evidence,
and expansion diagnostics (diagnostic only). The audit's `audit.json` records
the candidate positional/support statistics and selected panels; PNG sheets
are `runs/reconstruction_multigalaxy_v1/audit_hoii/panel_01.png` through `panel_07.png`.
