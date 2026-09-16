# Real CNN reconstruction test and PV reasoning contract — 2026-09-13

Follow-up: [dense NGC 3184/7793 results, initial Holmberg II failure audit, and
type-aware next comparison](MULTIGALAXY_AUDIT.md) (2026-09-14).

## What is trained?

Only the existing 2D CNN has trained weights. The current deterministic
reconstruction applies fixed pairwise rules and complete-link clustering, with
weighted geometric summaries. It has no optimizer, training examples, or learned
weights. Clustering is commonly called unsupervised, but no unsupervised neural
network is trained here. A future expansion fit would estimate parameters for
each candidate, rather than train a shared neural model.

All real-data runs below kept the same reconstruction settings: spatial
tolerance 0.6 kpc, velocity tolerance 30 km/s, minimum extent ratio 0.45,
minimum pair score 0.55, and at least two distinct cuts. CNN threshold was
0.075, with 4-connected components of at least four valid pixels. No parameter
search or threshold tuning was performed on these results.

## Data and provenance

The shipped checkpoint SHA-256 is
`7e6b3a00378e5d76c72a1954b95cab508e5f799f5def0b589146a751ce9ff6e0`.
It matches the archived clean-baseline `high_recall_model.keras` exactly.
Existing per-PV finite-value z-score normalization was reproduced, followed by
one forward pass per 96x256 cut, with no labels used during inference.

The archived clean-baseline manifests list ten training galaxies, four
validation galaxies, and four test galaxies without galaxy overlap. The four
test galaxies are DDO 53, Holmberg II, NGC 3184, and NGC 7793. This supports
the original split provenance, but these data have been inspected historically;
the present evaluation is exploratory, not a newly sealed publication test.

Raw FITS cube links are available. New predictions were generated from existing
blind PV arrays, rather than the largely catalog-centered archived component
tables. FITS beam values were recovered from AIPS HISTORY using the existing
postprocessing utility. Metadata velocity axes were used directly, including
descending axes. The tangent sky frame handles the FK5/ICRS transformation;
velocities retain the legacy FELO-HEL convention. Astropy normalizes that header
to VOPT-F2W/BARYCENT; no new velocity-frame correction was applied. That legacy
convention deserves explicit verification before publication-level velocity
errors are interpreted.

There were three experiments:

1. All 384 blind cuts from the existing four-galaxy test manifest (96 per galaxy).
2. DDO 53: 256 centers selected uniformly without replacement from the dense
   blind grid, seed 20260913; all eight orientations were retained at every
   center, for 2,048 cuts. Center selection never consulted shell labels or
   catalog coordinates.
3. Holmberg II: new blind PV cuts from the real cube, using the same nominal
   0.09-kpc galaxy-frame grid, 20,000-cut cap, random seed, 256 selected centers,
   and eight orientations as the DDO 53 experiment. No catalog or label file was
   read during generation or prediction. This is a subsample of that grid, not
   complete 0.09-kpc sampling.

## Matching and coverage

Catalog truth is loaded after reconstruction. A candidate/catalog pair is
eligible when:

- center separation <= max(catalog major radius, synthesized beam major FWHM);
- candidate-to-catalog major radius ratio is between 0.5 and 2;
- velocity-center separation <= max(catalog expansion entry, two model bins);
- at least two cuts contributing to that candidate intersect valid data in the
  catalog shell's projected envelope.

Pairs are matched one-to-one, maximizing match count before minimizing
normalized center/velocity offsets. Coverage uses the catalog ellipse and
expansion envelope for Types 2/3, and a 10-km/s cavity half-band for Type 1.
It does not guarantee adequate angular diversity, beam resolution, or S/N.

Catalog precision means matches / candidates, with unmatched candidates counted
as false for bookkeeping. An incomplete catalog means these are not confirmed
false discoveries. Counts of multiple eligible matches are geometric ambiguity
proxies, not definitive physical merging/fragmentation measurements.

## Results

| Data | Cuts | Components | Candidates | Catalog shells | Covered by >=2 cuts | Supported matches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DDO 53 sparse | 96 | 12 | 1 | 3 | 0 | 0 |
| Holmberg II sparse | 96 | 78 | 10 | 40 | 6 | 2 |
| NGC 3184 sparse | 96 | 92 | 8 | 40 | 1 | 0 |
| NGC 7793 sparse | 96 | 103 | 13 | 27 | 1 | 1 |
| Four-galaxy sparse total | 384 | 285 | 32 | 110 | 8 | 3 |
| DDO 53 denser sample | 2,048 | 130 | 35 | 3 | 3 | 2 |
| Holmberg II denser sample | 2,048 | 2,074 | 488 | 40 | 40 | 27 |

The sparse total has catalog precision 9.38%, recall 2.73%, and F1 4.23%.
The coverage-conditioned catalog recall is 3/8 = 37.5%; the sparse geometry
therefore confounds whole-catalog recall with inadequate observing coverage.

The denser DDO 53 sample has catalog precision 5.71%, recall 66.67%, and F1
10.53%, with 33 unmatched candidates. These results do not establish that the
current centroid heuristic is a good final reconstruction algorithm.

Earlier position-only matching produced five sparse-set correspondences.
Requiring support from the actual observing cuts removes two of them, leaving
the three reported above. Dense DDO 53 retains two under either rule. Both
counts are retained in the machine-readable metrics; this was an evaluation
correction, not a change to predictions or tuning of the reconstruction.

For denser DDO 53:

| Catalog shell | Type | Valid intersecting cuts | Cuts with any CNN pixel >=0.075 in catalog envelope | Reconstructed match |
| --- | ---: | ---: | ---: | --- |
| 1 | 1 | 10 | 9 | yes |
| 2 | 2 | 12 | 5 | yes |
| 3 | 3 | 4 | 0 | no |

The last column of CNN contact is deliberately optimistic: one pixel suffices,
so it is not a shell detection metric. Nevertheless, under this projected
catalog envelope the missed Type 3 shell has no threshold-level CNN evidence.
Reconstruction cannot reliably recover a signature that did not reach its input.
Review the cube, selected cuts, detector output, and catalog alignment before
attributing that miss solely to grouping.

The two matched candidates have center errors of 0.022 and 0.183 kpc, radius
errors of +45.2% and +57.1%, and velocity-center errors of +4.28 and +1.09 km/s.
Their observed velocity half-widths are 17.19 and 20.47 km/s. These are not
expansion-speed measurements; the catalog expansion entries are both 8 km/s.

Of 40,264 above-threshold pixels in the denser sample, 17,247 were outside the
valid observed region and were excluded before component extraction. Preserving
the padding/validity metadata is essential for both reconstruction approaches.

## Expansion diagnostic on real candidate envelopes

As a separate diagnostic, sampled CNN interval boundaries were passed to the
existing algebraic spherical-surface fit, with one contributing cut withheld.
No fit result was used to filter or improve the catalog scores above.

Of 35 dense candidates, 19 allowed a positive algebraic fit, two gave invalid
fits, and 14 lacked enough uncensored multi-cut boundary support. The valid-fit
withheld-cut residuals range from approximately 0.131 to 8.215; none pass the
0.1 illustrative threshold used in the idealized synthetic diagnostic.

This is not proof that the candidates lack expansion. The fitted boundaries
come from thresholded filled-region CNN masks, may be partial/censored, and
the fit currently lacks robust loss, native beam/channel convolution, and a
rotation-gradient model. The idealized wall-point fit cannot simply be treated
as an established real-data classifier. Type 1 cavities also must not be forced
to satisfy a resolved-expansion criterion.

## Updated LLM input

`examples/real_pv_v2_request.json` is a self-contained, approximately 70-kB JSON
request containing instructions, a strict output schema, and eight real
detections from eight cuts. It was selected numerically near the highest
mean-probability component, without using catalog matches. It is an illustrative
subset, explicitly identified as such, not a representative benchmark sample.

The v2 contract includes:

- Shared sky coordinates, cut centers/directions and slit widths.
- Sampled position-dependent foreground velocity intervals, preserving gaps.
- Valid velocity intervals and censoring at padding/observation boundaries.
- Probability summaries, beam FWHM, model bins, and native channel spacing.
- Explicit filled-region semantics and spatial-sampling completeness.
- Uniform-expansion physics, cross-cut consistency, unresolved-cavity handling,
  and permission to assign several branches from one cut to the same shell.
- Separate nullable expansion speed and observed velocity half-width outputs.

It excludes catalog IDs, truth masks, source filenames, galaxy names, and
deterministic membership/compatibility decisions. The prompt makes the physics
an explicit hypothesis rather than asserting that every detection is a shell.
More relevant PV information is useful; truth-derived context would invalidate
the comparison. There is no provider/API integration.

## Compute and artifacts

TensorFlow in the default Python 3.13 environment crashed during import. The
existing Python 3.11 `tf` environment ran TensorFlow 2.18.1 on CPU successfully;
no packages were installed. CNN inference took 6.27 s for 384 cuts and 33.43 s
for 2,048 cuts, excluding model load. Dense extraction took about 6.5 s and
clustering 0.19 s. Timings are local measurements, not hardware-independent
performance promises.

Authoritative final artifacts:

- `runs/reconstruction_real_v1/results/summary.json`
- `runs/reconstruction_real_dense_v1/results/summary.json`
- Per-galaxy `evidence.json`, `deterministic_output.json`, `matches.json`,
  `catalog_truth.json`, `catalog_coverage.json`, `catalog_covered_cut_ids.json`,
  `catalog_cnn_contact.json`, `expansion_diagnostics.json`, and `metrics.json`.
- `hishells_pv/experimental/reconstruction/examples/real_pv_v2_request.json`

`predictions/manifest.json` preserves source paths, input hashes, checkpoint
hash, normalization, selection, and runtime. Earlier intermediate evaluation
directories are retained for audit; only the `results/` directories use all
final support and contact diagnostics. Cached maps and large full-galaxy
requests are local run artifacts, not intended for source control.

The commands below require the archived cut datasets at the indicated local
paths (not included in Git) and a working TensorFlow Python for caching. For
fresh-cube generation with the now-packaged recipes, use the
[collaborator guide](../COLLABORATOR_GUIDE.md). Reproduce into new directories:

```sh
python hishells_pv/experimental/reconstruction/cache_real_predictions.py \
  --data-root training_data/standardized_5kpc_200kms_clean_physical_baseline \
  --model artifacts/models/hi_shell_pv_unet_clean_physical_baseline.keras \
  --output runs/reconstruction_repeat/predictions
python -m hishells_pv.experimental.reconstruction.real_data_test \
  --cache runs/reconstruction_repeat/predictions --output runs/reconstruction_repeat/results

python hishells_pv/experimental/reconstruction/cache_real_predictions.py \
  --data-root training_data/ddo53_physical_galaxy_grid_0p09kpc \
  --model artifacts/models/hi_shell_pv_unet_clean_physical_baseline.keras \
  --max-centers 256 --seed 20260913 --output runs/reconstruction_dense_repeat/predictions
python -m hishells_pv.experimental.reconstruction.real_data_test \
  --cache runs/reconstruction_dense_repeat/predictions --output runs/reconstruction_dense_repeat/results
```

Next: review real PV boundaries and the missed shell, then evaluate a robust
forward model of filled PV regions with expansion and nuisance gradients. Tune
acceptance and splitting on development galaxies. Compare any LLM on the same
PV evidence, not on summary fields that discard the expansion signature.

## Richer-galaxy follow-up: Holmberg II

The new 2,048-cut sample covers all 40 catalog entries with at least two valid
intersecting cuts. All 40 have some threshold-level CNN contact in at least one
cut; 39 have contact in at least two. Contact remains an optimistic one-pixel
diagnostic, not a detected-shell label or proof of adequate reconstruction input.

The frozen grouping rules yield 488 candidates and 27 supported, one-to-one
catalog matches: recall 67.5%, catalog precision 5.53%, and F1 10.23%. There
are 461 unmatched candidates and 13 missed catalog entries. Geometric matching
without requiring support from candidate-member cuts would count 31; that
weaker count is not used as the recovery result.

| Catalog type | Catalog entries | Matched |
| --- | ---: | ---: |
| 1 | 26 | 19 |
| 2 | 5 | 2 |
| 3 | 9 | 6 |

Across the 27 matches, median center error is 0.129 kpc, median absolute major
radius relative error is 31.2%, and median absolute velocity-center error is
1.28 km/s. These are conditional on passing the matching gates, not unbiased
errors across all shells. No physical expansion-speed recovery is established.

Missed catalog IDs are 5, 7, 14, 21, 22, 25, 26, 27, 28, 30, 31, 36, and 40.
Twelve of those have optimistic CNN contact in at least two cuts, so absence of
any above-threshold signal is not the sole explanation for these misses. Weak
or poorly shaped masks, component extraction, grouping, size estimation, and
catalog alignment all remain possible contributors. Nineteen catalog shells
have multiple eligible candidate matches, a duplicate/fragmentation warning,
not a verified physical fragmentation count. One candidate is eligible for
multiple catalog entries, also only an ambiguity proxy.

### Runtime and isolated scheduling change

PV generation took 16.1 s and CNN inference 33.84 s on CPU. The original
all-group-rescan clustering implementation was still running after roughly ten
minutes. It was interrupted after a run-local cached scheduler completed.
The cached scheduler reuses the existing `_can_merge` function, preserves its
summation order and exact priority/tie ordering, and only recalculates pairs
involving a newly merged group. Neither scientific gates nor the production
reconstruction source were changed.

The scheduler passed 80 reference-equivalence cases, including ties and same-cut
conflicts, and reproduced the entire prior dense DDO 53 and sparse Holmberg II
reconstruction outputs exactly. Full dense Holmberg II output equivalence was
not measured because the original run was interrupted. The cached run measured
8.99 s for extraction and 10.96 s for reconstruction. These timings exclude
model loading, catalog evaluation, serialization, and are not isolated hardware
benchmarks: the slower duplicate process was still active during this run.

Artifacts are under `runs/reconstruction_hoii_dense_v1/`:

- `generate_sample.py`: isolated run recipe reusing the existing PV sampler.
- `data/sampling_provenance.json`: grid selection and seed.
- `predictions/manifest.json`: checkpoint/input hashes and inference provenance.
- `cached_schedule.py` and `test_cached_schedule.py`: run-local scheduling and
  equivalence tests, developed test-first; not installed into the main pipeline.
- `results_cached/summary.json` and `results_cached/ho_ii/`: completed results.
- `results/`: interrupted reference run; do not use as completed results.

Reproduce the completed evaluation into a new directory:

```sh
python -m hishells_pv.experimental.reconstruction.recipes.cached_schedule \
  --cache runs/reconstruction_hoii_dense_v1/predictions \
  --output runs/reconstruction_hoii_dense_v1/results_cached_repeat
```

Conclusion: Holmberg II supplies a much stronger test than three-entry DDO 53,
and the baseline recovers approximately two-thirds of catalog entries with good
sampling coverage. However, its very low catalog precision and numerous
ambiguous duplicate matches prevent calling it a satisfactory shell finder.
This does not establish a need for an LLM: a deterministic PV-physics fit,
candidate consolidation, and acceptance criteria have not yet been evaluated.
