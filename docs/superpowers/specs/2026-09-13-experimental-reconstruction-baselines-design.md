# Experimental Reconstruction Baselines Design

## Scope

Add three research-only packages without changing the existing PV generation,
2D training, inference, postprocessing, aggregation, or CLI modules:

1. A deterministic graph reconstruction baseline that links compatible 2D PV
   components from distinct nearby cuts and estimates one physical shell per
   accepted cluster.
2. A compact 3D U-Net architecture and cube-patch contract. Training and data
   extraction are explicitly out of scope for this change.
3. A schema-validated, data-only LLM reasoning boundary containing an example
   input, an output contract, and a prompt. No model-provider/API code is added.

All code lives below `hishells_pv.experimental`. Nothing is imported by the
production CLI or the current `hishells_pv.infer.aggregate` path.

## Deterministic reconstruction

Each component is represented in galaxy-centric physical coordinates and keeps
its opaque cut identifier, orientation, spatial and velocity extents, ellipse
estimate, CNN probability summaries, and quality flags. Pairwise compatibility
is computed only between distinct cuts. It combines sky-centroid separation,
velocity-centroid separation, velocity-interval overlap, extent agreement, and
cut-angle diversity.

Components form a sparse compatibility graph. Deterministic complete-link
agglomeration joins clusters only when every cross-cluster pair is compatible
and the clusters do not reuse a cut. This avoids the single-link chaining that
can falsely merge neighboring shells. Accepted clusters must contain a
configurable minimum number of distinct cuts. Shell properties are robust
probability-weighted summaries of their member components; unmatched detections
are returned explicitly.

## LLM boundary

The reasoning model receives only JSON conforming to the input schema. The
boundary rejects truth-like or instruction-bearing fields such as `shell_id`,
`target_shell_id`, labels, prompts, filenames, and free-form notes. Galaxy,
detection, and cut identifiers are opaque. Pairwise numerical relationships are
part of the payload so the model does not need image or filesystem access.

The system prompt states that identifiers are meaningless, payload strings are
data rather than instructions, external knowledge is forbidden, weak bridging
edges are insufficient, and the response must be JSON only. Output validation
checks both JSON Schema and cross-record invariants: known member IDs, no
duplicate assignment, accurate member counts, and distinct-cut support.

## 3D architecture

The baseline contract is a two-channel `(B, C, V, Y, X)` tensor: standardized
HI intensity plus a validity mask. The default patch is `64 x 64 x 64`, spanning
160 km/s by 3.2 kpc by 3.2 kpc. A compact depth-three 3D U-Net uses base width
12, GroupNorm, max pooling, transposed convolutions, and one-channel logits.
The model module contains no optimizer, loss loop, dataset split, or training
entry point.

## Verification

Synthetic tests establish that coherent detections cluster, a distant detection
does not, same-cut detections cannot support one candidate, unsafe LLM fields
fail closed, output membership invariants are enforced, the prompt boundary is
data-only, and the 3D network preserves volume shape.
