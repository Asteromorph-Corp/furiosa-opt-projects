# E-means training kernels on RNGD

E-means uses RNGD for assignment, FP32 vector sums/counts, EMA, last-epoch means
and donor splitting, plus per-update centroid normalization/BF16 encoding.
`Params::emeans_device` defaults to `true`. The CPU
reference remains available with `Params { emeans_device: false, .. }`, or
`CLUSTERING=emeans EMEANS_DEVICE=0` in `ivf_bench`. Lloyd remains the default trainer.

## Execution boundary

The host samples/shuffles rows, prepares BF16 queries and original-f32 batch rows,
groups integer assignment IDs into routes and selects donors from a count snapshot
every five updates. Initial seed preparation and final returned-vector normalization
remain host work. Per-update centroid division, spherical normalization, BF16 rounding
and augmented norms run on RNGD; packed centroids stay in HBM. The EMA centroids are
read once at the end for the empty-final-cluster fallback. Count readback occurs only
at revival checkpoints and finalization. This is still a hybrid trainer: input
batch preparation, routing and input transfers remain on the host.

A logical update has two compute launches:

1. `assign_cached` first encodes all centroids from resident FP32 means, then loops
   over the query tiles inside the same device entry. Its distance
   operation computes only top-1 instead of the search probe's top-32. A second
   in-device reduction merges centroid partitions before returning one key per row.
2. `update` gathers groups of 32 original f32 rows, reduces their vectors/counts,
   updates persistent f32 EMA state, records unweighted sums in the last epoch,
   and divides sums by counts. The host supplies byte-offset routing, not sums.

Every five logical updates, the host snapshots dead clusters and samples distinct
live donors by count. `revive` gathers both children of each donor before either
write, halves their counts, applies alternating BF16-epsilon perturbations to their
vectors, and scatters their new state. It uses one extra launch when any split
is needed. A final `finish` extracts last-epoch means. Empty final clusters retain
their current EMA direction.

Counts occupy eight duplicated columns after the feature/padding columns so their
loads and broadcasts are aligned. Input rows append eight ones; reducing the same
rows therefore obtains counts together with vector sums. These columns are omitted
from returned vectors and from the donor perturbation pattern.

## Launch accounting

Reported host launch counts include compute entries, not PCIe DMA transfers.
An automatic 16,384-row batch over 262,144 training rows for three epochs has
48 logical updates: 96 assignment/update launches, up to 9 revival launches,
and one finalization launch (97 to 106 total).

The earlier host-EMA path invokes the search probe separately for every query
tile. For the same three epochs, it uses 192 compute launches on Sift/GistHuge
(4,096-query coarse shapes) and 768 on Gist/Deep/Openai (1,024-query coarse shapes).
It also unnecessarily computes 32 ranks per partition when training needs only one.

Logical batches larger than the compiled 16,384-row launch are split into pieces
with the packed centroid cache held fixed. Only the first piece refreshes the
cache; later pieces keep it even as the FP32 EMA means change. EMA decay is applied
only to the first piece and the same alpha weights every piece, preserving a single logical update. The cosine
schedule and revival frequency count logical updates, not pieces.

## Numerical and SDK details

Training L2 norms use the same BF16-rounded coordinates as the dot products
([paper Appendix J](https://arxiv.org/html/2611.09501v1)). A query-only positive margin proportional to the query norm
protects packed float-bit ranking near zero distance. It preserves the
unquantized ordering; packed-key quantization can still introduce ties. IP
assignment normalizes query/centroid directions to keep its key scores positive.
Updates sum the original f32 input values, not their BF16 copies. The CPU reference
uses f64 statistics, so full runs are not expected to be bitwise identical.

A routing tile has one writer per real centroid; a cluster's overflow runs occupy
later tiles. All real centroids appear in the first round, including empty ones,
so decay applies exactly once. Unused units write disjoint dummy rows. This avoids
atomic scatter-add and a partial inter-slice reduction.

The kernels compose plain device operations within `#[device]` entries, using
FP32 gather/reduce/update/scatter patterns informed by
[furiosa-opt-models](https://github.com/furiosa-ai/furiosa-opt-models/tree/c982976100d18d7a9641d5a8c22b89cec4544049),
particularly `ops/pointwise/add.rs` and `ops/index/scatter.rs`. No new SDK dependency
or model weights are required. The workspace is pinned to `furiosa-opt 0.10.0`.

`furiosa-opt` requires constant loop bounds, so loops guard their live prefix with a runtime
condition. Axis renaming is explicit: equal extents with different root names can
otherwise broadcast during tensor transfer. Kernels take caller-owned output tensors instead of
returning new tensors alongside mutated arguments, which fits the SDK 0.10.0 kernel ABI.

## Verification

`kernel::emeans::tests::statistics_match_reference` checks fused top-1 against separately launched partition ranks,
self-neighbor identity across a tail tile at normal and small vector scales, FP32 sums/counts/EMA and final means,
empty/overflow clusters, on-device donor splitting and complete training with
partial mini-batches.
The CPU reference has five arithmetic/schedule/convergence/revival tests.
`furivs-py/tests/test_emeans.py` checks both public trainers with L2/IP, original f32
result distances, save/load equality, serving, invalid options and logical batches
spanning multiple device pieces.


## Live routing transfers (SDK 0.10.0)

Only the live `routing.tiles` prefix is copied to the worst-case-capacity device
buffers. The update kernel reads no unused tail. `EMEANS_FULL_ROUTES=1` retains
full-capacity copies for comparison.


## Resident centroid encoding and SDK 0.10.0

`EMEANS_HOST_CENTROIDS=1` selects the previous host centroid encoder for A/B checks;
the default fuses device encoding into assignment. `EMEANS_BATCH_DMA=0` selects four
individual route writes; the default uses one SDK batched write of the same prefixes.
These switches do not change the EMA schedule, batch size or final-epoch estimator.

The encoder masks non-feature columns, normalizes IP directions, rounds features
to BF16, and computes L2 norms from those rounded coordinates. A two-BF16 high/low
norm plus constants produces the same augmented distance representation. The S-row
pitch is preserved when K differs (Deep: S=160, K=128). Reductions produce a pair
of scalar copies to meet the eight-byte DMA minimum; a transpose compacts them
before aligned broadcast. Full feature vectors are staged so live VRF storage
fits the 8 KiB per slice limit.

CPU and GPU FP32 reduction/normalization order differ. The GPU encoder is checked
against the rounded-coordinate norm in f64, allowing the two-BF16 representation's
rounding error (2e-5 relative including FP32 reduction). IP feature differences
are bounded by a BF16 ULP. Host/device centroid paths are not claimed bit-identical;
full/prefix and separate/batched transfer variants *are* checked byte-identical.

Production invokes direct kernel entry points rather than `.load()`-only preloaded kernel handles,
which matches how SDK 0.10.0 discovers kernel images. See [docs/rngd_results.md](rngd_results.md)
for measured RNGD outcomes.
