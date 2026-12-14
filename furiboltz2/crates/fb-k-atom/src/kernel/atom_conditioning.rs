//! The atom encoders that condition the atom transformers: upstream `AtomEncoder` of the input embedder and of the
//! diffusion conditioning (structure mode), and the per-layer AdaLN terms of `s = c`. A table written in a launch is
//! never gathered in it, so each encoder runs in two launches.
use super::ops_atom::{
    AtomRows, AtomWindows, BiasHeads, Block, FeatureRows, FeatureWeights, Features, Flits, Four, Lanes, Layers,
    LoadCluster, LoadSlice, PairChannels, PairLayerLayout, PairMlpWeights, PairOutputs, PairProjectionWeights,
    PairTableWeights, Position, PositionProjectionLayout, PositionProjectionWeights, RowCluster, RowSlice, SingleChannels, SingleWeights, Terms, TermWeights,
    TokenPlacement, TokenRows, Two, TwoBlocks, Vectors,
};
use super::ops_diffusion_attention::window::{Channels, Chip, Key, Query};
use super::pairs::{
    ChannelMajor, KeyIndex, KeyMask, PairInputs, PairTermRows, PairWeights, Vector, add_pairs, affine_pairs,
    gather_geometry, gather_keys, initial_pairs, key_registers, load_all, load_slot, norm_pairs, normalize_pairs,
    pair_mlp, position_terms, project_pairs, to_channel_major,
};
use super::precision::{AtomPrecision, ConditioningPrecision};
use super::rows::{
    BlockWeights, Rows, add_channels, add_rows, channel_registers, halves, norm_affine_rounded,
    norm_affine_unrounded, norm_scaled, norm_scaled_rounded, project, project_biased, project_halves,
    project_token, project_token_halves, round, sigmoid, sigmoid_f32, token_halves, widen, zip,
};
use fb_prim::nn::precision::{Faithful, Fast, Halves, Precision};
use furiosa_opt_std::prelude::*;

/// The per-layer AdaLN terms of three atom layers, `[Terms, Window, Query, Channels]`: slots `6 · layer + (attention
/// scale, attention shift, attention gate, transition scale, transition shift, transition gate)`.
pub(crate) type LayerTerms<Window, T = bf16> = HbmTensor<T, Chip, m![Terms, Window, Query, Channels]>;
type ChannelWeights<Cluster, Slice> = BlockWeights<Cluster, Slice, TwoBlocks, Channels>;
type ChannelBias<Cluster, Slice> = DmTensor<f32, Chip, Cluster, Slice, m![TwoBlocks, Block]>;

fn feature_block_registers<Window: AtomWindows>(
    device: &mut Device,
    weights: &FeatureWeights,
    block: usize,
) -> TrfTensor<bf16, Chip, RowCluster<Window>, RowSlice<Window>, m![Channels % 8], m![Features]> {
    // SAFETY: the broadcast placement holds the same bytes as the row placement.
    let block_weights: DmTensor<bf16, Chip, RowCluster<Window>, RowSlice<Window>, m![Channels % 8, Features]> = unsafe {
        weights
            .view()
            .tile::<m![Channels / 8], 1, m![1 # 16, Channels % 8, Features]>(block)
            .to_dm::<LoadCluster<Window>, LoadSlice<Window>, m![Channels % 8, Features]>(&mut device.tdma)
            .reshape()
    };
    device
        .sub
        .begin(block_weights.view())
        .fetch::<m![Channels % 8, Features / 16], m![Features % 16]>()
        .collect::<m![Channels % 8, Features / 16], m![Features % 16]>()
        .to_trf()
}

/// The contraction of BF16 atom features `$features` against one block of eight outputs of the weights, FP32 sums.
macro_rules! feature_block_sums {
    ($device:expr, $features:expr, $block_weights:expr) => {
        $device
            .main
            .begin($features.view())
            .fetch::<m![Query % 8, Features / 16], m![Features % 16]>()
            .collect::<m![Query % 8, Features / 16], m![Features % 16]>()
            .contract_outer::<m![Query % 8, Features / 32], m![Features % 32], _, _, _>(&$block_weights)
            .contract_packet::<m![1]>()
            .contract_time::<m![Query % 8]>()
            .contract_lane::<m![Query % 8], m![Channels % 8]>(LaneMode::Interleaved)
    };
}

/// `c = bf16(f · Wᵀ + b)` of the atom features, 416 → 128: FP32 sums, the BF16-valued bias added in FP32, rounded once.
pub(crate) fn atom_features<Window: AtomWindows>(
    device: &mut Device,
    features: &AtomRows<Window, bf16, m![Features]>,
    weights: &FeatureWeights,
    bias: &HbmTensor<f32, Chip, m![Channels]>,
) -> AtomRows<Window, bf16, m![Channels]> {
    let mut output: AtomRows<Window, bf16, m![Channels]> = DmTensor::new();
    #[unroll]
    for block in 0..Channels::SIZE / 8 {
        let block_weights = feature_block_registers::<Window>(device, weights, block);
        // SAFETY: as above.
        let block_bias: DmTensor<f32, Chip, RowCluster<Window>, RowSlice<Window>, m![Channels % 8]> = unsafe {
            bias.view()
                .tile::<m![Channels / 8], 1, m![1 # 16, Channels % 8]>(block)
                .to_dm::<LoadCluster<Window>, LoadSlice<Window>, m![Channels % 8]>(&mut device.tdma)
                .reshape()
        };
        let block_bias: VrfTensor<f32, Chip, RowCluster<Window>, RowSlice<Window>, m![Channels % 8]> = device
            .sub
            .begin(block_bias.view())
            .fetch::<m![1], m![Channels % 8]>()
            .collect::<m![1], m![Channels % 8]>()
            .to_vrf();
        feature_block_sums!(device, features, block_weights)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, &block_bias)
            .vector_final()
            .cast::<bf16, m![Channels % 8 # 16]>()
            .commit_trim::<m![Channels % 8]>()
            .commit_view(output.view_mut().tile::<m![Channels / 8], 1, m![Query % 8, 1 #{!} 16, Channels % 8]>(block));
    }
    output
}

/// `f · Wᵀ` of BF16 atom features, 416 → 128, the FP32 sums unrounded, eight outputs at a time.
fn atom_feature_sums<Window: AtomWindows>(
    device: &mut Device,
    features: &AtomRows<Window, bf16, m![Features]>,
    weights: &FeatureWeights,
) -> AtomRows<Window, f32, m![Channels]> {
    let mut output: AtomRows<Window, f32, m![Channels]> = DmTensor::new();
    #[unroll]
    for block in 0..Channels::SIZE / 8 {
        let block_weights = feature_block_registers::<Window>(device, weights, block);
        feature_block_sums!(device, features, block_weights)
            .commit_trim::<m![Channels % 8]>()
            .commit_view(output.view_mut().tile::<m![Channels / 8], 1, m![Query % 8, 1 #{!} 16, Channels % 8]>(block));
    }
    output
}

/// `c = f · Wᵀ + b` of the atom features in FP32 (faithful), from the halves of the features and of the weights.
pub(crate) fn faithful_atom_features<Window: AtomWindows>(
    device: &mut Device,
    features: &Halves<FeatureRows<Window>>,
    weights: &Halves<FeatureWeights>,
    bias: &HbmTensor<f32, Chip, m![Channels]>,
) -> AtomRows<Window, f32, m![Channels]> {
    let high: AtomRows<Window, bf16, m![Features]> = features.high.to_dm(&mut device.tdma);
    let low: AtomRows<Window, bf16, m![Features]> = features.low.to_dm(&mut device.tdma);
    let sums = three_product_sum!(
        device,
        (&high, &low),
        (&weights.high, &weights.low),
        atom_feature_sums::<Window>,
        add_rows
    );
    let bias: DmTensor<f32, Chip, RowCluster<Window>, RowSlice<Window>, m![Channels]> = load_all::<Window, _, _>(device, bias);
    add_channels(device, &sums, &bias)
}

/// `bf16(x · Wᵀ)` of BF16 atom rows, 128 → 128.
fn project_channels<Cluster: M, Slice: M>(
    device: &mut Device,
    rows: &Rows<Cluster, Slice, bf16, m![Channels]>,
    weights: &ChannelWeights<Cluster, Slice>,
) -> Rows<Cluster, Slice, bf16, m![Channels]> {
    let projected = project(device, rows, weights);
    // SAFETY: the two blocks of 64 outputs are the 128 channels.
    unsafe { projected.reshape::<Chip, Cluster, Slice, m![Query % 8, Channels]>() }
}

/// `bf16(sigmoid(bf16(x · Wᵀ + b)))` of BF16 atom rows, 128 → 128: an AdaLN scale or a layer's output gate.
fn gate<Cluster: M, Slice: M>(
    device: &mut Device,
    rows: &Rows<Cluster, Slice, bf16, m![Channels]>,
    weights: &ChannelWeights<Cluster, Slice>,
    bias: &ChannelBias<Cluster, Slice>,
) -> Rows<Cluster, Slice, bf16, m![Channels]> {
    let projected = project_biased(device, rows, weights, bias);
    // SAFETY: the two blocks of 64 outputs are the 128 channels.
    let projected: Rows<Cluster, Slice, bf16, m![Channels]> =
        unsafe { projected.reshape::<Chip, Cluster, Slice, m![Query % 8, Channels]>() };
    sigmoid(device, &projected)
}

/// One AdaLN's terms of the conditioning `s`, constant over the layer stack: BF16 values.
pub struct AdaLnTerms<Cluster: M, Slice: M, T: Scalar> {
    /// `bf16(sigmoid(bf16(W_s · sn + b_s)))`, the scale of `LN(a)`.
    pub scale: Rows<Cluster, Slice, T, m![Channels]>,
    /// `bf16(W_b · sn)`, the shift.
    pub shift: Rows<Cluster, Slice, T, m![Channels]>,
}

struct AdaLnWeights<'a, Cluster: M, Slice: M> {
    /// `γ` of `s_norm`, a LayerNorm with weight only.
    norm: &'a DmTensor<f32, Chip, Cluster, Slice, m![Channels]>,
    scale_weight: &'a ChannelWeights<Cluster, Slice>,
    scale_bias: &'a ChannelBias<Cluster, Slice>,
    shift_weight: &'a ChannelWeights<Cluster, Slice>,
}

/// AdaLN's terms of `s`, with `sn = bf16(LN(s) · γ)`.
fn adaln_terms<Cluster: M, Slice: M>(
    device: &mut Device,
    conditioning: &Rows<Cluster, Slice, bf16, m![Channels]>,
    weights: &AdaLnWeights<'_, Cluster, Slice>,
) -> AdaLnTerms<Cluster, Slice, bf16> {
    let normalized = norm_scaled_rounded(device, conditioning, weights.norm);
    AdaLnTerms {
        scale: gate(device, &normalized, weights.scale_weight, weights.scale_bias),
        shift: project_channels(device, &normalized, weights.shift_weight),
    }
}

fn store_term<Window: AtomWindows, T: MaterializableScalar>(
    device: &mut Device,
    term: &AtomRows<Window, T, m![Channels]>,
    terms: &mut LayerTerms<Window, T>,
    slot: usize,
) {
    term.view().to_hbm_view(
        &mut device.tdma,
        terms.view_mut().tile::<m![Terms], 1, m![1 #{!} 18, Window, Query, Channels]>(slot),
    );
}

/// The AdaLN scale and shift and the output gate of one block, from the conditioning `c`: BF16 for [`Fast`]
/// ([`block_terms`]), FP32 for [`Faithful`] ([`faithful_block_terms`]).
pub type BlockTerms<Window, P> = (
    AdaLnTerms<RowCluster<Window>, RowSlice<Window>, <P as Precision>::Stored>,
    AtomRows<Window, <P as Precision>::Stored, m![Channels]>,
);

/// One block's `bf16(sigmoid(bf16(W_s · sn + b_s)))`, `bf16(W_b · sn)` with `sn = bf16(LN(c) · γ)`, and
/// `bf16(sigmoid(bf16(W_g · c + b_g)))` from slots `slot, slot + 1, slot + 2` of the weights and vectors.
pub(crate) fn block_terms<Window: AtomWindows>(
    device: &mut Device,
    conditioning: &AtomRows<Window, bf16, m![Channels]>,
    weights: &TermWeights,
    vectors: &HbmTensor<f32, Chip, m![Terms, Channels]>,
    slot: usize,
) -> BlockTerms<Window, Fast> {
    let (norm, scale_weight, scale_bias, shift_weight, gate_weight, gate_bias) = (
        load_slot::<Window, _, _, _>(device, vectors, slot),
        load_slot::<Window, _, _, _>(device, weights, slot),
        load_slot::<Window, _, _, _>(device, vectors, slot + 1),
        load_slot::<Window, _, _, _>(device, weights, slot + 1),
        load_slot::<Window, _, _, _>(device, weights, slot + 2),
        load_slot::<Window, _, _, _>(device, vectors, slot + 2),
    );
    // SAFETY: a bias vector of 128 is the two blocks of 64 outputs.
    let scale_bias: ChannelBias<RowCluster<Window>, RowSlice<Window>> =
        unsafe { scale_bias.reshape::<Chip, RowCluster<Window>, RowSlice<Window>, m![TwoBlocks, Block]>() };
    // SAFETY: as above.
    let gate_bias: ChannelBias<RowCluster<Window>, RowSlice<Window>> =
        unsafe { gate_bias.reshape::<Chip, RowCluster<Window>, RowSlice<Window>, m![TwoBlocks, Block]>() };
    let adaln_weights =
        AdaLnWeights { norm: &norm, scale_weight: &scale_weight, scale_bias: &scale_bias, shift_weight: &shift_weight };
    let adaln = adaln_terms(device, conditioning, &adaln_weights);
    let gate = gate(device, conditioning, &gate_weight, &gate_bias);
    (adaln, gate)
}

/// One block's FP32 terms of the faithful score model: `sigmoid(W_s · sn + b_s)`, `W_b · sn` with `sn = LN(c) · γ`,
/// and `sigmoid(W_g · c + b_g)`, each projection from the halves of its input and weight.
pub(crate) fn faithful_block_terms<Window: AtomWindows>(
    device: &mut Device,
    conditioning: &AtomRows<Window, f32, m![Channels]>,
    weights: &Halves<TermWeights>,
    vectors: &HbmTensor<f32, Chip, m![Terms, Channels]>,
    slot: usize,
) -> BlockTerms<Window, Faithful> {
    let (norm, scale_bias, gate_bias): (
        DmTensor<f32, Chip, RowCluster<Window>, RowSlice<Window>, m![Channels]>,
        DmTensor<f32, Chip, RowCluster<Window>, RowSlice<Window>, m![Channels]>,
        DmTensor<f32, Chip, RowCluster<Window>, RowSlice<Window>, m![Channels]>,
    ) = (
        load_slot::<Window, _, _, _>(device, vectors, slot),
        load_slot::<Window, _, _, _>(device, vectors, slot + 1),
        load_slot::<Window, _, _, _>(device, vectors, slot + 2),
    );
    let (scale_weight, low_scale_weight): (ChannelWeights<RowCluster<Window>, RowSlice<Window>>, ChannelWeights<_, _>) =
        (load_slot::<Window, _, _, _>(device, &weights.high, slot), load_slot::<Window, _, _, _>(device, &weights.low, slot));
    let (shift_weight, low_shift_weight): (ChannelWeights<RowCluster<Window>, RowSlice<Window>>, ChannelWeights<_, _>) = (
        load_slot::<Window, _, _, _>(device, &weights.high, slot + 1),
        load_slot::<Window, _, _, _>(device, &weights.low, slot + 1),
    );
    let (gate_weight, low_gate_weight): (ChannelWeights<RowCluster<Window>, RowSlice<Window>>, ChannelWeights<_, _>) = (
        load_slot::<Window, _, _, _>(device, &weights.high, slot + 2),
        load_slot::<Window, _, _, _>(device, &weights.low, slot + 2),
    );
    let normalized = norm_scaled(device, conditioning, &norm);
    let normalized = halves(device, &normalized);
    let normalized = (&normalized.0, &normalized.1);
    let scale: AtomRows<Window, f32, m![Channels]> =
        project_halves(device, normalized, (&scale_weight, &low_scale_weight));
    let scale = add_channels(device, &scale, &scale_bias);
    let scale = sigmoid_f32(device, &scale);
    let shift: AtomRows<Window, f32, m![Channels]> =
        project_halves(device, normalized, (&shift_weight, &low_shift_weight));
    let conditioning = halves(device, conditioning);
    let gate: AtomRows<Window, f32, m![Channels]> =
        project_halves(device, (&conditioning.0, &conditioning.1), (&gate_weight, &low_gate_weight));
    let gate = add_channels(device, &gate, &gate_bias);
    let gate = sigmoid_f32(device, &gate);
    (AdaLnTerms { scale, shift }, gate)
}

/// One block's AdaLN scale and shift and output gate into slots `slot, slot + 1, slot + 2` of `terms` at precision `P`.
fn store_block_terms<Window: AtomWindows, P: AtomPrecision>(
    device: &mut Device,
    conditioning: &AtomRows<Window, P::Stored, m![Channels]>,
    weights: &P::Weight<TermWeights>,
    vectors: &HbmTensor<f32, Chip, m![Terms, Channels]>,
    terms: &mut LayerTerms<Window, P::Stored>,
    slot: usize,
) {
    let (adaln, gate) = P::block_terms::<Window>(device, conditioning, weights, vectors, slot);
    store_term::<Window, _>(device, &adaln.scale, terms, slot);
    store_term::<Window, _>(device, &adaln.shift, terms, slot + 1);
    store_term::<Window, _>(device, &gate, terms, slot + 2);
}

/// The step-invariant AdaLN terms of one atom transformer from the conditioning `c`, once per prediction, at `P`.
pub(crate) fn layer_terms<Window: AtomWindows, P: AtomPrecision>(
    device: &mut Device,
    conditioning: &HbmTensor<P::Stored, Chip, m![Window, Query, Channels]>,
    weights: &P::Weight<TermWeights>,
    vectors: &HbmTensor<f32, Chip, m![Terms, Channels]>,
    terms: &mut LayerTerms<Window, P::Stored>,
) {
    let conditioning: AtomRows<Window, P::Stored, m![Channels]> = conditioning.to_dm(&mut device.tdma);
    #[unroll]
    for block in 0..6 {
        let slot = 3 * block;
        store_block_terms::<Window, P>(device, &conditioning, weights, vectors, terms, slot);
    }
}

/// Each atom's pair terms at precision `P`: `c_to_p_trans_q(c)`, `c_to_p_trans_k(c)` and the two position terms of
/// [`position_terms`]. Row 0 of `vectors` is `embed_atompair_mask`'s weight.
fn pair_terms<Window: AtomWindows, Stack: AxisName, P: ConditioningPrecision>(
    device: &mut Device,
    conditioning: &AtomRows<Window, P::Stored, m![Channels]>,
    position: &HbmTensor<f32, Chip, m![Window, Query, Position]>,
    w_query_key: &P::Weight<PairProjectionWeights>,
    w_position: &P::Weight<PositionProjectionWeights>,
    vectors: &HbmTensor<f32, Chip, m![Stack, PairChannels]>,
    out_key_conditioning: &mut PairTermRows<Window, P::Stored>,
    out_key_position: &mut PairTermRows<Window, f32>,
    out_query_conditioning: &mut PairTermRows<Window, P::Stored>,
    out_query_position: &mut PairTermRows<Window, f32>,
) {
    let (query_conditioning, key_conditioning) = P::pair_projections::<Window>(device, conditioning, w_query_key);
    let position: AtomRows<Window, f32, m![Position]> = position.to_dm(&mut device.tdma);
    let w_position = P::load_all_weights::<Window, PositionProjectionLayout>(device, w_position);
    let mask_weight = load_slot::<Window, _, _, _>(device, vectors, 0);
    let projections = P::position_projections(device, &position, &w_position);
    let (key_position, query_position) = position_terms(device, projections, &mask_weight);
    key_conditioning.view().to_hbm_view(&mut device.tdma, out_key_conditioning.view_mut());
    key_position.view().to_hbm_view(&mut device.tdma, out_key_position.view_mut());
    query_conditioning.view().to_hbm_view(&mut device.tdma, out_query_conditioning.view_mut());
    query_position.view().to_hbm_view(&mut device.tdma, out_query_position.view_mut());
}

/// What a pair launch reads from HBM for its 1024 pairs: geometry, key masks and pair terms, with each window's key
/// byte offsets into them.
pub(crate) struct PairSources<'a, Window: AtomWindows, T: Scalar> {
    /// The query atoms' geometry rows `[x, y, z, 0, code, 0, 0, 0]`.
    pub query_geometry: &'a HbmTensor<f32, Chip, m![Window, Query, Lanes]>,
    /// Every atom's key-geometry row `[x, y, z, 1, code, 1, 0, 0]`, and one padding row.
    pub key_geometry: &'a HbmTensor<f32, Chip, m![{ <Window as AtomWindows>::GeometryRows }, Lanes]>,
    /// Which keys are in range, then which keys are live atoms.
    pub key_masks: &'a HbmTensor<f32, Chip, m![Two, Window, Key]>,
    /// Each window's key offsets into the geometry rows, the conditioning table and the position table.
    pub geometry_index: &'a KeyIndex<Window>,
    pub conditioning_index: &'a KeyIndex<Window>,
    pub position_index: &'a KeyIndex<Window>,
    pub key_conditioning: &'a PairTermRows<Window, T>,
    pub key_position: &'a PairTermRows<Window, f32>,
    pub query_conditioning: &'a PairTermRows<Window, T>,
    pub query_position: &'a PairTermRows<Window, f32>,
}

/// `p0` of the atom pair embedding ([`initial_pairs`]): each window's 128 keys gathered from the pair-term tables,
/// against its query rows. Rows 0 and 1 of `select` are the geometry lanes of `|d|²` and of the residue match.
fn initial_atom_pairs<Window: AtomWindows, P: ConditioningPrecision>(
    device: &mut Device,
    sources: &PairSources<'_, Window, P::Stored>,
    select: &HbmTensor<f32, Chip, m![Two, Lanes]>,
    distance_weight: &Vector<RowCluster<Window>, RowSlice<Window>, m![PairChannels]>,
) -> ChannelMajor<RowCluster<Window>, RowSlice<Window>, f32, m![PairChannels]> {
    let key_geometry = gather_geometry::<Window>(device, sources.key_geometry, sources.geometry_index);
    let key_conditioning =
        P::gather_key_conditioning::<Window>(device, sources.key_conditioning, sources.conditioning_index);
    let key_position = gather_keys::<Window>(device, sources.key_position, sources.position_index);
    let key_in_range: KeyMask<RowCluster<Window>, RowSlice<Window>> =
        sources.key_masks.view().tile::<m![Two], 1, m![1 # 2, Window, Key]>(0).to_dm(&mut device.tdma);
    let query_geometry: AtomRows<Window, f32, m![Lanes]> = sources.query_geometry.to_dm(&mut device.tdma);
    let query_conditioning: AtomRows<Window, P::Stored, m![PairChannels]> =
        sources.query_conditioning.to_dm(&mut device.tdma);
    let query_position: AtomRows<Window, f32, m![PairChannels]> = sources.query_position.to_dm(&mut device.tdma);
    let select_distance = load_slot::<Window, _, _, _>(device, select, 0);
    let select_residue = load_slot::<Window, _, _, _>(device, select, 1);
    let inputs = PairInputs {
        key_geometry: &key_geometry,
        key_position: &key_position,
        key_conditioning: &key_conditioning,
        key_in_range: &key_in_range,
        query_geometry: &query_geometry,
        query_position: &query_position,
        query_conditioning: &query_conditioning,
        select_distance: &select_distance,
        select_residue: &select_residue,
        distance_weight,
    };
    initial_pairs::<_, _, P>(device, &inputs)
}

/// The input embedder's atom encoder, first launch: `c` into `out_c`, each atom's pair terms for [`embed_pairs`] to
/// gather, and the AdaLN terms of `s = c` into `out_terms`.
pub(crate) fn embed_atoms<Window: AtomWindows>(
    device: &mut Device,
    features: &HbmTensor<bf16, Chip, m![Window, Query, Features]>,
    position: &HbmTensor<f32, Chip, m![Window, Query, Position]>,
    w_features: &HbmTensor<bf16, Chip, m![Channels, Features]>,
    b_features: &HbmTensor<f32, Chip, m![Channels]>,
    w_query_key: &HbmTensor<bf16, Chip, m![Two, PairChannels, Channels]>,
    w_position: &HbmTensor<bf16, Chip, m![PairChannels, Position]>,
    pair_vectors: &HbmTensor<f32, Chip, m![Four, PairChannels]>,
    term_weights: &HbmTensor<bf16, Chip, m![Terms, TwoBlocks, Block, Channels]>,
    term_vectors: &HbmTensor<f32, Chip, m![Terms, Channels]>,
    out_c: &mut HbmTensor<bf16, Chip, m![Window, Query, Channels]>,
    out_key_conditioning: &mut PairTermRows<Window, bf16>,
    out_key_position: &mut PairTermRows<Window, f32>,
    out_query_conditioning: &mut PairTermRows<Window, bf16>,
    out_query_position: &mut PairTermRows<Window, f32>,
    out_terms: &mut LayerTerms<Window>,
) {
    let atom_feats: AtomRows<Window, bf16, m![Features]> = features.to_dm(&mut device.tdma);
    let conditioning = atom_features::<Window>(device, &atom_feats, w_features, b_features);
    conditioning.view().to_hbm_view(&mut device.tdma, out_c.view_mut());
    pair_terms::<Window, _, Fast>(
        device, &conditioning, position, w_query_key, w_position, pair_vectors, out_key_conditioning, out_key_position,
        out_query_conditioning, out_query_position,
    );
    // The loops spell the slots as the kernel's image was built: layer by layer, attention then transition.
    #[unroll]
    for layer in 0..Layers::SIZE {
        #[unroll]
        for half in 0..2 {
            let slot = 6 * layer + 3 * half;
            store_block_terms::<Window, Fast>(device, &conditioning, term_weights, term_vectors, out_terms, slot);
        }
    }
}

/// The input embedder's atom encoder, second launch: the pair bias `bf16(W_p · bf16(LN(p)))` of the three atom
/// layers, channel-major FP32 with BF16 values, into `out_bias`. Rows 1 to 3 of `pair_vectors` are
/// `embed_atompair_ref_dist`'s weight and the pair LayerNorm's `γ` and `β`.
pub(crate) fn embed_pairs<Window: AtomWindows>(
    device: &mut Device,
    query_geometry: &HbmTensor<f32, Chip, m![Window, Query, Lanes]>,
    key_geometry: &HbmTensor<f32, Chip, m![{ <Window as AtomWindows>::GeometryRows }, Lanes]>,
    key_masks: &HbmTensor<f32, Chip, m![Two, Window, Key]>,
    geometry_index: &KeyIndex<Window>,
    conditioning_index: &KeyIndex<Window>,
    position_index: &KeyIndex<Window>,
    key_conditioning: &PairTermRows<Window, bf16>,
    key_position: &PairTermRows<Window, f32>,
    query_conditioning: &PairTermRows<Window, bf16>,
    query_position: &PairTermRows<Window, f32>,
    pair_vectors: &HbmTensor<f32, Chip, m![Four, PairChannels]>,
    select: &HbmTensor<f32, Chip, m![Two, Lanes]>,
    mlp: &HbmTensor<bf16, Chip, m![Four, PairOutputs, Flits, PairChannels]>,
    w_bias: &HbmTensor<bf16, Chip, m![PairOutputs, Flits, PairChannels]>,
    out_bias: &mut HbmTensor<f32, Chip, m![Window, Query, PairChannels, Key]>,
) {
    let sources = PairSources {
        query_geometry,
        key_geometry,
        key_masks,
        geometry_index,
        conditioning_index,
        position_index,
        key_conditioning,
        key_position,
        query_conditioning,
        query_position,
    };
    let distance_weight = load_slot::<Window, _, _, _>(device, pair_vectors, 1);
    let p0 = initial_atom_pairs::<Window, Fast>(device, &sources, select, &distance_weight);
    let (mlp0, mlp1, mlp2) = (
        load_slot::<Window, _, _, _>(device, mlp, 0),
        load_slot::<Window, _, _, _>(device, mlp, 1),
        load_slot::<Window, _, _, _>(device, mlp, 2),
    );
    let pairs = pair_mlp(device, &p0, [&mlp0, &mlp1, &mlp2]);
    let (gamma, beta) =
        (load_slot::<Window, _, _, _>(device, pair_vectors, 2), load_slot::<Window, _, _, _>(device, pair_vectors, 3));
    let normalized = norm_pairs(device, &pairs, &gamma, &beta);
    let w_bias: PairWeights<RowCluster<Window>, RowSlice<Window>> = load_all::<Window, _, _>(device, w_bias);
    let bias = project_pairs(device, &normalized, &w_bias);
    let bias = to_channel_major(device, &bias);
    bias.view().to_hbm_view(&mut device.tdma, out_bias.view_mut());
}

/// The diffusion conditioning's pair terms of each atom from `c` in HBM at precision `P`, its own launch.
pub(crate) fn conditioning_pair_terms<Window: AtomWindows, P: ConditioningPrecision>(
    device: &mut Device,
    conditioning: &HbmTensor<P::Stored, Chip, m![Window, Query, Channels]>,
    position: &HbmTensor<f32, Chip, m![Window, Query, Position]>,
    w_query_key: &P::Weight<PairProjectionWeights>,
    w_position: &P::Weight<PositionProjectionWeights>,
    vectors: &HbmTensor<f32, Chip, m![Vectors, PairChannels]>,
    out_key_conditioning: &mut PairTermRows<Window, P::Stored>,
    out_key_position: &mut PairTermRows<Window, f32>,
    out_query_conditioning: &mut PairTermRows<Window, P::Stored>,
    out_query_position: &mut PairTermRows<Window, f32>,
) {
    let conditioning: AtomRows<Window, P::Stored, m![Channels]> = conditioning.to_dm(&mut device.tdma);
    pair_terms::<Window, _, P>(
        device, &conditioning, position, w_query_key, w_position, vectors, out_key_conditioning, out_key_position,
        out_query_conditioning, out_query_position,
    );
}

/// One bias head of the diffusion conditioning, `f32(bf16(W_l · bf16(p̂ · γ_l + β_l)))` channel-major.
fn bias_head<Window: AtomWindows>(
    device: &mut Device,
    normalized: &ChannelMajor<RowCluster<Window>, RowSlice<Window>, f32, m![PairChannels]>,
    vectors: &HbmTensor<f32, Chip, m![Vectors, PairChannels]>,
    projections: &HbmTensor<bf16, Chip, m![BiasHeads, PairOutputs, Flits, PairChannels]>,
    head: usize,
) -> ChannelMajor<RowCluster<Window>, RowSlice<Window>, f32, m![PairChannels]> {
    let (gamma, beta) =
        (load_slot::<Window, _, _, _>(device, vectors, 2 + head), load_slot::<Window, _, _, _>(device, vectors, 8 + head));
    let affine = affine_pairs(device, normalized, &gamma, &beta);
    let weights = load_slot::<Window, _, _, _>(device, projections, head);
    let projected = project_pairs(device, &affine, &weights);
    to_channel_major(device, &projected)
}

/// The diffusion conditioning's atom pairs (structure mode) at precision `P`: `p` (FP32 channel-major) into `out_p`,
/// and the encoder's and decoder's pair biases, the sum of three bias heads each (BF16 values in FP32), into
/// `out_encoder` and `out_decoder`. `p0` adds `z_to_p` of the atom pair's tokens, gathered from [`pair_table`]'s rows
/// at `pair_index`'s byte offsets. The bias heads read the FP32 `p`, as CUDA autocast does at either precision.
pub(crate) fn pair_conditioning<Window: AtomWindows, P: ConditioningPrecision>(
    device: &mut Device,
    query_geometry: &HbmTensor<f32, Chip, m![Window, Query, Lanes]>,
    key_geometry: &HbmTensor<f32, Chip, m![{ <Window as AtomWindows>::GeometryRows }, Lanes]>,
    key_masks: &HbmTensor<f32, Chip, m![Two, Window, Key]>,
    geometry_index: &KeyIndex<Window>,
    conditioning_index: &KeyIndex<Window>,
    position_index: &KeyIndex<Window>,
    key_conditioning: &PairTermRows<Window, P::Stored>,
    key_position: &PairTermRows<Window, f32>,
    query_conditioning: &PairTermRows<Window, P::Stored>,
    query_position: &PairTermRows<Window, f32>,
    vectors: &HbmTensor<f32, Chip, m![Vectors, PairChannels]>,
    select: &HbmTensor<f32, Chip, m![Two, Lanes]>,
    mlp: &P::Weight<PairMlpWeights>,
    projections: &HbmTensor<bf16, Chip, m![BiasHeads, PairOutputs, Flits, PairChannels]>,
    pair_rows: &HbmTensor<P::Stored, Chip, m![{ <Window as AtomWindows>::PairRows }, PairChannels]>,
    pair_index: &HbmTensor<i32, Chip, m![Window, Query, Key]>,
    atom_mask: &HbmTensor<f32, Chip, m![Window, Query]>,
    out_p: &mut HbmTensor<f32, Chip, m![Window, Query, PairChannels, Key]>,
    out_encoder: &mut HbmTensor<f32, Chip, m![Window, Query, PairChannels, Key]>,
    out_decoder: &mut HbmTensor<f32, Chip, m![Window, Query, PairChannels, Key]>,
) {
    let sources = PairSources {
        query_geometry,
        key_geometry,
        key_masks,
        geometry_index,
        conditioning_index,
        position_index,
        key_conditioning,
        key_position,
        query_conditioning,
        query_position,
    };
    let distance_weight = load_slot::<Window, _, _, _>(device, vectors, 1);
    let p0 = initial_atom_pairs::<Window, P>(device, &sources, select, &distance_weight);
    let key_valid: KeyMask<RowCluster<Window>, RowSlice<Window>> =
        sources.key_masks.view().tile::<m![Two], 1, m![1 # 2, Window, Key]>(1).to_dm(&mut device.tdma);
    let token_pairs: super::pairs::PairMajor<RowCluster<Window>, RowSlice<Window>, P::Stored, m![PairChannels]> =
        pair_rows
            .gather::<m![{ <Window as AtomWindows>::PairRows }], m![PairChannels]>()
            .by_byte_offsets::<m![Window, Query, Key]>(pair_index)
            .to_dm(&mut device.tdma);
    let token_pairs = P::token_pairs_channel_major(device, &token_pairs);
    let key_valid = key_registers(device, &key_valid);
    let query_valid: DmTensor<f32, Chip, RowCluster<Window>, RowSlice<Window>, m![Query % 8]> =
        atom_mask.to_dm(&mut device.tdma);
    let query_valid: VrfTensor<f32, Chip, RowCluster<Window>, RowSlice<Window>, m![Query % 8]> = device
        .sub
        .begin(query_valid.view())
        .fetch::<m![1], m![Query % 8]>()
        .collect::<m![1], m![Query % 8]>()
        .to_vrf();
    let token_pairs: ChannelMajor<RowCluster<Window>, RowSlice<Window>, f32, m![PairChannels]> = device
        .main
        .begin(token_pairs.view())
        .fetch::<m![Query % 8, PairChannels, Key / 8], m![Key % 8]>()
        .collect::<m![Query % 8, PairChannels, Key / 8], m![Key % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Query % 8, PairChannels, Key / 8, Key / 4 % 2], m![Key % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &key_valid)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &query_valid)
        .vector_widen_concat::<m![Query % 8, PairChannels, Key / 8], m![Key % 8]>()
        .vector_final()
        .commit_trim::<m![Key % 8]>()
        .commit();
    let p0 = add_pairs(device, &p0, &token_pairs);
    let (mlp0, mlp1, mlp2) = (
        P::load_weight_slot::<Window, Four, PairLayerLayout>(device, mlp, 0),
        P::load_weight_slot::<Window, Four, PairLayerLayout>(device, mlp, 1),
        P::load_weight_slot::<Window, Four, PairLayerLayout>(device, mlp, 2),
    );
    let pairs = P::pair_mlp(device, &p0, [&mlp0, &mlp1, &mlp2]);
    pairs.view().to_hbm_view(&mut device.tdma, out_p.view_mut());
    let normalized = normalize_pairs(device, &pairs);
    let (encoder0, encoder1, encoder2) = (
        bias_head::<Window>(device, &normalized, vectors, projections, 0),
        bias_head::<Window>(device, &normalized, vectors, projections, 1),
        bias_head::<Window>(device, &normalized, vectors, projections, 2),
    );
    let encoder = add_pairs(device, &encoder0, &encoder1);
    let encoder = add_pairs(device, &encoder, &encoder2);
    encoder.view().to_hbm_view(&mut device.tdma, out_encoder.view_mut());
    let (decoder0, decoder1, decoder2) = (
        bias_head::<Window>(device, &normalized, vectors, projections, 3),
        bias_head::<Window>(device, &normalized, vectors, projections, 4),
        bias_head::<Window>(device, &normalized, vectors, projections, 5),
    );
    let decoder = add_pairs(device, &decoder0, &decoder1);
    let decoder = add_pairs(device, &decoder, &decoder2);
    decoder.view().to_hbm_view(&mut device.tdma, out_decoder.view_mut());
}

pub(crate) type PairTableRegisters<Window> =
    TrfTensor<bf16, Chip, RowCluster<Window>, RowSlice<Window>, m![PairChannels % 8], m![PairChannels / 8, Channels]>;
/// The z table's rows of one slice `[Query % 8, PairChunks, PairChannels]` in `T`.
pub(crate) type PairTableRows<Window, T> = DmTensor<
    T,
    Chip,
    RowCluster<Window>,
    RowSlice<Window>,
    m![Query % 8, { <Window as AtomWindows>::PairChunks }, PairChannels],
>;
pub(crate) type ChannelVector<Window> = VrfTensor<f32, Chip, RowCluster<Window>, RowSlice<Window>, m![Channels]>;

pub(crate) fn pair_table_registers<Window: AtomWindows>(
    device: &mut Device,
    weights: &PairTableWeights,
) -> PairTableRegisters<Window> {
    let weights: DmTensor<bf16, Chip, RowCluster<Window>, RowSlice<Window>, m![PairChannels, Channels]> =
        load_all::<Window, _, _>(device, weights);
    device
        .sub
        .begin(weights.view())
        .fetch::<m![PairChannels % 8, PairChannels / 8, Channels / 16], m![Channels % 16]>()
        .collect::<m![PairChannels % 8, PairChannels / 8, Channels / 16], m![Channels % 16]>()
        .to_trf()
}

/// The contraction of BF16 atom rows `$rows` against the z table's weights, FP32 sums.
macro_rules! pair_table_sums {
    ($device:expr, $rows:expr, $weights:expr) => {
        $device
            .main
            .begin($rows.view())
            .fetch::<m![Query % 8, Channels / 16], m![Channels % 16]>()
            .collect::<m![Query % 8, Channels / 16], m![Channels % 16]>()
            .contract_outer::<m![Query % 8, Channels / 32, PairChannels / 8], m![Channels % 32], _, _, _>(&$weights)
            .contract_packet::<m![1]>()
            .contract_time::<m![Query % 8, PairChannels / 8]>()
            .contract_lane::<m![Query % 8, PairChannels / 8], m![PairChannels % 8]>(LaneMode::Interleaved)
    };
}

/// One chunk of the z table at the fast precision: `bf16(W_z · bf16(LN(z)))` of the gathered pair rows, into chunk
/// `chunk` of `out`.
pub(crate) fn pair_table_chunk<Window: AtomWindows>(
    device: &mut Device,
    rows: &AtomRows<Window, bf16, m![Channels]>,
    (gamma, beta): (&ChannelVector<Window>, &ChannelVector<Window>),
    weights: &PairTableRegisters<Window>,
    out: &mut PairTableRows<Window, bf16>,
    chunk: usize,
) {
    let rows = norm_affine_rounded(device, rows, gamma, beta);
    pair_table_sums!(device, rows, weights)
        .cast::<bf16, m![PairChannels % 8 # 16]>()
        .commit_trim::<m![PairChannels % 8]>()
        .commit_view(
            out.view_mut()
                .tile::<m![{ <Window as AtomWindows>::PairChunks }], 1, m![Query % 8, 1 #{!} ({ <Window as AtomWindows>::PairChunks }), PairChannels]>(chunk),
        );
}

/// `W_z · x` of BF16 atom rows, the FP32 sums unrounded.
fn pair_table_projection_sums<Window: AtomWindows>(
    device: &mut Device,
    rows: &AtomRows<Window, bf16, m![Channels]>,
    weights: &PairTableRegisters<Window>,
) -> AtomRows<Window, f32, m![PairChannels]> {
    pair_table_sums!(device, rows, weights).commit_trim::<m![PairChannels % 8]>().commit()
}

/// One chunk of the z table at the faithful precision: `W_z · LN(z)` in FP32 from the halves of the normalized rows
/// and of `W_z`, into chunk `chunk` of `out`.
pub(crate) fn faithful_pair_table_chunk<Window: AtomWindows>(
    device: &mut Device,
    rows: &AtomRows<Window, bf16, m![Channels]>,
    (gamma, beta): (&ChannelVector<Window>, &ChannelVector<Window>),
    weights: &Halves<PairTableRegisters<Window>>,
    out: &mut PairTableRows<Window, f32>,
    chunk: usize,
) {
    let normalized = norm_affine_unrounded(device, rows, gamma, beta);
    let (high, low) = halves(device, &normalized);
    let projected = three_product_sum!(
        device,
        (&high, &low),
        (&weights.high, &weights.low),
        pair_table_projection_sums::<Window>,
        add_rows
    );
    projected.view().to_dm_view(
        &mut device.tdma,
        out.view_mut()
            .tile::<m![{ <Window as AtomWindows>::PairChunks }], 1, m![Query % 8, 1 #{!} ({ <Window as AtomWindows>::PairChunks }), PairChannels]>(chunk),
    );
}

/// The z table at precision `P`: `W_z · LN(z[pair])` for the host's list of token pairs (`model::atom::z_pair_tables`),
/// rows `[Window, Query, PairChunks, PairChannels]` that [`pair_conditioning`] reads as `[PairRows, PairChannels]`.
pub(crate) fn pair_table<Window: AtomWindows, Tok: TokenPlacement, P: ConditioningPrecision>(
    device: &mut Device,
    pair: &HbmTensor<bf16, Chip, m![Tok, { <Tok as TokenPlacement>::Partners }, Channels]>,
    pairs: &HbmTensor<i32, Chip, m![Window, Query, { <Window as AtomWindows>::PairChunks }]>,
    norm: &HbmTensor<f32, Chip, m![Two, Channels]>,
    weights: &P::Weight<PairTableWeights>,
    out: &mut HbmTensor<P::Stored, Chip, m![Window, Query, { <Window as AtomWindows>::PairChunks }, PairChannels]>,
) {
    let rows: DmTensor<
        bf16,
        Chip,
        RowCluster<Window>,
        RowSlice<Window>,
        m![Query % 8, { <Window as AtomWindows>::PairChunks }, Channels],
    > = pair
        .gather::<m![Tok, { <Tok as TokenPlacement>::Partners }], m![Channels]>()
        .by_byte_offsets::<m![Window, Query, { <Window as AtomWindows>::PairChunks }]>(pairs)
        .to_dm(&mut device.tdma);
    let gamma: Vector<RowCluster<Window>, RowSlice<Window>, m![Channels]> = load_slot::<Window, _, _, _>(device, norm, 0);
    let beta: Vector<RowCluster<Window>, RowSlice<Window>, m![Channels]> = load_slot::<Window, _, _, _>(device, norm, 1);
    let (gamma, beta) = (channel_registers(device, &gamma), channel_registers(device, &beta));
    let weights = P::pair_table_registers::<Window>(device, weights);
    let mut out_rows: PairTableRows<Window, P::Stored> = DmTensor::new();
    #[unroll]
    for chunk in 0..<<Window as AtomWindows>::PairChunks as M>::SIZE {
        let mut chunk_rows: AtomRows<Window, bf16, m![Channels]> = DmTensor::new();
        rows.view()
            .tile::<m![{ <Window as AtomWindows>::PairChunks }], 1, m![Query % 8, 1 # ({ <Window as AtomWindows>::PairChunks }), Channels]>(chunk)
            .to_dm_view(&mut device.tdma, chunk_rows.view_mut());
        P::pair_table_chunk::<Window>(device, &chunk_rows, (&gamma, &beta), &weights, &mut out_rows, chunk);
    }
    out_rows.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

type TokenStatistic<Tok> =
    VrfTensor<f32, Chip, <Tok as TokenPlacement>::Cluster, <Tok as TokenPlacement>::Slice, m![1 # 8]>;

fn token_vector<Tok: TokenPlacement>(
    device: &mut Device,
    vectors: &HbmTensor<f32, Chip, m![Two, SingleChannels]>,
    slot: usize,
) -> VrfTensor<f32, Chip, <Tok as TokenPlacement>::Cluster, <Tok as TokenPlacement>::Slice, m![SingleChannels]> {
    // SAFETY: the broadcast placement holds the same bytes as the token placement.
    let vector: TokenRows<Tok, f32, m![SingleChannels]> = unsafe {
        vectors
            .view()
            .tile::<m![Two], 1, m![1 # 2, SingleChannels]>(slot)
            .to_dm::<<Tok as TokenPlacement>::LoadCluster, <Tok as TokenPlacement>::LoadSlice, m![SingleChannels]>(&mut device.tdma)
            .reshape()
    };
    device.sub.begin(vector.view()).fetch::<m![SingleChannels / 8], m![SingleChannels % 8]>().collect::<m![SingleChannels / 8], m![SingleChannels % 8]>().to_vrf()
}

/// `(x − mean) · γ / sqrt(var + 1e-5) + β` of FP32 token rows `[384]` with FP32 statistics, finished as `$output`
/// (`bf16` rounds once); `γ, β` rows 0 and 1 of `$norm`.
macro_rules! norm_tokens {
    ($device:expr, $rows:expr, $norm:expr, $tok:ident, $output:ident) => {{
        let (mean, deviation) = token_statistics::<$tok>($device, $rows);
        let gamma = token_vector::<$tok>($device, $norm, 0);
        let beta = token_vector::<$tok>($device, $norm, 1);
        finish_rows!(
            $device
                .main
                .begin($rows.view())
                .fetch::<m![SingleChannels / 8], m![SingleChannels % 8]>()
                .collect::<m![SingleChannels / 8], m![SingleChannels % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![SingleChannels / 4], m![SingleChannels % 4]>()
                .vector_fp_binary(FpBinaryOp::SubF, &mean)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &gamma)
                .vector_fp_div(&deviation)
                .vector_widen_concat::<m![SingleChannels / 8], m![SingleChannels % 8]>()
                .vector_clip(ClipBinaryOpF32::Add, &beta)
                .vector_final(),
            SingleChannels,
            $output
        )
    }};
}

/// The mean and `sqrt(var + 1e-5)` over the 384 channels of FP32 token rows: two FP32 passes, then the square root.
fn token_statistics<Tok: TokenPlacement>(
    device: &mut Device,
    rows: &TokenRows<Tok, f32, m![SingleChannels]>,
) -> (TokenStatistic<Tok>, TokenStatistic<Tok>) {
    let mean: TokenStatistic<Tok> = device
        .main
        .begin(rows.view())
        .fetch::<m![SingleChannels / 8], m![SingleChannels % 8]>()
        .collect::<m![SingleChannels / 8], m![SingleChannels % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![SingleChannels / 4], m![SingleChannels % 4]>()
        .vector_intra_slice_reduce::<SingleChannels, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_fp_div(384f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf(&mut device.sub);
    let variance: TokenRows<Tok, f32, m![1 # 8]> = device
        .main
        .begin(rows.view())
        .fetch::<m![SingleChannels / 8], m![SingleChannels % 8]>()
        .collect::<m![SingleChannels / 8], m![SingleChannels % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![SingleChannels / 4], m![SingleChannels % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &mean)
        .vector_fp_binary_with_mode(FpBinaryOp::MulF(FpMulAlu::Mul0), BinaryArgMode::Mode00, 0.0f32)
        .vector_intra_slice_reduce::<SingleChannels, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_fp_div(384f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Add, 1e-5f32)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let deviation: TokenStatistic<Tok> = device
        .main
        .begin(variance.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf(&mut device.sub);
    (mean, deviation)
}

fn token_weights<Tok: TokenPlacement>(
    device: &mut Device,
    weights: &SingleWeights,
) -> BlockWeights<<Tok as TokenPlacement>::Cluster, <Tok as TokenPlacement>::Slice, TwoBlocks, SingleChannels> {
    // SAFETY: the broadcast placement holds the same bytes as the token placement.
    unsafe {
        weights
            .to_dm::<<Tok as TokenPlacement>::LoadCluster, <Tok as TokenPlacement>::LoadSlice, m![TwoBlocks, Block, SingleChannels]>(
                &mut device.tdma,
            )
            .reshape()
    }
}

/// One token's `s_to_c` row at the fast precision: `bf16(W_s · bf16(LN(s_trunk)))`.
pub(crate) fn single_projection<Tok: TokenPlacement>(
    device: &mut Device,
    single: &TokenRows<Tok, f32, m![SingleChannels]>,
    norm: &HbmTensor<f32, Chip, m![Two, SingleChannels]>,
    weights: &SingleWeights,
) -> TokenRows<Tok, bf16, m![Channels]> {
    let single: TokenRows<Tok, bf16, m![SingleChannels]> = norm_tokens!(device, single, norm, Tok, bf16);
    let weights = token_weights::<Tok>(device, weights);
    let s_to_c = project_token(device, &single, &weights);
    // SAFETY: the two blocks of 64 outputs are the 128 channels.
    unsafe { s_to_c.reshape::<Chip, <Tok as TokenPlacement>::Cluster, <Tok as TokenPlacement>::Slice, m![Channels]>() }
}

/// One token's `s_to_c` row at the faithful precision: `W_s · LN(s_trunk)` in FP32 from the halves of the normalized
/// row and of `W_s`.
pub(crate) fn faithful_single_projection<Tok: TokenPlacement>(
    device: &mut Device,
    single: &TokenRows<Tok, f32, m![SingleChannels]>,
    norm: &HbmTensor<f32, Chip, m![Two, SingleChannels]>,
    weights: &Halves<SingleWeights>,
) -> TokenRows<Tok, f32, m![Channels]> {
    let single: TokenRows<Tok, f32, m![SingleChannels]> = norm_tokens!(device, single, norm, Tok, f32);
    let (high_weights, low_weights) = (token_weights::<Tok>(device, &weights.high), token_weights::<Tok>(device, &weights.low));
    let (high, low) = token_halves(device, &single);
    project_token_halves(device, (&high, &low), (&high_weights, &low_weights))
}

/// The `s_to_c` table at precision `P`: `W_s · LN(s_trunk)` of each token, rows `[Tok, Channels]` that
/// [`atom_conditioning`] gathers at each atom's token.
pub(crate) fn single_table<Tok: TokenPlacement, P: ConditioningPrecision>(
    device: &mut Device,
    s_trunk: &HbmTensor<f32, Chip, m![Tok, SingleChannels]>,
    norm: &HbmTensor<f32, Chip, m![Two, SingleChannels]>,
    w_single: &P::Weight<SingleWeights>,
    out: &mut HbmTensor<P::Stored, Chip, m![Tok, Channels]>,
) {
    let single: TokenRows<Tok, f32, m![SingleChannels]> = s_trunk.to_dm(&mut device.tdma);
    let s_to_c = P::single_projection::<Tok>(device, &single, norm, w_single);
    s_to_c.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

pub(crate) type AtomMask<Window> = VrfTensor<f32, Chip, RowCluster<Window>, RowSlice<Window>, m![Query % 8]>;

/// `mask · s_to_c[token(atom)]` of the gathered rows `$rows` in `$element`, FP32.
macro_rules! masked_single {
    ($device:expr, $rows:expr, $mask:expr, $element:ident) => {
        fetch_rows!($device, $rows, Channels, $element)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Query % 8, Channels / 4], m![Channels % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), $mask)
            .vector_widen_concat::<m![Query % 8, Channels / 8], m![Channels % 8]>()
            .vector_final()
            .commit_trim::<m![Channels % 8]>()
            .commit()
    };
}

/// `c' = bf16(c + mask · s_to_c[token(atom)])` at the fast precision, from BF16 `c` and gathered rows.
pub(crate) fn add_single<Window: AtomWindows>(
    device: &mut Device,
    conditioning: &AtomRows<Window, bf16, m![Channels]>,
    gathered: &AtomRows<Window, bf16, m![Channels]>,
    mask: &AtomMask<Window>,
) -> AtomRows<Window, bf16, m![Channels]> {
    let masked: AtomRows<Window, f32, m![Channels]> = masked_single!(device, gathered, mask, bf16);
    let wide = widen(device, conditioning);
    let sum = zip(device, &wide, &masked, FpBinaryOp::AddF);
    round(device, &sum)
}

/// `c' = c + mask · s_to_c[token(atom)]` in FP32 at the faithful precision.
pub(crate) fn faithful_add_single<Window: AtomWindows>(
    device: &mut Device,
    conditioning: &AtomRows<Window, f32, m![Channels]>,
    gathered: &AtomRows<Window, f32, m![Channels]>,
    mask: &AtomMask<Window>,
) -> AtomRows<Window, f32, m![Channels]> {
    let masked: AtomRows<Window, f32, m![Channels]> = masked_single!(device, gathered, mask, f32);
    zip(device, conditioning, &masked, FpBinaryOp::AddF)
}

/// The diffusion conditioning's atom rows (structure mode) at precision `P`: `q = c = W · f + b` into `out_q`, and
/// `c' = c + mask · s_to_c[token(atom)]` into `out_c`, with `s_to_c` the table [`single_table`] wrote, gathered at
/// `atom_token`'s row offsets (upstream's one-hot bmm, exact). The fast precision rounds `c` and `c'` to BF16.
pub(crate) fn atom_conditioning<Window: AtomWindows, Tok: TokenPlacement, P: ConditioningPrecision>(
    device: &mut Device,
    features: &P::Weight<FeatureRows<Window>>,
    w_features: &P::Weight<FeatureWeights>,
    b_features: &HbmTensor<f32, Chip, m![Channels]>,
    single_table: &HbmTensor<P::Stored, Chip, m![Tok, Channels]>,
    atom_token: &HbmTensor<i32, Chip, m![Window, Query]>,
    atom_mask: &HbmTensor<f32, Chip, m![Window, Query]>,
    out_q: &mut HbmTensor<P::Stored, Chip, m![Window, Query, Channels]>,
    out_c: &mut HbmTensor<P::Stored, Chip, m![Window, Query, Channels]>,
) {
    let conditioning = P::atom_features::<Window>(device, features, w_features, b_features);
    conditioning.view().to_hbm_view(&mut device.tdma, out_q.view_mut());
    let gathered: AtomRows<Window, P::Stored, m![Channels]> = single_table
        .gather::<m![Tok], m![Channels]>()
        .by_byte_offsets::<m![Window, Query]>(atom_token)
        .to_dm(&mut device.tdma);
    let mask: DmTensor<f32, Chip, RowCluster<Window>, RowSlice<Window>, m![Query % 8]> = atom_mask.to_dm(&mut device.tdma);
    let mask: AtomMask<Window> =
        device.sub.begin(mask.view()).fetch::<m![1], m![Query % 8]>().collect::<m![1], m![Query % 8]>().to_vrf();
    let conditioning = P::add_single::<Window>(device, &conditioning, &gathered, &mask);
    conditioning.view().to_hbm_view(&mut device.tdma, out_c.view_mut());
}
