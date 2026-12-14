//! Boltz-2's `AtomTransformer` (`boltz/model/modules/transformersv2.py`): three `DiffusionTransformerLayer`s over
//! windows of atoms with the AdaLN terms of `s` precomputed, in the input embedder's BF16 (CPU AMP) form and the
//! diffusion module's FP32 form ([`AtomPrecision`]). One layer per launch: a table written in a launch is never
//! gathered in it.
use super::atom_conditioning::{AdaLnTerms, LayerTerms};
use super::ops_atom::{
    AtomRows, AtomWindows, Block, EightBlocks, FourBlocks, Hidden, HiddenOutputs, Layers, LoadCluster, PairChannels,
    Position, Rings, RowCluster, RowSlice, SwishOutputs, Terms, Two, TwoBlocks, Update,
};
use super::ops_diffusion_attention::window::{
    self, BiasDm, Channels, Chip, Dim, Head, InputDm, Key, KeyInputDm, MaskDm, Output, OutputDm, Query, Sect,
    WindowPlacement,
};
use super::pairs::load_slot;
use super::precision::{AtomPrecision, CoordinateWeights, LayerWeights};
use super::rows::{
    BlockWeights, Rows, StreamedWeights, norm, norm_affine, norm_rounded, project, round, silu, zip, zip_rounded,
};
use fb_prim::nn::precision::{Fast, Halves};
use furiosa_opt_std::prelude::*;

type KeySlice<Window> = <Window as WindowPlacement>::KeySlice;
pub(crate) type KeyRange<Window> = DmTensor<f32, Chip, RowCluster<Window>, KeySlice<Window>, m![Key]>;
type GatheredKeys<Window> = DmTensor<bf16, Chip, RowCluster<Window>, KeySlice<Window>, m![Key / 1, Channels]>;
type KeyRangeRegisters<Window> = VrfTensor<f32, Chip, RowCluster<Window>, KeySlice<Window>, m![Key]>;
pub(crate) type AttentionWeights = HbmTensor<bf16, Chip, m![Sect, Head, Dim, Channels]>;
pub(crate) type QueryBias = HbmTensor<f32, Chip, m![Head, Dim]>;
pub(crate) type OutputWeights = HbmTensor<bf16, Chip, m![Output, Head, Dim]>;
pub(crate) type ResidualRows<Window> = HbmTensor<f32, Chip, m![Window, Query, Channels]>;
/// The input embedder's BF16 residual rows `[Window, Query, Channels]`.
pub(crate) type EmbedderRows<Window> = HbmTensor<bf16, Chip, m![Window, Query, Channels]>;
/// The BF16 attention input `b = AdaLN(a)` of a layer; storing it in BF16 is exact.
pub(crate) type AttentionInput<Window> = HbmTensor<bf16, Chip, m![Window, Query, Channels]>;
pub(crate) type PairBias<Window> = HbmTensor<f32, Chip, m![Window, Query, PairChannels, Key]>;
/// A window's key masks `[2, Window, Key]`: in range, then valid.
pub(crate) type KeyMasks<Window> = HbmTensor<f32, Chip, m![Two, Window, Key]>;
/// The three layers' transition weights of one projection `[Outputs, Inputs]`, stacked in the streamed layout.
pub(crate) type StreamedStack<Outputs, Inputs> =
    HbmTensor<bf16, Chip, m![Layers, Outputs % 16, Inputs / 16 % 2, Outputs / 16, Inputs / 32, Inputs % 16]>;

/// `bf16(bf16(scale · bf16(LN(a))) + shift)`, AdaLN under AMP.
fn adaln_rounded<Cluster: M, Slice: M>(
    device: &mut Device,
    rows: &Rows<Cluster, Slice, bf16, m![Channels]>,
    terms: &AdaLnTerms<Cluster, Slice, bf16>,
) -> Rows<Cluster, Slice, bf16, m![Channels]> {
    let normalized = norm_rounded(device, rows);
    let scaled = zip_rounded(device, &terms.scale, &normalized, FpBinaryOp::MulF(FpMulAlu::Mul0));
    zip_rounded(device, &scaled, &terms.shift, FpBinaryOp::AddF)
}

/// `scale · LN(a) + shift` in FP32, AdaLN of the diffusion transformer: upstream mixes the BF16 terms into the FP32
/// stream without rounding.
fn adaln<Cluster: M, Slice: M>(
    device: &mut Device,
    rows: &Rows<Cluster, Slice, f32, m![Channels]>,
    terms: &AdaLnTerms<Cluster, Slice, f32>,
) -> Rows<Cluster, Slice, f32, m![Channels]> {
    let normalized = norm(device, rows);
    let scaled = zip(device, &terms.scale, &normalized, FpBinaryOp::MulF(FpMulAlu::Mul0));
    zip(device, &scaled, &terms.shift, FpBinaryOp::AddF)
}

fn term<Window: AtomWindows, T: MaterializableScalar>(
    device: &mut Device,
    terms: &LayerTerms<Window, T>,
    slot: usize,
) -> AtomRows<Window, T, m![Channels]> {
    terms.view().tile::<m![Terms], 1, m![1 # 18, Window, Query, Channels]>(slot).to_dm(&mut device.tdma)
}

/// The window attention's output `[Query, Output % 32]` as atom rows, by one DM to DM relayout.
fn attention_rows<Window: AtomWindows>(device: &mut Device, out: OutputDm<Window>) -> AtomRows<Window, f32, m![Channels]> {
    let rows: AtomRows<Window, f32, m![Output]> = out.to_dm(&mut device.tdma);
    // SAFETY: the 128 outputs are the 128 channels.
    unsafe { rows.reshape::<Chip, RowCluster<Window>, RowSlice<Window>, m![Query % 8, Channels]>() }
}

/// Gathered BF16 keys `$keys` with the keys past the input zeroed by `$in_range`, in FP32, up to the vector pass's end.
macro_rules! mask_keys {
    ($device:expr, $keys:expr, $in_range:expr) => {
        $device
            .main
            .begin($keys.view())
            .fetch::<m![Key / 1, Channels / 16], m![Channels % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Key / 1, Channels / 8], m![Channels % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Key / 1, Channels / 4], m![Channels % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), $in_range)
            .vector_widen_concat::<m![Key / 1, Channels / 8], m![Channels % 8]>()
            .vector_final()
    };
}

/// Gathered BF16 keys with the keys past the input zeroed, exactly, in FP32.
fn masked_keys<Window: AtomWindows>(
    device: &mut Device,
    keys: &GatheredKeys<Window>,
    in_range: &KeyRangeRegisters<Window>,
) -> KeyInputDm<Window> {
    mask_keys!(device, keys, in_range).commit_trim::<m![Channels % 8]>().commit()
}

/// Gathered BF16 keys with the keys past the input zeroed, exactly, kept in BF16.
fn masked_key_halves<Window: AtomWindows>(
    device: &mut Device,
    keys: &GatheredKeys<Window>,
    in_range: &KeyRangeRegisters<Window>,
) -> window::KeyInputHalfDm<Window> {
    mask_keys!(device, keys, in_range)
        .cast::<bf16, m![Channels % 8 # 16]>()
        .commit_trim::<m![Channels % 8]>()
        .commit()
}

/// The queries of a BF16 attention input table in FP32, exactly, one window and head in each slice.
fn attention_queries<Window: AtomWindows>(device: &mut Device, table: &AttentionInput<Window>) -> InputDm<Window> {
    let queries: DmTensor<bf16, Chip, RowCluster<Window>, <Window as WindowPlacement>::Slice, m![Query / 1, Channels]> =
        table.view().to_dm(&mut device.tdma);
    device
        .main
        .begin(queries.view())
        .fetch::<m![Query / 1, Channels / 16], m![Channels % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Query / 1, Channels / 8], m![Channels % 8]>()
        .commit_trim::<m![Channels % 8]>()
        .commit()
}

/// The queries and masked keys of the window attention of a BF16 attention input table `b` written by an earlier
/// launch: each window's 128 keys come from 8 half-blocks of 16 rows at the host's byte offsets
/// (`model::atom::index_hb_b16`); keys past the input are zeroed, as upstream's `single_to_keys`.
pub(crate) fn attention_operands<Window: AtomWindows>(
    device: &mut Device,
    attention_input: &AttentionInput<Window>,
    key_index: &HbmTensor<i32, Chip, m![Window, Head, Key / 16]>,
    key_in_range: &KeyRange<Window>,
) -> (InputDm<Window>, KeyInputDm<Window>) {
    let queries = attention_queries::<Window>(device, attention_input);
    let keys = gather_keys::<Window>(device, attention_input, key_index);
    let in_range = key_range_registers::<Window>(device, key_in_range);
    let keys = masked_keys::<Window>(device, &keys, &in_range);
    (queries, keys)
}

/// [`attention_operands`] of the faithful score model: the queries and masked keys as two BF16 halves of `b`.
pub(crate) fn faithful_attention_operands<Window: AtomWindows>(
    device: &mut Device,
    attention_input: &Halves<AttentionInput<Window>>,
    key_index: &HbmTensor<i32, Chip, m![Window, Head, Key / 16]>,
    key_in_range: &KeyRange<Window>,
) -> (
    (window::InputHalfDm<Window>, window::InputHalfDm<Window>),
    (window::KeyInputHalfDm<Window>, window::KeyInputHalfDm<Window>),
) {
    let queries: window::InputHalfDm<Window> = attention_input.high.view().to_dm(&mut device.tdma);
    let low_queries: window::InputHalfDm<Window> = attention_input.low.view().to_dm(&mut device.tdma);
    let in_range = key_range_registers::<Window>(device, key_in_range);
    let keys = gather_keys::<Window>(device, &attention_input.high, key_index);
    let keys = masked_key_halves::<Window>(device, &keys, &in_range);
    let low_keys = gather_keys::<Window>(device, &attention_input.low, key_index);
    let low_keys = masked_key_halves::<Window>(device, &low_keys, &in_range);
    ((queries, low_queries), (keys, low_keys))
}

/// `bf16(attention(b))` of the operands of [`attention_operands`], as atom rows.
pub(crate) fn window_attention<Window: AtomWindows>(
    device: &mut Device,
    (queries, keys): &(InputDm<Window>, KeyInputDm<Window>),
    bias: &BiasDm<Window>,
    key_valid: &MaskDm<Window>,
    attention: &AttentionWeights,
    query_bias: &QueryBias,
    output: &OutputWeights,
) -> AtomRows<Window, bf16, m![Channels]> {
    let out = window::forward_dm::<Window>(
        device, queries, keys, bias, key_valid, attention.view(), query_bias.view(), output.view(),
    );
    let out = attention_rows::<Window>(device, out);
    round(device, &out)
}

/// The FP32 window attention of the faithful score model on [`faithful_attention_operands`], as atom rows.
pub(crate) fn faithful_window_attention<Window: AtomWindows>(
    device: &mut Device,
    ((queries, low_queries), (keys, low_keys)): &(
        (window::InputHalfDm<Window>, window::InputHalfDm<Window>),
        (window::KeyInputHalfDm<Window>, window::KeyInputHalfDm<Window>),
    ),
    bias: &BiasDm<Window>,
    key_valid: &MaskDm<Window>,
    attention: &Halves<AttentionWeights>,
    query_bias: &QueryBias,
    output: &Halves<OutputWeights>,
) -> AtomRows<Window, f32, m![Channels]> {
    let out = window::faithful_forward_dm::<Window>(
        device,
        (queries, low_queries),
        (keys, low_keys),
        bias,
        key_valid,
        (&attention.high.view(), &attention.low.view()),
        query_bias.view(),
        (&output.high.view(), &output.low.view()),
    );
    attention_rows::<Window>(device, out)
}

/// Layer attention at precision `P` on the attention input table `b` an earlier launch wrote: BF16-rounded for
/// [`Fast`], FP32 for Faithful.
pub(crate) fn attend_from_table<Window: AtomWindows, P: AtomPrecision>(
    device: &mut Device,
    attention_input: &P::AttentionTable<Window>,
    bias: &BiasDm<Window>,
    key_index: &HbmTensor<i32, Chip, m![Window, Head, Key / 16]>,
    key_masks: &KeyMasks<Window>,
    attention: &P::Weight<AttentionWeights>,
    query_bias: &QueryBias,
    output: &P::Weight<OutputWeights>,
) -> AtomRows<Window, P::Stored, m![Channels]> {
    let key_in_range: KeyRange<Window> =
        key_masks.view().tile::<m![Two], 1, m![1 # 2, Window, Key]>(0).to_dm(&mut device.tdma);
    let key_valid: MaskDm<Window> =
        key_masks.view().tile::<m![Two], 1, m![1 # 2, Window, Key]>(1).to_dm(&mut device.tdma);
    let operands = P::attention_operands::<Window>(device, attention_input, key_index, &key_in_range);
    P::window_attention::<Window>(device, &operands, bias, &key_valid, attention, query_bias, output)
}

/// Each window's 128 keys of a BF16 attention input table, as 8 half-blocks of 16 rows.
fn gather_keys<Window: AtomWindows>(
    device: &mut Device,
    table: &AttentionInput<Window>,
    key_index: &HbmTensor<i32, Chip, m![Window, Head, Key / 16]>,
) -> GatheredKeys<Window> {
    let blocks: DmTensor<bf16, Chip, RowCluster<Window>, KeySlice<Window>, m![Key / 16, Query % 16, Channels]> = table
        .gather::<m![Window, Query / 16], m![Query % 16, Channels]>()
        .by_byte_offsets::<m![Window, Head, Key / 16]>(key_index)
        .to_dm(&mut device.tdma);
    // SAFETY: 8 half-blocks of 16 rows are the window's 128 keys.
    unsafe { blocks.reshape() }
}

fn key_range_registers<Window: AtomWindows>(
    device: &mut Device,
    key_in_range: &KeyRange<Window>,
) -> KeyRangeRegisters<Window> {
    device
        .sub
        .begin(key_in_range.view())
        .fetch::<m![Key / 8], m![Key % 8]>()
        .collect::<m![Key / 8], m![Key % 8]>()
        .to_vrf()
}

/// Layer `layer`'s four bias heads read from the pair bias in HBM, 16 KiB per slice instead of the whole 64 KiB.
fn layer_bias<Window: AtomWindows>(device: &mut Device, bias: &PairBias<Window>, layer: usize) -> BiasDm<Window> {
    let heads: AtomRows<Window, f32, m![PairChannels % 4, Key]> =
        bias.view().tile::<m![PairChannels / 4], 1, m![Window, Query, 1 # 4, PairChannels % 4, Key]>(layer).to_dm(&mut device.tdma);
    // SAFETY: a layer's four pair channels are its four heads.
    let heads: AtomRows<Window, f32, m![Head, Key]> = unsafe { heads.reshape() };
    heads.to_dm(&mut device.tdma)
}

/// One of the two halves `[Query % 8, Hidden]` of the SwiGLU projection `[Query % 8, 2, Hidden]` read `$lanes` elements
/// to a fetch packet: 0 the value, 1 the gate.
macro_rules! swiglu_half {
    ($device:expr, $swish:expr, $which:expr, $lanes:tt) => {
        $device
            .sub
            .begin($swish.view().tile::<m![Two], 1, m![Query % 8, Two = 1 # 2, Hidden]>($which))
            .fetch::<m![Query % 8, Hidden / $lanes], m![Hidden % $lanes]>()
            .collect::<m![Query % 8, Hidden / $lanes], m![Hidden % $lanes]>()
            .commit_trim::<m![Hidden % $lanes]>()
            .commit()
    };
}

/// One of the two halves of the SwiGLU projection `[Query % 8, 2, Hidden]`: 0 the value, 1 the gate.
pub(crate) fn half<Cluster: M, Slice: M>(
    device: &mut Device,
    swish: &Rows<Cluster, Slice, bf16, m![Two, Hidden]>,
    which: usize,
) -> Rows<Cluster, Slice, bf16, m![Hidden]> {
    swiglu_half!(device, swish, which, 16)
}

/// One of the two halves of the FP32 SwiGLU projection `[Query % 8, 2, Hidden]`, as [`half`].
pub(crate) fn half_f32<Cluster: M, Slice: M>(
    device: &mut Device,
    swish: &Rows<Cluster, Slice, f32, m![Two, Hidden]>,
    which: usize,
) -> Rows<Cluster, Slice, f32, m![Hidden]> {
    swiglu_half!(device, swish, which, 8)
}

struct AmpLayer<'a, Cluster: M, Slice: M> {
    attention_gate: Rows<Cluster, Slice, bf16, m![Channels]>,
    transition_adaln: AdaLnTerms<Cluster, Slice, bf16>,
    transition_gate: Rows<Cluster, Slice, bf16, m![Channels]>,
    swish: &'a BlockWeights<Cluster, Slice, EightBlocks, Channels>,
    a_to_b: &'a BlockWeights<Cluster, Slice, FourBlocks, Channels>,
    b_to_a: &'a BlockWeights<Cluster, Slice, TwoBlocks, Hidden>,
}

/// One input-embedder layer under AMP on the rows `a` and the attention input `b` an earlier launch wrote:
/// `a ← bf16(a + bf16(g₁ · attention(b)))`, then
/// `a ← bf16(a + bf16(g₂ · b_to_a(bf16(silu(x₁) · x₀) · a_to_b(t))))` with `[x₀, x₁] = swish(t)`, `t = AdaLN′(a)`.
fn amp_layer<Window: AtomWindows>(
    device: &mut Device,
    rows: &AtomRows<Window, bf16, m![Channels]>,
    attention_input: &AttentionInput<Window>,
    layer: &AmpLayer<'_, RowCluster<Window>, RowSlice<Window>>,
    attention_weights: &LayerAttention<'_>,
    bias: &BiasDm<Window>,
    key_masks: &KeyMasks<Window>,
    key_index: &HbmTensor<i32, Chip, m![Window, Head, Key / 16]>,
) -> AtomRows<Window, bf16, m![Channels]> {
    let attention = attend_from_table::<Window, Fast>(
        device,
        attention_input,
        bias,
        key_index,
        key_masks,
        attention_weights.weights,
        attention_weights.query_bias,
        attention_weights.output,
    );
    let gated = zip_rounded(device, &layer.attention_gate, &attention, FpBinaryOp::MulF(FpMulAlu::Mul0));
    let rows = zip_rounded(device, rows, &gated, FpBinaryOp::AddF);
    let transition_input = adaln_rounded(device, &rows, &layer.transition_adaln);
    let swish = project(device, &transition_input, layer.swish);
    // SAFETY: the eight blocks of 64 outputs are the two halves of 256.
    let swish: AtomRows<Window, bf16, m![Two, Hidden]> =
        unsafe { swish.reshape::<Chip, RowCluster<Window>, RowSlice<Window>, m![Query % 8, Two, Hidden]>() };
    let value = half(device, &swish, 0);
    let gate = half(device, &swish, 1);
    let gate = silu(device, &gate);
    let glu = zip_rounded(device, &gate, &value, FpBinaryOp::MulF(FpMulAlu::Mul0));
    let projected_b = project(device, &transition_input, layer.a_to_b);
    // SAFETY: the four blocks of 64 outputs are the 256 hidden units.
    let projected_b: AtomRows<Window, bf16, m![Hidden]> =
        unsafe { projected_b.reshape::<Chip, RowCluster<Window>, RowSlice<Window>, m![Query % 8, Hidden]>() };
    let hidden = zip_rounded(device, &glu, &projected_b, FpBinaryOp::MulF(FpMulAlu::Mul0));
    let transition_out = project(device, &hidden, layer.b_to_a);
    // SAFETY: the two blocks of 64 outputs are the 128 channels.
    let transition_out: AtomRows<Window, bf16, m![Channels]> =
        unsafe { transition_out.reshape::<Chip, RowCluster<Window>, RowSlice<Window>, m![Query % 8, Channels]>() };
    let gated = zip_rounded(device, &layer.transition_gate, &transition_out, FpBinaryOp::MulF(FpMulAlu::Mul0));
    zip_rounded(device, &rows, &gated, FpBinaryOp::AddF)
}

/// The weights and tables every input-embedder layer reads.
pub(crate) struct EmbedderLayers<'a, Window: AtomWindows> {
    pub(crate) terms: &'a LayerTerms<Window>,
    pub(crate) bias: &'a PairBias<Window>,
    pub(crate) key_masks: &'a KeyMasks<Window>,
    pub(crate) key_index: &'a HbmTensor<i32, Chip, m![Window, Head, Key / 16]>,
    pub(crate) swish: &'a HbmTensor<bf16, Chip, m![Layers, EightBlocks, Block, Channels]>,
    pub(crate) a_to_b: &'a HbmTensor<bf16, Chip, m![Layers, FourBlocks, Block, Channels]>,
    pub(crate) b_to_a: &'a HbmTensor<bf16, Chip, m![Layers, TwoBlocks, Block, Hidden]>,
}

pub(crate) struct LayerAttention<'a> {
    pub(crate) weights: &'a AttentionWeights,
    pub(crate) query_bias: &'a QueryBias,
    pub(crate) output: &'a OutputWeights,
}

/// `bf16(AdaLN(a))` of layer `layer`, the attention input under AMP.
fn rounded_attention_input<Window: AtomWindows>(
    device: &mut Device,
    rows: &AtomRows<Window, bf16, m![Channels]>,
    terms: &LayerTerms<Window>,
    layer: usize,
) -> AtomRows<Window, bf16, m![Channels]> {
    let adaln = AdaLnTerms {
        scale: term::<Window, _>(device, terms, 6 * layer),
        shift: term::<Window, _>(device, terms, 6 * layer + 1),
    };
    adaln_rounded(device, rows, &adaln)
}

/// Input-embedder layer `layer` on the attention input `b` an earlier launch wrote.
fn embedder_layer<Window: AtomWindows>(
    device: &mut Device,
    rows: &AtomRows<Window, bf16, m![Channels]>,
    attention_input: &AttentionInput<Window>,
    layers: &EmbedderLayers<'_, Window>,
    attention: &LayerAttention<'_>,
    layer: usize,
) -> AtomRows<Window, bf16, m![Channels]> {
    let swish = load_slot::<Window, _, _, _>(device, layers.swish, layer);
    let a_to_b = load_slot::<Window, _, _, _>(device, layers.a_to_b, layer);
    let b_to_a = load_slot::<Window, _, _, _>(device, layers.b_to_a, layer);
    let amp = AmpLayer {
        attention_gate: term::<Window, _>(device, layers.terms, 6 * layer + 2),
        transition_adaln: AdaLnTerms {
            scale: term::<Window, _>(device, layers.terms, 6 * layer + 3),
            shift: term::<Window, _>(device, layers.terms, 6 * layer + 4),
        },
        transition_gate: term::<Window, _>(device, layers.terms, 6 * layer + 5),
        swish: &swish,
        a_to_b: &a_to_b,
        b_to_a: &b_to_a,
    };
    let bias = layer_bias::<Window>(device, layers.bias, layer);
    amp_layer::<Window>(device, rows, attention_input, &amp, attention, &bias, layers.key_masks, layers.key_index)
}

/// The input embedder's first launch: layer 0's attention input on its rows `q = c`.
pub(crate) fn embed_attention_input<Window: AtomWindows>(
    device: &mut Device,
    conditioning: &EmbedderRows<Window>,
    terms: &LayerTerms<Window>,
    out_b: &mut AttentionInput<Window>,
) {
    let rows: AtomRows<Window, bf16, m![Channels]> = conditioning.to_dm(&mut device.tdma);
    let attention_in = rounded_attention_input::<Window>(device, &rows, terms, 0);
    attention_in.view().to_hbm_view(&mut device.tdma, out_b.view_mut());
}

/// Input-embedder layer `layer` (0 or 1, at run time) on the rows `a_in`: the updated rows into `out_a` and the next
/// layer's attention input into `out_b`.
pub(crate) fn embed_layer<Window: AtomWindows>(
    device: &mut Device,
    a_in: &EmbedderRows<Window>,
    b_in: &AttentionInput<Window>,
    terms: &LayerTerms<Window>,
    bias: &PairBias<Window>,
    key_masks: &KeyMasks<Window>,
    key_index: &HbmTensor<i32, Chip, m![Window, Head, Key / 16]>,
    swish: &HbmTensor<bf16, Chip, m![Layers, EightBlocks, Block, Channels]>,
    a_to_b: &HbmTensor<bf16, Chip, m![Layers, FourBlocks, Block, Channels]>,
    b_to_a: &HbmTensor<bf16, Chip, m![Layers, TwoBlocks, Block, Hidden]>,
    attention: &AttentionWeights,
    query_bias: &QueryBias,
    output: &OutputWeights,
    layer: &HbmScalar<usize>,
    out_a: &mut EmbedderRows<Window>,
    out_b: &mut AttentionInput<Window>,
) {
    let layers = EmbedderLayers { terms, bias, key_masks, key_index, swish, a_to_b, b_to_a };
    let attention = LayerAttention { weights: attention, query_bias, output };
    let layer = layer.to_spm(&mut device.tdma);
    let rows: AtomRows<Window, bf16, m![Channels]> = a_in.to_dm(&mut device.tdma);
    let rows = embedder_layer::<Window>(device, &rows, b_in, &layers, &attention, layer);
    let attention_in = rounded_attention_input::<Window>(device, &rows, layers.terms, layer + 1);
    rows.view().to_hbm_view(&mut device.tdma, out_a.view_mut());
    attention_in.view().to_hbm_view(&mut device.tdma, out_b.view_mut());
}

/// The input embedder's last atom layer, into the atom rows `q` its token stage pools.
pub(crate) fn embed_last_layer<Window: AtomWindows>(
    device: &mut Device,
    a_in: &EmbedderRows<Window>,
    b_in: &AttentionInput<Window>,
    terms: &LayerTerms<Window>,
    bias: &PairBias<Window>,
    key_masks: &KeyMasks<Window>,
    key_index: &HbmTensor<i32, Chip, m![Window, Head, Key / 16]>,
    swish: &HbmTensor<bf16, Chip, m![Layers, EightBlocks, Block, Channels]>,
    a_to_b: &HbmTensor<bf16, Chip, m![Layers, FourBlocks, Block, Channels]>,
    b_to_a: &HbmTensor<bf16, Chip, m![Layers, TwoBlocks, Block, Hidden]>,
    attention: &AttentionWeights,
    query_bias: &QueryBias,
    output: &OutputWeights,
    out_a: &mut EmbedderRows<Window>,
) {
    let layers = EmbedderLayers { terms, bias, key_masks, key_index, swish, a_to_b, b_to_a };
    let attention = LayerAttention { weights: attention, query_bias, output };
    let rows: AtomRows<Window, bf16, m![Channels]> = a_in.to_dm(&mut device.tdma);
    let rows = embedder_layer::<Window>(device, &rows, b_in, &layers, &attention, 2);
    rows.view().to_hbm_view(&mut device.tdma, out_a.view_mut());
}

/// `b = AdaLN(a)` of layer `layer`, the attention input, FP32.
fn attention_input<Window: AtomWindows, P: AtomPrecision>(
    device: &mut Device,
    rows: &AtomRows<Window, f32, m![Channels]>,
    terms: &LayerTerms<Window, P::Stored>,
    layer: usize,
) -> AtomRows<Window, f32, m![Channels]> {
    let (scale, shift) = (term::<Window, _>(device, terms, 6 * layer), term::<Window, _>(device, terms, 6 * layer + 1));
    let (scale, shift) = (P::widen_term::<Window>(device, scale), P::widen_term::<Window>(device, shift));
    adaln(device, rows, &AdaLnTerms { scale, shift })
}

/// The rest of a diffusion layer at precision `P` after its attention output: `a ← a + g₁ · attention`, then
/// `a ← a + g₂ · b_to_a(silu(x₁) · x₀ · a_to_b(t))` with `[x₀, x₁] = swish(t)`, `t = AdaLN′(a)`; the projections are
/// streamed. [`Fast`] rounds to BF16 where autocast does; Faithful keeps FP32, each projection from halves.
fn diffusion_tail<Window: AtomWindows, P: AtomPrecision>(
    device: &mut Device,
    rows: &AtomRows<Window, f32, m![Channels]>,
    attention: &AtomRows<Window, P::Stored, m![Channels]>,
    attention_gate: &AtomRows<Window, P::Stored, m![Channels]>,
    transition_adaln: &AdaLnTerms<RowCluster<Window>, RowSlice<Window>, f32>,
    transition_gate: &AtomRows<Window, P::Stored, m![Channels]>,
    swish: &P::Weight<StreamedWeights<RowCluster<Window>, SwishOutputs, Channels>>,
    a_to_b: &P::Weight<StreamedWeights<RowCluster<Window>, HiddenOutputs, Channels>>,
    b_to_a: &P::Weight<StreamedWeights<RowCluster<Window>, Channels, Hidden>>,
) -> AtomRows<Window, f32, m![Channels]> {
    let gated = P::product::<Window, Channels>(device, attention_gate, attention);
    let gated = P::widen_term::<Window>(device, gated);
    let rows = zip(device, rows, &gated, FpBinaryOp::AddF);
    let transition_input = adaln(device, &rows, transition_adaln);
    let transition_input = P::operand::<Window, Channels>(device, &transition_input);
    let projected = P::project_streamed::<Window, Channels, SwishOutputs>(device, &transition_input, swish);
    // SAFETY: the 512 outputs are the two halves of 256.
    let projected: AtomRows<Window, P::Stored, m![Two, Hidden]> =
        unsafe { projected.reshape::<Chip, RowCluster<Window>, RowSlice<Window>, m![Query % 8, Two, Hidden]>() };
    let value = P::swiglu_half::<Window>(device, &projected, 0);
    let gate = P::swiglu_half::<Window>(device, &projected, 1);
    let gate = P::silu::<Window, Hidden>(device, &gate);
    let glu = P::product::<Window, Hidden>(device, &gate, &value);
    let projected_b = P::project_streamed::<Window, Channels, HiddenOutputs>(device, &transition_input, a_to_b);
    // SAFETY: the 256 outputs are the 256 hidden units.
    let projected_b: AtomRows<Window, P::Stored, m![Hidden]> =
        unsafe { projected_b.reshape::<Chip, RowCluster<Window>, RowSlice<Window>, m![Query % 8, Hidden]>() };
    let hidden = P::product::<Window, Hidden>(device, &glu, &projected_b);
    let hidden = P::operand_of_stored::<Window, Hidden>(device, hidden);
    let transition_out = P::project_streamed::<Window, Hidden, Channels>(device, &hidden, b_to_a);
    let gated = P::product::<Window, Channels>(device, transition_gate, &transition_out);
    let gated = P::widen_term::<Window>(device, gated);
    zip(device, &rows, &gated, FpBinaryOp::AddF)
}

pub(crate) fn streamed_slot<Window: AtomWindows, Outputs: AxisName, Inputs: AxisName>(
    device: &mut Device,
    stack: &StreamedStack<Outputs, Inputs>,
    layer: usize,
) -> StreamedWeights<RowCluster<Window>, Outputs, Inputs> {
    // SAFETY: the broadcast cluster holds the same bytes as the row cluster.
    unsafe {
        stack
            .view()
            .tile::<m![Layers], 1, m![1 # 3, Outputs % 16, Inputs / 16 % 2, Outputs / 16, Inputs / 32, Inputs % 16]>(layer)
            .to_dm::<LoadCluster<Window>, m![Rings, Outputs % 16, Inputs / 16 % 2], m![Outputs / 16, Inputs / 32, Inputs % 16]>(
                &mut device.tdma,
            )
            .reshape()
    }
}

pub(crate) fn halves_slot<Window: AtomWindows, Outputs: AxisName, Inputs: AxisName>(
    device: &mut Device,
    stack: &Halves<StreamedStack<Outputs, Inputs>>,
    layer: usize,
) -> Halves<StreamedWeights<RowCluster<Window>, Outputs, Inputs>> {
    Halves {
        high: streamed_slot::<Window, _, _>(device, &stack.high, layer),
        low: streamed_slot::<Window, _, _>(device, &stack.low, layer),
    }
}

/// Diffusion layer `layer` at precision `P` on the residual rows `a`, with its attention input `b` from the previous
/// launch: the attention ([`attend_from_table`]), then the transition ([`diffusion_tail`]).
pub(crate) fn diffusion_layer<Window: AtomWindows, P: AtomPrecision>(
    device: &mut Device,
    rows: &AtomRows<Window, f32, m![Channels]>,
    attention_input: &P::AttentionTable<Window>,
    terms: &LayerTerms<Window, P::Stored>,
    bias: &PairBias<Window>,
    key_masks: &KeyMasks<Window>,
    key_index: &HbmTensor<i32, Chip, m![Window, Head, Key / 16]>,
    layer: usize,
    weights: &LayerWeights<'_, P>,
) -> AtomRows<Window, f32, m![Channels]> {
    let swish = P::streamed_slot::<Window, _, _>(device, weights.swish, layer);
    let a_to_b = P::streamed_slot::<Window, _, _>(device, weights.a_to_b, layer);
    let b_to_a = P::streamed_slot::<Window, _, _>(device, weights.b_to_a, layer);
    let (scale, shift) = (term::<Window, _>(device, terms, 6 * layer + 3), term::<Window, _>(device, terms, 6 * layer + 4));
    let transition_adaln =
        AdaLnTerms { scale: P::widen_term::<Window>(device, scale), shift: P::widen_term::<Window>(device, shift) };
    let (attention_gate, transition_gate) =
        (term::<Window, _>(device, terms, 6 * layer + 2), term::<Window, _>(device, terms, 6 * layer + 5));
    let bias = layer_bias::<Window>(device, bias, layer);
    let attention = attend_from_table::<Window, P>(
        device, attention_input, &bias, key_index, key_masks, weights.attention, weights.query_bias, weights.output,
    );
    diffusion_tail::<Window, P>(
        device, rows, &attention, &attention_gate, &transition_adaln, &transition_gate, &swish, &a_to_b, &b_to_a,
    )
}

fn store_attention_input<Window: AtomWindows, P: AtomPrecision>(
    device: &mut Device,
    rows: &AtomRows<Window, f32, m![Channels]>,
    terms: &LayerTerms<Window, P::Stored>,
    layer: usize,
    out: &mut P::AttentionTable<Window>,
) {
    let attention_in = attention_input::<Window, P>(device, rows, terms, layer);
    let attention_in = P::operand::<Window, Channels>(device, &attention_in);
    P::store_attention_rows::<Window>(device, attention_in, out);
}

/// The decoder's first launch: the attention input of layer 0 on the decoder's rows `q`.
pub(crate) fn decoder_input<Window: AtomWindows, P: AtomPrecision>(
    device: &mut Device,
    atoms: &ResidualRows<Window>,
    terms: &LayerTerms<Window, P::Stored>,
    out_b: &mut P::AttentionTable<Window>,
) {
    let rows: AtomRows<Window, f32, m![Channels]> = atoms.to_dm(&mut device.tdma);
    store_attention_input::<Window, P>(device, &rows, terms, 0, out_b);
}

/// The encoder's first launch: `a = q + W_r · r` (`r_to_q_trans` of the noisy coordinates, already scaled by `c_in`,
/// as precision `P` computes it) into `out_a`, and its layer-0 attention input into `out_b`.
pub(crate) fn encoder_input<Window: AtomWindows, P: AtomPrecision>(
    device: &mut Device,
    atoms: &ResidualRows<Window>,
    terms: &LayerTerms<Window, P::Stored>,
    coords: &HbmTensor<f32, Chip, m![Window, Query, Position]>,
    w_r: &CoordinateWeights,
    out_a: &mut ResidualRows<Window>,
    out_b: &mut P::AttentionTable<Window>,
) {
    let rows: AtomRows<Window, f32, m![Channels]> = atoms.to_dm(&mut device.tdma);
    let coords: AtomRows<Window, f32, m![Position]> = coords.to_dm(&mut device.tdma);
    let update = P::coordinate_update::<Window>(device, &coords, w_r);
    let updated = zip(device, &rows, &update, FpBinaryOp::AddF);
    let attention_in = attention_input::<Window, P>(device, &updated, terms, 0);
    let attention_in = P::operand::<Window, Channels>(device, &attention_in);
    updated.view().to_hbm_view(&mut device.tdma, out_a.view_mut());
    P::store_attention_rows::<Window>(device, attention_in, out_b);
}

/// Layer `layer` (0 or 1, at run time) on the residual rows `a_in`: the updated rows into `out_a` and the next
/// layer's attention input into `out_b`.
pub(crate) fn atom_layer<Window: AtomWindows, P: AtomPrecision>(
    device: &mut Device,
    a_in: &ResidualRows<Window>,
    b_in: &P::AttentionTable<Window>,
    terms: &LayerTerms<Window, P::Stored>,
    bias: &PairBias<Window>,
    key_masks: &KeyMasks<Window>,
    key_index: &HbmTensor<i32, Chip, m![Window, Head, Key / 16]>,
    attention: &P::Weight<AttentionWeights>,
    query_bias: &QueryBias,
    output: &P::Weight<OutputWeights>,
    swish: &P::Weight<StreamedStack<SwishOutputs, Channels>>,
    a_to_b: &P::Weight<StreamedStack<HiddenOutputs, Channels>>,
    b_to_a: &P::Weight<StreamedStack<Channels, Hidden>>,
    layer: &HbmScalar<usize>,
    out_a: &mut ResidualRows<Window>,
    out_b: &mut P::AttentionTable<Window>,
) {
    let layer = layer.to_spm(&mut device.tdma);
    let rows: AtomRows<Window, f32, m![Channels]> = a_in.to_dm(&mut device.tdma);
    let weights = LayerWeights::<P> { attention, query_bias, output, swish, a_to_b, b_to_a };
    let rows = diffusion_layer::<Window, P>(device, &rows, b_in, terms, bias, key_masks, key_index, layer, &weights);
    let attention_in = attention_input::<Window, P>(device, &rows, terms, layer + 1);
    let attention_in = P::operand::<Window, Channels>(device, &attention_in);
    rows.view().to_hbm_view(&mut device.tdma, out_a.view_mut());
    P::store_attention_rows::<Window>(device, attention_in, out_b);
}

/// The decoder's last layer and its position update `W · (LN(a) · γ + β)` (`atom_feat_to_atom_pos_update`) into
/// `out`, as precision `P` computes it; lanes 3 to 7 are zero.
pub(crate) fn decoder_last_layer<Window: AtomWindows, P: AtomPrecision>(
    device: &mut Device,
    a_in: &ResidualRows<Window>,
    b_in: &P::AttentionTable<Window>,
    terms: &LayerTerms<Window, P::Stored>,
    bias: &PairBias<Window>,
    key_masks: &KeyMasks<Window>,
    key_index: &HbmTensor<i32, Chip, m![Window, Head, Key / 16]>,
    attention: &P::Weight<AttentionWeights>,
    query_bias: &QueryBias,
    output: &P::Weight<OutputWeights>,
    swish: &P::Weight<StreamedStack<SwishOutputs, Channels>>,
    a_to_b: &P::Weight<StreamedStack<HiddenOutputs, Channels>>,
    b_to_a: &P::Weight<StreamedStack<Channels, Hidden>>,
    norm: &HbmTensor<f32, Chip, m![Two, Channels]>,
    head: &P::PositionHead,
    out: &mut HbmTensor<P::Stored, Chip, m![Window, Query, Update]>,
) {
    let rows: AtomRows<Window, f32, m![Channels]> = a_in.to_dm(&mut device.tdma);
    let weights = LayerWeights::<P> { attention, query_bias, output, swish, a_to_b, b_to_a };
    let rows = diffusion_layer::<Window, P>(device, &rows, b_in, terms, bias, key_masks, key_index, 2, &weights);
    let gamma = load_slot::<Window, _, _, _>(device, norm, 0);
    let beta = load_slot::<Window, _, _, _>(device, norm, 1);
    let normalized = norm_affine(device, &rows, &gamma, &beta);
    let update = P::position_update::<Window>(device, &normalized, head);
    update.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// The encoder's last layer into `out`, the decoder's skip rows.
pub(crate) fn encoder_last_layer<Window: AtomWindows, P: AtomPrecision>(
    device: &mut Device,
    a_in: &ResidualRows<Window>,
    b_in: &P::AttentionTable<Window>,
    terms: &LayerTerms<Window, P::Stored>,
    bias: &PairBias<Window>,
    key_masks: &KeyMasks<Window>,
    key_index: &HbmTensor<i32, Chip, m![Window, Head, Key / 16]>,
    attention: &P::Weight<AttentionWeights>,
    query_bias: &QueryBias,
    output: &P::Weight<OutputWeights>,
    swish: &P::Weight<StreamedStack<SwishOutputs, Channels>>,
    a_to_b: &P::Weight<StreamedStack<HiddenOutputs, Channels>>,
    b_to_a: &P::Weight<StreamedStack<Channels, Hidden>>,
    out: &mut ResidualRows<Window>,
) {
    let rows: AtomRows<Window, f32, m![Channels]> = a_in.to_dm(&mut device.tdma);
    let weights = LayerWeights::<P> { attention, query_bias, output, swish, a_to_b, b_to_a };
    let rows = diffusion_layer::<Window, P>(device, &rows, b_in, terms, bias, key_masks, key_index, 2, &weights);
    rows.view().to_hbm_view(&mut device.tdma, out.view_mut());
}
