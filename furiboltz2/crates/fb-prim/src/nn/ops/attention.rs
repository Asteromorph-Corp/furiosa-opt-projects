//! The core of a multi-head attention, one head and a block of query rows in each slice: scores `q · kᵀ`, the masked
//! softmax over the keys, and the context `p · v`.
//!
//! Every op takes BF16 operands, sums products in FP32 and rounds each result to BF16 once, as torch does under
//! autocast.
use super::linear::{contract_rows, stationary};
use crate::nn::{Chip, Module};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

axes![Operands = 2];

/// The width a head's scores are scaled by: `q · kᵀ / ROOT`, with `ROOT = √(head width)`.
pub trait HeadWidth {
    const ROOT: f32;
}

/// Heads of 24 channels (the single track's 384 channels over 16 heads).
pub struct Width24;

impl HeadWidth for Width24 {
    const ROOT: f32 = 4.898979485566356;
}

/// Heads of 32 channels (triangle attention's 128 channels over 4 heads).
pub struct Width32;

impl HeadWidth for Width32 {
    const ROOT: f32 = 5.656_854;
}

/// The keys of every slice whole, scores rounded as they leave the contraction.
pub struct Whole;

/// The keys in blocks `Block` of `Key` so each block fits the tensor registers; the FP32 scores round in one pass after
/// the last.
pub struct KeyBlocks<Index, Block>(PhantomData<(Index, Block)>);

/// `bf16(q · kᵀ)` of a slice's query rows (section 0 of its [`Projections`]) against the keys `[Key, Dim]` held whole.
pub struct AttentionScores<Rows, Form> {
    rows: PhantomData<(Rows, Form)>,
}

impl<Rows, Form> AttentionScores<Rows, Form> {
    pub fn new() -> Self {
        Self { rows: PhantomData }
    }
}

pub type Projections<Cluster, Slice, Sections, Rows, Dim> =
    DmTensor<bf16, Chip, Cluster, Slice, m![Sections, { Rows }, Dim]>;

/// One section of the projections, such as the queries (section 0) or the gates.
pub fn section<'p, Cluster: M, Slice: M, Sections: AxisName, Rows: M, Dim: AxisName>(
    projections: &'p Projections<Cluster, Slice, Sections, Rows, Dim>,
    index: usize,
) -> DmTensorView<'p, bf16, Chip, Cluster, Slice, m![1 # ({ m![Sections] }), { Rows }, Dim]> {
    projections
        .view()
        .tile::<m![Sections], 1, m![1 # ({ m![Sections] }), { Rows }, Dim]>(index)
}

impl<'q, 'k, Cluster, Slice, Sections, Rows, Key, Dim>
    Module<(
        &'q Projections<Cluster, Slice, Sections, Rows, Dim>,
        &'k DmTensor<bf16, Chip, Cluster, Slice, m![Key, Dim]>,
    )> for AttentionScores<Rows, Whole>
where
    Cluster: M,
    Slice: M,
    Sections: AxisName,
    Rows: M,
    Key: AxisName,
    Dim: AxisName,
{
    type Output = DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Key]>;

    fn forward(
        &self,
        device: &mut Device,
        (projections, keys): (
            &'q Projections<Cluster, Slice, Sections, Rows, Dim>,
            &'k DmTensor<bf16, Chip, Cluster, Slice, m![Key, Dim]>,
        ),
    ) -> Self::Output {
        let keys = stationary::<_, _, m![Key], Dim, _>(device, keys.view());
        contract_rows::<_, _, Rows, m![Key], Dim, _>(device, section(projections, 0), &keys)
    }
}

/// The queries alone, `[Rows, Dim]` in each slice, not a section of packed projections: the same scores.
impl<'q, 'k, Cluster, Slice, Rows, Key, Dim>
    Module<(
        &'q DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Dim]>,
        &'k DmTensor<bf16, Chip, Cluster, Slice, m![Key, Dim]>,
    )> for AttentionScores<Rows, Whole>
where
    Cluster: M,
    Slice: M,
    Rows: M,
    Key: AxisName,
    Dim: AxisName,
{
    type Output = DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Key]>;

    fn forward(
        &self,
        device: &mut Device,
        (queries, keys): (
            &'q DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Dim]>,
            &'k DmTensor<bf16, Chip, Cluster, Slice, m![Key, Dim]>,
        ),
    ) -> Self::Output {
        let keys = stationary::<_, _, m![Key], Dim, _>(device, keys.view());
        contract_rows::<_, _, Rows, m![Key], Dim, _>(device, queries.view(), &keys)
    }
}

impl<'q, 'k, Cluster, Slice, Sections, Rows, Key, Dim, Index, Block>
    Module<(
        &'q Projections<Cluster, Slice, Sections, Rows, Dim>,
        &'k DmTensor<bf16, Chip, Cluster, Slice, m![Key, Dim]>,
    )> for AttentionScores<Rows, KeyBlocks<Index, Block>>
where
    Cluster: M,
    Slice: M,
    Sections: AxisName,
    Rows: M,
    Key: AxisName,
    Dim: AxisName,
    Index: M + Count,
    Block: M,
{
    type Output = DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Key]>;

    fn forward(
        &self,
        device: &mut Device,
        (projections, keys): (
            &'q Projections<Cluster, Slice, Sections, Rows, Dim>,
            &'k DmTensor<bf16, Chip, Cluster, Slice, m![Key, Dim]>,
        ),
    ) -> Self::Output {
        let mut scores: DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Key]> = DmTensor::new();
        #[unroll]
        for block in 0..<Index as M>::SIZE {
            let block_keys = keys
                .view()
                .tile::<Index, 1, m![1 # ({ Index }), { Block }, Dim]>(block);
            let block_keys = stationary::<_, _, Block, Dim, _>(device, block_keys);
            device
                .main
                .begin(section(projections, 0))
                .fetch::<m![{ Rows }, Dim / 16], m![Dim % 16]>()
                .collect::<m![{ Rows }, Dim / 16], m![Dim % 16]>()
                .contract_outer::<m![{ Rows }, Dim / 32, { Block } / 8], m![Dim % 32], _, _, _>(
                    &block_keys,
                )
                .contract_packet::<m![1]>()
                .contract_time::<m![{ Rows }, { Block } / 8]>()
                .contract_lane::<m![{ Rows }, { Block } / 8], m![Key % 8]>(LaneMode::Interleaved)
                .commit_trim::<m![Key % 8]>()
                .commit_view(
                    scores
                        .view_mut()
                        .tile::<Index, 1, m![{ Rows }, 1 #{!} ({ Index }), { Block }]>(block),
                );
        }
        device
            .main
            .begin(scores.view())
            .fetch::<m![{ Rows }, Key / 8], m![Key % 8]>()
            .collect::<m![{ Rows }, Key / 8], m![Key % 8]>()
            .cast::<bf16, m![Key % 8 # 16]>()
            .commit_trim::<m![Key % 8]>()
            .commit()
    }
}

/// The scaled scores: `bf16(f32(s) / ROOT)`, one FP32 division and one rounding.
fn scaled<Cluster: M, Slice: M, Rows: M, Key: AxisName, Width: HeadWidth>(
    device: &mut Device,
    scores: &DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Key]>,
) -> DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Key]> {
    device
        .main
        .begin(scores.view())
        .fetch::<m![{ Rows }, Key / 16], m![Key % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Rows }, Key / 8], m![Key % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Rows }, Key / 4], m![Key % 4]>()
        .vector_fp_div(Width::ROOT)
        .vector_widen_concat::<m![{ Rows }, Key / 8], m![Key % 8]>()
        .vector_final()
        .cast::<bf16, m![Key % 8 # 16]>()
        .commit_trim::<m![Key % 8]>()
        .commit()
}

/// The additive mask of each key in the vector registers: `0` for a real key, `−10⁶` for a padded one, in FP32.
fn mask_bias<Cluster: M, Slice: M, Key: AxisName>(
    device: &mut Device,
    mask: &DmTensor<f32, Chip, Cluster, Slice, m![Key]>,
) -> VrfTensor<f32, Chip, Cluster, Slice, m![Key]> {
    device
        .sub
        .begin(mask.view())
        .fetch::<m![Key / 8], m![Key % 8]>()
        .collect::<m![Key / 8], m![Key % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Key / 4], m![Key % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, 1f32)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 1e6f32)
        .vector_widen_concat::<m![Key / 8], m![Key % 8]>()
        .vector_final()
        .to_vrf()
}

/// The bias added as a second interleaved stream, every query row at once.
pub struct Interleaved;

/// The bias added from the vector registers, `TileRows` rows a tile over the tiles `Index`.
pub struct QueryTiles<Index, TileRows>(PhantomData<(Index, TileRows)>);

/// `p = bf16(exp(l − max l) / Σ exp(l − max l))` over the keys of each query row, with the logits
/// `l = f32(bf16(f32(s) / ROOT)) + f32(bias) + (m − 1) · 10⁶` and every step in FP32.
pub struct MaskedSoftmax<Rows, Width, Form> {
    rows: PhantomData<(Rows, Width, Form)>,
}

impl<Rows, Width, Form> MaskedSoftmax<Rows, Width, Form> {
    pub fn new() -> Self {
        Self { rows: PhantomData }
    }
}

pub type RowRegisters<Cluster, Slice, Rows> = VrfTensor<f32, Chip, Cluster, Slice, m![{ Rows }, 1 # 8]>;

/// `p = bf16(exp(l − max l) / Σ exp(l − max l))` of FP32 logits `[Rows, Key]`, the statistics going straight into
/// registers.
fn softmax<Cluster: M, Slice: M, Rows: M, Key: AxisName>(
    device: &mut Device,
    logits: &DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Key]>,
) -> DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Key]> {
    let largest = row_maximum::<_, _, Rows, Key>(device, logits);
    let exponentials = shifted_exponentials::<_, _, Rows, Key>(device, logits, &largest);
    let sum = row_sum::<_, _, Rows, Key>(device, &exponentials);
    normalized::<_, _, Rows, Key>(device, &exponentials, &sum)
}

/// The maximum of each row of FP32 logits `[Rows, Key]`, from the reduction into the sub context's registers.
pub fn row_maximum<Cluster: M, Slice: M, Rows: M, Key: AxisName>(
    device: &mut Device,
    logits: &DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Key]>,
) -> RowRegisters<Cluster, Slice, Rows> {
    device
        .main
        .begin(logits.view())
        .fetch::<m![{ Rows }, Key / 8], m![Key % 8]>()
        .collect::<m![{ Rows }, Key / 8], m![Key % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Rows }, Key / 4], m![Key % 4]>()
        .vector_intra_slice_reduce::<Key, m![{ Rows }], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf(&mut device.sub)
}

/// `exp(l − m)` in FP32 of each row of FP32 logits `[Rows, Key]`, `m` the row's statistic in the registers.
pub fn shifted_exponentials<Cluster: M, Slice: M, Rows: M, Key: AxisName>(
    device: &mut Device,
    logits: &DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Key]>,
    largest: &RowRegisters<Cluster, Slice, Rows>,
) -> DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Key]> {
    device
        .main
        .begin(logits.view())
        .fetch::<m![{ Rows }, Key / 8], m![Key % 8]>()
        .collect::<m![{ Rows }, Key / 8], m![Key % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Rows }, Key / 4], m![Key % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, largest)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![{ Rows }, Key / 8], m![Key % 8]>()
        .vector_final()
        .commit_trim::<m![Key % 8]>()
        .commit()
}

/// The sum of each row of FP32 values `[Rows, Key]`, from the reduction into the sub context's registers.
pub fn row_sum<Cluster: M, Slice: M, Rows: M, Key: AxisName>(
    device: &mut Device,
    exponentials: &DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Key]>,
) -> RowRegisters<Cluster, Slice, Rows> {
    device
        .main
        .begin(exponentials.view())
        .fetch::<m![{ Rows }, Key / 8], m![Key % 8]>()
        .collect::<m![{ Rows }, Key / 8], m![Key % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Rows }, Key / 4], m![Key % 4]>()
        .vector_intra_slice_reduce::<Key, m![{ Rows }], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf(&mut device.sub)
}

/// `bf16(e / s)` of each row of FP32 exponentials `[Rows, Key]`, `s` the row's statistic in the registers.
pub fn normalized<Cluster: M, Slice: M, Rows: M, Key: AxisName>(
    device: &mut Device,
    exponentials: &DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Key]>,
    sum: &RowRegisters<Cluster, Slice, Rows>,
) -> DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Key]> {
    device
        .main
        .begin(exponentials.view())
        .fetch::<m![{ Rows }, Key / 8], m![Key % 8]>()
        .collect::<m![{ Rows }, Key / 8], m![Key % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Rows }, Key / 4], m![Key % 4]>()
        .vector_fp_div(sum)
        .vector_widen_concat::<m![{ Rows }, Key / 8], m![Key % 8]>()
        .vector_final()
        .cast::<bf16, m![Key % 8 # 16]>()
        .commit_trim::<m![Key % 8]>()
        .commit()
}

impl<'x, Cluster, Slice, Rows, Key, Width>
    Module<(
        &'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Key]>,
        &'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Key]>,
        &'x DmTensor<f32, Chip, Cluster, Slice, m![Key]>,
    )> for MaskedSoftmax<Rows, Width, Interleaved>
where
    Cluster: M,
    Slice: M,
    Rows: M,
    Key: AxisName,
    Width: HeadWidth,
{
    type Output = DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Key]>;

    fn forward(
        &self,
        device: &mut Device,
        (scores, bias, mask): (
            &'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Key]>,
            &'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Key]>,
            &'x DmTensor<f32, Chip, Cluster, Slice, m![Key]>,
        ),
    ) -> Self::Output {
        let scaled = scaled::<_, _, Rows, Key, Width>(device, scores);
        let mask = mask_bias(device, mask);
        let logits: DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Key]> = device
            .main
            .begin_interleaved::<Operands, _, _, _, _, _>(scaled.view(), bias.view())
            .fetch::<m![{ Rows }, Key / 16, Operands], m![Key % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Rows }, Key / 16, Operands, Key % 16 / 8], m![Key % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<Operands, m![{ Rows }, Key / 8]>()
            .vector_narrow_split::<m![{ Rows }, Key / 4], m![Key % 4]>()
            .vector_fp_zip(FpBinaryOp::AddF)
            .vector_widen_concat::<m![{ Rows }, Key / 8], m![Key % 8]>()
            .vector_clip(ClipBinaryOpF32::Add, &mask)
            .vector_final()
            .commit_trim::<m![Key % 8]>()
            .commit();
        softmax(device, &logits)
    }
}

impl<'x, Cluster, Slice, Rows, Key, Width, Index, TileRows>
    Module<(
        &'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Key]>,
        &'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Key]>,
        &'x DmTensor<f32, Chip, Cluster, Slice, m![Key]>,
    )> for MaskedSoftmax<Rows, Width, QueryTiles<Index, TileRows>>
where
    Cluster: M,
    Slice: M,
    Rows: M,
    Key: AxisName,
    Width: HeadWidth,
    Index: M + Count,
    TileRows: M,
{
    type Output = DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Key]>;

    fn forward(
        &self,
        device: &mut Device,
        (scores, bias, mask): (
            &'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Key]>,
            &'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Key]>,
            &'x DmTensor<f32, Chip, Cluster, Slice, m![Key]>,
        ),
    ) -> Self::Output {
        let scaled = scaled::<_, _, Rows, Key, Width>(device, scores);
        let mask = mask_bias(device, mask);
        let mut logits: DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Key]> = DmTensor::new();
        #[unroll]
        for tile in 0..<Index as M>::SIZE {
            let tile_bias: VrfTensor<f32, Chip, Cluster, Slice, m![{ TileRows }, Key]> = device
                .sub
                .begin(
                    bias.view()
                        .tile::<Index, 1, m![1 # ({ Index }), { TileRows }, Key]>(tile),
                )
                .fetch::<m![{ TileRows }, Key / 16], m![Key % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![{ TileRows }, Key / 8], m![Key % 8]>()
                .to_vrf();
            device
                .main
                .begin(
                    scaled
                        .view()
                        .tile::<Index, 1, m![1 # ({ Index }), { TileRows }, Key]>(tile),
                )
                .fetch::<m![{ TileRows }, Key / 16], m![Key % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![{ TileRows }, Key / 8], m![Key % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![{ TileRows }, Key / 4], m![Key % 4]>()
                .vector_fp_binary(FpBinaryOp::AddF, &tile_bias)
                .vector_widen_concat::<m![{ TileRows }, Key / 8], m![Key % 8]>()
                .vector_clip(ClipBinaryOpF32::Add, &mask)
                .vector_final()
                .commit_trim::<m![Key % 8]>()
                .commit_view(
                    logits
                        .view_mut()
                        .tile::<Index, 1, m![1 #{!} ({ Index }), { TileRows }, Key]>(tile),
                );
        }
        softmax(device, &logits)
    }
}

/// `bf16(p · v)` of each query row: probabilities `[Rows, Key]` against values held transposed `[Dim, Key]` (see
/// [`super::Transpose`]).
pub struct AttentionContext<Rows> {
    rows: PhantomData<Rows>,
}

impl<Rows> AttentionContext<Rows> {
    pub fn new() -> Self {
        Self { rows: PhantomData }
    }
}

impl<'x, Cluster, Slice, Rows, Key, Dim>
    Module<(
        &'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Key]>,
        &'x DmTensor<bf16, Chip, Cluster, Slice, m![Dim, Key]>,
    )> for AttentionContext<Rows>
where
    Cluster: M,
    Slice: M,
    Rows: M,
    Key: AxisName,
    Dim: AxisName,
{
    type Output = DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Dim]>;

    fn forward(
        &self,
        device: &mut Device,
        (probabilities, values): (
            &'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Key]>,
            &'x DmTensor<bf16, Chip, Cluster, Slice, m![Dim, Key]>,
        ),
    ) -> Self::Output {
        let values = stationary::<_, _, m![Dim], Key, _>(device, values.view());
        contract_rows::<_, _, Rows, m![Dim], Key, _>(device, probabilities.view(), &values)
    }
}

/// Logits without queries or keys: the BF16 bias read `[Key, Rows]` and transposed, plus an FP32 mask (`0` or `−10⁶`)
/// in HBM. This is Boltz-2's pair-weighted averaging.
pub struct BiasOnly;

/// No score scaling: [`BiasOnly`] logits have no scores to scale.
pub struct Unscaled;

/// `p[h, j] = bf16(exp(l − max l) / Σ exp(l − max l))` with `l = f32(bias[j, h]) + mask[j]`, every step in FP32.
impl<'x, Cluster, Slice, Rows, Key, Mask>
    Module<(
        &'x DmTensor<bf16, Chip, Cluster, Slice, m![Key, Rows]>,
        &'x HbmTensor<f32, Chip, Mask>,
    )> for MaskedSoftmax<Rows, Unscaled, BiasOnly>
where
    Cluster: M,
    Slice: M,
    Rows: AxisName,
    Key: AxisName,
    Mask: M,
{
    type Output = DmTensor<bf16, Chip, Cluster, Slice, m![Rows, Key]>;

    fn forward(
        &self,
        device: &mut Device,
        (bias, mask): (
            &'x DmTensor<bf16, Chip, Cluster, Slice, m![Key, Rows]>,
            &'x HbmTensor<f32, Chip, Mask>,
        ),
    ) -> Self::Output {
        let logits = bias_only_logits(device, bias, mask);
        softmax::<_, _, m![Rows], Key>(device, &logits)
    }
}

/// The [`BiasOnly`] logits `l[h, j] = f32(bias[j, h]) + mask[j]` in FP32.
pub fn bias_only_logits<Cluster: M, Slice: M, Rows: AxisName, Key: AxisName, Mask: M>(
    device: &mut Device,
    bias: &DmTensor<bf16, Chip, Cluster, Slice, m![Key, Rows]>,
    mask: &HbmTensor<f32, Chip, Mask>,
) -> DmTensor<f32, Chip, Cluster, Slice, m![Rows, Key]> {
    let bias: DmTensor<bf16, Chip, Cluster, Slice, m![Rows, Key]> = device
        .main
        .begin(bias.view())
        .fetch::<m![Key / 4, Key % 4], m![Rows]>()
        .collect::<m![Key / 4, Key % 4], m![Rows # 16]>()
        .transpose::<m![Key / 4, Rows], m![Key % 4 # 16]>()
        .commit_trim::<m![Key % 4]>()
        .commit();
    let mask: DmTensor<f32, Chip, Cluster, Slice, m![Key]> = mask.to_dm(&mut device.tdma);
    let mask: VrfTensor<f32, Chip, Cluster, Slice, m![Key]> = device
        .sub
        .begin(mask.view())
        .fetch::<m![Key / 8], m![Key % 8]>()
        .collect::<m![Key / 8], m![Key % 8]>()
        .to_vrf();
    device
        .main
        .begin(bias.view())
        .fetch::<m![Rows, Key / 16], m![Key % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Rows, Key / 8], m![Key % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Rows, Key / 4], m![Key % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &mask)
        .vector_widen_concat::<m![Rows, Key / 8], m![Key % 8]>()
        .vector_final()
        .commit_trim::<m![Key % 8]>()
        .commit()
}
