//! The MSA module's kernels that are not row-wise passes: its first state and the weights of the pair-weighted
//! averaging.
use core::marker::PhantomData;
use fb_prim::nn::ops::{
    BiasOnly, BroadcastAdd, Cast, MaskedSoftmax, RowRegisters, Unscaled, bias_only_logits, normalized, row_maximum,
    row_sum, shifted_exponentials,
};
use fb_prim::nn::{Chip, Module};
use furiosa_opt_std::prelude::*;

/// `bf16(s)` of the single state `[Tokens, Features]`.
pub struct CastSingle<Cluster, Slice>(PhantomData<(Cluster, Slice)>);

impl<Cluster, Slice> CastSingle<Cluster, Slice> {
    pub fn new() -> Self {
        Self(PhantomData)
    }
}

impl<'x, Cluster: M, Slice: M, Tokens: AxisName, Features: AxisName>
    Module<HbmTensorView<'x, f32, Chip, m![Tokens, Features]>> for CastSingle<Cluster, Slice>
{
    type Output = HbmTensor<bf16, Chip, m![Tokens, Features]>;

    fn forward(
        &self,
        device: &mut Device,
        single: HbmTensorView<'x, f32, Chip, m![Tokens, Features]>,
    ) -> Self::Output {
        let single: DmTensor<f32, Chip, Cluster, Slice, m![Features]> =
            single.to_dm(&mut device.tdma);
        // A local, not a temporary: a borrowed constant temporary is promoted, and 0.10.0 has no MIR for it.
        let cast = Cast;
        cast.forward(device, &single).to_hbm(&mut device.tdma)
    }
}

/// The MSA module's first state `m[s, t, c] = f32(bf16(a[s, t, c] + e[t, c]))`: the projected MSA features `a` plus
/// the projected single `e`, every MSA row in turn.
pub struct Initialize<Cluster, Slice>(PhantomData<(Cluster, Slice)>);

impl<Cluster, Slice> Initialize<Cluster, Slice> {
    pub fn new() -> Self {
        Self(PhantomData)
    }
}

impl<'x, Cluster: M, Slice: M, Msa: AxisName, Tokens: AxisName, Channels: AxisName>
    Module<(
        &'x HbmTensor<bf16, Chip, m![Msa, Tokens, Channels]>,
        &'x HbmTensor<bf16, Chip, m![Tokens, Channels]>,
    )> for Initialize<Cluster, Slice>
{
    type Output = HbmTensor<f32, Chip, m![Msa, Tokens, Channels]>;

    fn forward(
        &self,
        device: &mut Device,
        (projected, single): (
            &'x HbmTensor<bf16, Chip, m![Msa, Tokens, Channels]>,
            &'x HbmTensor<bf16, Chip, m![Tokens, Channels]>,
        ),
    ) -> Self::Output {
        let single: DmTensor<bf16, Chip, Cluster, Slice, m![Channels]> =
            single.to_dm(&mut device.tdma);
        let add = BroadcastAdd;
        let mut output = HbmTensor::new();
        for sequence in 0..Msa::SIZE {
            let row: DmTensor<bf16, Chip, Cluster, Slice, m![Channels]> = projected
                .view()
                .tile::<m![Msa], 1, m![1 # ({ m![Msa] }), Tokens, Channels]>(sequence)
                .to_dm(&mut device.tdma);
            let sum = add.forward(device, (&row, &single));
            sum.view().to_hbm_view(
                &mut device.tdma,
                output
                    .view_mut()
                    .tile::<m![Msa], 1, m![1 #{!} ({ m![Msa] }), Tokens, Channels]>(sequence),
            );
        }
        output
    }
}

/// The weights `p[h, i, j] = softmax_j(b[i, j, h] + mask[i, j])` of the pair-weighted averaging, from the bias
/// projection `[Query, Key, Channels]` whose first `Heads` channels are the heads' biases.
pub struct PairSoftmax<Cluster, Slice, Heads>(PhantomData<(Cluster, Slice, Heads)>);

impl<Cluster, Slice, Heads> PairSoftmax<Cluster, Slice, Heads> {
    pub fn new() -> Self {
        Self(PhantomData)
    }
}

impl<'x, Cluster: M, Slice: M, Query: AxisName, Key: AxisName, Channels: AxisName, Heads: AxisName>
    Module<(
        &'x HbmTensor<bf16, Chip, m![Query, Key, Channels]>,
        &'x HbmTensor<f32, Chip, m![Query, Key]>,
    )> for PairSoftmax<Cluster, Slice, Heads>
{
    type Output = HbmTensor<bf16, Chip, m![Heads, Query, Key]>;

    fn forward(
        &self,
        device: &mut Device,
        (bias, mask): (
            &'x HbmTensor<bf16, Chip, m![Query, Key, Channels]>,
            &'x HbmTensor<f32, Chip, m![Query, Key]>,
        ),
    ) -> Self::Output {
        let heads = head_biases::<Cluster, Slice, Query, Key, Channels, Heads>(device, bias);
        let softmax = MaskedSoftmax::<Heads, Unscaled, BiasOnly>::new();
        softmax
            .forward(device, (&heads, mask))
            .to_hbm(&mut device.tdma)
    }
}

/// The heads' biases `[Key, Heads]` of one query row: the first `Heads` channels of the bias projection
/// `[Query, Key, Channels]`.
fn head_biases<Cluster: M, Slice: M, Query: AxisName, Key: AxisName, Channels: AxisName, Heads: AxisName>(
    device: &mut Device,
    bias: &HbmTensor<bf16, Chip, m![Query, Key, Channels]>,
) -> DmTensor<bf16, Chip, Cluster, Slice, m![Key, Heads]> {
    // SAFETY: `Channels` read as `Channels / Heads` groups of the heads, in the same order.
    let heads = unsafe {
        bias.view()
            .reshape::<Chip, m![Query, Key, Channels / 8, Heads]>()
    }
    .tile::<m![Channels / 8], 1, m![Query, Key, 1 # ({ m![Channels / 8] }), Heads]>(0);
    heads.to_dm(&mut device.tdma)
}

/// One row statistic of each head, `[Heads, Lanes]` in HBM: the value in the first of the eight lanes, the
/// `[Heads, 1 # 8]` rows the vector engine reads, stored whole so that every row is a full write.
fn load_statistic<Cluster: M, Slice: M, Query: AxisName, Heads: AxisName, Lanes: AxisName>(
    device: &mut Device,
    statistic: &HbmTensor<f32, Chip, m![Query, Heads, Lanes]>,
) -> DmTensor<f32, Chip, Cluster, Slice, m![Heads, 1 # 8]> {
    let rows: DmTensor<f32, Chip, Cluster, Slice, m![Heads, Lanes]> = statistic.to_dm(&mut device.tdma);
    // SAFETY: the same 32-byte rows, the statistic in the first lane.
    unsafe { rows.reshape() }
}

/// Row statistics `[Heads, 1 # 8]` into the sub context's registers, as the softmax steps read them.
fn row_registers<Cluster: M, Slice: M, Heads: AxisName>(
    device: &mut Device,
    statistic: &DmTensor<f32, Chip, Cluster, Slice, m![Heads, 1 # 8]>,
) -> RowRegisters<Cluster, Slice, m![Heads]> {
    device.sub.begin(statistic.view()).fetch::<m![Heads], m![1 # 8]>().collect::<m![Heads], m![1 # 8]>().to_vrf()
}

/// Row statistics `[Heads, 1 # 8]` into HBM as whole rows `[Heads, Lanes]`.
fn store_statistic<Cluster: M, Slice: M, Query: AxisName, Heads: AxisName, Lanes: AxisName>(
    device: &mut Device,
    statistic: DmTensor<f32, Chip, Cluster, Slice, m![Heads, 1 # 8]>,
) -> HbmTensor<f32, Chip, m![Query, Heads, Lanes]> {
    // SAFETY: the same 32-byte rows; storing all eight lanes writes whole rows.
    let rows: DmTensor<f32, Chip, Cluster, Slice, m![Heads, Lanes]> = unsafe { statistic.reshape() };
    rows.to_hbm(&mut device.tdma)
}

/// One key tile's update of the pair-weighted averaging's softmax statistics, for a softmax over keys in several
/// tiles: the running maximum `m' = max(m, max_j l)` and sum `s' = s · exp(m − m') + Σ_j exp(l − m')` of each query
/// row and head, with [`PairSoftmax`]'s logits and steps.
pub struct PairSoftmaxStatistics<Cluster, Slice, Heads, Lanes>(PhantomData<(Cluster, Slice, Heads, Lanes)>);

impl<Cluster, Slice, Heads, Lanes> PairSoftmaxStatistics<Cluster, Slice, Heads, Lanes> {
    pub fn new() -> Self {
        Self(PhantomData)
    }
}

impl<'x, Cluster: M, Slice: M, Query: AxisName, Key: AxisName, Channels: AxisName, Heads: AxisName, Lanes: AxisName>
    Module<(
        &'x HbmTensor<bf16, Chip, m![Query, Key, Channels]>,
        &'x HbmTensor<f32, Chip, m![Query, Key]>,
        &'x HbmTensor<f32, Chip, m![Query, Heads, Lanes]>,
        &'x HbmTensor<f32, Chip, m![Query, Heads, Lanes]>,
    )> for PairSoftmaxStatistics<Cluster, Slice, Heads, Lanes>
{
    type Output = (HbmTensor<f32, Chip, m![Query, Heads, Lanes]>, HbmTensor<f32, Chip, m![Query, Heads, Lanes]>);

    fn forward(
        &self,
        device: &mut Device,
        (bias, mask, previous_max, previous_sum): (
            &'x HbmTensor<bf16, Chip, m![Query, Key, Channels]>,
            &'x HbmTensor<f32, Chip, m![Query, Key]>,
            &'x HbmTensor<f32, Chip, m![Query, Heads, Lanes]>,
            &'x HbmTensor<f32, Chip, m![Query, Heads, Lanes]>,
        ),
    ) -> Self::Output {
        let heads = head_biases::<Cluster, Slice, Query, Key, Channels, Heads>(device, bias);
        let logits = bias_only_logits(device, &heads, mask);
        let tile_max = row_maximum::<_, _, m![Heads], Key>(device, &logits);
        let previous_max = load_statistic::<Cluster, Slice, Query, Heads, Lanes>(device, previous_max);
        let previous_sum = load_statistic::<Cluster, Slice, Query, Heads, Lanes>(device, previous_sum);
        let new_max: DmTensor<f32, Chip, Cluster, Slice, m![Heads, 1 # 8]> = device
            .main
            .begin(previous_max.view())
            .fetch::<m![Heads], m![1 # 8]>()
            .collect::<m![Heads], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Max, &tile_max)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let new_max_registers = row_registers(device, &new_max);
        let exponentials = shifted_exponentials::<_, _, m![Heads], Key>(device, &logits, &new_max_registers);
        let tile_sum = row_sum::<_, _, m![Heads], Key>(device, &exponentials);
        let rescale: RowRegisters<Cluster, Slice, m![Heads]> = device
            .main
            .begin(previous_max.view())
            .fetch::<m![Heads], m![1 # 8]>()
            .collect::<m![Heads], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &new_max_registers)
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf(&mut device.sub);
        let new_sum: DmTensor<f32, Chip, Cluster, Slice, m![Heads, 1 # 8]> = device
            .main
            .begin(previous_sum.view())
            .fetch::<m![Heads], m![1 # 8]>()
            .collect::<m![Heads], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &rescale)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Add, &tile_sum)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        (
            store_statistic::<Cluster, Slice, Query, Heads, Lanes>(device, new_max),
            store_statistic::<Cluster, Slice, Query, Heads, Lanes>(device, new_sum),
        )
    }
}

/// The pair-weighted averaging's weights over one key tile from the softmax statistics of all key tiles,
/// `p[h, i, j] = bf16(exp(l − m) / s)`, with [`PairSoftmax`]'s logits and steps.
pub struct PairSoftmaxWeights<Cluster, Slice, Heads, Lanes>(PhantomData<(Cluster, Slice, Heads, Lanes)>);

impl<Cluster, Slice, Heads, Lanes> PairSoftmaxWeights<Cluster, Slice, Heads, Lanes> {
    pub fn new() -> Self {
        Self(PhantomData)
    }
}

impl<'x, Cluster: M, Slice: M, Query: AxisName, Key: AxisName, Channels: AxisName, Heads: AxisName, Lanes: AxisName>
    Module<(
        &'x HbmTensor<bf16, Chip, m![Query, Key, Channels]>,
        &'x HbmTensor<f32, Chip, m![Query, Key]>,
        &'x HbmTensor<f32, Chip, m![Query, Heads, Lanes]>,
        &'x HbmTensor<f32, Chip, m![Query, Heads, Lanes]>,
    )> for PairSoftmaxWeights<Cluster, Slice, Heads, Lanes>
{
    type Output = HbmTensor<bf16, Chip, m![Heads, Query, Key]>;

    fn forward(
        &self,
        device: &mut Device,
        (bias, mask, maximum, sum): (
            &'x HbmTensor<bf16, Chip, m![Query, Key, Channels]>,
            &'x HbmTensor<f32, Chip, m![Query, Key]>,
            &'x HbmTensor<f32, Chip, m![Query, Heads, Lanes]>,
            &'x HbmTensor<f32, Chip, m![Query, Heads, Lanes]>,
        ),
    ) -> Self::Output {
        let heads = head_biases::<Cluster, Slice, Query, Key, Channels, Heads>(device, bias);
        let logits = bias_only_logits(device, &heads, mask);
        let maximum = load_statistic::<Cluster, Slice, Query, Heads, Lanes>(device, maximum);
        let maximum = row_registers(device, &maximum);
        let exponentials = shifted_exponentials::<_, _, m![Heads], Key>(device, &logits, &maximum);
        let sum = load_statistic::<Cluster, Slice, Query, Heads, Lanes>(device, sum);
        let sum = row_registers(device, &sum);
        normalized::<_, _, m![Heads], Key>(device, &exponentials, &sum).to_hbm(&mut device.tdma)
    }
}
