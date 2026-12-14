//! The outer-product mean of a deep MSA as one contraction over its rows: the FP32 sums
//! `s[c, d] = Σ_m l[i, c, m] · r[j, d, m]` of the masked operands, 512 MSA rows a pass, accumulated in DM, and the pair
//! count `n[i, j]` from the first mask channel. The mean `o = bf16(f32(bf16(s)) / max(n, 1))` projects to `bf16(o · Wᵀ
//! + b)`, BF16 products summed in FP32, the bias added in FP32 before the one rounding.
use super::switch::{Broadcast1, switch_registers};
use crate::nn::{Chip, Module};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

axes![Operands = 2];

pub type PairSums<Cluster, Slice, Query, Partner, Left, Right> =
    DmTensor<f32, Chip, Cluster, Slice, m![Query % 4, Partner % 8, Left % 32, Right % 32]>;

type Part<Cluster, Slice, Query, Left, Right> =
    DmTensor<f32, Chip, Cluster, Slice, m![Query % 4, Left % 32, Right % 32]>;

type RightRegisters<Cluster, Slice, Right, Msa> =
    TrfTensor<bf16, Chip, Cluster, Slice, m![Right % 8], m![Right / 8 % 4, Msa % 512]>;

type LeftRows<Cluster, Slice, Query, Left, Msa> =
    DmTensor<bf16, Chip, Cluster, Slice, m![Query % 4, Left % 32, Msa % 512]>;

type CountRegisters<Cluster, Slice, Query, Partner> =
    VrfTensor<f32, Chip, Cluster, Slice, m![Query % 4, Partner % 8, 1 # 8]>;

/// `Σ_m l · r` of one block of 512 MSA rows: a slice's left channels against one partner's right channels.
fn block_products<Cluster: M, Slice: M, Query: AxisName, Left: AxisName, Right: AxisName, Msa: AxisName>(
    d: &mut Device,
    left: &LeftRows<Cluster, Slice, Query, Left, Msa>,
    right: &RightRegisters<Cluster, Slice, Right, Msa>,
) -> Part<Cluster, Slice, Query, Left, Right> {
    d.main
        .begin(left.view())
        .fetch::<m![Query % 4, Left % 32, Msa % 512 / 16], m![Msa % 16]>()
        .collect::<m![Query % 4, Left % 32, Msa % 512 / 16], m![Msa % 16]>()
        .contract_outer::<m![Query % 4, Left % 32, Msa % 512 / 32, Right / 8 % 4], m![Msa % 32], _, _, _>(right)
        .contract_packet::<m![1]>()
        .contract_time::<m![Query % 4, Left % 32, Right / 8 % 4]>()
        .contract_lane::<m![Query % 4, Left % 32, Right / 8 % 4], m![Right % 8]>(LaneMode::Interleaved)
        .commit_trim::<m![Right % 8]>()
        .commit()
}

/// One partner's resident sums, copied out of their strided place on the main context.
fn resident_copy<Cluster: M, Slice: M, Query: AxisName, Left: AxisName, Right: AxisName, Element: M>(
    d: &mut Device,
    resident: DmTensorView<'_, f32, Chip, Cluster, Slice, Element>,
) -> Part<Cluster, Slice, Query, Left, Right> {
    d.main
        .begin(resident)
        .fetch::<m![Query % 4, Left % 32, Right % 32 / 8], m![Right % 8]>()
        .collect::<m![Query % 4, Left % 32, Right % 32 / 8], m![Right % 8]>()
        .commit_trim::<m![Right % 8]>()
        .commit()
}

/// `s + p` in FP32 of a partner's sums `s` and a block's part `p`, as one interleaved stream, committed into `place`.
fn add_part<Cluster: M, Slice: M, Query: AxisName, Left: AxisName, Right: AxisName, Output: M>(
    d: &mut Device,
    sums: &Part<Cluster, Slice, Query, Left, Right>,
    part: &Part<Cluster, Slice, Query, Left, Right>,
    place: DmTensorViewMut<'_, f32, Chip, Cluster, Slice, Output>,
) {
    d.main
        .begin_interleaved::<Operands, _, _, _, _, _>(sums.view(), part.view())
        .fetch::<m![Query % 4, Left % 32, Right % 32 / 8, Operands], m![Right % 8]>()
        .collect::<m![Query % 4, Left % 32, Right % 32 / 8, Operands], m![Right % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Operands, m![Query % 4, Left % 32, Right % 32 / 8]>()
        .vector_narrow_split::<m![Query % 4, Left % 32, Right % 32 / 4], m![Right % 4]>()
        .vector_fp_zip(FpBinaryOp::AddF)
        .vector_widen_concat::<m![Query % 4, Left % 32, Right % 32 / 8], m![Right % 8]>()
        .vector_final()
        .commit_trim::<m![Right % 8]>()
        .commit_view(place);
}

/// `max(n, 1)` of each pair count, in the vector registers.
fn count_registers<Cluster: M, Slice: M, Query: AxisName, Partner: AxisName>(
    d: &mut Device,
    counts: &DmTensor<f32, Chip, Cluster, Slice, m![Query % 4, Partner % 8, 1 # 8]>,
) -> CountRegisters<Cluster, Slice, Query, Partner> {
    d.sub
        .begin(counts.view())
        .fetch::<m![Query % 4, Partner % 8], m![1 # 8]>()
        .collect::<m![Query % 4, Partner % 8], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Max, 1f32)
        .vector_final()
        .to_vrf()
}

/// The pair counts `[Query % 4, Partner % 8]` of a slice spread to one flit each: `0 + n` per padded lane.
fn padded_counts<Cluster: M, Slice: M, Query: AxisName, Partner: AxisName>(
    d: &mut Device,
    counts: &DmTensor<f32, Chip, Cluster, Slice, m![Query % 4, Partner % 8]>,
) -> DmTensor<f32, Chip, Cluster, Slice, m![Query % 4, Partner % 8, 1 # 8]> {
    let counts: VrfTensor<f32, Chip, Cluster, Slice, m![Query % 4, Partner % 8]> = d
        .sub
        .begin(counts.view())
        .fetch::<m![Query % 4], m![Partner % 8]>()
        .collect::<m![Query % 4], m![Partner % 8]>()
        .to_vrf();
    let mut zero: DmTensor<f32, Chip, Cluster, Slice, m![Query % 4, Partner % 8, 1 # 8]> = DmTensor::new();
    zero.view_mut().memset(0f32, &mut d.sub);
    d.main
        .begin(zero.view())
        .fetch::<m![Query % 4, Partner % 8], m![1 # 8]>()
        .collect::<m![Query % 4, Partner % 8], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Query % 4, Partner % 8, 1 # 2], m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &counts)
        .vector_widen_concat::<m![Query % 4, Partner % 8], m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

/// The projection of the mean, as a kernel receives its weight `[Outputs, Products]` and BF16 bias `[Outputs]`.
pub trait MeanProjection<Outputs: AxisName, Products: AxisName> {
    fn bias<Cluster: M, Slice: M>(&self, d: &mut Device) -> DmTensor<bf16, Chip, Cluster, Slice, m![Outputs]>;

    fn shard(&self, shard: usize) -> HbmTensorView<'_, bf16, Chip, m![1 # 8, Outputs % 16, Products]>;
}

/// The weight and the bias under the projection's own names.
pub struct ProjectionWeights<'w, Outputs: AxisName, Products: AxisName> {
    pub weight: &'w HbmTensor<bf16, Chip, m![Outputs, Products]>,
    pub bias: &'w HbmTensor<bf16, Chip, m![Outputs]>,
}

impl<Outputs: AxisName, Products: AxisName> MeanProjection<Outputs, Products> for ProjectionWeights<'_, Outputs, Products> {
    fn bias<Cluster: M, Slice: M>(&self, d: &mut Device) -> DmTensor<bf16, Chip, Cluster, Slice, m![Outputs]> {
        self.bias.view().to_dm(&mut d.tdma)
    }

    fn shard(&self, shard: usize) -> HbmTensorView<'_, bf16, Chip, m![1 # 8, Outputs % 16, Products]> {
        self.weight
            .view()
            .tile::<m![Outputs / 16], 1, m![1 # 8, Outputs % 16, Products]>(shard)
    }
}

/// The weight `[Rows, Columns]` and the bias `[Rows]` of a linear, relabeled as `[Outputs, Products]` at each read.
pub struct RelabeledWeights<'w, Rows: AxisName, Columns: AxisName, Outputs, Products> {
    pub weight: &'w HbmTensor<bf16, Chip, m![Rows, Columns]>,
    pub bias: &'w HbmTensor<bf16, Chip, m![Rows]>,
    names: PhantomData<(Outputs, Products)>,
}

impl<'w, Rows: AxisName, Columns: AxisName, Outputs, Products> RelabeledWeights<'w, Rows, Columns, Outputs, Products> {
    pub fn new(weight: &'w HbmTensor<bf16, Chip, m![Rows, Columns]>, bias: &'w HbmTensor<bf16, Chip, m![Rows]>) -> Self {
        Self {
            weight,
            bias,
            names: PhantomData,
        }
    }
}

impl<Rows: AxisName, Columns: AxisName, Outputs: AxisName, Products: AxisName> MeanProjection<Outputs, Products>
    for RelabeledWeights<'_, Rows, Columns, Outputs, Products>
{
    fn bias<Cluster: M, Slice: M>(&self, d: &mut Device) -> DmTensor<bf16, Chip, Cluster, Slice, m![Outputs]> {
        // SAFETY: the same vector under the projection's name.
        unsafe { self.bias.view().reshape::<Chip, m![Outputs]>() }.to_dm(&mut d.tdma)
    }

    fn shard(&self, shard: usize) -> HbmTensorView<'_, bf16, Chip, m![1 # 8, Outputs % 16, Products]> {
        // SAFETY: the same weight under the projection's names.
        unsafe { self.weight.view().reshape::<Chip, m![Outputs, Products]>() }
            .tile::<m![Outputs / 16], 1, m![1 # 8, Outputs % 16, Products]>(shard)
    }
}

/// `bf16(o · Wᵀ + b)` of the mean of a slice's pairs. The weight goes 16 outputs at a time, each shard broadcast into
/// every slice's tensor registers by the switch.
fn projected_mean<Cluster, Slice, Query, Partner, Left, Right, Products, Outputs, Weights, Element>(
    d: &mut Device,
    sums: DmTensorView<'_, f32, Chip, Cluster, Slice, Element>,
    counts: &CountRegisters<Cluster, Slice, Query, Partner>,
    weights: &Weights,
) -> DmTensor<bf16, Chip, Cluster, Slice, m![Query % 4, Partner % 8, Outputs]>
where
    Cluster: M,
    Slice: M,
    Query: AxisName,
    Partner: AxisName,
    Left: AxisName,
    Right: AxisName,
    Products: AxisName,
    Outputs: AxisName,
    Weights: MeanProjection<Outputs, Products>,
    Element: M,
{
    let rounded: DmTensor<bf16, Chip, Cluster, Slice, m![Query % 4, Partner % 8, Left % 32, Right % 32]> = d
        .main
        .begin(sums)
        .fetch::<m![Query % 4, Partner % 8, Left % 32, Right % 32 / 8], m![Right % 8]>()
        .collect::<m![Query % 4, Partner % 8, Left % 32, Right % 32 / 8], m![Right % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .cast::<bf16, m![Right % 8 # 16]>()
        .commit_trim::<m![Right % 8]>()
        .commit();
    let mean: DmTensor<bf16, Chip, Cluster, Slice, m![Query % 4, Partner % 8, Left % 32, Right % 32]> = d
        .main
        .begin(rounded.view())
        .fetch::<m![Query % 4, Partner % 8, Left % 32, Right % 32 / 16], m![Right % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Query % 4, Partner % 8, Left % 32, Right % 32 / 8], m![Right % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Query % 4, Partner % 8, Left % 32, Right % 32 / 4], m![Right % 4]>()
        .vector_fp_div(counts)
        .vector_widen_concat::<m![Query % 4, Partner % 8, Left % 32, Right % 32 / 8], m![Right % 8]>()
        .vector_final()
        .cast::<bf16, m![Right % 8 # 16]>()
        .commit_trim::<m![Right % 8]>()
        .commit();
    // SAFETY: a pair's 32 × 32 values lay out as its `Products` features.
    let mean: DmTensor<bf16, Chip, Cluster, Slice, m![Query % 4, Partner % 8, Products]> = unsafe { mean.reshape() };
    let mut output: DmTensor<bf16, Chip, Cluster, Slice, m![Query % 4, Partner % 8, Outputs]> = DmTensor::new();
    let bias = weights.bias::<Cluster, Slice>(d);
    #[unroll]
    for shard in 0..8 {
        let piece: DmTensor<bf16, Chip, Cluster, m![Outputs % 8, Outputs / 8 % 2, Products / 64], m![Products % 64]> =
            weights.shard(shard).to_dm(&mut d.tdma);
        let piece: TrfTensor<bf16, Chip, Cluster, Slice, m![Outputs % 8], m![Outputs / 8 % 2, Products]> =
            switch_registers::<
                Broadcast1<256, 1>,
                m![1],
                m![Products % 64],
                Slice,
                m![Outputs % 8, Outputs / 8 % 2, Products / 64],
                m![Outputs % 8, Outputs / 8 % 2, Products / 16],
                m![Products % 16],
                _,
                _,
                _,
                _,
                _,
            >(d, piece.view());
        let sums: DmTensor<f32, Chip, Cluster, Slice, m![Query % 4, Partner % 8, Outputs % 16]> = d
            .main
            .begin(mean.view())
            .fetch::<m![Query % 4, Partner % 8, Products / 16], m![Products % 16]>()
            .collect::<m![Query % 4, Partner % 8, Products / 16], m![Products % 16]>()
            .contract_outer::<m![Query % 4, Partner % 8, Products / 32, Outputs / 8 % 2], m![Products % 32], _, _, _>(
                &piece,
            )
            .contract_packet::<m![1]>()
            .contract_time::<m![Query % 4, Partner % 8, Outputs / 8 % 2]>()
            .contract_lane::<m![Query % 4, Partner % 8, Outputs / 8 % 2], m![Outputs % 8]>(LaneMode::Interleaved)
            .commit_trim::<m![Outputs % 8]>()
            .commit();
        let shard_bias: VrfTensor<f32, Chip, Cluster, Slice, m![Outputs % 16]> = d
            .sub
            .begin(bias.view().tile::<m![Outputs / 16], 1, m![1 # 8, Outputs % 16]>(shard))
            .fetch::<m![Outputs % 16 / 16], m![Outputs % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Outputs % 16 / 8], m![Outputs % 8]>()
            .to_vrf();
        d.main
            .begin(sums.view())
            .fetch::<m![Query % 4, Partner % 8, Outputs % 16 / 8], m![Outputs % 8]>()
            .collect::<m![Query % 4, Partner % 8, Outputs % 16 / 8], m![Outputs % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Query % 4, Partner % 8, Outputs % 16 / 4], m![Outputs % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, &shard_bias)
            .vector_widen_concat::<m![Query % 4, Partner % 8, Outputs % 16 / 8], m![Outputs % 8]>()
            .vector_final()
            .cast::<bf16, m![Outputs % 8 # 16]>()
            .commit_trim::<m![Outputs % 8]>()
            .commit_view(
                output
                    .view_mut()
                    .tile::<m![Outputs / 16], 1, m![Query % 4, Partner % 8, 1 #{!} 8, Outputs % 16]>(shard),
            );
    }
    output
}

/// The FP32 sums of every pair over all MSA rows, accumulated into the resident [`PairSums`] the kernel is lent, the
/// right operand `[Query, Left, Msa]` read as `[Partner, Right, Msa]`.
pub struct ResidentProducts(());

impl ResidentProducts {
    pub fn new() -> Self {
        Self(())
    }
}

impl<'x, Cluster, Slice, Query, Partner, Left, Right, Msa>
    Module<(
        &'x HbmTensor<bf16, Chip, m![Query, Left, Msa]>,
        &'x HbmTensor<bf16, Chip, m![Query, Left, Msa]>,
        &'x mut PairSums<Cluster, Slice, Query, Partner, Left, Right>,
    )> for ResidentProducts
where
    Cluster: M,
    Slice: M,
    Query: AxisName,
    Partner: AxisName,
    Left: AxisName,
    Right: AxisName,
    Msa: AxisName,
{
    type Output = ();

    fn forward(
        &self,
        d: &mut Device,
        (left, right, sums): (
            &'x HbmTensor<bf16, Chip, m![Query, Left, Msa]>,
            &'x HbmTensor<bf16, Chip, m![Query, Left, Msa]>,
            &'x mut PairSums<Cluster, Slice, Query, Partner, Left, Right>,
        ),
    ) {
        sums.view_mut().memset(0f32, &mut d.sub);
        #[unroll]
        for block in 0..Msa::SIZE / 512 {
            let rows: LeftRows<Cluster, Slice, Query, Left, Msa> = left
                .view()
                .tile::<m![Left / 32], 1, m![Query, 1 # 2, Left % 32, Msa]>(0)
                .tile::<m![Msa / 512], 1, m![Query, 1 # 2, Left % 32, 1 # ({ m![Msa / 512] }), Msa % 512]>(block)
                .to_dm(&mut d.tdma);
            #[unroll]
            for pair in 0..4 {
                let first = pair * 2;
                let second = first + 1;
                let first_right = partner_registers::<Cluster, Slice, Partner, Right, _, _, _>(d, right, first, block);
                let second_right = partner_registers::<Cluster, Slice, Partner, Right, _, _, _>(d, right, second, block);
                let part = block_products(d, &rows, &first_right);
                accumulate(d, sums, &part, first);
                let part = block_products(d, &rows, &second_right);
                accumulate(d, sums, &part, second);
            }
        }
    }
}

/// Partner `partner` of the right operand for MSA block `block`, broadcast into the tensor registers by the switch.
fn partner_registers<Cluster, Slice, Partner, Right, Query, Left, Msa>(
    d: &mut Device,
    right: &HbmTensor<bf16, Chip, m![Query, Left, Msa]>,
    partner: usize,
    block: usize,
) -> RightRegisters<Cluster, Slice, Right, Msa>
where
    Cluster: M,
    Slice: M,
    Partner: AxisName,
    Right: AxisName,
    Query: AxisName,
    Left: AxisName,
    Msa: AxisName,
{
    // SAFETY: the right operand is the same `[token, channel, row]` tensor under partner names.
    let view = unsafe { right.view().reshape::<Chip, m![Partner, Right, Msa]>() }
        .tile::<m![Partner % 8], 1, m![Partner / 8, 1 # 8, Right, Msa]>(partner)
        .tile::<m![Right / 32], 1, m![Partner / 8, 1 # 8, 1 # 2, Right % 32, Msa]>(0)
        .tile::<m![Msa / 512], 1, m![Partner / 8, 1 # 8, 1 # 2, Right % 32, 1 # ({ m![Msa / 512] }), Msa % 512]>(block);
    let copy: DmTensor<bf16, Chip, Cluster, m![Partner / 8 % 8, Right % 8, Right / 8 % 4, Msa % 512 / 512], m![Msa % 512]> =
        view.to_dm(&mut d.tdma);
    switch_registers::<
        Broadcast1<32, 1>,
        m![1],
        m![Msa % 512],
        Slice,
        m![Right % 8, Right / 8 % 4, Msa % 512 / 512],
        m![Right % 8, Right / 8 % 4, Msa % 512 / 16],
        m![Msa % 16],
        _,
        _,
        _,
        _,
        _,
    >(d, copy.view())
}

fn accumulate<Cluster: M, Slice: M, Query: AxisName, Partner: AxisName, Left: AxisName, Right: AxisName>(
    d: &mut Device,
    sums: &mut PairSums<Cluster, Slice, Query, Partner, Left, Right>,
    part: &Part<Cluster, Slice, Query, Left, Right>,
    partner: usize,
) {
    let old = sums
        .view()
        .tile::<m![Partner % 8], 1, m![Query % 4, 1 # 8, Left % 32, Right % 32]>(partner);
    let old = resident_copy::<_, _, Query, Left, Right, _>(d, old);
    add_part(
        d,
        &old,
        part,
        sums.view_mut()
            .tile::<m![Partner % 8], 1, m![Query % 4, 1 #{!} 8, Left % 32, Right % 32]>(partner),
    );
}

/// The pair counts `n[i, j]` `[Query, Partner, 1 # 8]`: the contraction of channel 32 (the first mask copy) over all
/// MSA rows, 512 at a time.
pub struct PairCounts<Cluster, Slice, Partner, Right>(PhantomData<(Cluster, Slice, Partner, Right)>);

impl<Cluster, Slice, Partner, Right> PairCounts<Cluster, Slice, Partner, Right> {
    pub fn new() -> Self {
        Self(PhantomData)
    }
}

impl<'x, Cluster, Slice, Query, Partner, Left, Right, Msa>
    Module<(
        &'x HbmTensor<bf16, Chip, m![Query, Left, Msa]>,
        &'x HbmTensor<bf16, Chip, m![Query, Left, Msa]>,
    )> for PairCounts<Cluster, Slice, Partner, Right>
where
    Cluster: M,
    Slice: M,
    Query: AxisName,
    Partner: AxisName,
    Left: AxisName,
    Right: AxisName,
    Msa: AxisName,
{
    type Output = HbmTensor<f32, Chip, m![Query, Partner, 1 # 8]>;

    fn forward(
        &self,
        d: &mut Device,
        (left, right): (
            &'x HbmTensor<bf16, Chip, m![Query, Left, Msa]>,
            &'x HbmTensor<bf16, Chip, m![Query, Left, Msa]>,
        ),
    ) -> Self::Output {
        let mut sum = block_counts::<Cluster, Slice, Partner, Right, _, _, _>(d, left, right, 0);
        for step in 0..Msa::SIZE / 512 - 1 {
            let part = block_counts::<Cluster, Slice, Partner, Right, _, _, _>(d, left, right, step + 1);
            let next: DmTensor<f32, Chip, Cluster, Slice, m![Partner % 32]> = d
                .main
                .begin_interleaved::<Operands, _, _, _, _, _>(sum.view(), part.view())
                .fetch::<m![Partner % 32 / 8, Operands], m![Partner % 8]>()
                .collect::<m![Partner % 32 / 8, Operands], m![Partner % 8]>()
                .vector_init()
                .vector_intra_slice_unzip::<Operands, m![Partner % 32 / 8]>()
                .vector_narrow_split::<m![Partner % 32 / 4], m![Partner % 4]>()
                .vector_fp_zip(FpBinaryOp::AddF)
                .vector_widen_concat::<m![Partner % 32 / 8], m![Partner % 8]>()
                .vector_final()
                .commit_trim::<m![Partner % 8]>()
                .commit();
            next.view().to_dm_view(&mut d.tdma, sum.view_mut());
        }
        let counts: VrfTensor<f32, Chip, Cluster, Slice, m![Partner % 32]> = d
            .sub
            .begin(sum.view())
            .fetch::<m![Partner % 32 / 8], m![Partner % 8]>()
            .collect::<m![Partner % 32 / 8], m![Partner % 8]>()
            .to_vrf();
        let mut zero: DmTensor<f32, Chip, Cluster, Slice, m![Partner % 32, 1 # 8]> = DmTensor::new();
        zero.view_mut().memset(0f32, &mut d.sub);
        let padded: DmTensor<f32, Chip, Cluster, Slice, m![Partner % 32, 1 # 8]> = d
            .main
            .begin(zero.view())
            .fetch::<m![Partner % 32], m![1 # 8]>()
            .collect::<m![Partner % 32], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Partner % 32, 1 # 2], m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, &counts)
            .vector_widen_concat::<m![Partner % 32], m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        padded.to_hbm(&mut d.tdma)
    }
}

fn block_counts<Cluster, Slice, Partner, Right, Query, Left, Msa>(
    d: &mut Device,
    left: &HbmTensor<bf16, Chip, m![Query, Left, Msa]>,
    right: &HbmTensor<bf16, Chip, m![Query, Left, Msa]>,
    block: usize,
) -> DmTensor<f32, Chip, Cluster, Slice, m![Partner % 32]>
where
    Cluster: M,
    Slice: M,
    Partner: AxisName,
    Right: AxisName,
    Query: AxisName,
    Left: AxisName,
    Msa: AxisName,
{
    let mask = left
        .view()
        .tile::<m![Left], 1, m![Query, 1 # 64, Msa]>(32)
        .tile::<m![Msa / 512], 1, m![Query, 1 # 64, 1 # ({ m![Msa / 512] }), Msa % 512]>(block);
    let mask: DmTensor<bf16, Chip, Cluster, Slice, m![Msa % 512]> = mask.to_dm(&mut d.tdma);
    // SAFETY: the right operand is the same `[token, channel, row]` tensor under partner names.
    let partners = unsafe { right.view().reshape::<Chip, m![Partner, Right, Msa]>() }
        .tile::<m![Right], 1, m![Partner, 1 # 64, Msa]>(32)
        .tile::<m![Msa / 512], 1, m![Partner, 1 # 64, 1 # ({ m![Msa / 512] }), Msa % 512]>(block);
    let partners: DmTensor<
        bf16,
        Chip,
        Cluster,
        m![Partner % 8, Partner / 8 % 4, Msa % 512 / 128, Partner / 32 % 2],
        m![Msa % 128],
    > = partners.to_dm(&mut d.tdma);
    let partners: TrfTensor<bf16, Chip, Cluster, Slice, m![Partner % 8], m![Partner / 8 % 4, Msa % 512]> =
        switch_registers::<
            Broadcast1<128, 2>,
            m![1],
            m![Msa % 128],
            Slice,
            m![Partner % 8, Partner / 8 % 4, Msa % 512 / 128],
            m![Partner % 8, Partner / 8 % 4, Msa % 512 / 16],
            m![Msa % 16],
            _,
            _,
            _,
            _,
            _,
        >(d, partners.view());
    d.main
        .begin(mask.view())
        .fetch::<m![Msa % 512 / 16], m![Msa % 16]>()
        .collect::<m![Msa % 512 / 16], m![Msa % 16]>()
        .contract_outer::<m![Msa % 512 / 32, Partner / 8 % 4], m![Msa % 32], _, _, _>(&partners)
        .contract_packet::<m![1]>()
        .contract_time::<m![Partner / 8 % 4]>()
        .contract_lane::<m![Partner / 8 % 4], m![Partner % 8]>(LaneMode::Interleaved)
        .commit_trim::<m![Partner % 8]>()
        .commit()
}

/// The mean of every pair from the resident sums and counts: `bf16(o · Wᵀ + b)` `[Query, Partner, Outputs]`.
pub struct ProjectedMean<Outputs, Products>(PhantomData<(Outputs, Products)>);

impl<Outputs, Products> ProjectedMean<Outputs, Products> {
    pub fn new() -> Self {
        Self(PhantomData)
    }
}

impl<'x, Cluster, Slice, Query, Partner, Left, Right, Outputs, Products, Weights>
    Module<(
        &'x PairSums<Cluster, Slice, Query, Partner, Left, Right>,
        &'x HbmTensor<f32, Chip, m![Query, Partner, 1 # 8]>,
        Weights,
    )> for ProjectedMean<Outputs, Products>
where
    Cluster: M,
    Slice: M,
    Query: AxisName,
    Partner: AxisName,
    Left: AxisName,
    Right: AxisName,
    Outputs: AxisName,
    Products: AxisName,
    Weights: MeanProjection<Outputs, Products>,
{
    type Output = HbmTensor<bf16, Chip, m![Query, Partner, Outputs]>;

    fn forward(
        &self,
        d: &mut Device,
        (sums, counts, weights): (
            &'x PairSums<Cluster, Slice, Query, Partner, Left, Right>,
            &'x HbmTensor<f32, Chip, m![Query, Partner, 1 # 8]>,
            Weights,
        ),
    ) -> Self::Output {
        let counts: DmTensor<f32, Chip, Cluster, Slice, m![Query % 4, Partner % 8, 1 # 8]> =
            counts.to_dm(&mut d.tdma);
        let counts = count_registers(d, &counts);
        projected_mean::<_, _, _, _, Left, Right, Products, Outputs, _, _>(d, sums.view(), &counts, &weights)
            .to_hbm(&mut d.tdma)
    }
}

/// The whole outer-product mean in one kernel, in blocks of 128 queries and 128 partners; the slices hold
/// `[Partner / 8 % 8, Query / 4 % 32]`.
pub struct FusedOuterProductMean<Cluster, Slice>(PhantomData<(Cluster, Slice)>);

impl<Cluster, Slice> FusedOuterProductMean<Cluster, Slice> {
    pub fn new() -> Self {
        Self(PhantomData)
    }
}

type BlockProducts<Cluster, Slice, Query, Partner, Left, Right> =
    DmTensor<f32, Chip, Cluster, Slice, m![Partner / 128, Query % 4, Partner % 8, Left % 32, Right % 32]>;

impl<'x, Cluster, Slice, Query, Partner, Left, Right, Msa, Outputs, Products>
    Module<(
        &'x HbmTensor<bf16, Chip, m![Query, Left, Msa]>,
        &'x HbmTensor<bf16, Chip, m![Partner, Right, Msa]>,
        &'x HbmTensor<bf16, Chip, m![Outputs, Products]>,
        &'x HbmTensor<bf16, Chip, m![Outputs]>,
    )> for FusedOuterProductMean<Cluster, Slice>
where
    Cluster: M,
    Slice: M,
    Query: AxisName,
    Partner: AxisName,
    Left: AxisName,
    Right: AxisName,
    Msa: AxisName,
    Outputs: AxisName,
    Products: AxisName,
{
    type Output = HbmTensor<bf16, Chip, m![Query, Partner, Outputs]>;

    fn forward(
        &self,
        d: &mut Device,
        (left, right, weight, bias): (
            &'x HbmTensor<bf16, Chip, m![Query, Left, Msa]>,
            &'x HbmTensor<bf16, Chip, m![Partner, Right, Msa]>,
            &'x HbmTensor<bf16, Chip, m![Outputs, Products]>,
            &'x HbmTensor<bf16, Chip, m![Outputs]>,
        ),
    ) -> Self::Output {
        let weights = ProjectionWeights { weight, bias };
        let mut output = HbmTensor::new();
        let mut sums: BlockProducts<Cluster, Slice, Query, Partner, Left, Right> = DmTensor::new();
        for queries in 0..Query::SIZE / 128 {
            block_sums(d, left, right, &mut sums, queries);
            for partners in 0..Partner::SIZE / 128 {
                let counts = block_pair_counts::<Cluster, Slice, _, _, _, _, _>(d, left, right, queries, partners);
                let counts = padded_counts(d, &counts);
                let counts = count_registers(d, &counts);
                let pairs = sums
                    .view()
                    .tile::<m![Partner / 128], 1, m![1 # 2, Query % 4, Partner % 8, Left % 32, Right % 32]>(partners);
                let projected =
                    projected_mean::<_, _, Query, Partner, Left, Right, Products, Outputs, _, _>(d, pairs, &counts, &weights);
                projected.view().to_hbm_view(
                    &mut d.tdma,
                    output
                        .view_mut()
                        .tile::<m![Query / 128], 1, m![1 #{!} ({ m![Query / 128] }), Query % 128, Partner, Outputs]>(queries)
                        .tile::<m![Partner / 128], 1, m![
                            1 #{!} ({ m![Query / 128] }),
                            Query % 128,
                            1 #{!} ({ m![Partner / 128] }),
                            Partner % 128,
                            Outputs
                        ]>(partners),
                );
            }
        }
        output
    }
}

fn block_sums<Cluster, Slice, Query, Partner, Left, Right, Msa>(
    d: &mut Device,
    left: &HbmTensor<bf16, Chip, m![Query, Left, Msa]>,
    right: &HbmTensor<bf16, Chip, m![Partner, Right, Msa]>,
    sums: &mut BlockProducts<Cluster, Slice, Query, Partner, Left, Right>,
    queries: usize,
) where
    Cluster: M,
    Slice: M,
    Query: AxisName,
    Partner: AxisName,
    Left: AxisName,
    Right: AxisName,
    Msa: AxisName,
{
    sums.view_mut().memset(0f32, &mut d.sub);
    for block in 0..Msa::SIZE / 512 {
        let rows: LeftRows<Cluster, Slice, Query, Left, Msa> = left
            .view()
            .tile::<m![Query / 128], 1, m![1 # ({ m![Query / 128] }), Query % 128, Left, Msa]>(queries)
            .tile::<m![Left / 32], 1, m![1 # ({ m![Query / 128] }), Query % 128, 1 # 2, Left % 32, Msa]>(0)
            .tile::<m![Msa / 512], 1, m![
                1 # ({ m![Query / 128] }),
                Query % 128,
                1 # 2,
                Left % 32,
                1 # ({ m![Msa / 512] }),
                Msa % 512
            ]>(block)
            .to_dm(&mut d.tdma);
        for partners in 0..Partner::SIZE / 128 {
            let copy: DmTensor<
                bf16,
                Chip,
                Cluster,
                m![Partner / 8 % 8, Right % 8, Right / 8 % 4, Msa % 512 / 512],
                m![Partner % 8, Msa % 512],
            > = right
                .view()
                .tile::<m![Partner / 128], 1, m![1 # ({ m![Partner / 128] }), Partner % 128, Right, Msa]>(partners)
                .tile::<m![Right / 32], 1, m![1 # ({ m![Partner / 128] }), Partner % 128, 1 # 2, Right % 32, Msa]>(0)
                .tile::<m![Msa / 512], 1, m![
                    1 # ({ m![Partner / 128] }),
                    Partner % 128,
                    1 # 2,
                    Right % 32,
                    1 # ({ m![Msa / 512] }),
                    Msa % 512
                ]>(block)
                .to_dm(&mut d.tdma);
            #[unroll]
            for pair in 0..4 {
                let first = pair * 2;
                let second = first + 1;
                let first_right = cached_partner::<_, Slice, Partner, Right, Msa>(d, &copy, first);
                let second_right = cached_partner::<_, Slice, Partner, Right, Msa>(d, &copy, second);
                let part = block_products(d, &rows, &first_right);
                accumulate_block(d, sums, &part, first, partners);
                let part = block_products(d, &rows, &second_right);
                accumulate_block(d, sums, &part, second, partners);
            }
        }
    }
}

/// Partner `partner` of a block of right rows already in DM, broadcast into the tensor registers by the switch.
fn cached_partner<Cluster: M, Slice: M, Partner: AxisName, Right: AxisName, Msa: AxisName>(
    d: &mut Device,
    copy: &DmTensor<
        bf16,
        Chip,
        Cluster,
        m![Partner / 8 % 8, Right % 8, Right / 8 % 4, Msa % 512 / 512],
        m![Partner % 8, Msa % 512],
    >,
    partner: usize,
) -> RightRegisters<Cluster, Slice, Right, Msa> {
    let part = copy.view().tile::<m![Partner % 8], 1, m![1 # 8, Msa % 512]>(partner);
    switch_registers::<
        Broadcast1<32, 1>,
        m![1],
        m![Msa % 512],
        Slice,
        m![Right % 8, Right / 8 % 4, Msa % 512 / 512],
        m![Right % 8, Right / 8 % 4, Msa % 512 / 16],
        m![Msa % 16],
        _,
        _,
        _,
        _,
        _,
    >(d, part)
}

fn accumulate_block<Cluster: M, Slice: M, Query: AxisName, Partner: AxisName, Left: AxisName, Right: AxisName>(
    d: &mut Device,
    sums: &mut BlockProducts<Cluster, Slice, Query, Partner, Left, Right>,
    part: &Part<Cluster, Slice, Query, Left, Right>,
    partner: usize,
    partners: usize,
) {
    let old = sums
        .view()
        .tile::<m![Partner / 128], 1, m![1 # 2, Query % 4, Partner % 8, Left % 32, Right % 32]>(partners)
        .tile::<m![Partner % 8], 1, m![1 # 2, Query % 4, 1 # 8, Left % 32, Right % 32]>(partner);
    let old = resident_copy::<_, _, Query, Left, Right, _>(d, old);
    add_part(
        d,
        &old,
        part,
        sums.view_mut()
            .tile::<m![Partner / 128], 1, m![1 #{!} 2, Query % 4, Partner % 8, Left % 32, Right % 32]>(partners)
            .tile::<m![Partner % 8], 1, m![1 #{!} 2, Query % 4, 1 #{!} 8, Left % 32, Right % 32]>(partner),
    );
}

/// The counts `[Query % 4, Partner % 8]` of a slice's pairs in one query block and one partner block.
fn block_pair_counts<Cluster, Slice, Query, Partner, Left, Right, Msa>(
    d: &mut Device,
    left: &HbmTensor<bf16, Chip, m![Query, Left, Msa]>,
    right: &HbmTensor<bf16, Chip, m![Partner, Right, Msa]>,
    queries: usize,
    partners: usize,
) -> DmTensor<f32, Chip, Cluster, Slice, m![Query % 4, Partner % 8]>
where
    Cluster: M,
    Slice: M,
    Query: AxisName,
    Partner: AxisName,
    Left: AxisName,
    Right: AxisName,
    Msa: AxisName,
{
    let mut sum = block_pair_count::<Cluster, Slice, _, _, _, _, _>(d, left, right, queries, partners, 0);
    for step in 0..Msa::SIZE / 512 - 1 {
        let part = block_pair_count::<Cluster, Slice, _, _, _, _, _>(d, left, right, queries, partners, step + 1);
        let next: DmTensor<f32, Chip, Cluster, Slice, m![Query % 4, Partner % 8]> = d
            .main
            .begin_interleaved::<Operands, _, _, _, _, _>(sum.view(), part.view())
            .fetch::<m![Query % 4, Operands], m![Partner % 8]>()
            .collect::<m![Query % 4, Operands], m![Partner % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<Operands, m![Query % 4]>()
            .vector_narrow_split::<m![Query % 4, Partner % 8 / 4], m![Partner % 4]>()
            .vector_fp_zip(FpBinaryOp::AddF)
            .vector_widen_concat::<m![Query % 4], m![Partner % 8]>()
            .vector_final()
            .commit_trim::<m![Partner % 8]>()
            .commit();
        next.view().to_dm_view(&mut d.tdma, sum.view_mut());
    }
    sum
}

fn block_pair_count<Cluster, Slice, Query, Partner, Left, Right, Msa>(
    d: &mut Device,
    left: &HbmTensor<bf16, Chip, m![Query, Left, Msa]>,
    right: &HbmTensor<bf16, Chip, m![Partner, Right, Msa]>,
    queries: usize,
    partners: usize,
    block: usize,
) -> DmTensor<f32, Chip, Cluster, Slice, m![Query % 4, Partner % 8]>
where
    Cluster: M,
    Slice: M,
    Query: AxisName,
    Partner: AxisName,
    Left: AxisName,
    Right: AxisName,
    Msa: AxisName,
{
    let mask = left
        .view()
        .tile::<m![Query / 128], 1, m![1 # ({ m![Query / 128] }), Query % 128, Left, Msa]>(queries)
        .tile::<m![Left], 1, m![1 # ({ m![Query / 128] }), Query % 128, 1 # 64, Msa]>(32)
        .tile::<m![Msa / 512], 1, m![1 # ({ m![Query / 128] }), Query % 128, 1 # 64, 1 # ({ m![Msa / 512] }), Msa % 512]>(
            block,
        );
    let mask: DmTensor<bf16, Chip, Cluster, Slice, m![Query % 4, Msa % 512]> = mask.to_dm(&mut d.tdma);
    let partner_mask = right
        .view()
        .tile::<m![Partner / 128], 1, m![1 # ({ m![Partner / 128] }), Partner % 128, Right, Msa]>(partners)
        .tile::<m![Right], 1, m![1 # ({ m![Partner / 128] }), Partner % 128, 1 # 64, Msa]>(32)
        .tile::<m![Msa / 512], 1, m![
            1 # ({ m![Partner / 128] }),
            Partner % 128,
            1 # 64,
            1 # ({ m![Msa / 512] }),
            Msa % 512
        ]>(block);
    let partner_mask: DmTensor<bf16, Chip, Cluster, m![Partner / 8 % 8, Partner % 8, Msa % 512 / 128], m![Msa % 128]> =
        partner_mask.to_dm(&mut d.tdma);
    let partner_mask: TrfTensor<bf16, Chip, Cluster, Slice, m![Partner % 8], m![Msa % 512]> = switch_registers::<
        Broadcast1<32, 1>,
        m![1],
        m![Msa % 128],
        Slice,
        m![Partner % 8, Msa % 512 / 128],
        m![Partner % 8, Msa % 512 / 16],
        m![Msa % 16],
        _,
        _,
        _,
        _,
        _,
    >(d, partner_mask.view());
    d.main
        .begin(mask.view())
        .fetch::<m![Query % 4, Msa % 512 / 16], m![Msa % 16]>()
        .collect::<m![Query % 4, Msa % 512 / 16], m![Msa % 16]>()
        .contract_outer::<m![Query % 4, Msa % 512 / 32], m![Msa % 32], _, _, _>(&partner_mask)
        .contract_packet::<m![1]>()
        .contract_time::<m![Query % 4]>()
        .contract_lane::<m![Query % 4], m![Partner % 8]>(LaneMode::Interleaved)
        .commit_trim::<m![Partner % 8]>()
        .commit()
}
