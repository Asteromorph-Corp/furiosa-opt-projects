//! `bf16(x · weightᵀ)` of the rows in each slice, products of BF16 values summed in FP32 and rounded once.
//! The plan type of a [`Linear`] says where the rest of the contraction lies: nowhere ([`OnePass`]), in chunks of the
//! same slice ([`Chunks`]), or in other slices ([`AcrossSlices`]).
use super::pointwise::AddBf16;
use super::registers;
use crate::nn::{Chip, Module};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// A projection whose weight is staged in DM, contracted as `Plan` says.
pub struct Linear<Weight, Plan> {
    weight: Weight,
    plan: PhantomData<Plan>,
}

impl<Weight, Plan> Linear<Weight, Plan> {
    pub fn new(weight: Weight) -> Self {
        Self {
            weight,
            plan: PhantomData,
        }
    }
}

/// Each slice holds the whole contraction of its outputs.
pub(crate) struct OnePass;

/// Each slice walks the contraction over `Inputs` in `Chunk`-sized pieces; the FP32 sums of the pieces add before
/// rounding.
pub struct Chunks<Chunk>(PhantomData<Chunk>);

/// Each slice computes its outputs in `Chunk`-sized pieces; each piece rounds to BF16 as it commits.
pub struct OutputChunks<Chunk>(PhantomData<Chunk>);

/// Pieces of `InputChunk` inputs and `OutputChunk` outputs; each piece rounds to BF16, and the pieces add in input
/// order with a rounding after each add.
pub struct RoundedPartials<InputChunk, OutputChunk>(PhantomData<(InputChunk, OutputChunk)>);

/// The weights of a gated pair `[Halves, Units, Inputs]` in one fill of the tensor registers: one contraction gives
/// both projections `[Rows, Halves, Units]`, each sum rounding to BF16 at commit.
pub struct Paired<Units>(PhantomData<Units>);

/// The slice computes the block `Block` of the outputs; `Sum` ([`OneSum`] or [`PieceSums`]) says how the contraction
/// sums.
pub struct OutputBlock<Block, Sum>(PhantomData<(Block, Sum)>);

/// The whole contraction sums in FP32 and rounds to BF16 once, at commit.
pub struct OneSum;

/// Each piece of 32 inputs sums in FP32 and rounds to BF16; the pieces then add in input order, each add rounding once.
pub struct PieceSums;

pub struct RoundedAtCommit;

/// Each slice holds one block of the contraction; the FP32 sums of the blocks add across slices before rounding.
pub struct AcrossSlices<Slices>(PhantomData<Slices>);

type WeightRegisters<Cluster, Slice, Outputs, Inputs> =
    TrfTensor<bf16, Chip, Cluster, Slice, m![{ Outputs } % 8], m![{ Outputs } / 8, { Inputs }]>;

fn weight_registers<Cluster: M, Slice: M, Outputs: M, Inputs: M, Element: M>(
    device: &mut Device,
    weight: DmTensorView<'_, bf16, Chip, Cluster, Slice, Element>,
) -> WeightRegisters<Cluster, Slice, Outputs, Inputs> {
    device
        .sub
        .begin(weight)
        .fetch::<m![{ Outputs } % 8, { Outputs } / 8], m![{ Inputs }]>()
        .collect::<m![{ Outputs } % 8, { Outputs } / 8, { Inputs } / 16], m![{ Inputs } % 16]>()
        .to_trf()
}

macro_rules! contract_pass {
    (@tail $stream:expr; $lane:ty; => cast_bf16($cast:ty)) => {
        $stream
            .cast::<bf16, $cast>()
            .commit_trim::<$lane>()
            .commit()
    };
    (@tail $stream:expr; $lane:ty; => cast_bf16_into($cast:ty, $dst:expr)) => {
        $stream
            .cast::<bf16, $cast>()
            .commit_trim::<$lane>()
            .commit_view($dst)
    };
    (@tail $stream:expr; $lane:ty; => commit_bf16) => {
        $stream
            .commit_trim::<$lane>()
            .commit_cast::<bf16>()
            .commit()
    };
    (@tail $stream:expr; $lane:ty; => commit_bf16_into($dst:expr)) => {
        $stream
            .commit_trim::<$lane>()
            .commit_cast::<bf16>()
            .commit_view($dst)
    };
    (@tail $stream:expr; $lane:ty; => fp32) => {
        $stream
            .commit_trim::<$lane>()
            .commit()
    };
    (@tail $stream:expr; $lane:ty; => fp32_into($dst:expr)) => {
        $stream
            .commit_trim::<$lane>()
            .commit_view($dst)
    };
    (@tail $stream:expr; $lane:ty; => then $( .$op:ident $(::< $($ot:ty),+ >)? ( $($oa:expr),* $(,)? ) )+) => {
        $stream
            $( .$op $(::< $($ot),+ >)? ( $($oa),* ) )+
    };

    (
        $device:expr, $src:expr, $weight:expr;
        fetch($ft:ty, $fp:ty), collect($ct:ty, $cp:ty);
        outer($ot:ty, $op:ty), time($tt:ty), lane($lane:ty);
        => $($tail:tt)+
    ) => {
        contract_pass!(@tail
            $device
                .main
                .begin($src)
                .fetch::<$ft, $fp>()
                .collect::<$ct, $cp>()
                .contract_outer::<$ot, $op, _, _, _>($weight)
                .contract_packet::<m![1]>()
                .contract_time::<$tt>()
                .contract_lane::<$tt, $lane>(LaneMode::Interleaved);
            $lane;
            => $($tail)+
        )
    };
    (
        $device:expr, $src:expr, $weight:expr;
        stream($st:ty, $sp:ty);
        outer($ot:ty, $op:ty), time($tt:ty), lane($lane:ty);
        => $($tail:tt)+
    ) => {
        contract_pass!(
            $device, $src, $weight;
            fetch($st, $sp), collect($st, $sp);
            outer($ot, $op), time($tt), lane($lane);
            => $($tail)+
        )
    };
}

impl<'x, Cluster: M, Slice: M, Rows: M, Outputs: M, Inputs: M>
    Module<&'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, { Inputs }]>>
    for Linear<DmTensor<bf16, Chip, Cluster, Slice, m![{ Outputs }, { Inputs }]>, OnePass>
{
    type Output = DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, { Outputs }]>;

    fn forward(
        &self,
        device: &mut Device,
        rows: &'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, { Inputs }]>,
    ) -> Self::Output {
        let weight = weight_registers::<_, _, Outputs, Inputs, _>(device, self.weight.view());
        contract_pass!(
            device, rows.view(), &weight;
            fetch(m![{ Rows }], m![{ Inputs }]),
            collect(m![{ Rows }, { Inputs } / 16], m![{ Inputs } % 16]);
            outer(m![{ Rows }, { Inputs } / 32, { Outputs } / 8], m![{ Inputs } % 32]),
            time(m![{ Rows }, { Outputs } / 8]),
            lane(m![{ Outputs } % 8]);
            => cast_bf16(m![{ Outputs } % 8 # 16])
        )
    }
}

type ChunkIndex<Inputs, Chunk> = m![Inputs / ({ Chunk })];

type ChunkUnits<Inputs, Chunk> = m![Inputs % ({ Chunk })];

type ReadChunk<Lead, Inputs, Chunk> =
    m![{ Lead }, 1 # ({ ChunkIndex<Inputs, Chunk> }), { ChunkUnits<Inputs, Chunk> }];

type ChunkSums<Cluster, Slice, Rows, Inputs, Chunk, Outputs> =
    DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Inputs / ({ Chunk }), { Outputs }]>;

impl<'x, Cluster: M, Slice: M, Rows: M, Outputs: M, Inputs: AxisName, Chunk: Count>
    Module<&'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Inputs]>>
    for Linear<DmTensor<bf16, Chip, Cluster, Slice, m![{ Outputs }, Inputs]>, Chunks<Chunk>>
{
    type Output = DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, { Outputs }]>;

    fn forward(
        &self,
        device: &mut Device,
        rows: &'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Inputs]>,
    ) -> Self::Output {
        let mut sums: ChunkSums<Cluster, Slice, Rows, Inputs, Chunk, Outputs> = DmTensor::new();
        #[unroll]
        for chunk in 0..Inputs::SIZE / Chunk::SIZE {
            let weight = self
                .weight
                .view()
                .tile::<ChunkIndex<Inputs, Chunk>, 1, ReadChunk<Outputs, Inputs, Chunk>>(chunk);
            let rows = rows
                .view()
                .tile::<ChunkIndex<Inputs, Chunk>, 1, ReadChunk<Rows, Inputs, Chunk>>(chunk);
            let sum = sums
                .view_mut()
                .tile::<ChunkIndex<Inputs, Chunk>, 1, m![{ Rows }, 1 #{!} ({ ChunkIndex<Inputs, Chunk> }), { Outputs }]>(
                    chunk,
                );
            let weight =
                weight_registers::<_, _, Outputs, ChunkUnits<Inputs, Chunk>, _>(device, weight);
            contract_pass!(
                device, rows, &weight;
                fetch(m![{ Rows }], ChunkUnits<Inputs, Chunk>),
                collect(m![{ Rows }, Inputs % ({ Chunk }) / 16], m![Inputs % 16]);
                outer(m![{ Rows }, Inputs % ({ Chunk }) / 32, { Outputs } / 8], m![Inputs % 32]),
                time(m![{ Rows }, { Outputs } / 8]),
                lane(m![{ Outputs } % 8]);
                => fp32_into(sum)
            );
        }
        sum_chunks(device, &sums)
    }
}

/// `bf16(sum)` of the FP32 chunk sums of each output, added in FP32 and rounded once.
fn sum_chunks<Cluster: M, Slice: M, Rows: M, Inputs: AxisName, Chunk: Count, Outputs: M>(
    device: &mut Device,
    sums: &ChunkSums<Cluster, Slice, Rows, Inputs, Chunk, Outputs>,
) -> DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, { Outputs }]> {
    device
        .main
        .begin(sums.view())
        .fetch::<m![{ Rows }, Inputs / ({ Chunk }), { Outputs } / 8], m![{ Outputs } % 8]>()
        .collect::<m![{ Rows }, Inputs / ({ Chunk }), { Outputs } / 8], m![{ Outputs } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Rows }, Inputs / ({ Chunk }), { Outputs } / 4], m![{ Outputs } % 4]>()
        .vector_intra_slice_reduce::<Inputs, m![{ Rows }, { Outputs } / 4], m![{ Outputs } % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![{ Rows }, { Outputs } / 8], m![{ Outputs } % 8]>()
        .vector_final()
        .cast::<bf16, m![{ Outputs } % 8 # 16]>()
        .commit_trim::<m![{ Outputs } % 8]>()
        .commit()
}

impl<'x, Cluster: M, Slice: M, Rows: M, Outputs: M, Inputs: M, Slices: M>
    Module<&'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, { Inputs }]>>
    for Linear<
        DmTensor<bf16, Chip, Cluster, Slice, m![{ Outputs }, { Inputs }]>,
        AcrossSlices<Slices>,
    >
{
    type Output = DmTensor<bf16, Chip, Cluster, Slices, m![{ Rows }, { Outputs }]>;

    fn forward(
        &self,
        device: &mut Device,
        rows: &'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, { Inputs }]>,
    ) -> Self::Output {
        let weight = weight_registers::<_, _, Outputs, Inputs, _>(device, self.weight.view());
        contract_pass!(
            device, rows.view(), &weight;
            fetch(m![{ Rows }], m![{ Inputs }]),
            collect(m![{ Rows }, { Inputs } / 16], m![{ Inputs } % 16]);
            outer(m![{ Rows }, { Inputs } / 32, { Outputs } / 8], m![{ Inputs } % 32]),
            time(m![{ Rows }, { Outputs } / 8]),
            lane(m![{ Outputs } % 8]);
            => then
                .vector_init()
                .vector_inter_slice_reduce::<Slices, m![{ Rows }, { Outputs } / 8]>(InterSliceReduceOpF32::Add)
                .vector_final()
                .cast::<bf16, m![{ Outputs } % 8 # 16]>()
                .commit_trim::<m![{ Outputs } % 8]>()
                .commit()
        )
    }
}

/// The stationary operand `[Rows, Columns]` in each slice's tensor registers: eight rows in the lanes, the rest in
/// time.
pub(crate) fn stationary<Cluster: M, Slice: M, Rows: M, Columns: AxisName, Element: M>(
    device: &mut Device,
    rows: DmTensorView<'_, bf16, Chip, Cluster, Slice, Element>,
) -> TrfTensor<bf16, Chip, Cluster, Slice, m![{ Rows } % 8], m![{ Rows } / 8, Columns]> {
    device
        .sub
        .begin(rows)
        .fetch::<m![{ Rows } % 8, { Rows } / 8, Columns / 16], m![Columns % 16]>()
        .collect::<m![{ Rows } % 8, { Rows } / 8, Columns / 16], m![Columns % 16]>()
        .to_trf()
}

/// `bf16(x · yᵀ)` of the rows of `x` against the stationary rows `y` (see [`stationary`]), summed in FP32.
pub(crate) fn contract_rows<
    Cluster: M,
    Slice: M,
    Rows: M,
    Stationary: M,
    Columns: AxisName,
    Element: M,
>(
    device: &mut Device,
    x: DmTensorView<'_, bf16, Chip, Cluster, Slice, Element>,
    y: &TrfTensor<
        bf16,
        Chip,
        Cluster,
        Slice,
        m![{ Stationary } % 8],
        m![{ Stationary } / 8, Columns],
    >,
) -> DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, { Stationary }]> {
    contract_pass!(
        device, x, y;
        stream(m![{ Rows }, Columns / 16], m![Columns % 16]);
        outer(m![{ Rows }, Columns / 32, { Stationary } / 8], m![Columns % 32]),
        time(m![{ Rows }, { Stationary } / 8]),
        lane(m![{ Stationary } % 8]);
        => cast_bf16(m![{ Stationary } % 8 # 16])
    )
}

/// `bf16(x · Wᵀ + b)` of the rows `[Rows, Inputs]` each slice holds: `W` `[Outputs, Inputs]` in the tensor registers,
/// its outputs split as `Lanes` (eight) and `Groups`, and the FP32 bias `b` `[Outputs]` in the vector registers, added
/// to the FP32 sum before the one rounding.
pub(crate) fn biased_projection<
    Cluster: M,
    Slice: M,
    Rows: M,
    Inputs: AxisName,
    Outputs: M,
    Groups: M,
    Lanes: M,
>(
    device: &mut Device,
    rows: &DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Inputs]>,
    weight: &TrfTensor<bf16, Chip, Cluster, Slice, Lanes, m![{ Groups }, Inputs]>,
    bias: &VrfTensor<f32, Chip, Cluster, Slice, Outputs>,
) -> DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, { Outputs }]> {
    contract_pass!(
        device, rows.view(), weight;
        stream(m![{ Rows }, Inputs / 16], m![Inputs % 16]);
        outer(m![{ Rows }, Inputs / 32, { Groups }], m![Inputs % 32]),
        time(m![{ Rows }, { Groups }]),
        lane(Lanes);
        => then
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, bias)
            .vector_final()
            .cast::<bf16, m![{ Lanes } # 16]>()
            .commit_trim::<Lanes>()
            .commit()
    )
}

/// `bf16(Σ_h x_h · W_hᵀ)` of the rows `[Rows, Heads, Width]`: the products of all heads summed in FP32 and rounded
/// once.
pub(crate) fn head_projection<
    Cluster: M,
    Slice: M,
    Rows: M,
    Heads: AxisName,
    Width: AxisName,
    Outputs: M,
    Groups: M,
    Lanes: M,
>(
    device: &mut Device,
    rows: &DmTensor<bf16, Chip, Cluster, Slice, m![Heads, { Rows }, Width]>,
    weight: &TrfTensor<bf16, Chip, Cluster, Slice, Lanes, m![{ Groups }, Heads, Width]>,
) -> DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, { Outputs }]> {
    contract_pass!(
        device, rows.view(), weight;
        stream(m![{ Rows }, Heads, Width / 16], m![Width % 16]);
        outer(m![{ Rows }, Heads, { Groups }], m![Width]),
        time(m![{ Rows }, { Groups }]),
        lane(Lanes);
        => cast_bf16(m![{ Lanes } # 16])
    )
}

pub(crate) fn contract_rows_into<
    Cluster: M,
    Slice: M,
    Rows: M,
    Stationary: M,
    Columns: AxisName,
    Element: M,
    Output: M,
>(
    device: &mut Device,
    x: DmTensorView<'_, bf16, Chip, Cluster, Slice, Element>,
    y: &TrfTensor<
        bf16,
        Chip,
        Cluster,
        Slice,
        m![{ Stationary } % 8],
        m![{ Stationary } / 8, Columns],
    >,
    output: DmTensorViewMut<'_, bf16, Chip, Cluster, Slice, Output>,
) {
    contract_pass!(
        device, x, y;
        stream(m![{ Rows }, Columns / 16], m![Columns % 16]);
        outer(m![{ Rows }, Columns / 32, { Stationary } / 8], m![Columns % 32]),
        time(m![{ Rows }, { Stationary } / 8]),
        lane(m![{ Stationary } % 8]);
        => cast_bf16_into(m![{ Stationary } % 8 # 16], output)
    );
}

type OutputChunkIndex<Outputs, Chunk> = m![Outputs / ({ Chunk })];

type OutputChunkUnits<Outputs, Chunk> = m![Outputs % ({ Chunk })];

impl<'x, Cluster: M, Slice: M, Rows: M, Outputs: AxisName, Inputs: AxisName, Chunk: Count>
    Module<&'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Inputs]>>
    for Linear<DmTensor<bf16, Chip, Cluster, Slice, m![Outputs, Inputs]>, OutputChunks<Chunk>>
{
    type Output = DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Outputs]>;

    fn forward(
        &self,
        device: &mut Device,
        rows: &'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Inputs]>,
    ) -> Self::Output {
        let mut output: Self::Output = DmTensor::new();
        for chunk in 0..Outputs::SIZE / Chunk::SIZE {
            let weight = self.weight.view().tile::<
                OutputChunkIndex<Outputs, Chunk>,
                1,
                m![1 # ({ OutputChunkIndex<Outputs, Chunk> }), { OutputChunkUnits<Outputs, Chunk> }, Inputs],
            >(chunk);
            let weight: WeightRegisters<Cluster, Slice, OutputChunkUnits<Outputs, Chunk>, m![Inputs]> =
                weight_registers::<_, _, OutputChunkUnits<Outputs, Chunk>, m![Inputs], _>(device, weight);
            let place = output.view_mut().tile::<
                OutputChunkIndex<Outputs, Chunk>,
                1,
                m![{ Rows }, 1 #{!} ({ OutputChunkIndex<Outputs, Chunk> }), { OutputChunkUnits<Outputs, Chunk> }],
            >(chunk);
            contract_pass!(
                device, rows.view(), &weight;
                stream(m![{ Rows }, Inputs / 16], m![Inputs % 16]);
                outer(m![{ Rows }, Inputs / 32, Outputs % ({ Chunk }) / 8], m![Inputs % 32]),
                time(m![{ Rows }, Outputs % ({ Chunk }) / 8]),
                lane(m![Outputs % 8]);
                => commit_bf16_into(place)
            );
        }
        output
    }
}

impl<Cluster: M, Slice: M, Outputs: AxisName, Inputs: AxisName>
    Linear<WeightRegisters<Cluster, Slice, m![Outputs], m![Inputs]>, RoundedAtCommit>
{
    pub fn in_registers(
        device: &mut Device,
        weight: DmTensorView<'_, bf16, Chip, Cluster, Slice, m![Outputs, Inputs]>,
    ) -> Self {
        Self::new(weight_registers::<_, _, m![Outputs], m![Inputs], _>(device, weight))
    }
}

impl<'x, Cluster: M, Slice: M, Rows: M, Outputs: AxisName, Inputs: AxisName>
    Module<&'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Inputs]>>
    for Linear<WeightRegisters<Cluster, Slice, m![Outputs], m![Inputs]>, RoundedAtCommit>
{
    type Output = DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Outputs]>;

    fn forward(
        &self,
        device: &mut Device,
        rows: &'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Inputs]>,
    ) -> Self::Output {
        contract_pass!(
            device, rows.view(), &self.weight;
            stream(m![{ Rows }, Inputs / 16], m![Inputs % 16]);
            outer(m![{ Rows }, Inputs / 32, Outputs / 8], m![Inputs % 32]),
            time(m![{ Rows }, Outputs / 8]),
            lane(m![Outputs % 8]);
            => commit_bf16
        )
    }
}

/// [`OutputChunks`] with a bias added to each piece's FP32 sums before the one rounding to BF16.
pub struct BiasedOutputChunks<Chunk>(PhantomData<Chunk>);

macro_rules! impl_biased_output_chunks {
    (
        [ $( $lt:lifetime ),* ] $bias_ty:ty;
        stage($dev_stage:ident, $bias_stage:ident) => { $($stage:stmt;)* };
        vrf($dev_vrf:ident, $bias_vrf:ident, $chunk:ident) => $vrf_expr:expr
    ) => {
        impl<'x, $( $lt, )* Cluster: M, Slice: M, Rows: M, Outputs: AxisName, Inputs: AxisName, Chunk: Count>
            Module<&'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Inputs]>>
            for Linear<
                (
                    DmTensor<bf16, Chip, Cluster, Slice, m![Outputs, Inputs]>,
                    $bias_ty,
                ),
                BiasedOutputChunks<Chunk>,
            >
        {
            type Output = DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Outputs]>;

            fn forward(
                &self,
                $dev_stage: &mut Device,
                rows: &'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Inputs]>,
            ) -> Self::Output {
                let (weight, $bias_stage) = &self.weight;
                let mut output: Self::Output = DmTensor::new();
                $($stage)*
                let $dev_vrf = $dev_stage;
                let $bias_vrf = &$bias_stage;
                for $chunk in 0..Outputs::SIZE / Chunk::SIZE {
                    let piece = weight.view().tile::<
                        OutputChunkIndex<Outputs, Chunk>,
                        1,
                        m![1 # ({ OutputChunkIndex<Outputs, Chunk> }), { OutputChunkUnits<Outputs, Chunk> }, Inputs],
                    >($chunk);
                    let piece: WeightRegisters<Cluster, Slice, OutputChunkUnits<Outputs, Chunk>, m![Inputs]> =
                        weight_registers::<_, _, OutputChunkUnits<Outputs, Chunk>, m![Inputs], _>($dev_vrf, piece);
                    let sums: DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, { OutputChunkUnits<Outputs, Chunk> }]> =
                        contract_pass!(
                            $dev_vrf, rows.view(), &piece;
                            stream(m![{ Rows }, Inputs / 16], m![Inputs % 16]);
                            outer(m![{ Rows }, Inputs / 32, Outputs % ({ Chunk }) / 8], m![Inputs % 32]),
                            time(m![{ Rows }, Outputs % ({ Chunk }) / 8]),
                            lane(m![Outputs % 8]);
                            => fp32
                        );
                    let bias: VrfTensor<f32, Chip, Cluster, Slice, m![{ OutputChunkUnits<Outputs, Chunk> }]> =
                        $vrf_expr;
                    let place = output.view_mut().tile::<
                        OutputChunkIndex<Outputs, Chunk>,
                        1,
                        m![{ Rows }, 1 #{!} ({ OutputChunkIndex<Outputs, Chunk> }), { OutputChunkUnits<Outputs, Chunk> }],
                    >($chunk);
                    $dev_vrf
                        .main
                        .begin(sums.view())
                        .fetch::<m![{ Rows }, Outputs % ({ Chunk }) / 8], m![Outputs % 8]>()
                        .collect::<m![{ Rows }, Outputs % ({ Chunk }) / 8], m![Outputs % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<m![{ Rows }, Outputs % ({ Chunk }) / 4], m![Outputs % 4]>()
                        .vector_fp_binary(FpBinaryOp::AddF, &bias)
                        .vector_widen_concat::<m![{ Rows }, Outputs % ({ Chunk }) / 8], m![Outputs % 8]>()
                        .vector_final()
                        .cast::<bf16, m![Outputs % 8 # 16]>()
                        .commit_trim::<m![Outputs % 8]>()
                        .commit_view(place);
                }
                output
            }
        }
    };
}

/// The FP32 bias in HBM; each call copies it into DM.
impl_biased_output_chunks!(
    ['b] &'b HbmTensor<f32, Chip, m![Outputs]>;
    stage(device, bias) => {
        let bias: DmTensor<f32, Chip, Cluster, Slice, m![Outputs]> = bias.to_dm(&mut device.tdma);
    };
    vrf(device, bias, chunk) => registers::<
        m![Outputs % ({ Chunk }) / 8],
        m![Outputs % 8],
        _,
        _,
        _,
        m![{ OutputChunkUnits<Outputs, Chunk> }],
    >(
        device,
        bias.view().tile::<
            OutputChunkIndex<Outputs, Chunk>,
            1,
            m![1 # ({ OutputChunkIndex<Outputs, Chunk> }), { OutputChunkUnits<Outputs, Chunk> }],
        >(chunk),
    )
);

/// The BF16 bias already in DM, widened to FP32 for each piece.
impl_biased_output_chunks!(
    [] DmTensor<bf16, Chip, Cluster, Slice, m![Outputs]>;
    stage(device, bias) => {};
    vrf(device, bias, chunk) => device
        .sub
        .begin(bias.view().tile::<
            OutputChunkIndex<Outputs, Chunk>,
            1,
            m![1 # ({ OutputChunkIndex<Outputs, Chunk> }), { OutputChunkUnits<Outputs, Chunk> }],
        >(chunk))
        .fetch::<m![Outputs % ({ Chunk }) / 16], m![Outputs % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Outputs % ({ Chunk }) / 8], m![Outputs % 8]>()
        .to_vrf()
);

/// `y = bf16(f32(y) + f32(bf16(x_k · W_kᵀ)))` over the input pieces `k` in order: each piece sums in FP32 and rounds to
/// BF16, then each add rounds.
impl<'x, Cluster, Slice, Rows, Outputs, Inputs, InputChunk, OutputChunk>
    Module<&'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Inputs]>>
    for Linear<DmTensor<bf16, Chip, Cluster, Slice, m![Outputs, Inputs]>, RoundedPartials<InputChunk, OutputChunk>>
where
    Cluster: M,
    Slice: M,
    Rows: M,
    Outputs: AxisName,
    Inputs: AxisName,
    InputChunk: Count,
    OutputChunk: Count,
{
    type Output = DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Outputs]>;

    fn forward(
        &self,
        device: &mut Device,
        rows: &'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Inputs]>,
    ) -> Self::Output {
        let mut sum: Self::Output = DmTensor::new();
        for output in 0..Outputs::SIZE / OutputChunk::SIZE {
            rounded_partial::<_, _, Rows, _, _, InputChunk, OutputChunk>(device, rows, &self.weight, output, 0, &mut sum);
        }
        let mut partial: Self::Output = DmTensor::new();
        for step in 0..Inputs::SIZE / InputChunk::SIZE - 1 {
            let input = step + 1;
            for output in 0..Outputs::SIZE / OutputChunk::SIZE {
                rounded_partial::<_, _, Rows, _, _, InputChunk, OutputChunk>(
                    device,
                    rows,
                    &self.weight,
                    output,
                    input,
                    &mut partial,
                );
            }
            let add = AddBf16;
            let next = add.forward(device, (&sum, &partial));
            next.view().to_dm_view(&mut device.tdma, sum.view_mut());
        }
        sum
    }
}

/// `bf16(x_k · W_{o,k}ᵀ)` of input piece `k` and output piece `o`, committed into piece `o` of `sums`.
fn rounded_partial<Cluster, Slice, Rows, Outputs, Inputs, InputChunk, OutputChunk>(
    device: &mut Device,
    rows: &DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Inputs]>,
    weight: &DmTensor<bf16, Chip, Cluster, Slice, m![Outputs, Inputs]>,
    output: usize,
    input: usize,
    sums: &mut DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Outputs]>,
) where
    Cluster: M,
    Slice: M,
    Rows: M,
    Outputs: AxisName,
    Inputs: AxisName,
    InputChunk: Count,
    OutputChunk: Count,
{
    let rows = rows
        .view()
        .tile::<ChunkIndex<Inputs, InputChunk>, 1, ReadChunk<Rows, Inputs, InputChunk>>(input);
    let weight = weight
        .view()
        .tile::<
            OutputChunkIndex<Outputs, OutputChunk>,
            1,
            m![1 # ({ OutputChunkIndex<Outputs, OutputChunk> }), { OutputChunkUnits<Outputs, OutputChunk> }, Inputs],
        >(output)
        .tile::<
            ChunkIndex<Inputs, InputChunk>,
            1,
            m![
                1 # ({ OutputChunkIndex<Outputs, OutputChunk> }),
                { OutputChunkUnits<Outputs, OutputChunk> },
                1 # ({ ChunkIndex<Inputs, InputChunk> }),
                { ChunkUnits<Inputs, InputChunk> }
            ],
        >(input);
    let weight: WeightRegisters<
        Cluster,
        Slice,
        OutputChunkUnits<Outputs, OutputChunk>,
        ChunkUnits<Inputs, InputChunk>,
    > = weight_registers::<_, _, OutputChunkUnits<Outputs, OutputChunk>, ChunkUnits<Inputs, InputChunk>, _>(
        device, weight,
    );
    let place = sums.view_mut().tile::<
        OutputChunkIndex<Outputs, OutputChunk>,
        1,
        m![{ Rows }, 1 #{!} ({ OutputChunkIndex<Outputs, OutputChunk> }), { OutputChunkUnits<Outputs, OutputChunk> }],
    >(output);
    contract_pass!(
        device, rows, &weight;
        stream(m![{ Rows }, Inputs % ({ InputChunk }) / 16], m![Inputs % 16]);
        outer(m![{ Rows }, Inputs % ({ InputChunk }) / 32, Outputs % ({ OutputChunk }) / 8], m![Inputs % 32]),
        time(m![{ Rows }, Outputs % ({ OutputChunk }) / 8]),
        lane(m![Outputs % 8]);
        => commit_bf16_into(place)
    );
}

type PairedRegisters<Cluster, Slice, Halves, Units, Inputs> =
    TrfTensor<bf16, Chip, Cluster, Slice, m![{ Units } % 8], m![Halves, { Units } / 8, Inputs]>;

impl<Cluster: M, Slice: M, Halves: AxisName, Units: M, Inputs: AxisName>
    Linear<PairedRegisters<Cluster, Slice, Halves, Units, Inputs>, Paired<Units>>
{
    pub fn in_registers(
        device: &mut Device,
        weight: DmTensorView<'_, bf16, Chip, Cluster, Slice, m![Halves, { Units }, Inputs]>,
    ) -> Self {
        Self::new(
            device
                .sub
                .begin(weight)
                .fetch::<m![{ Units } % 8, Halves, { Units } / 8], m![Inputs]>()
                .collect::<m![{ Units } % 8, Halves, { Units } / 8, Inputs / 16], m![Inputs % 16]>()
                .to_trf(),
        )
    }
}

/// `bf16(x · W_pᵀ)` for both weights `p` of the pair, BF16 products summed in FP32 and rounded at commit.
impl<'x, Cluster: M, Slice: M, Rows: M, Halves: AxisName, Units: M, Inputs: AxisName>
    Module<&'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Inputs]>>
    for Linear<PairedRegisters<Cluster, Slice, Halves, Units, Inputs>, Paired<Units>>
{
    type Output = DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Halves, { Units }]>;

    fn forward(
        &self,
        device: &mut Device,
        rows: &'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Inputs]>,
    ) -> Self::Output {
        contract_pass!(
            device, rows.view(), &self.weight;
            stream(m![{ Rows }, Inputs / 16], m![Inputs % 16]);
            outer(m![{ Rows }, Inputs / 32, Halves, { Units } / 8], m![Inputs % 32]),
            time(m![{ Rows }, Halves, { Units } / 8]),
            lane(m![{ Units } % 8]);
            => commit_bf16
        )
    }
}

impl<Cluster: M, Slice: M, Block: M, Inputs: AxisName, Sum>
    Linear<WeightRegisters<Cluster, Slice, Block, m![Inputs]>, OutputBlock<Block, Sum>>
{
    pub fn in_registers(
        device: &mut Device,
        weight: DmTensorView<'_, bf16, Chip, Cluster, Slice, m![{ Block }, Inputs]>,
    ) -> Self {
        Self::new(weight_registers::<_, _, Block, m![Inputs], _>(device, weight))
    }
}

/// `bf16(x · Wᵀ)` of the block, BF16 products summed in FP32 and rounded once at commit.
impl<'x, Cluster: M, Slice: M, Rows: M, Block: M, Inputs: AxisName>
    Module<&'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Inputs]>>
    for Linear<WeightRegisters<Cluster, Slice, Block, m![Inputs]>, OutputBlock<Block, OneSum>>
{
    type Output = DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, { Block }]>;

    fn forward(
        &self,
        device: &mut Device,
        rows: &'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Inputs]>,
    ) -> Self::Output {
        contract_pass!(
            device, rows.view(), &self.weight;
            stream(m![{ Rows }, Inputs / 16], m![Inputs % 16]);
            outer(m![{ Rows }, Inputs / 32, { Block } / 8], m![Inputs % 32]),
            time(m![{ Rows }, { Block } / 8]),
            lane(m![{ Block } % 8]);
            => commit_bf16
        )
    }
}

/// `y = bf16(f32(y) + f32(bf16(x_k · W_kᵀ)))` over the pieces `k` of 32 inputs in order; each piece's FP32 sums round
/// at commit, then the pieces add.
impl<'x, Cluster: M, Slice: M, Rows: M, Block: M, Inputs: AxisName>
    Module<&'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Inputs]>>
    for Linear<WeightRegisters<Cluster, Slice, Block, m![Inputs]>, OutputBlock<Block, PieceSums>>
{
    type Output = DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, { Block }]>;

    fn forward(
        &self,
        device: &mut Device,
        rows: &'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Inputs]>,
    ) -> Self::Output {
        let pieces: DmTensor<bf16, Chip, Cluster, Slice, m![Inputs / 32, { Rows }, { Block }]> =
            contract_pass!(
                device, rows.view(), &self.weight;
                stream(m![{ Rows }, Inputs / 16], m![Inputs % 16]);
                outer(m![{ Rows }, Inputs / 32, { Block } / 8], m![Inputs % 32]),
                time(m![{ Rows }, Inputs / 32, { Block } / 8]),
                lane(m![{ Block } % 8]);
                => commit_bf16
            );
        let mut sum: Self::Output = DmTensor::new();
        pieces
            .view()
            .tile::<m![Inputs / 32], 1, m![1 # ({ m![Inputs / 32] }), { Rows }, { Block }]>(0)
            .to_dm_view(&mut device.tdma, sum.view_mut());
        let add = AddBf16;
        for step in 0..Inputs::SIZE / 32 - 1 {
            let mut piece: Self::Output = DmTensor::new();
            pieces
                .view()
                .tile::<m![Inputs / 32], 1, m![1 # ({ m![Inputs / 32] }), { Rows }, { Block }]>(step + 1)
                .to_dm_view(&mut device.tdma, piece.view_mut());
            let next = add.forward(device, (&sum, &piece));
            next.view().to_dm_view(&mut device.tdma, sum.view_mut());
        }
        sum
    }
}
