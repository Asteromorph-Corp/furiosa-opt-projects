//! Passes over rows: atom rows `[Query % 8, Width]` (eight query atoms of one window in each slice) and token rows
//! `[Width]` (one token in each slice). Contractions take BF16 operands and sum in FP32, the vector engine computes in
//! FP32, and a pass rounds to BF16 (to nearest even) only where its doc says so.
use super::ops_atom::{Block, RingInputs, RingOutputs, Rings, Two};
use super::ops_diffusion_attention::window::{Channels, Chip, Query};
use furiosa_opt_std::prelude::*;

pub(crate) type Rows<Cluster, Slice, T, X> = RowsOf<Query, Cluster, Slice, T, X>;

pub(crate) type RowsOf<Row, Cluster, Slice, T, X> = DmTensor<T, Chip, Cluster, Slice, m![Row % 8, { X }]>;

pub(crate) type BlockWeights<Cluster, Slice, Blocks, Inputs> =
    DmTensor<bf16, Chip, Cluster, Slice, m![Blocks, Block, Inputs]>;

pub(crate) type BlockRows<Cluster, Slice, Blocks> = DmTensor<bf16, Chip, Cluster, Slice, m![Query % 8, Blocks, Block]>;

/// The 256 slices relabelled as 8 rings of 32 for the Switch: ring `Rings`, then `(RingOutputs, RingInputs)`.
type RingSlices = m![Rings, RingOutputs, RingInputs];

/// Weights `[Outputs, Inputs]` of a streamed projection (`model::atom::pack_sw`): slice `(Outputs % 16,
/// Inputs / 16 % 2)` of each ring holds `[Outputs / 16, Inputs / 32, Inputs % 16]`, the same in every ring.
pub(crate) type StreamedWeights<Cluster, Outputs, Inputs> =
    DmTensor<bf16, Chip, Cluster, m![Rings, Outputs % 16, Inputs / 16 % 2], m![Outputs / 16, Inputs / 32, Inputs % 16]>;

/// `f32(x)` of BF16 rows `[Row % 8, Width]`, exact.
pub(crate) fn widen<Row: AxisName, Cluster: M, Slice: M, Width: AxisName>(
    device: &mut Device,
    rows: &RowsOf<Row, Cluster, Slice, bf16, m![Width]>,
) -> RowsOf<Row, Cluster, Slice, f32, m![Width]> {
    device
        .sub
        .begin(rows.view())
        .fetch::<m![Row % 8, Width / 16], m![Width % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Row % 8, Width / 8], m![Width % 8]>()
        .commit_trim::<m![Width % 8]>()
        .commit()
}

/// `bf16(x)` of FP32 rows `[Row % 8, Width]`.
pub(crate) fn round<Row: AxisName, Cluster: M, Slice: M, Width: AxisName>(
    device: &mut Device,
    rows: &RowsOf<Row, Cluster, Slice, f32, m![Width]>,
) -> RowsOf<Row, Cluster, Slice, bf16, m![Width]> {
    device
        .main
        .begin(rows.view())
        .fetch::<m![Row % 8, Width / 8], m![Width % 8]>()
        .collect::<m![Row % 8, Width / 8], m![Width % 8]>()
        .cast::<bf16, m![Width % 8 # 16]>()
        .commit_trim::<m![Width % 8]>()
        .commit()
}

/// `max(x, 0)` of BF16 atom rows, exact: ReLU commutes with the rounding.
pub(crate) fn relu<Cluster: M, Slice: M, Width: AxisName>(
    device: &mut Device,
    rows: &Rows<Cluster, Slice, bf16, m![Width]>,
) -> Rows<Cluster, Slice, bf16, m![Width]> {
    device
        .main
        .begin(rows.view())
        .fetch::<m![Query % 8, Width / 16], m![Width % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Query % 8, Width / 8], m![Width % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Max, 0f32)
        .vector_final()
        .cast::<bf16, m![Width % 8 # 16]>()
        .commit_trim::<m![Width % 8]>()
        .commit()
}

pub(crate) fn relu_f32<Cluster: M, Slice: M, Width: AxisName>(
    device: &mut Device,
    rows: &Rows<Cluster, Slice, f32, m![Width]>,
) -> Rows<Cluster, Slice, f32, m![Width]> {
    device
        .main
        .begin(rows.view())
        .fetch::<m![Query % 8, Width / 8], m![Width % 8]>()
        .collect::<m![Query % 8, Width / 8], m![Width % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Max, 0f32)
        .vector_final()
        .commit_trim::<m![Width % 8]>()
        .commit()
}

macro_rules! fetch_rows {
    ($device:expr, $rows:expr, $width:ident, bf16) => {
        $device
            .main
            .begin($rows.view())
            .fetch::<m![Query % 8, $width / 16], m![$width % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Query % 8, $width / 8], m![$width % 8]>()
    };
    ($device:expr, $rows:expr, $width:ident, f32) => {
        $device
            .main
            .begin($rows.view())
            .fetch::<m![Query % 8, $width / 8], m![$width % 8]>()
            .collect::<m![Query % 8, $width / 8], m![$width % 8]>()
    };
}

macro_rules! finish_rows {
    ($chain:expr, $width:ident, f32) => {
        $chain.commit_trim::<m![$width % 8]>().commit()
    };
    ($chain:expr, $width:ident, bf16) => {
        $chain
            .cast::<bf16, m![$width % 8 # 16]>()
            .commit_trim::<m![$width % 8]>()
            .commit()
    };
}

/// `lhs op rhs` of two FP32 rows `[$rows % 8, $width]`, one interleaved stream on the FP ALU, written as `$out`.
macro_rules! zip_f32_rows {
    ($device:expr, $rows:ident, $width:ident, $lhs:expr, $rhs:expr, $op:expr, $out:ident) => {
        finish_rows!(
            $device
                .main
                .begin_interleaved::<Two, _, _, _, _, _>($lhs.view(), $rhs.view())
                .fetch::<m![$rows % 8, $width / 8, Two], m![$width % 8]>()
                .collect::<m![$rows % 8, $width / 8, Two], m![$width % 8]>()
                .vector_init()
                .vector_intra_slice_unzip::<Two, m![$rows % 8, $width / 8]>()
                .vector_narrow_split::<m![$rows % 8, $width / 4], m![$width % 4]>()
                .vector_fp_zip($op)
                .vector_widen_concat::<m![$rows % 8, $width / 8], m![$width % 8]>()
                .vector_final(),
            $width,
            $out
        )
    };
    ($device:expr, $width:ident, $lhs:expr, $rhs:expr, $op:expr, $out:ident) => {
        zip_f32_rows!($device, Query, $width, $lhs, $rhs, $op, $out)
    };
}

/// The sum `x_hi·W_hi + x_lo·W_hi + x_hi·W_lo` of a faithful contraction, from the operand's `(high, low)` halves and
/// the weight's `(weights, low_weights)`: `$contract` computes one product's FP32 sums and `$add` adds two of them.
/// The second product is added before the third contraction runs.
macro_rules! three_product_sum {
    ($device:expr, ($high:expr, $low:expr), ($weights:expr, $low_weights:expr), $contract:expr, $add:expr) => {{
        let sums = $contract($device, $high, $weights);
        let low_sums = $contract($device, $low, $weights);
        let sums = $add($device, &sums, &low_sums);
        let low_weight_sums = $contract($device, $high, $low_weights);
        $add($device, &sums, &low_weight_sums)
    }};
}

macro_rules! sigmoid_rows {
    ($device:expr, $width:ident, $rows:expr, $input:ident -> $out:ident) => {
        finish_rows!(
            fetch_rows!($device, $rows, $width, $input)
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Query % 8, $width / 4], m![$width % 4]>()
                .vector_fp_unary(FpUnaryOp::Sigmoid)
                .vector_widen_concat::<m![Query % 8, $width / 8], m![$width % 8]>()
                .vector_final(),
            $width,
            $out
        )
    };
}

pub(crate) fn zip<Cluster: M, Slice: M, Width: AxisName>(
    device: &mut Device,
    lhs: &Rows<Cluster, Slice, f32, m![Width]>,
    rhs: &Rows<Cluster, Slice, f32, m![Width]>,
    op: FpBinaryOp,
) -> Rows<Cluster, Slice, f32, m![Width]> {
    zip_f32_rows!(device, Width, lhs, rhs, op, f32)
}

pub(crate) fn add_rows<Cluster: M, Slice: M, Width: AxisName>(
    device: &mut Device,
    lhs: &Rows<Cluster, Slice, f32, m![Width]>,
    rhs: &Rows<Cluster, Slice, f32, m![Width]>,
) -> Rows<Cluster, Slice, f32, m![Width]> {
    zip(device, lhs, rhs, FpBinaryOp::AddF)
}

/// `bf16(x op y)` of two BF16 atom rows: read exactly as FP32, combined in FP32, rounded once.
pub(crate) fn zip_rounded<Cluster: M, Slice: M, Width: AxisName>(
    device: &mut Device,
    lhs: &Rows<Cluster, Slice, bf16, m![Width]>,
    rhs: &Rows<Cluster, Slice, bf16, m![Width]>,
    op: FpBinaryOp,
) -> Rows<Cluster, Slice, bf16, m![Width]> {
    device
        .main
        .begin_interleaved::<Two, _, _, _, _, _>(lhs.view(), rhs.view())
        .fetch::<m![Query % 8, Width / 16, Two], m![Width % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Query % 8, Width / 16, Two, Width % 16 / 8], m![Width % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Two, m![Query % 8, Width / 16, Width % 16 / 8]>()
        .vector_narrow_split::<m![Query % 8, Width / 16, Width % 16 / 4], m![Width % 4]>()
        .vector_fp_zip(op)
        .vector_widen_concat::<m![Query % 8, Width / 16, Width % 16 / 8], m![Width % 8]>()
        .vector_final()
        .cast::<bf16, m![Width % 8 # 16]>()
        .commit_trim::<m![Width % 8]>()
        .commit()
}

/// `bf16(x − f32(high))` of FP32 rows and their BF16 rounding `high`: the low half of `x`, `x ≈ f32(high) + f32(low)`.
pub(crate) fn low_half<Row: AxisName, Cluster: M, Slice: M, Width: AxisName>(
    device: &mut Device,
    rows: &RowsOf<Row, Cluster, Slice, f32, m![Width]>,
    high: &RowsOf<Row, Cluster, Slice, bf16, m![Width]>,
) -> RowsOf<Row, Cluster, Slice, bf16, m![Width]> {
    let high = widen(device, high);
    zip_f32_rows!(device, Row, Width, rows, high, FpBinaryOp::SubF, bf16)
}

/// `bf16(sigmoid(x))` of BF16 atom rows, computed in FP32 and rounded once.
pub(crate) fn sigmoid<Cluster: M, Slice: M, Width: AxisName>(
    device: &mut Device,
    rows: &Rows<Cluster, Slice, bf16, m![Width]>,
) -> Rows<Cluster, Slice, bf16, m![Width]> {
    sigmoid_rows!(device, Width, rows, bf16 -> bf16)
}

/// `bf16(silu(x)) = bf16(x · sigmoid(x))` of BF16 atom rows: the sigmoid stays FP32 and the product rounds once,
/// as torch computes SiLU on BF16.
pub(crate) fn silu<Cluster: M, Slice: M, Width: AxisName>(
    device: &mut Device,
    rows: &Rows<Cluster, Slice, bf16, m![Width]>,
) -> Rows<Cluster, Slice, bf16, m![Width]> {
    let sigmoid: Rows<Cluster, Slice, f32, m![Width]> = sigmoid_rows!(device, Width, rows, bf16 -> f32);
    let wide = widen(device, rows);
    zip_f32_rows!(device, Width, wide, sigmoid, FpBinaryOp::MulF(FpMulAlu::Mul0), bf16)
}

pub(crate) fn sigmoid_f32<Cluster: M, Slice: M, Width: AxisName>(
    device: &mut Device,
    rows: &Rows<Cluster, Slice, f32, m![Width]>,
) -> Rows<Cluster, Slice, f32, m![Width]> {
    sigmoid_rows!(device, Width, rows, f32 -> f32)
}

pub(crate) fn silu_f32<Cluster: M, Slice: M, Width: AxisName>(
    device: &mut Device,
    rows: &Rows<Cluster, Slice, f32, m![Width]>,
) -> Rows<Cluster, Slice, f32, m![Width]> {
    let sigmoid = sigmoid_f32(device, rows);
    zip_f32_rows!(device, Width, rows, sigmoid, FpBinaryOp::MulF(FpMulAlu::Mul0), f32)
}

/// The two BF16 halves `bf16(x)` and `bf16(x − bf16(x))` of FP32 rows `[Row % 8, Width]`.
pub(crate) fn halves<Row: AxisName, Cluster: M, Slice: M, Width: AxisName>(
    device: &mut Device,
    rows: &RowsOf<Row, Cluster, Slice, f32, m![Width]>,
) -> (RowsOf<Row, Cluster, Slice, bf16, m![Width]>, RowsOf<Row, Cluster, Slice, bf16, m![Width]>) {
    let high = round(device, rows);
    let low = low_half(device, rows, &high);
    (high, low)
}

fn weight_block<Cluster: M, Slice: M, Blocks: AxisName, Inputs: AxisName>(
    device: &mut Device,
    weights: &BlockWeights<Cluster, Slice, Blocks, Inputs>,
    block: usize,
) -> TrfTensor<bf16, Chip, Cluster, Slice, m![Block % 8], m![Block / 8, Inputs]> {
    device
        .sub
        .begin(weights.view().tile::<m![Blocks], 1, m![1 # Blocks, Block, Inputs]>(block))
        .fetch::<m![Block % 8, Block / 8, Inputs / 16], m![Inputs % 16]>()
        .collect::<m![Block % 8, Block / 8, Inputs / 16], m![Inputs % 16]>()
        .to_trf()
}

/// The contraction of one block of 64 outputs of BF16 atom rows `$rows` against the block's weights, FP32 sums.
macro_rules! project_block_sums {
    ($device:expr, $rows:expr, $block_weights:expr, $inputs:ident) => {
        $device
            .main
            .begin($rows.view())
            .fetch::<m![Query % 8, $inputs / 16], m![$inputs % 16]>()
            .collect::<m![Query % 8, $inputs / 16], m![$inputs % 16]>()
            .contract_outer::<m![Query % 8, $inputs / 32, Block / 8], m![$inputs % 32], _, _, _>(&$block_weights)
            .contract_packet::<m![1]>()
            .contract_time::<m![Query % 8, Block / 8]>()
            .contract_lane::<m![Query % 8, Block / 8], m![Block % 8]>(LaneMode::Interleaved)
    };
}

macro_rules! project_block_step {
    (
        $device:expr, $rows:expr, $block_weights:expr, $output:expr, $block:expr,
        $inputs:ident, $blocks:ident, unrounded
    ) => {
        project_block_sums!($device, $rows, $block_weights, $inputs)
            .commit_trim::<m![Block % 8]>()
            .commit_view($output.view_mut().tile::<m![$blocks], 1, m![Query % 8, 1 #{!} $blocks, Block]>($block));
    };
    (
        $device:expr, $rows:expr, $block_weights:expr, $output:expr, $block:expr,
        $inputs:ident, $blocks:ident
        $(, clip($clip_op:expr, $clip_arg:expr))?
    ) => {
        project_block_sums!($device, $rows, $block_weights, $inputs)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            $(.vector_clip($clip_op, $clip_arg))?
            .vector_final()
            .cast::<bf16, m![Block % 8 # 16]>()
            .commit_trim::<m![Block % 8]>()
            .commit_view($output.view_mut().tile::<m![$blocks], 1, m![Query % 8, 1 #{!} $blocks, Block]>($block));
    };
}

macro_rules! project_blocks {
    (
        $device:expr, $rows:expr, $weights:expr,
        $cluster:ident, $slice:ident, $inputs:ident, $blocks:ident
        $(, clip($clip_op:expr, $clip_arg:expr))?
    ) => {{
        let mut output: BlockRows<$cluster, $slice, $blocks> = DmTensor::new();
        #[unroll]
        for block in 0..$blocks::SIZE {
            let block_weights = weight_block($device, $weights, block);
            project_block_step!(
                $device, $rows, block_weights, output, block, $inputs, $blocks
                $(, clip($clip_op, $clip_arg))?
            );
        }
        output
    }};
    (
        $device:expr, $rows:expr, $weights:expr,
        $cluster:ident, $slice:ident, $inputs:ident, $blocks:ident,
        bias($bias:expr)
    ) => {{
        let mut output: BlockRows<$cluster, $slice, $blocks> = DmTensor::new();
        #[unroll]
        for block in 0..$blocks::SIZE {
            let block_weights = weight_block($device, $weights, block);
            let block_bias: VrfTensor<f32, Chip, $cluster, $slice, m![Block]> = $device
                .sub
                .begin($bias.view().tile::<m![$blocks], 1, m![1 # $blocks, Block]>(block))
                .fetch::<m![Block / 8], m![Block % 8]>()
                .collect::<m![Block / 8], m![Block % 8]>()
                .to_vrf();
            project_block_step!(
                $device, $rows, block_weights, output, block, $inputs, $blocks,
                clip(ClipBinaryOpF32::Add, &block_bias)
            );
        }
        output
    }};
}

/// `bf16(x · Wᵀ)` of BF16 atom rows: FP32 sums rounded once, one block of 64 outputs at a time.
pub(crate) fn project<Cluster: M, Slice: M, Inputs: AxisName, Blocks: AxisName>(
    device: &mut Device,
    rows: &Rows<Cluster, Slice, bf16, m![Inputs]>,
    weights: &BlockWeights<Cluster, Slice, Blocks, Inputs>,
) -> BlockRows<Cluster, Slice, Blocks> {
    project_blocks!(device, rows, weights, Cluster, Slice, Inputs, Blocks)
}

/// `x · Wᵀ` of BF16 atom rows, the FP32 sums unrounded, one block of 64 outputs at a time.
pub(crate) fn project_sums<Cluster: M, Slice: M, Inputs: AxisName, Blocks: AxisName>(
    device: &mut Device,
    rows: &Rows<Cluster, Slice, bf16, m![Inputs]>,
    weights: &BlockWeights<Cluster, Slice, Blocks, Inputs>,
) -> DmTensor<f32, Chip, Cluster, Slice, m![Query % 8, Blocks, Block]> {
    let mut output: DmTensor<f32, Chip, Cluster, Slice, m![Query % 8, Blocks, Block]> = DmTensor::new();
    #[unroll]
    for block in 0..Blocks::SIZE {
        let block_weights = weight_block(device, weights, block);
        project_block_step!(device, rows, block_weights, output, block, Inputs, Blocks, unrounded);
    }
    output
}

pub(crate) fn project_sums_rows<Cluster: M, Slice: M, Inputs: AxisName, Blocks: AxisName, Outputs: AxisName>(
    device: &mut Device,
    rows: &Rows<Cluster, Slice, bf16, m![Inputs]>,
    weights: &BlockWeights<Cluster, Slice, Blocks, Inputs>,
) -> Rows<Cluster, Slice, f32, m![Outputs]> {
    let sums = project_sums(device, rows, weights);
    // SAFETY: the blocks of 64 outputs are the outputs.
    unsafe { sums.reshape() }
}

/// `x · Wᵀ` to FP32 precision from the halves of `x` and `W`: `x_hi·W_hi + x_lo·W_hi + x_hi·W_lo`.
pub(crate) fn project_halves<Cluster: M, Slice: M, Inputs: AxisName, Blocks: AxisName, Outputs: AxisName>(
    device: &mut Device,
    (high, low): (&Rows<Cluster, Slice, bf16, m![Inputs]>, &Rows<Cluster, Slice, bf16, m![Inputs]>),
    (weights, low_weights): (&BlockWeights<Cluster, Slice, Blocks, Inputs>, &BlockWeights<Cluster, Slice, Blocks, Inputs>),
) -> Rows<Cluster, Slice, f32, m![Outputs]> {
    three_product_sum!(
        device,
        (high, low),
        (weights, low_weights),
        project_sums_rows::<Cluster, Slice, Inputs, Blocks, Outputs>,
        add_rows
    )
}

/// `bf16(max(x · Wᵀ, 0))` of BF16 atom rows: FP32 sums, ReLU in FP32, rounded once.
pub(crate) fn project_relu<Cluster: M, Slice: M, Inputs: AxisName, Blocks: AxisName>(
    device: &mut Device,
    rows: &Rows<Cluster, Slice, bf16, m![Inputs]>,
    weights: &BlockWeights<Cluster, Slice, Blocks, Inputs>,
) -> BlockRows<Cluster, Slice, Blocks> {
    project_blocks!(device, rows, weights, Cluster, Slice, Inputs, Blocks, clip(ClipBinaryOpF32::Max, 0f32))
}

/// `bf16(x · Wᵀ + b)` of BF16 atom rows with an FP32 bias `[Blocks, Block]` (BF16 values): the bias joins the FP32
/// sums, rounded once.
pub(crate) fn project_biased<Cluster: M, Slice: M, Inputs: AxisName, Blocks: AxisName>(
    device: &mut Device,
    rows: &Rows<Cluster, Slice, bf16, m![Inputs]>,
    weights: &BlockWeights<Cluster, Slice, Blocks, Inputs>,
    bias: &DmTensor<f32, Chip, Cluster, Slice, m![Blocks, Block]>,
) -> BlockRows<Cluster, Slice, Blocks> {
    project_blocks!(device, rows, weights, Cluster, Slice, Inputs, Blocks, bias(bias))
}

/// The channel-major FP32 sums `[Outputs, Query % 8]` of a streamed projection of the rows in the tensor registers.
macro_rules! streamed_sums {
    ($device:expr, $rows:expr, $weights:expr, $inputs:ident, $outputs:ident) => {
        $device
            .main
            .begin($weights.view())
            .fetch::<m![$outputs / 16, $inputs / 32], m![$inputs % 16]>()
            .switch::<RingSlices, m![$outputs / 16, $outputs % 16, $inputs / 32, $inputs / 16 % 2]>(SwitchConfig::Broadcast01 {
                slice1: 16,
                slice0: 2,
                time0: $inputs::SIZE / 32,
            })
            .collect::<m![$outputs, $inputs / 16], m![$inputs % 16]>()
            .contract_outer::<m![$outputs, $inputs / 32], m![$inputs % 32], _, _, _>(&$rows)
            .contract_packet::<m![1]>()
            .contract_time::<m![$outputs]>()
            .contract_lane::<m![$outputs], m![Query % 8]>(LaneMode::Interleaved)
    };
}

/// `bf16(x · Wᵀ)` of BF16 atom rows with streamed weights: the weights stream around each ring of 32 slices into the
/// contraction (Switch `Broadcast01`) and the channel-major FP32 sums round once to BF16 before a 4 × 8 transpose
/// back to rows. A slice holds 1/32 of the weights.
pub(crate) fn project_streamed<Cluster: M, Slice: M, Inputs: AxisName, Outputs: AxisName>(
    device: &mut Device,
    input: &Rows<Cluster, Slice, bf16, m![Inputs]>,
    weights: &StreamedWeights<Cluster, Outputs, Inputs>,
) -> Rows<Cluster, Slice, bf16, m![Outputs]> {
    let rows = streamed_rows(device, input);
    let sums: DmTensor<bf16, Chip, Cluster, RingSlices, m![Outputs, Query % 8]> = streamed_sums!(device, rows, weights, Inputs, Outputs)
        .cast::<bf16, m![Query % 8 # 16]>()
        .commit_trim::<m![Query % 8]>()
        .commit();
    let output: DmTensor<bf16, Chip, Cluster, RingSlices, m![Query % 8, Outputs]> = device
        .sub
        .begin(sums.view())
        .fetch::<m![Outputs / 4, Outputs % 4], m![Query % 8]>()
        .collect::<m![Outputs / 4, Outputs % 4], m![Query % 8 # 16]>()
        .transpose::<m![Outputs / 4, Query % 8], m![Outputs % 4 # 16]>()
        .commit_trim::<m![Outputs % 4]>()
        .commit();
    // SAFETY: the rings' slices, named as the rows' slices again.
    unsafe { output.reshape::<Chip, Cluster, Slice, m![Query % 8, Outputs]>() }
}

fn streamed_rows<Cluster: M, Slice: M, Inputs: AxisName>(
    device: &mut Device,
    input: &Rows<Cluster, Slice, bf16, m![Inputs]>,
) -> TrfTensor<bf16, Chip, Cluster, RingSlices, m![Query % 8], m![Inputs]> {
    device
        .sub
        // SAFETY: the same slices, named as rings.
        .begin(unsafe { input.view().reshape::<Chip, Cluster, RingSlices, m![Query % 8, Inputs]>() })
        .fetch::<m![Query % 8, Inputs / 16], m![Inputs % 16]>()
        .collect::<m![Query % 8, Inputs / 16], m![Inputs % 16]>()
        .to_trf()
}

fn streamed_sums_f32<Cluster: M, Inputs: AxisName, Outputs: AxisName>(
    device: &mut Device,
    rows: &TrfTensor<bf16, Chip, Cluster, RingSlices, m![Query % 8], m![Inputs]>,
    weights: &StreamedWeights<Cluster, Outputs, Inputs>,
) -> DmTensor<f32, Chip, Cluster, RingSlices, m![Outputs, Query % 8]> {
    streamed_sums!(device, rows, weights, Inputs, Outputs).commit_trim::<m![Query % 8]>().commit()
}

fn add_channel_major<Cluster: M, Outputs: AxisName>(
    device: &mut Device,
    lhs: &DmTensor<f32, Chip, Cluster, RingSlices, m![Outputs, Query % 8]>,
    rhs: &DmTensor<f32, Chip, Cluster, RingSlices, m![Outputs, Query % 8]>,
) -> DmTensor<f32, Chip, Cluster, RingSlices, m![Outputs, Query % 8]> {
    device
        .main
        .begin_interleaved::<Two, _, _, _, _, _>(lhs.view(), rhs.view())
        .fetch::<m![Outputs, Two], m![Query % 8]>()
        .collect::<m![Outputs, Two], m![Query % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Two, m![Outputs]>()
        .vector_narrow_split::<m![Outputs, Query % 8 / 4], m![Query % 4]>()
        .vector_fp_zip(FpBinaryOp::AddF)
        .vector_widen_concat::<m![Outputs], m![Query % 8]>()
        .vector_final()
        .commit_trim::<m![Query % 8]>()
        .commit()
}

/// `x · Wᵀ` to FP32 precision from the halves of `x` and of the streamed `W`: [`project_streamed`]'s contraction for
/// `x_hi·W_hi`, `x_lo·W_hi` and `x_hi·W_lo`, summed channel-major in FP32, then one 2 × 8 FP32 transpose to rows.
pub(crate) fn project_streamed_halves<Cluster: M, Slice: M, Inputs: AxisName, Outputs: AxisName>(
    device: &mut Device,
    (high, low): (&Rows<Cluster, Slice, bf16, m![Inputs]>, &Rows<Cluster, Slice, bf16, m![Inputs]>),
    (weights, low_weights): (&StreamedWeights<Cluster, Outputs, Inputs>, &StreamedWeights<Cluster, Outputs, Inputs>),
) -> Rows<Cluster, Slice, f32, m![Outputs]> {
    let high = streamed_rows(device, high);
    let low = streamed_rows(device, low);
    let sums = three_product_sum!(
        device,
        (&high, &low),
        (weights, low_weights),
        streamed_sums_f32,
        add_channel_major
    );
    let output: DmTensor<f32, Chip, Cluster, RingSlices, m![Query % 8, Outputs]> = device
        .sub
        .begin(sums.view())
        .fetch::<m![Outputs / 2, Outputs % 2], m![Query % 8]>()
        .collect::<m![Outputs / 2, Outputs % 2], m![Query % 8]>()
        .transpose::<m![Outputs / 2, Query % 8], m![Outputs % 2 # 8]>()
        .commit_trim::<m![Outputs % 2]>()
        .commit();
    // SAFETY: the rings' slices, named as the rows' slices again.
    unsafe { output.reshape::<Chip, Cluster, Slice, m![Query % 8, Outputs]>() }
}

/// The contraction of one block of 64 outputs of one BF16 token row `$row` against the block's weights, FP32 sums.
macro_rules! token_block_sums {
    ($device:expr, $row:expr, $block_weights:expr, $inputs:ident) => {
        $device
            .main
            .begin($row.view())
            .fetch::<m![$inputs / 16], m![$inputs % 16]>()
            .collect::<m![$inputs / 16], m![$inputs % 16]>()
            .contract_outer::<m![$inputs / 32, Block / 8], m![$inputs % 32], _, _, _>(&$block_weights)
            .contract_packet::<m![1]>()
            .contract_time::<m![Block / 8]>()
            .contract_lane::<m![Block / 8], m![Block % 8]>(LaneMode::Interleaved)
    };
}

/// `bf16(x · Wᵀ)` of one BF16 token row `[Inputs]` in each slice: FP32 sums rounded once, 64 outputs at a time.
pub(crate) fn project_token<Cluster: M, Slice: M, Inputs: AxisName, Blocks: AxisName>(
    device: &mut Device,
    row: &DmTensor<bf16, Chip, Cluster, Slice, m![Inputs]>,
    weights: &BlockWeights<Cluster, Slice, Blocks, Inputs>,
) -> DmTensor<bf16, Chip, Cluster, Slice, m![Blocks, Block]> {
    let mut output: DmTensor<bf16, Chip, Cluster, Slice, m![Blocks, Block]> = DmTensor::new();
    #[unroll]
    for block in 0..Blocks::SIZE {
        let block_weights = weight_block(device, weights, block);
        token_block_sums!(device, row, block_weights, Inputs)
            .cast::<bf16, m![Block % 8 # 16]>()
            .commit_trim::<m![Block % 8]>()
            .commit_view(output.view_mut().tile::<m![Blocks], 1, m![1 #{!} Blocks, Block]>(block));
    }
    output
}

/// `x · Wᵀ` of one BF16 token row in each slice, the FP32 sums unrounded.
pub(crate) fn project_token_sums<Cluster: M, Slice: M, Inputs: AxisName, Blocks: AxisName, Outputs: AxisName>(
    device: &mut Device,
    row: &DmTensor<bf16, Chip, Cluster, Slice, m![Inputs]>,
    weights: &BlockWeights<Cluster, Slice, Blocks, Inputs>,
) -> DmTensor<f32, Chip, Cluster, Slice, m![Outputs]> {
    let mut output: DmTensor<f32, Chip, Cluster, Slice, m![Blocks, Block]> = DmTensor::new();
    #[unroll]
    for block in 0..Blocks::SIZE {
        let block_weights = weight_block(device, weights, block);
        token_block_sums!(device, row, block_weights, Inputs)
            .commit_trim::<m![Block % 8]>()
            .commit_view(output.view_mut().tile::<m![Blocks], 1, m![1 #{!} Blocks, Block]>(block));
    }
    // SAFETY: the blocks of 64 outputs are the outputs.
    unsafe { output.reshape() }
}

/// `x · Wᵀ` of one token row in each slice to FP32 precision from the halves of `x` and `W`.
pub(crate) fn project_token_halves<Cluster: M, Slice: M, Inputs: AxisName, Blocks: AxisName, Outputs: AxisName>(
    device: &mut Device,
    (high, low): (&DmTensor<bf16, Chip, Cluster, Slice, m![Inputs]>, &DmTensor<bf16, Chip, Cluster, Slice, m![Inputs]>),
    (weights, low_weights): (&BlockWeights<Cluster, Slice, Blocks, Inputs>, &BlockWeights<Cluster, Slice, Blocks, Inputs>),
) -> DmTensor<f32, Chip, Cluster, Slice, m![Outputs]> {
    three_product_sum!(
        device,
        (high, low),
        (weights, low_weights),
        project_token_sums::<Cluster, Slice, Inputs, Blocks, Outputs>,
        add_tokens
    )
}

/// `lhs op rhs` of two FP32 token rows `[$width]`, one interleaved stream on the FP ALU, written as `$out`.
macro_rules! zip_f32_token {
    ($device:expr, $width:ident, $lhs:expr, $rhs:expr, $op:expr, $out:ident) => {
        finish_rows!(
            $device
                .main
                .begin_interleaved::<Two, _, _, _, _, _>($lhs.view(), $rhs.view())
                .fetch::<m![$width / 8, Two], m![$width % 8]>()
                .collect::<m![$width / 8, Two], m![$width % 8]>()
                .vector_init()
                .vector_intra_slice_unzip::<Two, m![$width / 8]>()
                .vector_narrow_split::<m![$width / 4], m![$width % 4]>()
                .vector_fp_zip($op)
                .vector_widen_concat::<m![$width / 8], m![$width % 8]>()
                .vector_final(),
            $width,
            $out
        )
    };
}

pub(crate) fn add_tokens<Cluster: M, Slice: M, Width: AxisName>(
    device: &mut Device,
    lhs: &DmTensor<f32, Chip, Cluster, Slice, m![Width]>,
    rhs: &DmTensor<f32, Chip, Cluster, Slice, m![Width]>,
) -> DmTensor<f32, Chip, Cluster, Slice, m![Width]> {
    zip_f32_token!(device, Width, lhs, rhs, FpBinaryOp::AddF, f32)
}

/// The two BF16 halves `bf16(x)` and `bf16(x − bf16(x))` of one FP32 token row in each slice.
pub(crate) fn token_halves<Cluster: M, Slice: M, Width: AxisName>(
    device: &mut Device,
    row: &DmTensor<f32, Chip, Cluster, Slice, m![Width]>,
) -> (DmTensor<bf16, Chip, Cluster, Slice, m![Width]>, DmTensor<bf16, Chip, Cluster, Slice, m![Width]>) {
    let high: DmTensor<bf16, Chip, Cluster, Slice, m![Width]> = finish_rows!(
        device.main.begin(row.view()).fetch::<m![Width / 8], m![Width % 8]>().collect::<m![Width / 8], m![Width % 8]>(),
        Width,
        bf16
    );
    let wide = widen_token(device, &high);
    let low = zip_f32_token!(device, Width, row, wide, FpBinaryOp::SubF, bf16);
    (high, low)
}

/// `f32(x)` of one BF16 token row in each slice, exact.
pub(crate) fn widen_token<Cluster: M, Slice: M, Width: AxisName>(
    device: &mut Device,
    row: &DmTensor<bf16, Chip, Cluster, Slice, m![Width]>,
) -> DmTensor<f32, Chip, Cluster, Slice, m![Width]> {
    device
        .sub
        .begin(row.view())
        .fetch::<m![Width / 16], m![Width % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Width / 8], m![Width % 8]>()
        .commit_trim::<m![Width % 8]>()
        .commit()
}

/// `bf16(x + y)` of two BF16 token rows: read exactly as FP32, added in FP32, rounded once.
pub(crate) fn add_tokens_rounded<Cluster: M, Slice: M, Width: AxisName>(
    device: &mut Device,
    lhs: &DmTensor<bf16, Chip, Cluster, Slice, m![Width]>,
    rhs: &DmTensor<bf16, Chip, Cluster, Slice, m![Width]>,
) -> DmTensor<bf16, Chip, Cluster, Slice, m![Width]> {
    device
        .main
        .begin_interleaved::<Two, _, _, _, _, _>(lhs.view(), rhs.view())
        .fetch::<m![Width / 16, Two], m![Width % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Width / 16, Two, Width % 16 / 8], m![Width % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Two, m![Width / 16, Width % 16 / 8]>()
        .vector_narrow_split::<m![Width / 16, Width % 16 / 4], m![Width % 4]>()
        .vector_fp_zip(FpBinaryOp::AddF)
        .vector_widen_concat::<m![Width / 16, Width % 16 / 8], m![Width % 8]>()
        .vector_final()
        .cast::<bf16, m![Width % 8 # 16]>()
        .commit_trim::<m![Width % 8]>()
        .commit()
}

/// Each row's FP32 mean or `sqrt(var + 1e-5)` over its 128 channels, in the vector registers.
pub(crate) type RowStatistic<Cluster, Slice> = VrfTensor<f32, Chip, Cluster, Slice, m![Query % 8, 1 # 8]>;

macro_rules! row_statistics {
    ($device:expr, $rows:expr, $cluster:ident, $slice:ident, $elem:ident) => {{
        let mean: RowStatistic<$cluster, $slice> = fetch_rows!($device, $rows, Channels, $elem)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Query % 8, Channels / 4], m![Channels % 4]>()
            .vector_intra_slice_reduce::<Channels, m![Query % 8], m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_fp_div(128f32)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf(&mut $device.sub);
        let variance: DmTensor<f32, Chip, $cluster, $slice, m![Query % 8, 1 # 8]> =
            fetch_rows!($device, $rows, Channels, $elem)
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Query % 8, Channels / 4], m![Channels % 4]>()
                .vector_fp_binary(FpBinaryOp::SubF, &mean)
                .vector_fp_binary_with_mode(FpBinaryOp::MulF(FpMulAlu::Mul0), BinaryArgMode::Mode00, 0.0f32)
                .vector_intra_slice_reduce::<Channels, m![Query % 8], m![1 # 4]>(IntraSliceReduceOpF32::Add)
                .vector_fp_div(128f32)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_clip(ClipBinaryOpF32::Add, 1e-5f32)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
        let deviation: RowStatistic<$cluster, $slice> = $device
            .main
            .begin(variance.view())
            .fetch::<m![Query % 8], m![1 # 8]>()
            .collect::<m![Query % 8], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_unary(FpUnaryOp::Sqrt)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf(&mut $device.sub);
        (mean, deviation)
    }};
}

/// The mean and `sqrt(var + 1e-5)` over the 128 channels of BF16 atom rows: two FP32 passes, then the square root.
fn statistics<Cluster: M, Slice: M>(
    device: &mut Device,
    rows: &Rows<Cluster, Slice, bf16, m![Channels]>,
) -> (RowStatistic<Cluster, Slice>, RowStatistic<Cluster, Slice>) {
    row_statistics!(device, rows, Cluster, Slice, bf16)
}

fn statistics_f32<Cluster: M, Slice: M>(
    device: &mut Device,
    rows: &Rows<Cluster, Slice, f32, m![Channels]>,
) -> (RowStatistic<Cluster, Slice>, RowStatistic<Cluster, Slice>) {
    row_statistics!(device, rows, Cluster, Slice, f32)
}

pub(crate) fn channel_registers<Cluster: M, Slice: M>(
    device: &mut Device,
    vector: &DmTensor<f32, Chip, Cluster, Slice, m![Channels]>,
) -> VrfTensor<f32, Chip, Cluster, Slice, m![Channels]> {
    device
        .sub
        .begin(vector.view())
        .fetch::<m![Channels / 8], m![Channels % 8]>()
        .collect::<m![Channels / 8], m![Channels % 8]>()
        .to_vrf()
}

macro_rules! norm_pass {
    (
        $device:expr, $rows:expr, $mean:expr, $deviation:expr, $input:ident -> $output:ident
        $(, gamma: $gamma:expr)?
        $(, beta: $beta:expr)?
    ) => {
        finish_rows!(
            fetch_rows!($device, $rows, Channels, $input)
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Query % 8, Channels / 4], m![Channels % 4]>()
                .vector_fp_binary(FpBinaryOp::SubF, &$mean)
                $(.vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), $gamma))?
                .vector_fp_div(&$deviation)
                .vector_widen_concat::<m![Query % 8, Channels / 8], m![Channels % 8]>()
                $(.vector_clip(ClipBinaryOpF32::Add, $beta))?
                .vector_final(),
            Channels,
            $output
        )
    };
}

/// `bf16(LN(x))` of BF16 atom rows without affine (AdaLN's `a_norm`): FP32 statistics, rounded once.
pub(crate) fn norm_rounded<Cluster: M, Slice: M>(
    device: &mut Device,
    rows: &Rows<Cluster, Slice, bf16, m![Channels]>,
) -> Rows<Cluster, Slice, bf16, m![Channels]> {
    let (mean, deviation) = statistics(device, rows);
    norm_pass!(device, rows, mean, deviation, bf16 -> bf16)
}

/// `bf16((x − mean) · γ / sd)` of BF16 atom rows (AdaLN's `s_norm`, a LayerNorm with weight only).
pub(crate) fn norm_scaled_rounded<Cluster: M, Slice: M>(
    device: &mut Device,
    rows: &Rows<Cluster, Slice, bf16, m![Channels]>,
    gamma: &DmTensor<f32, Chip, Cluster, Slice, m![Channels]>,
) -> Rows<Cluster, Slice, bf16, m![Channels]> {
    let (mean, deviation) = statistics(device, rows);
    let gamma = channel_registers(device, gamma);
    norm_pass!(device, rows, mean, deviation, bf16 -> bf16, gamma: &gamma)
}

/// `bf16((x − mean) · γ / sd + β)` of BF16 atom rows, `γ` and `β` already in the vector registers (a LayerNorm of
/// `x.float()`).
pub(crate) fn norm_affine_rounded<Cluster: M, Slice: M>(
    device: &mut Device,
    rows: &Rows<Cluster, Slice, bf16, m![Channels]>,
    gamma: &VrfTensor<f32, Chip, Cluster, Slice, m![Channels]>,
    beta: &VrfTensor<f32, Chip, Cluster, Slice, m![Channels]>,
) -> Rows<Cluster, Slice, bf16, m![Channels]> {
    let (mean, deviation) = statistics(device, rows);
    norm_pass!(device, rows, mean, deviation, bf16 -> bf16, gamma: gamma, beta: beta)
}

/// `(x − mean) · γ / sd + β` of BF16 atom rows, `γ` and `β` already in the vector registers, FP32 out: the LayerNorm
/// of `x.float()` that an FP32 Linear reads unrounded.
pub(crate) fn norm_affine_unrounded<Cluster: M, Slice: M>(
    device: &mut Device,
    rows: &Rows<Cluster, Slice, bf16, m![Channels]>,
    gamma: &VrfTensor<f32, Chip, Cluster, Slice, m![Channels]>,
    beta: &VrfTensor<f32, Chip, Cluster, Slice, m![Channels]>,
) -> Rows<Cluster, Slice, f32, m![Channels]> {
    let (mean, deviation) = statistics(device, rows);
    norm_pass!(device, rows, mean, deviation, bf16 -> f32, gamma: gamma, beta: beta)
}

pub(crate) fn norm_affine<Cluster: M, Slice: M>(
    device: &mut Device,
    rows: &Rows<Cluster, Slice, f32, m![Channels]>,
    gamma: &DmTensor<f32, Chip, Cluster, Slice, m![Channels]>,
    beta: &DmTensor<f32, Chip, Cluster, Slice, m![Channels]>,
) -> Rows<Cluster, Slice, f32, m![Channels]> {
    let (mean, deviation) = statistics_f32(device, rows);
    let gamma = channel_registers(device, gamma);
    let beta = channel_registers(device, beta);
    norm_pass!(device, rows, mean, deviation, f32 -> f32, gamma: &gamma, beta: &beta)
}

pub(crate) fn norm<Cluster: M, Slice: M>(
    device: &mut Device,
    rows: &Rows<Cluster, Slice, f32, m![Channels]>,
) -> Rows<Cluster, Slice, f32, m![Channels]> {
    let (mean, deviation) = statistics_f32(device, rows);
    norm_pass!(device, rows, mean, deviation, f32 -> f32)
}

/// `(x − mean) · γ / sd` of FP32 atom rows, FP32 out (AdaLN's `s_norm` in faithful).
pub(crate) fn norm_scaled<Cluster: M, Slice: M>(
    device: &mut Device,
    rows: &Rows<Cluster, Slice, f32, m![Channels]>,
    gamma: &DmTensor<f32, Chip, Cluster, Slice, m![Channels]>,
) -> Rows<Cluster, Slice, f32, m![Channels]> {
    let (mean, deviation) = statistics_f32(device, rows);
    let gamma = channel_registers(device, gamma);
    norm_pass!(device, rows, mean, deviation, f32 -> f32, gamma: &gamma)
}

pub(crate) fn add_channels<Cluster: M, Slice: M>(
    device: &mut Device,
    rows: &Rows<Cluster, Slice, f32, m![Channels]>,
    vector: &DmTensor<f32, Chip, Cluster, Slice, m![Channels]>,
) -> Rows<Cluster, Slice, f32, m![Channels]> {
    let vector = channel_registers(device, vector);
    finish_rows!(
        fetch_rows!(device, rows, Channels, f32)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, &vector)
            .vector_final(),
        Channels,
        f32
    )
}
