//! One-pass FP32 vector operations over a [`Flits`] table: each is one vector-engine pass from DM tensors to a fresh DM
//! tensor. An operation takes its register operand already in the vector registers (8 KiB a slice), so the caller
//! decides how long each lives. Each computes in FP32 and rounds after every FP operation, in the order its doc says.
use crate::nn::Chip;
use furiosa_opt_std::prelude::*;

/// How a pass streams the elements of one slice: `Time` flits of the eight-lane `Packet`, split into `Narrow` flits of
/// the four-lane `Half` for the FP units and widened back.
pub trait Flits {
    type Cluster: M;
    type Slice: M;
    type Element: M;
    type Time: M;
    type Packet: M;
    type Narrow: M;
    type Half: M;
}

/// A shape whose passes can stream two operands interleaved along an axis of two: `Pairs` is its time with the two
/// operands innermost.
pub trait Interleaved: Flits {
    type Operands: AxisName;
    type Pairs: M;
}

pub struct Values<S: Flits>(pub DmTensor<f32, Chip, S::Cluster, S::Slice, S::Element>);

pub struct Registers<S: Flits>(pub VrfTensor<f32, Chip, S::Cluster, S::Slice, S::Element>);

/// `values` copied into the vector registers of its slices.
pub fn registers<S: Flits>(device: &mut Device, values: &Values<S>) -> Registers<S> {
    Registers(device.sub.begin(values.0.view()).fetch::<S::Time, S::Packet>().collect::<S::Time, S::Packet>().to_vrf())
}

macro_rules! fp32_pass {
    (
        $device:expr, $src:expr;
        narrow $( .$op:ident ( $($arg:expr),* $(,)? ) )+
        $( ; wide $( .$wop:ident ( $($warg:expr),* $(,)? ) )+ )?
    ) => {
        fp32_pass!($device, $src, TagMode::Zero;
            .vector_narrow_split::<S::Narrow, S::Half>()
            $( .$op ( $($arg),* ) )+
            .vector_widen_concat::<S::Time, S::Packet>()
            $( $( .$wop ( $($warg),* ) )+ )?
        )
    };
    (
        $device:expr, $src:expr, $tag:expr;
        $( .$op:ident $(::< $($t:ty),+ >)? ( $($arg:expr),* $(,)? ) )+
    ) => {
        Values(
            $device
                .main
                .begin($src.0.view())
                .fetch::<S::Time, S::Packet>()
                .collect::<S::Time, S::Packet>()
                .vector_init()
                .vector_intra_slice_tag($tag)
                $( .$op $(::< $($t),+ >)? ( $($arg),* ) )+
                .vector_final()
                .commit_trim::<S::Packet>()
                .commit(),
        )
    };
}

/// `lhs ∘ rhs` for `op` (`AddF`, `SubF` or `MulF(Mul0)`), `rhs` broadcast over the slots it lacks.
pub fn binary<S: Flits, B: Flits<Cluster = S::Cluster, Slice = S::Slice>>(
    device: &mut Device,
    lhs: &Values<S>,
    rhs: &Registers<B>,
    op: FpBinaryOp,
) -> Values<S> {
    fp32_pass!(device, lhs; narrow .vector_fp_binary(op, &rhs.0))
}

/// `lhs ∘ rhs` where `rhs` is loaded into the registers for this pass only.
pub fn with<S: Flits>(device: &mut Device, lhs: &Values<S>, rhs: &Values<S>, op: FpBinaryOp) -> Values<S> {
    let rhs_reg = registers(device, rhs);
    binary(device, lhs, &rhs_reg, op)
}

/// `lhs ∘ rhs` for `op` with both operands streamed together, interleaved on [`Interleaved::Operands`].
pub fn zip<S: Interleaved>(device: &mut Device, lhs: &Values<S>, rhs: &Values<S>, op: FpBinaryOp) -> Values<S> {
    Values(
        device
            .main
            .begin_interleaved::<S::Operands, _, _, _, _, _>(lhs.0.view(), rhs.0.view())
            .fetch::<S::Pairs, S::Packet>()
            .collect::<S::Pairs, S::Packet>()
            .vector_init()
            .vector_intra_slice_unzip::<S::Operands, S::Time>()
            .vector_narrow_split::<S::Narrow, S::Half>()
            .vector_fp_zip(op)
            .vector_widen_concat::<S::Time, S::Packet>()
            .vector_final()
            .commit_trim::<S::Packet>()
            .commit(),
    )
}

/// `(values · scale) · factor`, `factor` an immediate.
pub fn scaled<S: Flits, B: Flits<Cluster = S::Cluster, Slice = S::Slice>>(
    device: &mut Device,
    values: &Values<S>,
    scale: &Registers<B>,
    factor: f32,
) -> Values<S> {
    fp32_pass!(device, values;
        narrow
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &scale.0)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), factor)
    )
}

/// `numerator / denominator`. A pass divides after its other FP operations, so a product and a quotient take two
/// passes.
pub fn divided<S: Flits, B: Flits<Cluster = S::Cluster, Slice = S::Slice>>(
    device: &mut Device,
    numerator: &Values<S>,
    denominator: &Registers<B>,
) -> Values<S> {
    fp32_pass!(device, numerator; narrow .vector_fp_div(&denominator.0))
}

/// `values · scale + offset`, `scale` and `offset` immediates.
pub fn affine<S: Flits>(device: &mut Device, values: &Values<S>, scale: f32, offset: f32) -> Values<S> {
    fp32_pass!(device, values;
        narrow
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
            .vector_fp_binary(FpBinaryOp::AddF, offset)
    )
}

/// `acc · point + coeff`, `coeff` an immediate: one Horner step of a polynomial in `point`.
pub fn horner<S: Flits>(device: &mut Device, acc: &Values<S>, point: &Registers<S>, coeff: f32) -> Values<S> {
    fp32_pass!(device, acc;
        narrow
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &point.0)
            .vector_fp_binary(FpBinaryOp::AddF, coeff)
    )
}

/// `max(values, bound)` or `min(values, bound)`, `bound` an immediate.
pub fn clipped<S: Flits>(device: &mut Device, values: &Values<S>, op: ClipBinaryOpF32, bound: f32) -> Values<S> {
    fp32_pass!(device, values, TagMode::Zero; .vector_clip(op, bound))
}

/// `clamp(values, low, high)`: a `Max` pass, then a `Min` pass.
pub fn clamped<S: Flits>(device: &mut Device, values: &Values<S>, low: f32, high: f32) -> Values<S> {
    let floored = clipped(device, values, ClipBinaryOpF32::Max, low);
    clipped(device, &floored, ClipBinaryOpF32::Min, high)
}

/// `[values > 0]` as 1 or 0, from a comparison tag.
pub fn positive<S: Flits>(device: &mut Device, values: &Values<S>) -> Values<S> {
    fp32_pass!(
        device,
        values,
        TagMode::Comparison([Cmp::Greater(0.0f32), Cmp::False, Cmp::False, Cmp::False]);
        .vector_logic(LogicBinaryOpF32::BitAnd, 0f32)
        .vector_narrow_split::<S::Narrow, S::Half>()
        .vector_fp_binary(
            FpBinaryOp::AddF,
            Branched::imm(TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]), 1f32)
                .imm(TagGuard::all(), 0f32),
        )
        .vector_widen_concat::<S::Time, S::Packet>()
    )
}

/// `torch.sign(values)`: 1, −1 or 0, from two comparison tags.
pub fn sign<S: Flits>(device: &mut Device, values: &Values<S>) -> Values<S> {
    fp32_pass!(
        device,
        values,
        TagMode::Comparison([Cmp::Greater(0.0f32), Cmp::Less(0.0f32), Cmp::False, Cmp::False]);
        .vector_logic(LogicBinaryOpF32::BitAnd, 0f32)
        .vector_narrow_split::<S::Narrow, S::Half>()
        .vector_fp_binary(
            FpBinaryOp::AddF,
            Branched::imm(TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]), 1f32)
                .imm(TagGuard::matches([BitReq::Ignore, BitReq::One, BitReq::Ignore, BitReq::Ignore]), -1f32)
                .imm(TagGuard::all(), 0f32),
        )
        .vector_widen_concat::<S::Time, S::Packet>()
    )
}

/// `sqrt(values)`.
pub fn root<S: Flits>(device: &mut Device, values: &Values<S>) -> Values<S> {
    fp32_pass!(device, values; narrow .vector_fp_unary(FpUnaryOp::Sqrt))
}

/// `sqrt(values) + pad`. Padding slots hold `pad = 1`, so a norm a later pass divides by stays positive there.
pub fn root_plus<S: Flits>(device: &mut Device, values: &Values<S>, pad: &Registers<S>) -> Values<S> {
    fp32_pass!(device, values;
        narrow .vector_fp_unary(FpUnaryOp::Sqrt);
        wide .vector_clip(ClipBinaryOpF32::Add, &pad.0)
    )
}

/// Veltkamp's split `x = high + low` with `C = 4097`: `s = C·x`, `high = s − (s − x)`, `low = x − high`.
fn split<S: Flits>(device: &mut Device, values: &Values<S>) -> (Values<S>, Values<S>) {
    let scaled = affine(device, values, 4097.0, 0.0);
    let diff = with(device, &scaled, values, FpBinaryOp::SubF);
    let high = with(device, &scaled, &diff, FpBinaryOp::SubF);
    let low = with(device, values, &high, FpBinaryOp::SubF);
    (high, low)
}

/// `fma(lhs, rhs, addend)` rounded once, emulated from FP32 passes (Dekker's exact product, TwoSum) to match torch's
/// CPU
/// `cross` and `linalg.norm` bit for bit.
pub fn fused_multiply_add<S: Flits>(
    device: &mut Device,
    lhs: &Values<S>,
    rhs: &Values<S>,
    addend: &Values<S>,
) -> Values<S> {
    let product = FpBinaryOp::MulF(FpMulAlu::Mul0);
    let (lhs_high, lhs_low) = split(device, lhs);
    let (rhs_high, rhs_low) = split(device, rhs);
    let prod = with(device, lhs, rhs, product);
    let err = with(device, &lhs_high, &rhs_high, product);
    let err = with(device, &err, &prod, FpBinaryOp::SubF);
    let err = {
        let term = with(device, &lhs_high, &rhs_low, product);
        with(device, &err, &term, FpBinaryOp::AddF)
    };
    let err = {
        let term = with(device, &lhs_low, &rhs_high, product);
        with(device, &err, &term, FpBinaryOp::AddF)
    };
    let err = {
        let term = with(device, &lhs_low, &rhs_low, product);
        with(device, &err, &term, FpBinaryOp::AddF)
    };
    let sum = with(device, &prod, addend, FpBinaryOp::AddF);
    let addend_approx = with(device, &sum, &prod, FpBinaryOp::SubF);
    let sum_err = {
        let prod_approx = with(device, &sum, &addend_approx, FpBinaryOp::SubF);
        let prod_round = with(device, &prod, &prod_approx, FpBinaryOp::SubF);
        let addend_round = with(device, addend, &addend_approx, FpBinaryOp::SubF);
        with(device, &prod_round, &addend_round, FpBinaryOp::AddF)
    };
    let total_err = with(device, &sum_err, &err, FpBinaryOp::AddF);
    with(device, &sum, &total_err, FpBinaryOp::AddF)
}
