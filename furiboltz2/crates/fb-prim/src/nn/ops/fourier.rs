//! Boltz-2's contact encoding features (`boltz/model/modules/trunkv2.py`, `ContactConditioning`): `bf16(cos(2π·x))` of
//! the random Fourier projection `x` under autocast, then masked and shifted into the encoder's input row.
use super::{Lanes, Spread, Time};
use crate::nn::{Chip, Module};
use furiosa_opt_std::prelude::*;

axes![Angles = 2];

/// 2π rounded to FP32.
const TURN: f32 = 6.283_185_5;

/// 1 / 2π rounded to FP32.
const TURNS_PER_RADIAN: f32 = 0.159_154_94;

/// 1.5 · 2²³: an FP32 sum with it rounds the other term to an integer, because its unit in the last place is 1.
const ROUNDING_SHIFT: f32 = 12_582_912.0;

/// `bf16(cos(θ))` of the angles `θ = bf16(2π·x)` of BF16 rows `x`. The vector unit's cosine returns NaN outside about
/// `[−2π, 2π]`, so `θ` first loses its nearest multiple of 2π, `2π · round(θ / 2π)`, in FP32.
pub struct FourierCosine;

impl<'x, Cluster: M, Slice: M, Rows: M, Features: AxisName>
    Module<&'x Spread<bf16, Cluster, Slice, Rows, m![Features]>> for FourierCosine
{
    type Output = Spread<bf16, Cluster, Slice, Rows, m![Features]>;

    fn forward(
        &self,
        device: &mut Device,
        x: &'x Spread<bf16, Cluster, Slice, Rows, m![Features]>,
    ) -> Self::Output {
        let angle = angle(device, x);
        let turns = nearest_turns(device, &angle);
        let turns = turns_in_radians(device, &turns);
        let widened = widened(device, &angle);
        reduced_cosine(device, &widened, &turns)
    }
}

/// `f32(c) · mask + head` in FP32 of BF16 rows `c` and FP32 rows `mask` and `head`, which load into the vector
/// registers first.
pub struct MaskAndShift;

impl<'x, Cluster: M, Slice: M, Rows: M, Features: AxisName>
    Module<(
        &'x Spread<bf16, Cluster, Slice, Rows, m![Features]>,
        &'x Spread<f32, Cluster, Slice, Rows, m![Features]>,
        &'x Spread<f32, Cluster, Slice, Rows, m![Features]>,
    )> for MaskAndShift
{
    type Output = Spread<f32, Cluster, Slice, Rows, m![Features]>;

    fn forward(
        &self,
        device: &mut Device,
        (rows, mask, head): (
            &'x Spread<bf16, Cluster, Slice, Rows, m![Features]>,
            &'x Spread<f32, Cluster, Slice, Rows, m![Features]>,
            &'x Spread<f32, Cluster, Slice, Rows, m![Features]>,
        ),
    ) -> Self::Output {
        let mask = registers::<Rows, Features, _, _>(device, mask);
        let head = registers::<Rows, Features, _, _>(device, head);
        device
            .main
            .begin(rows.view())
            .fetch::<m![{ Rows }, Features / 16], m![Features % 16]>()
            .fetch_cast::<f32>()
            .collect::<Time<Rows, Features>, Lanes<Features>>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Rows }, Features / 4], m![Features % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &mask)
            .vector_fp_binary(FpBinaryOp::AddF, &head)
            .vector_widen_concat::<Time<Rows, Features>, Lanes<Features>>()
            .vector_final()
            .commit_trim::<Lanes<Features>>()
            .commit()
    }
}

fn angle<Cluster: M, Slice: M, Rows: M, Features: AxisName>(
    device: &mut Device,
    x: &Spread<bf16, Cluster, Slice, Rows, m![Features]>,
) -> Spread<bf16, Cluster, Slice, Rows, m![Features]> {
    device
        .main
        .begin(x.view())
        .fetch::<m![{ Rows }, Features / 16], m![Features % 16]>()
        .fetch_cast::<f32>()
        .collect::<Time<Rows, Features>, Lanes<Features>>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Rows }, Features / 4], m![Features % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), TURN)
        .vector_widen_concat::<Time<Rows, Features>, Lanes<Features>>()
        .vector_final()
        .cast::<bf16, m![Features % 8 # 16]>()
        .commit_trim::<Lanes<Features>>()
        .commit()
}

/// `θ / 2π + 1.5 · 2²³` in FP32: the nearest whole number of turns, offset by the rounding shift.
fn nearest_turns<Cluster: M, Slice: M, Rows: M, Features: AxisName>(
    device: &mut Device,
    angle: &Spread<bf16, Cluster, Slice, Rows, m![Features]>,
) -> Spread<f32, Cluster, Slice, Rows, m![Features]> {
    device
        .main
        .begin(angle.view())
        .fetch::<m![{ Rows }, Features / 16], m![Features % 16]>()
        .fetch_cast::<f32>()
        .collect::<Time<Rows, Features>, Lanes<Features>>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Rows }, Features / 4], m![Features % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), TURNS_PER_RADIAN)
        .vector_fp_binary(FpBinaryOp::AddF, ROUNDING_SHIFT)
        .vector_widen_concat::<Time<Rows, Features>, Lanes<Features>>()
        .vector_final()
        .commit_trim::<Lanes<Features>>()
        .commit()
}

/// `(t − 1.5 · 2²³) · 2π` in FP32: the shifted turns back to radians.
fn turns_in_radians<Cluster: M, Slice: M, Rows: M, Features: AxisName>(
    device: &mut Device,
    turns: &Spread<f32, Cluster, Slice, Rows, m![Features]>,
) -> Spread<f32, Cluster, Slice, Rows, m![Features]> {
    device
        .main
        .begin(turns.view())
        .fetch::<Time<Rows, Features>, Lanes<Features>>()
        .collect::<Time<Rows, Features>, Lanes<Features>>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Rows }, Features / 4], m![Features % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, ROUNDING_SHIFT)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), TURN)
        .vector_widen_concat::<Time<Rows, Features>, Lanes<Features>>()
        .vector_final()
        .commit_trim::<Lanes<Features>>()
        .commit()
}

/// `f32(θ)` through the sub context, so the main context's next pass can read it beside the turns.
fn widened<Cluster: M, Slice: M, Rows: M, Features: AxisName>(
    device: &mut Device,
    angle: &Spread<bf16, Cluster, Slice, Rows, m![Features]>,
) -> Spread<f32, Cluster, Slice, Rows, m![Features]> {
    device
        .sub
        .begin(angle.view())
        .fetch::<m![{ Rows }, Features / 16], m![Features % 16]>()
        .fetch_cast::<f32>()
        .collect::<Time<Rows, Features>, Lanes<Features>>()
        .commit_trim::<Lanes<Features>>()
        .commit()
}

/// `bf16(cos(θ − turns))`, both FP32 operands read as one interleaved stream.
fn reduced_cosine<Cluster: M, Slice: M, Rows: M, Features: AxisName>(
    device: &mut Device,
    angle: &Spread<f32, Cluster, Slice, Rows, m![Features]>,
    turns: &Spread<f32, Cluster, Slice, Rows, m![Features]>,
) -> Spread<bf16, Cluster, Slice, Rows, m![Features]> {
    device
        .main
        .begin_interleaved::<Angles, _, _, _, _, _>(angle.view(), turns.view())
        .fetch::<m![{ Rows }, Features / 8, Angles], m![Features % 8]>()
        .collect::<m![{ Rows }, Features / 8, Angles], m![Features % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Angles, m![{ Rows }, Features / 8]>()
        .vector_narrow_split::<m![{ Rows }, Features / 4], m![Features % 4]>()
        .vector_fp_zip(FpBinaryOp::SubF)
        .vector_fp_unary(FpUnaryOp::Cos)
        .vector_widen_concat::<Time<Rows, Features>, Lanes<Features>>()
        .vector_final()
        .cast::<bf16, m![Features % 8 # 16]>()
        .commit_trim::<Lanes<Features>>()
        .commit()
}

fn registers<Rows: M, Features: AxisName, Cluster: M, Slice: M>(
    device: &mut Device,
    rows: &Spread<f32, Cluster, Slice, Rows, m![Features]>,
) -> VrfTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Features]> {
    super::registers::<Time<Rows, Features>, Lanes<Features>, _, _, _, _>(device, rows.view())
}
