//! `bf16(silu(bf16(x · gateᵀ)) * bf16(x · upᵀ))` for each row: the gated feed-forward of Boltz-2's transition.
use super::linear::{Linear, OnePass};
use super::Spread;
use crate::nn::{Chip, Module};
use furiosa_opt_std::prelude::*;

axes![Operands = 2];

/// The gate and up projections of a SwiGLU feed-forward, their weights `[Units, Features]` staged in DM: the
/// `Units` hidden units each slice computes for its rows.
pub(crate) struct SwiGlu<Weight> {
    gate: Linear<Weight, OnePass>,
    up: Linear<Weight, OnePass>,
}

impl<Weight> SwiGlu<Weight> {
    pub(crate) fn new(gate: Weight, up: Weight) -> Self {
        Self {
            gate: Linear::new(gate),
            up: Linear::new(up),
        }
    }
}

impl<'x, Features: M, Units: M, Cluster: M, Slice: M, Rows: M>
    Module<&'x Spread<bf16, Cluster, Slice, Rows, Features>>
    for SwiGlu<DmTensor<bf16, Chip, Cluster, Slice, m![{ Units }, { Features }]>>
{
    type Output = Spread<bf16, Cluster, Slice, Rows, Units>;

    fn forward(
        &self,
        device: &mut Device,
        rows: &'x Spread<bf16, Cluster, Slice, Rows, Features>,
    ) -> Self::Output {
        let gate = self.gate.forward(device, rows);
        let up = self.up.forward(device, rows);
        let activated = silu(device, &gate);
        product(device, &activated, &up)
    }
}

/// `bf16(x * sigmoid(x))` of each value, in FP32 with `x` held in the stash and rounded once.
fn silu<Units: M, Cluster: M, Slice: M, Rows: M>(
    device: &mut Device,
    gate: &Spread<bf16, Cluster, Slice, Rows, Units>,
) -> Spread<bf16, Cluster, Slice, Rows, Units> {
    device
        .main
        .begin(gate.view())
        .fetch::<m![{ Rows }, { Units } / 16], m![{ Units } % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Rows }, { Units } / 8], m![{ Units } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Rows }, { Units } / 4], m![{ Units } % 4]>()
        .vector_stash()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_widen_concat::<m![{ Rows }, { Units } / 8], m![{ Units } % 8]>()
        .vector_final()
        .cast::<bf16, m![{ Units } % 8 # 16]>()
        .commit_trim::<m![{ Units } % 8]>()
        .commit()
}

/// `bf16(a * b)` of each pair of values, multiplied in FP32 and rounded once.
fn product<Units: M, Cluster: M, Slice: M, Rows: M>(
    device: &mut Device,
    activated: &Spread<bf16, Cluster, Slice, Rows, Units>,
    up: &Spread<bf16, Cluster, Slice, Rows, Units>,
) -> Spread<bf16, Cluster, Slice, Rows, Units> {
    device
        .main
        .begin_interleaved::<Operands, _, _, _, _, _>(activated.view(), up.view())
        .fetch::<m![{ Rows }, { Units } / 16, Operands], m![{ Units } % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Rows }, { Units } / 16, Operands, { Units } % 16 / 8], m![{ Units } % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Operands, m![{ Rows }, { Units } / 8]>()
        .vector_narrow_split::<m![{ Rows }, { Units } / 4], m![{ Units } % 4]>()
        .vector_fp_zip(FpBinaryOp::MulF(FpMulAlu::Mul1))
        .vector_widen_concat::<m![{ Rows }, { Units } / 8], m![{ Units } % 8]>()
        .vector_final()
        .cast::<bf16, m![{ Units } % 8 # 16]>()
        .commit_trim::<m![{ Units } % 8]>()
        .commit()
}
