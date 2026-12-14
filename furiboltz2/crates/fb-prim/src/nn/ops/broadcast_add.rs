//! `f32(bf16(f32(a) + f32(b)))` of two BF16 vectors: one FP32 add, rounded to BF16 once and held as FP32.
use crate::nn::{Chip, Module};
use furiosa_opt_std::prelude::*;

axes![Operands = 2];

/// The BF16-rounded sum of two `[Features]` BF16 vectors, widened back to FP32 for a residual stream: the MSA
/// module's first state, each MSA row plus the projected single.
pub struct BroadcastAdd;

impl<'x, Cluster: M, Slice: M, Features: AxisName>
    Module<(
        &'x DmTensor<bf16, Chip, Cluster, Slice, m![Features]>,
        &'x DmTensor<bf16, Chip, Cluster, Slice, m![Features]>,
    )> for BroadcastAdd
{
    type Output = DmTensor<f32, Chip, Cluster, Slice, m![Features]>;

    fn forward(
        &self,
        device: &mut Device,
        (a, b): (
            &'x DmTensor<bf16, Chip, Cluster, Slice, m![Features]>,
            &'x DmTensor<bf16, Chip, Cluster, Slice, m![Features]>,
        ),
    ) -> Self::Output {
        let sum: DmTensor<bf16, Chip, Cluster, Slice, m![Features]> = device
            .main
            .begin_interleaved::<Operands, _, _, _, _, _>(a.view(), b.view())
            .fetch::<m![Features / 16, Operands], m![Features % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Features / 16, Operands, Features % 16 / 8], m![Features % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<Operands, m![Features / 8]>()
            .vector_narrow_split::<m![Features / 4], m![Features % 4]>()
            .vector_fp_zip(FpBinaryOp::AddF)
            .vector_widen_concat::<m![Features / 8], m![Features % 8]>()
            .vector_final()
            .cast::<bf16, m![Features % 8 # 16]>()
            .commit_trim::<m![Features % 8]>()
            .commit();
        device
            .main
            .begin(sum.view())
            .fetch::<m![Features / 16], m![Features % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Features / 8], m![Features % 8]>()
            .commit_trim::<m![Features % 8]>()
            .commit()
    }
}
