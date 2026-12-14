//! `bf16(x)` of FP32 values, rounded once to nearest even.
use super::{Lanes, Spread, Time};
use crate::nn::{Chip, Module};
use furiosa_opt_std::prelude::*;

/// The BF16 rounding of each FP32 value, rows of `Features` in each slice or one row of them.
pub struct Cast;

impl<'x, Cluster: M, Slice: M, Rows: M, Features: AxisName>
    Module<&'x Spread<f32, Cluster, Slice, Rows, m![Features]>> for Cast
{
    type Output = Spread<bf16, Cluster, Slice, Rows, m![Features]>;

    fn forward(
        &self,
        device: &mut Device,
        rows: &'x Spread<f32, Cluster, Slice, Rows, m![Features]>,
    ) -> Self::Output {
        device
            .main
            .begin(rows.view())
            .fetch::<Time<Rows, Features>, Lanes<Features>>()
            .collect::<Time<Rows, Features>, Lanes<Features>>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .cast::<bf16, m![Features % 8 # 16]>()
            .commit_trim::<Lanes<Features>>()
            .commit()
    }
}

impl<'x, Cluster: M, Slice: M, Features: AxisName>
    Module<&'x DmTensor<f32, Chip, Cluster, Slice, m![Features]>> for Cast
{
    type Output = DmTensor<bf16, Chip, Cluster, Slice, m![Features]>;

    fn forward(
        &self,
        device: &mut Device,
        row: &'x DmTensor<f32, Chip, Cluster, Slice, m![Features]>,
    ) -> Self::Output {
        device
            .main
            .begin(row.view())
            .fetch::<m![Features / 8], Lanes<Features>>()
            .collect::<m![Features / 8], Lanes<Features>>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .cast::<bf16, m![Features % 8 # 16]>()
            .commit_trim::<Lanes<Features>>()
            .commit()
    }
}
