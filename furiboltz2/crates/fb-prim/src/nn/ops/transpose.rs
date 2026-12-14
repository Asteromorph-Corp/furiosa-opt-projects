//! `[Rows, Columns]` to `[Columns, Rows]` of BF16 values on the transpose engine, four rows at a time.
use crate::nn::{Chip, Module};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// The transpose `y[c, r] = x[r, c]` of the `[Rows, Columns]` BF16 values each slice holds; it rounds nothing.
pub struct Transpose<Rows, Columns> {
    axes: PhantomData<(Rows, Columns)>,
}

impl<Rows, Columns> Transpose<Rows, Columns> {
    pub fn new() -> Self {
        Self { axes: PhantomData }
    }
}

impl<'x, Cluster: M, Slice: M, Rows: AxisName, Columns: AxisName>
    Module<&'x DmTensor<bf16, Chip, Cluster, Slice, m![Rows, Columns]>>
    for Transpose<Rows, Columns>
{
    type Output = DmTensor<bf16, Chip, Cluster, Slice, m![Columns, Rows]>;

    fn forward(
        &self,
        device: &mut Device,
        x: &'x DmTensor<bf16, Chip, Cluster, Slice, m![Rows, Columns]>,
    ) -> Self::Output {
        device
            .sub
            .begin(x.view())
            .fetch::<m![Rows / 4, Columns / 8, Rows % 4], m![Columns % 8]>()
            .collect::<m![Rows / 4, Columns / 8, Rows % 4], m![Columns % 8 # 16]>()
            .transpose::<m![Rows / 4, Columns / 8, Columns % 8], m![Rows % 4 # 16]>()
            .commit_trim::<m![Rows % 4]>()
            .commit()
    }
}
