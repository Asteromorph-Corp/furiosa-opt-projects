//! Whole rows from DM to a fresh HBM tensor, unrounded.
use crate::nn::{Chip, Module};
use furiosa_opt_std::prelude::*;

/// The store of a tensor whose slices each hold whole rows into a fresh `[Tokens, Features]` HBM tensor. It writes
/// an allocated tensor: `DmTensor::to_hbm`, whose output address the backend assigns, compiles to another image.
pub struct Store;

impl<D, Tokens, Features, Cluster, Slice>
    Module<DmTensor<D, Chip, Cluster, Slice, m![Tokens / Tokens, Features]>> for Store
where
    D: MaterializableScalar,
    Tokens: AxisName,
    Features: AxisName,
    Cluster: M,
    Slice: M,
{
    type Output = HbmTensor<D, Chip, m![Tokens, Features]>;

    fn forward(
        &self,
        device: &mut Device,
        rows: DmTensor<D, Chip, Cluster, Slice, m![Tokens / Tokens, Features]>,
    ) -> Self::Output {
        let mut output = HbmTensor::new();
        rows.view().to_hbm_view(&mut device.tdma, output.view_mut());
        output
    }
}
