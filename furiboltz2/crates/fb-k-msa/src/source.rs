//! How the deep MSA compositions read their HBM inputs: weights and LayerNorm vectors staged whole into DM, and the MSA
//! state tile by tile; each kernel keeps its own reads because a copy from a tensor or a view, and a relabel, are image
//! ops.
use core::marker::PhantomData;
use fb_prim::nn::{AllClusters, AllSlices, Chip};
use furiosa_opt_std::prelude::*;

/// An HBM tensor, or a view of one, that a composition copies into DM.
pub trait Source<D: MaterializableScalar, Element: M> {
    fn copy<Cluster: M, Slice: M>(self, device: &mut Device) -> DmTensor<D, Chip, Cluster, Slice, Element>;
}

impl<D: MaterializableScalar, Element: M> Source<D, Element> for &HbmTensor<D, Chip, Element> {
    fn copy<Cluster: M, Slice: M>(self, device: &mut Device) -> DmTensor<D, Chip, Cluster, Slice, Element> {
        self.to_dm(&mut device.tdma)
    }
}

impl<D: MaterializableScalar, Element: M> Source<D, Element> for HbmTensorView<'_, D, Chip, Element> {
    fn copy<Cluster: M, Slice: M>(self, device: &mut Device) -> DmTensor<D, Chip, Cluster, Slice, Element> {
        self.to_dm(&mut device.tdma)
    }
}

/// How a tensor reaches the DM of every slice of a placement.
pub trait Staging {
    fn stage<D, Cluster, Slice, Element, From>(
        device: &mut Device,
        source: From,
    ) -> DmTensor<D, Chip, Cluster, Slice, Element>
    where
        D: MaterializableScalar,
        Cluster: M,
        Slice: M,
        Element: M,
        From: Source<D, Element>;
}

pub struct CopyInto;

impl Staging for CopyInto {
    fn stage<D, Cluster, Slice, Element, From>(
        device: &mut Device,
        source: From,
    ) -> DmTensor<D, Chip, Cluster, Slice, Element>
    where
        D: MaterializableScalar,
        Cluster: M,
        Slice: M,
        Element: M,
        From: Source<D, Element>,
    {
        source.copy(device)
    }
}

/// One DMA into every slice of the chip under anonymous broadcasts, then a relabel to the placement's names: 0.10.0
/// refuses a broadcast DMA straight into a placement whose slices are built from sub-axes the source lacks (vISA
/// `prev != sub_shape`).
pub struct CopyEverywhere;

impl Staging for CopyEverywhere {
    fn stage<D, Cluster, Slice, Element, From>(
        device: &mut Device,
        source: From,
    ) -> DmTensor<D, Chip, Cluster, Slice, Element>
    where
        D: MaterializableScalar,
        Cluster: M,
        Slice: M,
        Element: M,
        From: Source<D, Element>,
    {
        let everywhere = source.copy::<AllClusters, AllSlices>(device);
        // SAFETY: every slice holds the whole tensor under both names.
        unsafe { everywhere.reshape() }
    }
}

/// One tile of `Tile` MSA rows of every query of `[Msa, Query, Features]`, as a tile view reads it.
pub type MsaTile<Msa, Query, Features, Tile> =
    m![1 # ({ m![Msa / ({ Tile })] }), Msa % ({ Tile }), Query, Features];

/// The MSA state `[Msa, Query, Features]` in HBM, read one tile of MSA rows at a time.
pub trait MsaTiles {
    type Msa: AxisName;
    type Query: AxisName;
    type Features: AxisName;

    fn msa_tile<Tile: Count>(
        &self,
        index: usize,
    ) -> HbmTensorView<'_, f32, Chip, MsaTile<Self::Msa, Self::Query, Self::Features, Tile>>;
}

/// A state `[Msa, Tokens, Features]` as the kernel receives it, its tokens read as the queries `Query`.
pub struct Relabeled<'x, Msa: AxisName, Tokens: AxisName, Query, Features: AxisName> {
    state: &'x HbmTensor<f32, Chip, m![Msa, Tokens, Features]>,
    query: PhantomData<Query>,
}

impl<'x, Msa: AxisName, Tokens: AxisName, Query, Features: AxisName> Relabeled<'x, Msa, Tokens, Query, Features> {
    pub fn new(state: &'x HbmTensor<f32, Chip, m![Msa, Tokens, Features]>) -> Self {
        Self {
            state,
            query: PhantomData,
        }
    }
}

impl<Msa: AxisName, Tokens: AxisName, Query: AxisName, Features: AxisName> MsaTiles
    for Relabeled<'_, Msa, Tokens, Query, Features>
{
    type Msa = Msa;
    type Query = Query;
    type Features = Features;

    fn msa_tile<Tile: Count>(&self, index: usize) -> HbmTensorView<'_, f32, Chip, MsaTile<Msa, Query, Features, Tile>> {
        // SAFETY: the tokens are the queries, in the same order.
        unsafe { self.state.view().reshape::<Chip, m![Msa, Query, Features]>() }
            .tile::<m![Msa / ({ Tile })], 1, MsaTile<Msa, Query, Features, Tile>>(index)
    }
}

/// A view of a state already relabeled `[Msa, Query, Features]`.
impl<Msa: AxisName, Query: AxisName, Features: AxisName> MsaTiles for HbmTensorView<'_, f32, Chip, m![Msa, Query, Features]> {
    type Msa = Msa;
    type Query = Query;
    type Features = Features;

    fn msa_tile<Tile: Count>(&self, index: usize) -> HbmTensorView<'_, f32, Chip, MsaTile<Msa, Query, Features, Tile>> {
        (*self).tile::<m![Msa / ({ Tile })], 1, MsaTile<Msa, Query, Features, Tile>>(index)
    }
}
