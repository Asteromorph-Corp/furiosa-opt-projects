//! Where each phase of a composition computes, and how a tensor reaches the next phase. Two phases that share a place
//! need no move ([`Stay`]); a copy into the same place is still a DMA in the kernel image.
use crate::nn::Chip;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// Where a phase computes: the clusters and slices its rows spread over, and the rows of one slice.
pub trait Phase {
    type Cluster: M;
    type Slice: M;
    type Rows: M;
}

/// A phase's placement as a layout table writes it.
pub struct Place<Cluster, Slice, Rows>(PhantomData<(Cluster, Slice, Rows)>);

impl<Cluster: M, Slice: M, Rows: M> Phase for Place<Cluster, Slice, Rows> {
    type Cluster = Cluster;
    type Slice = Slice;
    type Rows = Rows;
}

pub type Placed<P, D, Element> =
    DmTensor<D, Chip, <P as Phase>::Cluster, <P as Phase>::Slice, Element>;

pub type RowsIn<P, D, Columns> = Placed<P, D, m![{ <P as Phase>::Rows }, { Columns }]>;

/// A move of a tensor into the placement the next phase reads.
pub trait Relayout<From> {
    type To;

    fn relayout(device: &mut Device, from: From) -> Self::To;
}

/// The next phase computes where this one did, so nothing moves.
pub struct Stay;

impl<From> Relayout<From> for Stay {
    type To = From;

    fn relayout(_: &mut Device, from: From) -> From {
        from
    }
}

/// A DMA into rows of `Columns` in phase `P`.
pub struct Transfer<P, Columns>(PhantomData<(P, Columns)>);

impl<D, Cluster, Slice, Element, P, Columns> Relayout<DmTensor<D, Chip, Cluster, Slice, Element>>
    for Transfer<P, Columns>
where
    D: Scalar,
    Cluster: M,
    Slice: M,
    Element: M,
    P: Phase,
    Columns: M,
{
    type To = RowsIn<P, D, Columns>;

    fn relayout(device: &mut Device, from: DmTensor<D, Chip, Cluster, Slice, Element>) -> Self::To {
        from.to_dm(&mut device.tdma)
    }
}

/// The same bytes with each slice's rows named `Rows`: no data moves, but the kernel image records it.
pub struct Relabel<Rows>(PhantomData<Rows>);

impl<D, Cluster, Slice, Old, Columns, Rows>
    Relayout<DmTensor<D, Chip, Cluster, Slice, m![{ Old }, { Columns }]>> for Relabel<Rows>
where
    D: Scalar,
    Cluster: M,
    Slice: M,
    Old: M,
    Columns: M,
    Rows: M,
{
    type To = DmTensor<D, Chip, Cluster, Slice, m![{ Rows }, { Columns }]>;

    fn relayout(
        _: &mut Device,
        from: DmTensor<D, Chip, Cluster, Slice, m![{ Old }, { Columns }]>,
    ) -> Self::To {
        // SAFETY: the table pairs `Old` and `Rows` only when both lay a slice's rows out in the same order.
        unsafe { from.reshape() }
    }
}

impl<From, First, Second> Relayout<From> for (First, Second)
where
    First: Relayout<From>,
    Second: Relayout<First::To>,
{
    type To = Second::To;

    fn relayout(device: &mut Device, from: From) -> Self::To {
        let middle = First::relayout(device, from);
        Second::relayout(device, middle)
    }
}

/// Where a kernel over tokens puts the token axis `Self`: one token a slice, walked `Chunk` partners at a time.
pub trait TokenSlices: AxisName {
    type Cluster: M;
    type Slice: M;
    type Chunk: Count;
}

pub(crate) type TokenRow<D, Tokens, Features> = DmTensor<
    D,
    Chip,
    <Tokens as TokenSlices>::Cluster,
    <Tokens as TokenSlices>::Slice,
    m![Features],
>;

pub(crate) type PairRow<D, Tokens, Partners, Features> = DmTensor<
    D,
    Chip,
    <Tokens as TokenSlices>::Cluster,
    <Tokens as TokenSlices>::Slice,
    m![Partners, Features],
>;

pub(crate) type PairChunk<D, Tokens, Partners, Features> = DmTensor<
    D,
    Chip,
    <Tokens as TokenSlices>::Cluster,
    <Tokens as TokenSlices>::Slice,
    m![{ Part<Tokens, Partners> }, Features],
>;

pub(crate) type Part<Tokens, Partners> = m![Partners % ({ <Tokens as TokenSlices>::Chunk })];

pub(crate) type ChunkIndex<Tokens, Partners> = m![Partners / ({ <Tokens as TokenSlices>::Chunk })];

pub(crate) type ReadChunk<Tokens, Partners, Features> =
    m![1 # ({ ChunkIndex<Tokens, Partners> }), { Part<Tokens, Partners> }, Features];

pub(crate) type WriteChunk<Tokens, Partners, Features> =
    m![1 #{!} ({ ChunkIndex<Tokens, Partners> }), { Part<Tokens, Partners> }, Features];

pub(crate) type ReadPairs<Tokens, Partners, Features> =
    m![Tokens, 1 # ({ ChunkIndex<Tokens, Partners> }), { Part<Tokens, Partners> }, Features];

pub(crate) type WritePairs<Tokens, Partners, Features> =
    m![Tokens, 1 #{!} ({ ChunkIndex<Tokens, Partners> }), { Part<Tokens, Partners> }, Features];

pub(crate) type ReadTransposed<Tokens, Partners, Features> =
    m![1 # ({ ChunkIndex<Tokens, Partners> }), { Part<Tokens, Partners> }, Tokens, Features];
