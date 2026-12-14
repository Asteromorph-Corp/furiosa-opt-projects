//! The FP32 residual stream of a Pairformer track as one flat HBM tensor, and `x + f32(u)`, the add of a BF16
//! update to it, rounded once to FP32 and stored as a fresh tensor.
//!
//! A kernel picks how much of the stream sits in DM at once: [`Whole`], [`Chunks`] (whole in DM, added in chunks that
//! fit the vector registers) or [`Tiles`] (for a stream larger than DM).
use crate::nn::ops::add::{add_update, add_update_in_chunks};
use crate::nn::{Chip, Module};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

pub type Stream<Values> = HbmTensor<f32, Chip, m![Values]>;

pub type Update<Values> = HbmTensor<bf16, Chip, m![Values]>;

/// The whole stream in DM: each slice loads its values as `Addressed` and adds them as one run `Run`.
pub struct Whole<Cluster, Slice, Addressed, Run>(pub PhantomData<(Cluster, Slice, Addressed, Run)>);

/// The whole stream in DM as [`Whole`], added `Chunk` values at a time (such as `m![Run % 256]`, indexed by `Index`).
pub struct Chunks<Cluster, Slice, Addressed, Run, Index, Chunk>(
    pub PhantomData<(Cluster, Slice, Addressed, Run, Index, Chunk)>,
);

/// The stream in tiles `Index` of `Tile` values (such as `m![Values % 131072]`), `Run` values of each tile a slice.
pub struct Tiles<Cluster, Slice, Index, Tile, Run>(
    pub PhantomData<(Cluster, Slice, Index, Tile, Run)>,
);

impl<'x, Values, Cluster, Slice, Addressed, Run> Module<(&'x Stream<Values>, &'x Update<Values>)>
    for Whole<Cluster, Slice, Addressed, Run>
where
    Values: AxisName,
    Cluster: M,
    Slice: M,
    Addressed: M,
    Run: AxisName,
{
    type Output = Stream<Values>;

    fn forward(
        &self,
        device: &mut Device,
        (stream, update): (&'x Stream<Values>, &'x Update<Values>),
    ) -> Self::Output {
        let stream: DmTensor<f32, Chip, Cluster, Slice, Addressed> = stream.to_dm(&mut device.tdma);
        let update: DmTensor<bf16, Chip, Cluster, Slice, Addressed> =
            update.to_dm(&mut device.tdma);
        // SAFETY: `Addressed` and `Run` name a slice's values in the same order.
        let stream: DmTensor<f32, Chip, Cluster, Slice, m![Run]> = unsafe { stream.reshape() };
        // SAFETY: as above.
        let update: DmTensor<bf16, Chip, Cluster, Slice, m![Run]> = unsafe { update.reshape() };
        let sum: DmTensor<f32, Chip, Cluster, Slice, m![Run]> =
            add_update::<m![Run], Run, _, _, _, _>(device, stream.view(), update.view());
        // SAFETY: as above.
        let sum: DmTensor<f32, Chip, Cluster, Slice, Addressed> = unsafe { sum.reshape() };
        sum.to_hbm(&mut device.tdma)
    }
}

impl<'x, Values, Cluster, Slice, Addressed, Run, Index, Chunk>
    Module<(&'x Stream<Values>, &'x Update<Values>)>
    for Chunks<Cluster, Slice, Addressed, Run, Index, Chunk>
where
    Values: AxisName,
    Cluster: M,
    Slice: M,
    Addressed: M,
    Run: AxisName,
    Index: M + Count,
    Chunk: M,
{
    type Output = Stream<Values>;

    fn forward(
        &self,
        device: &mut Device,
        (stream, update): (&'x Stream<Values>, &'x Update<Values>),
    ) -> Self::Output {
        let stream: DmTensor<f32, Chip, Cluster, Slice, Addressed> = stream.to_dm(&mut device.tdma);
        let update: DmTensor<bf16, Chip, Cluster, Slice, Addressed> =
            update.to_dm(&mut device.tdma);
        // SAFETY: `Addressed` and `Run` name a slice's values in the same order.
        let stream: DmTensor<f32, Chip, Cluster, Slice, m![Run]> = unsafe { stream.reshape() };
        // SAFETY: as above.
        let update: DmTensor<bf16, Chip, Cluster, Slice, m![Run]> = unsafe { update.reshape() };
        let sum = add_update_in_chunks::<Index, Chunk, Run, _, _>(device, &stream, &update);
        // SAFETY: as above.
        let sum: DmTensor<f32, Chip, Cluster, Slice, Addressed> = unsafe { sum.reshape() };
        sum.to_hbm(&mut device.tdma)
    }
}

impl<'x, Values, Cluster, Slice, Index, Tile, Run> Module<(&'x Stream<Values>, &'x Update<Values>)>
    for Tiles<Cluster, Slice, Index, Tile, Run>
where
    Values: AxisName,
    Cluster: M,
    Slice: M,
    Index: M + Count,
    Tile: M,
    Run: M,
{
    type Output = Stream<Values>;

    fn forward(
        &self,
        device: &mut Device,
        (stream, update): (&'x Stream<Values>, &'x Update<Values>),
    ) -> Self::Output {
        let mut sum = Stream::<Values>::new();
        for tile in 0..<Index as M>::SIZE {
            let stream: DmTensor<f32, Chip, Cluster, Slice, Run> = stream
                .view()
                .tile::<Index, 1, m![1 # ({ Index }), { Tile }]>(tile)
                .to_dm(&mut device.tdma);
            let update: DmTensor<bf16, Chip, Cluster, Slice, Run> = update
                .view()
                .tile::<Index, 1, m![1 # ({ Index }), { Tile }]>(tile)
                .to_dm(&mut device.tdma);
            let tile_sum: DmTensor<f32, Chip, Cluster, Slice, Run> =
                add_update::<Run, Values, _, _, _, _>(device, stream.view(), update.view());
            tile_sum.view().to_hbm_view(
                &mut device.tdma,
                sum.view_mut()
                    .tile::<Index, 1, m![1 #{!} ({ Index }), { Tile }]>(tile),
            );
        }
        sum
    }
}
