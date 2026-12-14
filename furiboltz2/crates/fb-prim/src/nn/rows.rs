//! Row-wise blocks over a `[Rows, Features]` tensor in HBM: a leaf op run on every row ([`Rowwise`]), such as a
//! LayerNorm ([`RowNorm`]) or a projection ([`RowProjection`]). The rows reach DM as [`Whole`], [`InTiles`],
//! [`OneTile`] or [`Selected`] says; a tensor under another name is read as its rows `[sequence · token, channel]`.
use crate::nn::layout::{Phase, Placed, RowsIn};
use crate::nn::ops::{
    BiasedOutputChunks, Direct, KeepsFp32, LayerNorm, Linear, OutputChunks, ToBf16, Unrounded,
};
use crate::nn::{Chip, Module};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// Every row in DM at once, the output stored as a fresh tensor.
pub struct Whole;

/// Tiles of `Tile` rows (such as `m![8192]`), each loaded, computed and stored into its place in turn.
pub struct InTiles<Tile>(PhantomData<Tile>);

/// One tile of `Tile` rows that holds every row, at the constant index 0: 0.10.0 refuses a run-time index into one
/// tile.
pub struct OneTile<Tile>(PhantomData<Tile>);

/// `Walk` with its tile index `if Rows == Tile { 0 } else { tile }`; the comparison is part of the kernel image.
pub struct Selected<Walk>(PhantomData<Walk>);

/// Where the rows `Self` of `Features` compute when they reach DM as `Walk` says.
pub trait RowLayout<Features: AxisName, Walk>: AxisName {
    type Place: Phase;
}

type TileIndex<Rows, Tile> = m![Rows / ({ Tile })];

type ReadTile<Rows, Tile, Features> =
    m![1 # ({ TileIndex<Rows, Tile> }), Rows % ({ Tile }), Features];

type WriteTile<Rows, Tile, Features> =
    m![1 #{!} ({ TileIndex<Rows, Tile> }), Rows % ({ Tile }), Features];

type Placement<Rows, Features, Walk, D, Columns = Features> =
    RowsIn<<Rows as RowLayout<Features, Walk>>::Place, D, m![Columns]>;

/// `op` on every row of `Features`, the rows placed as `Rows`' table says for `Walk`. The input may name the same
/// row-major values otherwise; the output is the rows `[Rows, Outputs]`.
pub struct Rowwise<Op, Rows, Features, Walk> {
    op: Op,
    walk: PhantomData<(Rows, Features, Walk)>,
}

impl<Op, Rows, Features, Walk> Rowwise<Op, Rows, Features, Walk> {
    pub fn of(op: Op) -> Self {
        Self {
            op,
            walk: PhantomData,
        }
    }
}

/// A tensor read as the rows `[Rows, Features]` of its row-major values: the relabel of its HBM view is an op of the
/// kernel.
pub struct AsRows<'a, D: MaterializableScalar, Input: M, Rows, Features>(
    &'a HbmTensor<D, Chip, Input>,
    PhantomData<(Rows, Features)>,
);

impl<'a, D: MaterializableScalar, Input: M, Rows, Features> AsRows<'a, D, Input, Rows, Features> {
    pub fn new(tensor: &'a HbmTensor<D, Chip, Input>) -> Self {
        Self(tensor, PhantomData)
    }
}

impl<D: MaterializableScalar, Input: M, Rows, Features> Clone for AsRows<'_, D, Input, Rows, Features> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: MaterializableScalar, Input: M, Rows, Features> Copy for AsRows<'_, D, Input, Rows, Features> {}

/// How the rows `[Rows, Features]` of a tensor in HBM reach DM.
pub trait RowSource: Copy {
    type Element: MaterializableScalar;
    type Rows: AxisName;
    type Features: AxisName;

    fn load<Cluster: M, Slice: M, Element: M>(
        self,
        device: &mut Device,
    ) -> DmTensor<Self::Element, Chip, Cluster, Slice, Element>;

    fn load_tile<Tile: Count, Cluster: M, Slice: M, Element: M>(
        self,
        device: &mut Device,
        tile: usize,
    ) -> DmTensor<Self::Element, Chip, Cluster, Slice, Element>;

    fn load_only_tile<Tile: Count, Cluster: M, Slice: M, Element: M>(
        self,
        device: &mut Device,
    ) -> DmTensor<Self::Element, Chip, Cluster, Slice, Element>;
}

impl<D: MaterializableScalar, Rows: AxisName, Features: AxisName> RowSource for &HbmTensor<D, Chip, m![Rows, Features]> {
    type Element = D;
    type Rows = Rows;
    type Features = Features;

    fn load<Cluster: M, Slice: M, Element: M>(self, device: &mut Device) -> DmTensor<D, Chip, Cluster, Slice, Element> {
        self.to_dm(&mut device.tdma)
    }

    fn load_tile<Tile: Count, Cluster: M, Slice: M, Element: M>(
        self,
        device: &mut Device,
        tile: usize,
    ) -> DmTensor<D, Chip, Cluster, Slice, Element> {
        self.view()
            .tile::<TileIndex<Rows, Tile>, 1, ReadTile<Rows, Tile, Features>>(tile)
            .to_dm(&mut device.tdma)
    }

    fn load_only_tile<Tile: Count, Cluster: M, Slice: M, Element: M>(
        self,
        device: &mut Device,
    ) -> DmTensor<D, Chip, Cluster, Slice, Element> {
        self.view()
            .tile::<TileIndex<Rows, Tile>, 1, ReadTile<Rows, Tile, Features>>(0)
            .to_dm(&mut device.tdma)
    }
}

impl<D: MaterializableScalar, Input: M, Rows: AxisName, Features: AxisName> RowSource
    for AsRows<'_, D, Input, Rows, Features>
{
    type Element = D;
    type Rows = Rows;
    type Features = Features;

    fn load<Cluster: M, Slice: M, Element: M>(self, device: &mut Device) -> DmTensor<D, Chip, Cluster, Slice, Element> {
        // SAFETY: the tensor holds `[Rows, Features]` in row-major order under its own name.
        unsafe { self.0.view().reshape::<Chip, m![Rows, Features]>() }.to_dm(&mut device.tdma)
    }

    fn load_tile<Tile: Count, Cluster: M, Slice: M, Element: M>(
        self,
        device: &mut Device,
        tile: usize,
    ) -> DmTensor<D, Chip, Cluster, Slice, Element> {
        // SAFETY: as in `load`.
        unsafe { self.0.view().reshape::<Chip, m![Rows, Features]>() }
            .tile::<TileIndex<Rows, Tile>, 1, ReadTile<Rows, Tile, Features>>(tile)
            .to_dm(&mut device.tdma)
    }

    fn load_only_tile<Tile: Count, Cluster: M, Slice: M, Element: M>(
        self,
        device: &mut Device,
    ) -> DmTensor<D, Chip, Cluster, Slice, Element> {
        // SAFETY: as in `load`.
        unsafe { self.0.view().reshape::<Chip, m![Rows, Features]>() }
            .tile::<TileIndex<Rows, Tile>, 1, ReadTile<Rows, Tile, Features>>(0)
            .to_dm(&mut device.tdma)
    }
}

impl<Op, Source, E, Rows, Features, Outputs> Module<Source>
    for Rowwise<Op, Rows, Features, Whole>
where
    E: MaterializableScalar,
    Source: RowSource<Rows = Rows, Features = Features>,
    Rows: RowLayout<Features, Whole>,
    Features: AxisName,
    Outputs: AxisName,
    Op: for<'a> Module<
            &'a Placement<Rows, Features, Whole, Source::Element>,
            Output = Placement<Rows, Features, Whole, E, Outputs>,
        >,
{
    type Output = HbmTensor<E, Chip, m![Rows, Outputs]>;

    fn forward(&self, device: &mut Device, input: Source) -> Self::Output {
        let rows: Placement<Rows, Features, Whole, Source::Element> =
            input.load(device);
        let output = self.op.forward(device, &rows);
        output.to_hbm::<m![Rows, Outputs]>(&mut device.tdma)
    }
}

impl<Op, Source, E, Rows, Features, Outputs, Tile> Module<Source>
    for Rowwise<Op, Rows, Features, InTiles<Tile>>
where
    E: MaterializableScalar,
    Source: RowSource<Rows = Rows, Features = Features>,
    Rows: RowLayout<Features, InTiles<Tile>>,
    Features: AxisName,
    Outputs: AxisName,
    Tile: Count,
    Op: for<'a> Module<
            &'a Placement<Rows, Features, InTiles<Tile>, Source::Element>,
            Output = Placement<Rows, Features, InTiles<Tile>, E, Outputs>,
        >,
{
    type Output = HbmTensor<E, Chip, m![Rows, Outputs]>;

    fn forward(&self, device: &mut Device, input: Source) -> Self::Output {
        let mut output: Self::Output = HbmTensor::new();
        for tile in 0..Rows::SIZE / <Tile as M>::SIZE {
            let rows: Placement<Rows, Features, InTiles<Tile>, Source::Element> =
                input.load_tile::<Tile, _, _, _>(device, tile);
            let rows = self.op.forward(device, &rows);
            rows.view().to_hbm_view(
                &mut device.tdma,
                output
                    .view_mut()
                    .tile::<TileIndex<Rows, Tile>, 1, WriteTile<Rows, Tile, Outputs>>(tile),
            );
        }
        output
    }
}

impl<Op, Source, E, Rows, Features, Outputs, Tile> Module<Source>
    for Rowwise<Op, Rows, Features, OneTile<Tile>>
where
    E: MaterializableScalar,
    Source: RowSource<Rows = Rows, Features = Features>,
    Rows: RowLayout<Features, OneTile<Tile>>,
    Features: AxisName,
    Outputs: AxisName,
    Tile: Count,
    Op: for<'a> Module<
            &'a Placement<Rows, Features, OneTile<Tile>, Source::Element>,
            Output = Placement<Rows, Features, OneTile<Tile>, E, Outputs>,
        >,
{
    type Output = HbmTensor<E, Chip, m![Rows, Outputs]>;

    fn forward(&self, device: &mut Device, input: Source) -> Self::Output {
        let mut output: Self::Output = HbmTensor::new();
        for _ in 0..Rows::SIZE / <Tile as M>::SIZE {
            let rows: Placement<Rows, Features, OneTile<Tile>, Source::Element> =
                input.load_only_tile::<Tile, _, _, _>(device);
            let rows = self.op.forward(device, &rows);
            rows.view().to_hbm_view(
                &mut device.tdma,
                output
                    .view_mut()
                    .tile::<TileIndex<Rows, Tile>, 1, WriteTile<Rows, Tile, Outputs>>(0),
            );
        }
        output
    }
}

impl<Op, Source, E, Rows, Features, Outputs, Tile> Module<Source>
    for Rowwise<Op, Rows, Features, Selected<InTiles<Tile>>>
where
    E: MaterializableScalar,
    Source: RowSource<Rows = Rows, Features = Features>,
    Rows: RowLayout<Features, Selected<InTiles<Tile>>>,
    Features: AxisName,
    Outputs: AxisName,
    Tile: Count,
    Op: for<'a> Module<
            &'a Placement<Rows, Features, Selected<InTiles<Tile>>, Source::Element>,
            Output = Placement<Rows, Features, Selected<InTiles<Tile>>, E, Outputs>,
        >,
{
    type Output = HbmTensor<E, Chip, m![Rows, Outputs]>;

    fn forward(&self, device: &mut Device, input: Source) -> Self::Output {
        let mut output: Self::Output = HbmTensor::new();
        for tile in 0..Rows::SIZE / <Tile as M>::SIZE {
            let tile = if Rows::SIZE == <Tile as M>::SIZE { 0 } else { tile };
            let rows: Placement<Rows, Features, Selected<InTiles<Tile>>, Source::Element> =
                input.load_tile::<Tile, _, _, _>(device, tile);
            let rows = self.op.forward(device, &rows);
            rows.view().to_hbm_view(
                &mut device.tdma,
                output
                    .view_mut()
                    .tile::<TileIndex<Rows, Tile>, 1, WriteTile<Rows, Tile, Outputs>>(tile),
            );
        }
        output
    }
}

impl<Op, Source, E, Rows, Features, Outputs, Tile> Module<Source>
    for Rowwise<Op, Rows, Features, Selected<OneTile<Tile>>>
where
    E: MaterializableScalar,
    Source: RowSource<Rows = Rows, Features = Features>,
    Rows: RowLayout<Features, Selected<OneTile<Tile>>>,
    Features: AxisName,
    Outputs: AxisName,
    Tile: Count,
    Op: for<'a> Module<
            &'a Placement<Rows, Features, Selected<OneTile<Tile>>, Source::Element>,
            Output = Placement<Rows, Features, Selected<OneTile<Tile>>, E, Outputs>,
        >,
{
    type Output = HbmTensor<E, Chip, m![Rows, Outputs]>;

    fn forward(&self, device: &mut Device, input: Source) -> Self::Output {
        let mut output: Self::Output = HbmTensor::new();
        for tile in 0..Rows::SIZE / <Tile as M>::SIZE {
            let _tile = if Rows::SIZE == <Tile as M>::SIZE { 0 } else { tile };
            let rows: Placement<Rows, Features, Selected<OneTile<Tile>>, Source::Element> =
                input.load_only_tile::<Tile, _, _, _>(device);
            let rows = self.op.forward(device, &rows);
            rows.view().to_hbm_view(
                &mut device.tdma,
                output
                    .view_mut()
                    .tile::<TileIndex<Rows, Tile>, 1, WriteTile<Rows, Tile, Outputs>>(0),
            );
        }
        output
    }
}

/// Two tensors in, both read as rows `[Rows, Features]` ([`AsRows`]) and combined row by row.
impl<'x, Op, D, F, E, First, Second, Rows, Features>
    Module<(AsRows<'x, D, First, Rows, Features>, AsRows<'x, F, Second, Rows, Features>)>
    for Rowwise<Op, Rows, Features, Whole>
where
    D: MaterializableScalar,
    F: MaterializableScalar,
    E: MaterializableScalar,
    First: M,
    Second: M,
    Rows: RowLayout<Features, Whole>,
    Features: AxisName,
    Op: for<'a> Module<
            (&'a Placement<Rows, Features, Whole, D>, &'a Placement<Rows, Features, Whole, F>),
            Output = Placement<Rows, Features, Whole, E>,
        >,
{
    type Output = HbmTensor<E, Chip, m![Rows, Features]>;

    fn forward(
        &self,
        device: &mut Device,
        (first, second): (AsRows<'x, D, First, Rows, Features>, AsRows<'x, F, Second, Rows, Features>),
    ) -> Self::Output {
        let first: Placement<Rows, Features, Whole, D> =
            RowSource::load(first, device);
        let second: Placement<Rows, Features, Whole, F> =
            RowSource::load(second, device);
        let output = self.op.forward(device, (&first, &second));
        output.to_hbm::<m![Rows, Features]>(&mut device.tdma)
    }
}

impl<'x, Op, D, F, E, First, Second, Rows, Features, Tile>
    Module<(AsRows<'x, D, First, Rows, Features>, AsRows<'x, F, Second, Rows, Features>)>
    for Rowwise<Op, Rows, Features, InTiles<Tile>>
where
    D: MaterializableScalar,
    F: MaterializableScalar,
    E: MaterializableScalar,
    First: M,
    Second: M,
    Rows: RowLayout<Features, InTiles<Tile>>,
    Features: AxisName,
    Tile: Count,
    Op: for<'a> Module<
            (
                &'a Placement<Rows, Features, InTiles<Tile>, D>,
                &'a Placement<Rows, Features, InTiles<Tile>, F>,
            ),
            Output = Placement<Rows, Features, InTiles<Tile>, E>,
        >,
{
    type Output = HbmTensor<E, Chip, m![Rows, Features]>;

    fn forward(
        &self,
        device: &mut Device,
        (first, second): (AsRows<'x, D, First, Rows, Features>, AsRows<'x, F, Second, Rows, Features>),
    ) -> Self::Output {
        let mut output: Self::Output = HbmTensor::new();
        for tile in 0..Rows::SIZE / <Tile as M>::SIZE {
            let first: Placement<Rows, Features, InTiles<Tile>, D> =
                RowSource::load_tile::<Tile, _, _, _>(first, device, tile);
            let second: Placement<Rows, Features, InTiles<Tile>, F> =
                RowSource::load_tile::<Tile, _, _, _>(second, device, tile);
            let rows = self.op.forward(device, (&first, &second));
            rows.view().to_hbm_view(
                &mut device.tdma,
                output
                    .view_mut()
                    .tile::<TileIndex<Rows, Tile>, 1, WriteTile<Rows, Tile, Features>>(tile),
            );
        }
        output
    }
}

pub type RowNorm<'w, Rows, Features, Walk, Order> =
    Rowwise<LayerNorm<Direct<'w, Features>, Unrounded<Order>>, Rows, Features, Walk>;

impl<'w, Rows, Features: AxisName, Walk, Order: KeepsFp32> RowNorm<'w, Rows, Features, Walk, Order> {
    pub fn new(
        weight: &'w HbmTensor<f32, Chip, m![Features]>,
        bias: &'w HbmTensor<f32, Chip, m![Features]>,
    ) -> Self {
        Self::of(LayerNorm::new(Direct { weight, bias }))
    }
}

/// How a projection over the rows `Self` walks them.
pub trait ProjectionLayout: AxisName {
    type Walk;
}

/// `linear` of one tile of rows: BF16 rows as they are, FP32 rows rounded to BF16 first.
pub struct Projection<Linear>(Linear);

impl<'x, Linear, Cluster: M, Slice: M, Rows: M, Inputs: AxisName, Output>
    Module<&'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Inputs]>> for Projection<Linear>
where
    Linear: Module<&'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Inputs]>, Output = Output>,
{
    type Output = Output;

    fn forward(
        &self,
        device: &mut Device,
        rows: &'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Inputs]>,
    ) -> Self::Output {
        self.0.forward(device, rows)
    }
}

impl<'x, Linear, Cluster: M, Slice: M, Rows: M, Inputs: AxisName, Output>
    Module<&'x DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Inputs]>> for Projection<Linear>
where
    Linear: for<'a> Module<&'a DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Inputs]>, Output = Output>,
{
    type Output = Output;

    fn forward(
        &self,
        device: &mut Device,
        rows: &'x DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Inputs]>,
    ) -> Self::Output {
        // A local, not a temporary: a borrowed constant temporary is promoted, and 0.10.0 has no MIR for it.
        let round = ToBf16;
        let rows = round.forward(device, rows);
        self.0.forward(device, &rows)
    }
}

pub type RowProjection<Rows, Inputs, Linear> =
    Rowwise<Projection<Linear>, Rows, Inputs, <Rows as ProjectionLayout>::Walk>;

type ProjectionPlace<Rows, Inputs> =
    <Rows as RowLayout<Inputs, <Rows as ProjectionLayout>::Walk>>::Place;

type ProjectionWeight<Rows, Outputs, Inputs> =
    Placed<ProjectionPlace<Rows, Inputs>, bf16, m![Outputs, Inputs]>;

type Piece = m![32];

impl<Rows, Outputs: AxisName, Inputs: AxisName>
    RowProjection<Rows, Inputs, Linear<ProjectionWeight<Rows, Outputs, Inputs>, OutputChunks<Piece>>>
where
    Rows: ProjectionLayout + RowLayout<Inputs, <Rows as ProjectionLayout>::Walk>,
{
    pub fn stage(device: &mut Device, weight: &HbmTensor<bf16, Chip, m![Outputs, Inputs]>) -> Self {
        Self::of(Projection(Linear::new(weight.to_dm(&mut device.tdma))))
    }
}

type HbmBiasedWeight<'b, Rows, Outputs, Inputs> = (
    ProjectionWeight<Rows, Outputs, Inputs>,
    &'b HbmTensor<f32, Chip, m![Outputs]>,
);

impl<'b, Rows, Outputs: AxisName, Inputs: AxisName>
    RowProjection<
        Rows,
        Inputs,
        Linear<HbmBiasedWeight<'b, Rows, Outputs, Inputs>, BiasedOutputChunks<Piece>>,
    >
where
    Rows: ProjectionLayout + RowLayout<Inputs, <Rows as ProjectionLayout>::Walk>,
{
    pub fn stage_biased(
        device: &mut Device,
        weight: &HbmTensor<bf16, Chip, m![Outputs, Inputs]>,
        bias: &'b HbmTensor<f32, Chip, m![Outputs]>,
    ) -> Self {
        Self::of(Projection(Linear::new((weight.to_dm(&mut device.tdma), bias))))
    }
}

type StagedBiasedWeight<Rows, Outputs, Inputs> = (
    ProjectionWeight<Rows, Outputs, Inputs>,
    Placed<ProjectionPlace<Rows, Inputs>, bf16, m![Outputs]>,
);

impl<Rows, Outputs: AxisName, Inputs: AxisName>
    RowProjection<
        Rows,
        Inputs,
        Linear<StagedBiasedWeight<Rows, Outputs, Inputs>, BiasedOutputChunks<Piece>>,
    >
where
    Rows: ProjectionLayout + RowLayout<Inputs, <Rows as ProjectionLayout>::Walk>,
{
    pub fn stage_with_bias(
        device: &mut Device,
        weight: &HbmTensor<bf16, Chip, m![Outputs, Inputs]>,
        bias: &HbmTensor<bf16, Chip, m![Outputs]>,
    ) -> Self {
        let weight = weight.to_dm(&mut device.tdma);
        Self::of(Projection(Linear::new((weight, bias.to_dm(&mut device.tdma)))))
    }
}
