//! Boltz-2's `Transition` (`boltz/model/layers/transition.py`): `down(silu(gate(LN(x))) * up(LN(x)))` with
//! BF16 weights, FP32 LayerNorm statistics and every product rounded to BF16 once.
use crate::nn::layout::{Phase, Placed, Relayout, RowsIn};
use crate::nn::ops::{AddInChunks, LayerNorm, Linear, NormWeights, SwiGlu};
use crate::nn::{Chip, Module};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// The layout table of a transition over `Self` rows of `Features`, with `Hidden` units between the projections.
pub trait Layout<Features: AxisName, Hidden: AxisName>: AxisName {
    type Norm: Phase;
    type FeedForward: Phase;
    type HiddenBlock: M;
    type ToFeedForward: Relayout<
            RowsIn<Self::Norm, bf16, m![Features]>,
            To = RowsIn<Self::FeedForward, bf16, m![Features]>,
        >;
    type Down: Phase;
    type DownInputs: M;
    type DownOutputs: M;
    type Projection;
    type ToDown: Relayout<
            RowsIn<Self::FeedForward, bf16, Self::HiddenBlock>,
            To = RowsIn<Self::Down, bf16, Self::DownInputs>,
        >;
    type ToOutput;
    type Output: Phase;
}

type DownWeight<Shape, Features, Hidden> = Placed<
    <Shape as Layout<Features, Hidden>>::Down,
    bf16,
    m![{ <Shape as Layout<Features, Hidden>>::DownOutputs }, {
        <Shape as Layout<Features, Hidden>>::DownInputs
    }],
>;

type FeedForwardWeight<Shape, Features, Hidden> = Placed<
    <Shape as Layout<Features, Hidden>>::FeedForward,
    bf16,
    m![
        { <Shape as Layout<Features, Hidden>>::HiddenBlock },
        Features
    ],
>;

/// A transition with its weights staged in DM as the table `Shape` places them, rounding as `Order` says.
pub struct Transition<
    Shape: Layout<Features, Hidden>,
    Features: AxisName,
    Hidden: AxisName,
    Parameters,
    Order,
> {
    norm: LayerNorm<Parameters, Order>,
    feed_forward: SwiGlu<FeedForwardWeight<Shape, Features, Hidden>>,
    down: Linear<DownWeight<Shape, Features, Hidden>, Shape::Projection>,
}

impl<Shape, Features, Hidden, Parameters, Order>
    Transition<Shape, Features, Hidden, Parameters, Order>
where
    Shape: Layout<Features, Hidden>,
    Features: AxisName,
    Hidden: AxisName,
{
    pub fn stage<Norm>(
        device: &mut Device,
        norm: Norm,
        gate: &HbmTensor<bf16, Chip, m![Hidden, Features]>,
        up: &HbmTensor<bf16, Chip, m![Hidden, Features]>,
        down: &HbmTensor<bf16, Chip, m![Features, Hidden]>,
    ) -> Self
    where
        Norm: NormWeights<
                <Shape::Norm as Phase>::Cluster,
                <Shape::Norm as Phase>::Slice,
                Features,
                Staged = Parameters,
            >,
    {
        let feed_forward = SwiGlu::new(gate.to_dm(&mut device.tdma), up.to_dm(&mut device.tdma));
        let down = Linear::new(down.to_dm(&mut device.tdma));
        let norm = LayerNorm::new(norm.stage(device));
        Self {
            norm,
            feed_forward,
            down,
        }
    }
}

/// The rows of the table's LayerNorm phase, FP32 in, BF16 out in the table's output phase.
impl<'x, Shape, Features, Hidden, Parameters, Order, Projected>
    Module<&'x RowsIn<Shape::Norm, f32, m![Features]>>
    for Transition<Shape, Features, Hidden, Parameters, Order>
where
    Shape: Layout<Features, Hidden>,
    Features: AxisName,
    Hidden: AxisName,
    LayerNorm<Parameters, Order>: for<'a> Module<
            &'a RowsIn<Shape::Norm, f32, m![Features]>,
            Output = RowsIn<Shape::Norm, bf16, m![Features]>,
        >,
    SwiGlu<FeedForwardWeight<Shape, Features, Hidden>>: for<'a> Module<
            &'a RowsIn<Shape::FeedForward, bf16, m![Features]>,
            Output = RowsIn<Shape::FeedForward, bf16, Shape::HiddenBlock>,
        >,
    Linear<DownWeight<Shape, Features, Hidden>, Shape::Projection>:
        for<'a> Module<&'a RowsIn<Shape::Down, bf16, Shape::DownInputs>, Output = Projected>,
    Shape::ToOutput: Relayout<Projected, To = RowsIn<Shape::Output, bf16, m![Features]>>,
{
    type Output = RowsIn<Shape::Output, bf16, m![Features]>;

    fn forward(
        &self,
        device: &mut Device,
        rows: &'x RowsIn<Shape::Norm, f32, m![Features]>,
    ) -> Self::Output {
        let normalized = self.norm.forward(device, rows);
        let normalized = Shape::ToFeedForward::relayout(device, normalized);
        let activated = self.feed_forward.forward(device, &normalized);
        let activated = Shape::ToDown::relayout(device, activated);
        let projected = self.down.forward(device, &activated);
        Shape::ToOutput::relayout(device, projected)
    }
}

/// Rows in HBM load into the LayerNorm phase first.
impl<'x, Shape, Features, Hidden, Parameters, Order>
    Module<&'x HbmTensor<f32, Chip, m![Shape, Features]>>
    for Transition<Shape, Features, Hidden, Parameters, Order>
where
    Shape: Layout<Features, Hidden>,
    Features: AxisName,
    Hidden: AxisName,
    Self: for<'a> Module<
            &'a RowsIn<Shape::Norm, f32, m![Features]>,
            Output = RowsIn<Shape::Output, bf16, m![Features]>,
        >,
{
    type Output = RowsIn<Shape::Output, bf16, m![Features]>;

    fn forward(
        &self,
        device: &mut Device,
        rows: &'x HbmTensor<f32, Chip, m![Shape, Features]>,
    ) -> Self::Output {
        let rows: RowsIn<Shape::Norm, f32, m![Features]> = rows.to_dm(&mut device.tdma);
        self.forward(device, &rows)
    }
}

/// The extra table of a transition run over tiles of rows, as [`TiledResidual`] does.
pub trait Tiles<Features: AxisName, Hidden: AxisName>: Layout<Features, Hidden> {
    type Tile: Count;
    type Addressed: M;
    type AddChunk: Count;
}

/// `x + transition(x)` over tiles of rows, each stored into its place in a fresh FP32 tensor.
pub struct TiledResidual<Inner>(pub Inner);

type TileIndex<Rows, Tile> = m![Rows / ({ Tile })];

type ReadTile<Rows, Tile, Features> =
    m![1 # ({ TileIndex<Rows, Tile> }), Rows % ({ Tile }), Features];

type WriteTile<Rows, Tile, Features> =
    m![1 #{!} ({ TileIndex<Rows, Tile> }), Rows % ({ Tile }), Features];

impl<'x, Shape, Features, Hidden, Parameters, Order>
    Module<&'x HbmTensor<f32, Chip, m![Shape, Features]>>
    for TiledResidual<Transition<Shape, Features, Hidden, Parameters, Order>>
where
    Shape: Tiles<Features, Hidden>,
    Features: AxisName,
    Hidden: AxisName,
    Transition<Shape, Features, Hidden, Parameters, Order>: for<'a> Module<
            &'a RowsIn<Shape::Norm, f32, m![Features]>,
            Output = RowsIn<Shape::Norm, bf16, m![Features]>,
        >,
{
    type Output = HbmTensor<f32, Chip, m![Shape, Features]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x HbmTensor<f32, Chip, m![Shape, Features]>,
    ) -> Self::Output {
        let mut output = HbmTensor::new();
        for tile in 0..Shape::SIZE / <Shape::Tile as M>::SIZE {
            let rows: Placed<Shape::Norm, f32, m![{ Shape::Addressed }, Features]> = input
                .view()
                .tile::<TileIndex<Shape, Shape::Tile>, 1, ReadTile<Shape, Shape::Tile, Features>>(
                    tile,
                )
                .to_dm(&mut device.tdma);
            // SAFETY: `Addressed` and the phase's rows lay a slice's rows out in the same order.
            let rows: RowsIn<Shape::Norm, f32, m![Features]> = unsafe { rows.reshape() };
            let update = self.0.forward(device, &rows);
            // A local, not a temporary: a borrowed constant temporary is promoted, and 0.10.0 has no MIR for it.
            let add = AddInChunks::<Shape::AddChunk>(PhantomData);
            let sum = add.forward(device, (&rows, update));
            // SAFETY: as above.
            let sum: Placed<Shape::Norm, f32, m![{ Shape::Addressed }, Features]> =
                unsafe { sum.reshape() };
            let place = output
                .view_mut()
                .tile::<TileIndex<Shape, Shape::Tile>, 1, WriteTile<Shape, Shape::Tile, Features>>(
                    tile,
                );
            sum.view().to_hbm_view(&mut device.tdma, place);
        }
        output
    }
}
