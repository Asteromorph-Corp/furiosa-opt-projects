//! The pair-weighted averaging of a deep MSA (thousands of rows), as compositions of fb_prim leaf ops.
use crate::source::{MsaTiles, Source, Staging};
use core::marker::PhantomData;
use fb_prim::nn::ops::{Divided, LayerNorm, Linear, RoundedAtCommit, Separate};
use fb_prim::nn::{Chip, Module};
use furiosa_opt_std::prelude::*;

/// Where a deep front computes: each slice holds `Rows` MSA rows of one query, and a pass reads `Tile` rows of every
/// query.
pub trait FrontLayout {
    type Cluster: M;
    type Slice: M;
    type Rows: M;
    type Tile: Count;
    type Staging: Staging;
}

/// The front of the pair-weighted averaging: the value and gate projections of `LayerNorm(m)`, both weights resident in
/// the tensor registers; each tile of MSA rows normalizes once.
pub struct AveragingFront<Layout>(PhantomData<Layout>);

impl<Layout> AveragingFront<Layout> {
    pub fn new() -> Self {
        Self(PhantomData)
    }
}

type Projected<Msa, Query, Hidden> = HbmTensor<bf16, Chip, m![Msa, Query, Hidden]>;

type TileIndex<Msa, Tile> = m![Msa / ({ Tile })];

type WriteTile<Msa, Query, Columns, Tile> =
    m![1 #{!} ({ TileIndex<Msa, Tile> }), Msa % ({ Tile }), Query, Columns];

/// `bf16(bf16(LayerNorm(m)) · Wᵀ)` for each weight: the LayerNorm in [`Divided`] order rounds once to BF16, and each
/// projection's BF16 products sum in FP32 and round once at commit.
impl<'w, Layout, State, Norm, Features, Hidden>
    Module<(
        State,
        Norm,
        Norm,
        HbmTensorView<'w, bf16, Chip, m![Hidden, Features]>,
        HbmTensorView<'w, bf16, Chip, m![Hidden, Features]>,
    )> for AveragingFront<Layout>
where
    Layout: FrontLayout,
    State: MsaTiles<Features = Features>,
    Norm: Source<f32, m![Features]>,
    Features: AxisName,
    Hidden: AxisName,
{
    type Output = (
        Projected<State::Msa, State::Query, Hidden>,
        Projected<State::Msa, State::Query, Hidden>,
    );

    fn forward(
        &self,
        device: &mut Device,
        (state, weight, bias, values, gates): (
            State,
            Norm,
            Norm,
            HbmTensorView<'w, bf16, Chip, m![Hidden, Features]>,
            HbmTensorView<'w, bf16, Chip, m![Hidden, Features]>,
        ),
    ) -> Self::Output {
        let value_weight: DmTensor<bf16, Chip, Layout::Cluster, Layout::Slice, m![Hidden, Features]> =
            Layout::Staging::stage(device, values);
        let value = Linear::<_, RoundedAtCommit>::in_registers(device, value_weight.view());
        let gate_weight: DmTensor<bf16, Chip, Layout::Cluster, Layout::Slice, m![Hidden, Features]> =
            Layout::Staging::stage(device, gates);
        let gate = Linear::<_, RoundedAtCommit>::in_registers(device, gate_weight.view());
        let weight: DmTensor<f32, Chip, Layout::Cluster, Layout::Slice, m![Features]> =
            Layout::Staging::stage(device, weight);
        let bias: DmTensor<f32, Chip, Layout::Cluster, Layout::Slice, m![Features]> =
            Layout::Staging::stage(device, bias);
        let norm = LayerNorm::<_, Divided>::new(Separate::new(weight, bias));
        let mut values = HbmTensor::new();
        let mut gates = HbmTensor::new();
        for tile in 0..<State::Msa as AxisName>::SIZE / <Layout::Tile as M>::SIZE {
            let rows: DmTensor<f32, Chip, Layout::Cluster, Layout::Slice, m![{ Layout::Rows }, Features]> =
                state.msa_tile::<Layout::Tile>(tile).to_dm(&mut device.tdma);
            let normalized = norm.forward(device, &rows);
            let projected = value.forward(device, &normalized);
            projected.view().to_hbm_view(
                &mut device.tdma,
                values.view_mut().tile::<TileIndex<State::Msa, Layout::Tile>, 1, WriteTile<State::Msa, State::Query, Hidden, Layout::Tile>>(tile),
            );
            let projected = gate.forward(device, &normalized);
            projected.view().to_hbm_view(
                &mut device.tdma,
                gates.view_mut().tile::<TileIndex<State::Msa, Layout::Tile>, 1, WriteTile<State::Msa, State::Query, Hidden, Layout::Tile>>(tile),
            );
        }
        (values, gates)
    }
}
