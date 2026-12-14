//! Boltz-2's pair-weighted average (`PairWeightedAveraging` in `boltz/model/layers/pair_averaging.py`), after its
//! softmax: `o[m, i, h, d] = Σ_j p[h, i, j] · v[m, j, h, d]` for every MSA row `m`, gated by `sigmoid(g)`.
use super::gate::{Interleaved, Multiply, Sigmoid};
use crate::nn::{Chip, Module};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// Where a pair-weighted average computes: each cluster holds `ClusterQueries` of the queries, `TileQueries` at a time;
/// each slice holds one MSA row and four heads.
pub trait AverageLayout {
    type Cluster: M;
    type ClusterQueries: M;
    type Tile: M;
    type Tiles: Count;
    type TileQueries: M;
}

/// The pair-weighted average of a layout, its MSA rows read as `Form` says: [`Whole`] when the slices hold every MSA
/// row, [`InBlocks`] and [`InBlocksResident`] for an MSA of many blocks of 128 rows.
pub struct PairWeightedAverage<Layout, Form = Whole>(PhantomData<(Layout, Form)>);

impl<Layout, Form> PairWeightedAverage<Layout, Form> {
    pub fn new() -> Self {
        Self(PhantomData)
    }
}

/// The slices hold every MSA row, one a slice.
pub struct Whole;

/// The MSA rows go 128 at a time, one a slice; each block streams the weights of each tile of queries again.
pub struct InBlocks;

/// The MSA rows go 128 at a time, one a slice; the weights of all a cluster's queries are broadcast once and stay in
/// DM.
pub struct InBlocksResident;

type SliceHeads<Heads> = m![Heads % 4];

type AverageRows<Layout, Heads> = m![{ <Layout as AverageLayout>::ClusterQueries }, Heads % 4];

type Inputs<'x, Msa, Query, Key, Heads, Dim> = (
    &'x HbmTensor<bf16, Chip, m![Heads, Query, Key]>,
    &'x HbmTensor<bf16, Chip, m![Msa, Key, Heads, Dim]>,
    &'x HbmTensor<bf16, Chip, m![Msa, Query, Heads, Dim]>,
);

/// `bf16(bf16(Σ_j p · v) · bf16(sigmoid(g)))`: BF16 products summed in FP32 by the contraction engine and rounded at
/// commit, then the sigmoid gate, the average first in the product's stream. The slices hold `[Msa, Heads / 4]`.
impl<'x, Layout, Msa, Query, Key, Heads, Dim> Module<Inputs<'x, Msa, Query, Key, Heads, Dim>>
    for PairWeightedAverage<Layout, Whole>
where
    Layout: AverageLayout,
    Msa: AxisName,
    Query: AxisName,
    Key: AxisName,
    Heads: AxisName,
    Dim: AxisName,
{
    type Output = HbmTensor<bf16, Chip, m![Msa, Query, Heads, Dim]>;

    fn forward(
        &self,
        device: &mut Device,
        (weights, values, gate): Inputs<'x, Msa, Query, Key, Heads, Dim>,
    ) -> Self::Output {
        type Slices<Msa, Heads> = m![Msa, Heads / 4];
        let values: DmTensor<bf16, Chip, Layout::Cluster, Slices<Msa, Heads>, m![Key, Heads % 4, Dim]> =
            values.to_dm(&mut device.tdma);
        let values = transpose_values(device, &values);
        let mut average: DmTensor<bf16, Chip, Layout::Cluster, Slices<Msa, Heads>, m![{ AverageRows<Layout, Heads> }, Dim]> =
            DmTensor::new();
        for tile in 0..<Layout::Tiles as M>::SIZE {
            let part: DmTensor<bf16, Chip, Layout::Cluster, m![Msa / 32, { Layout::TileQueries }, Heads / 4], m![Heads % 4, Key]> =
                weights
                    .view()
                    .tile::<Layout::Tile, 1, m![Heads, { Layout::Cluster }, 1 # ({ Layout::Tiles }), { Layout::TileQueries }, Key]>(
                        tile,
                    )
                    .to_dm(&mut device.tdma);
            let broadcast = broadcast_weights::<_, _, Layout::TileQueries, Slices<Msa, Heads>, Heads, Key, _>(device, &part);
            average_tile::<Layout, _, _, _, _, _>(device, &values, &broadcast, &mut average, tile);
        }
        let gate: DmTensor<bf16, Chip, Layout::Cluster, Slices<Msa, Heads>, m![{ AverageRows<Layout, Heads> }, Dim]> =
            gate.to_dm(&mut device.tdma);
        gated::<AverageRows<Layout, Heads>, _, _, _>(device, &average, &gate).to_hbm(&mut device.tdma)
    }
}

type BlockSlices<Msa, Heads> = m![Msa % 128, Heads / 4];

type ReadBlock<Msa, Query, Heads, Dim> = m![1 # ({ m![Msa / 128] }), Msa % 128, Query, Heads, Dim];

type WriteBlock<Msa, Query, Heads, Dim> = m![1 #{!} ({ m![Msa / 128] }), Msa % 128, Query, Heads, Dim];

/// [`Whole`]'s average for each block of 128 MSA rows in turn, its result stored into its place.
impl<'x, Layout, Msa, Query, Key, Heads, Dim> Module<Inputs<'x, Msa, Query, Key, Heads, Dim>>
    for PairWeightedAverage<Layout, InBlocks>
where
    Layout: AverageLayout,
    Msa: AxisName,
    Query: AxisName,
    Key: AxisName,
    Heads: AxisName,
    Dim: AxisName,
{
    type Output = HbmTensor<bf16, Chip, m![Msa, Query, Heads, Dim]>;

    fn forward(
        &self,
        device: &mut Device,
        (weights, values, gate): Inputs<'x, Msa, Query, Key, Heads, Dim>,
    ) -> Self::Output {
        let mut output = HbmTensor::new();
        for block in 0..Msa::SIZE / 128 {
            let block_values: DmTensor<bf16, Chip, Layout::Cluster, BlockSlices<Msa, Heads>, m![Key, Heads % 4, Dim]> = values
                .view()
                .tile::<m![Msa / 128], 1, ReadBlock<Msa, Key, Heads, Dim>>(block)
                .to_dm(&mut device.tdma);
            let block_values = transpose_values(device, &block_values);
            let mut average: DmTensor<bf16, Chip, Layout::Cluster, BlockSlices<Msa, Heads>, m![{ AverageRows<Layout, Heads> }, Dim]> =
                DmTensor::new();
            for tile in 0..<Layout::Tiles as M>::SIZE {
                let part: DmTensor<
                    bf16,
                    Chip,
                    Layout::Cluster,
                    m![Msa / 32 % 4, { Layout::TileQueries }, Heads / 4],
                    m![Heads % 4, Key],
                > = weights
                    .view()
                    .tile::<Layout::Tile, 1, m![Heads, { Layout::Cluster }, 1 # ({ Layout::Tiles }), { Layout::TileQueries }, Key]>(
                        tile,
                    )
                    .to_dm(&mut device.tdma);
                let broadcast =
                    broadcast_weights::<_, _, Layout::TileQueries, BlockSlices<Msa, Heads>, Heads, Key, _>(device, &part);
                average_tile::<Layout, _, _, _, _, _>(device, &block_values, &broadcast, &mut average, tile);
            }
            let block_gate: DmTensor<bf16, Chip, Layout::Cluster, BlockSlices<Msa, Heads>, m![{ AverageRows<Layout, Heads> }, Dim]> =
                gate.view()
                    .tile::<m![Msa / 128], 1, ReadBlock<Msa, Query, Heads, Dim>>(block)
                    .to_dm(&mut device.tdma);
            gated::<AverageRows<Layout, Heads>, _, _, _>(device, &average, &block_gate).view().to_hbm_view(
                &mut device.tdma,
                output
                    .view_mut()
                    .tile::<m![Msa / 128], 1, WriteBlock<Msa, Query, Heads, Dim>>(block),
            );
        }
        output
    }
}

/// [`InBlocks`] with the weights of all a cluster's queries broadcast once, before the first block.
impl<'x, Layout, Msa, Query, Key, Heads, Dim> Module<Inputs<'x, Msa, Query, Key, Heads, Dim>>
    for PairWeightedAverage<Layout, InBlocksResident>
where
    Layout: AverageLayout,
    Msa: AxisName,
    Query: AxisName,
    Key: AxisName,
    Heads: AxisName,
    Dim: AxisName,
{
    type Output = HbmTensor<bf16, Chip, m![Msa, Query, Heads, Dim]>;

    fn forward(
        &self,
        device: &mut Device,
        (weights, values, gate): Inputs<'x, Msa, Query, Key, Heads, Dim>,
    ) -> Self::Output {
        let part: DmTensor<bf16, Chip, Layout::Cluster, m![{ Layout::ClusterQueries }, Heads / 4], m![Heads % 4, Key]> =
            weights.to_dm(&mut device.tdma);
        let broadcast =
            broadcast_weights::<_, _, Layout::ClusterQueries, BlockSlices<Msa, Heads>, Heads, Key, _>(device, &part);
        let mut output = HbmTensor::new();
        for block in 0..Msa::SIZE / 128 {
            let average = {
                let block_values: DmTensor<bf16, Chip, Layout::Cluster, BlockSlices<Msa, Heads>, m![Key, Heads % 4, Dim]> =
                    values
                        .view()
                        .tile::<m![Msa / 128], 1, ReadBlock<Msa, Key, Heads, Dim>>(block)
                        .to_dm(&mut device.tdma);
                let block_values = transpose_values(device, &block_values);
                let mut average: DmTensor<bf16, Chip, Layout::Cluster, BlockSlices<Msa, Heads>, m![{ AverageRows<Layout, Heads> }, Dim]> =
                    DmTensor::new();
                for head in 0..4 {
                    let head_values = head_registers(device, &block_values, head);
                    let head_weights = broadcast
                        .view()
                        .tile::<SliceHeads<Heads>, 1, m![1 # 4, { Layout::ClusterQueries }, Key]>(head);
                    average_head_into::<Layout::ClusterQueries, _, _, _, _, _, _>(
                        device,
                        head_weights,
                        &head_values,
                        average
                            .view_mut()
                            .tile::<SliceHeads<Heads>, 1, m![{ Layout::ClusterQueries }, 1 #{!} 4, Dim]>(head),
                    );
                }
                average
            };
            let block_gate: DmTensor<bf16, Chip, Layout::Cluster, BlockSlices<Msa, Heads>, m![{ AverageRows<Layout, Heads> }, Dim]> =
                gate.view()
                    .tile::<m![Msa / 128], 1, ReadBlock<Msa, Query, Heads, Dim>>(block)
                    .to_dm(&mut device.tdma);
            gated::<AverageRows<Layout, Heads>, _, _, _>(device, &average, &block_gate).view().to_hbm_view(
                &mut device.tdma,
                output
                    .view_mut()
                    .tile::<m![Msa / 128], 1, WriteBlock<Msa, Query, Heads, Dim>>(block),
            );
        }
        output
    }
}

/// The values `[Key, Heads % 4, Dim]` of each slice's MSA row, transposed to `[Heads % 4, Dim, Key]` as the tensor
/// registers take them.
fn transpose_values<Cluster: M, Slice: M, Key: AxisName, Heads: AxisName, Dim: AxisName>(
    device: &mut Device,
    values: &DmTensor<bf16, Chip, Cluster, Slice, m![Key, Heads % 4, Dim]>,
) -> DmTensor<bf16, Chip, Cluster, Slice, m![Heads % 4, Dim, Key]> {
    device
        .main
        .begin(values.view())
        .fetch::<m![Heads % 4, Key / 4, Dim / 16, Key % 4], m![Dim % 16]>()
        .collect::<m![Heads % 4, Key / 4, Dim / 16, Key % 4], m![Dim % 16]>()
        .transpose::<m![Heads % 4, Key / 4, Dim], m![Key % 4 # 16]>()
        .commit_trim::<m![Key % 4]>()
        .commit()
}

/// The weights `[Heads % 4, Key]` of the `Queries` the slices of `part` hold, broadcast by the switch to every slice of
/// `Slices`.
fn broadcast_weights<Cluster, Source, Queries, Slices, Heads, Key, Element>(
    device: &mut Device,
    part: &DmTensor<bf16, Chip, Cluster, Source, Element>,
) -> DmTensor<bf16, Chip, Cluster, Slices, m![Heads % 4, { Queries }, Key]>
where
    Cluster: M,
    Source: M,
    Queries: M,
    Slices: M,
    Heads: AxisName,
    Key: AxisName,
    Element: M,
{
    device
        .sub
        .begin(part.view())
        .fetch::<m![Heads % 4], m![Key]>()
        .switch::<Slices, m![Heads % 4, { Queries }]>(SwitchConfig::Broadcast1 {
            slice1: <Queries as M>::SIZE,
            slice0: 2,
        })
        .collect::<m![Heads % 4, { Queries }, Key / 16], m![Key % 16]>()
        .commit_trim::<m![Key % 16]>()
        .commit()
}

fn head_registers<Cluster: M, Slice: M, Heads: AxisName, Dim: AxisName, Key: AxisName>(
    device: &mut Device,
    values: &DmTensor<bf16, Chip, Cluster, Slice, m![Heads % 4, Dim, Key]>,
    head: usize,
) -> TrfTensor<bf16, Chip, Cluster, Slice, m![Dim % 8], m![Dim / 8, Key]> {
    let head_values = values
        .view()
        .tile::<SliceHeads<Heads>, 1, m![1 # 4, Dim, Key]>(head);
    device
        .sub
        .begin(head_values)
        .fetch::<m![Dim % 8, Dim / 8], m![Key]>()
        .collect::<m![Dim % 8, Dim / 8, Key / 16], m![Key % 16]>()
        .to_trf()
}

/// `bf16(Σ_j p[q, j] · v[j, d])` of one head for the queries `Queries`, summed in FP32 and rounded at commit.
fn average_head<Queries: M, Cluster: M, Slice: M, Dim: AxisName, Key: AxisName, Element: M>(
    device: &mut Device,
    weights: DmTensorView<'_, bf16, Chip, Cluster, Slice, Element>,
    values: &TrfTensor<bf16, Chip, Cluster, Slice, m![Dim % 8], m![Dim / 8, Key]>,
) -> DmTensor<bf16, Chip, Cluster, Slice, m![{ Queries }, Dim]> {
    device
        .main
        .begin(weights)
        .fetch::<m![{ Queries }, Key / 16], m![Key % 16]>()
        .collect::<m![{ Queries }, Key / 16], m![Key % 16]>()
        .contract_outer::<m![{ Queries }, Key / 32, Dim / 8], m![Key % 32], _, _, _>(values)
        .contract_packet::<m![1]>()
        .contract_time::<m![{ Queries }, Dim / 8]>()
        .contract_lane::<m![{ Queries }, Dim / 8], m![Dim % 8]>(LaneMode::Interleaved)
        .commit_trim::<m![Dim % 8]>()
        .commit_cast::<bf16>()
        .commit()
}

fn average_head_into<Queries: M, Cluster: M, Slice: M, Dim: AxisName, Key: AxisName, Element: M, Output: M>(
    device: &mut Device,
    weights: DmTensorView<'_, bf16, Chip, Cluster, Slice, Element>,
    values: &TrfTensor<bf16, Chip, Cluster, Slice, m![Dim % 8], m![Dim / 8, Key]>,
    output: DmTensorViewMut<'_, bf16, Chip, Cluster, Slice, Output>,
) {
    device
        .main
        .begin(weights)
        .fetch::<m![{ Queries }, Key / 16], m![Key % 16]>()
        .collect::<m![{ Queries }, Key / 16], m![Key % 16]>()
        .contract_outer::<m![{ Queries }, Key / 32, Dim / 8], m![Key % 32], _, _, _>(values)
        .contract_packet::<m![1]>()
        .contract_time::<m![{ Queries }, Dim / 8]>()
        .contract_lane::<m![{ Queries }, Dim / 8], m![Dim % 8]>(LaneMode::Interleaved)
        .commit_trim::<m![Dim % 8]>()
        .commit_cast::<bf16>()
        .commit_view(output);
}

fn average_tile<Layout, Cluster, Slice, Heads, Dim, Key>(
    device: &mut Device,
    values: &DmTensor<bf16, Chip, Cluster, Slice, m![Heads % 4, Dim, Key]>,
    broadcast: &DmTensor<bf16, Chip, Cluster, Slice, m![Heads % 4, { Layout::TileQueries }, Key]>,
    average: &mut DmTensor<bf16, Chip, Cluster, Slice, m![{ AverageRows<Layout, Heads> }, Dim]>,
    tile: usize,
) where
    Layout: AverageLayout,
    Cluster: M,
    Slice: M,
    Heads: AxisName,
    Dim: AxisName,
    Key: AxisName,
{
    for head in 0..4 {
        let head_values = head_registers(device, values, head);
        let head_weights = broadcast
            .view()
            .tile::<SliceHeads<Heads>, 1, m![1 # 4, { Layout::TileQueries }, Key]>(head);
        let head_average = average_head::<Layout::TileQueries, _, _, _, _, _>(device, head_weights, &head_values);
        head_average.view().to_dm_view(
            &mut device.tdma,
            average
                .view_mut()
                .tile::<Layout::Tile, 1, m![1 #{!} ({ Layout::Tiles }), { Layout::TileQueries }, Heads % 4, Dim]>(tile)
                .tile::<SliceHeads<Heads>, 1, m![1 #{!} ({ Layout::Tiles }), { Layout::TileQueries }, 1 #{!} 4, Dim]>(head),
        );
    }
}

/// `bf16(a · bf16(sigmoid(g)))` of the average `a` and the gate `g`, `Rows` rows of `Dim` a slice.
fn gated<Rows: M, Cluster: M, Slice: M, Dim: AxisName>(
    device: &mut Device,
    average: &DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Dim]>,
    gate: &DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Dim]>,
) -> DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Dim]> {
    let gate = Sigmoid::<Rows, Dim>::new().forward(device, gate.view());
    Multiply::<Rows, Interleaved>::new().forward(device, (average, &gate))
}
