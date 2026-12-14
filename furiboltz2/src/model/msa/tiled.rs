//! 256-token tiled MSA module (`N = 256 * k`, `N > 512`): Boltz-2's 4-layer MSA module over a `k × k` [`TiledPair`] and
//! `k`-tile [`TiledSingle`] with the static 256-token shapes ([`Tokens256Msa128`] up to 128 MSA rows,
//! [`Tokens256Msa8192`] up to 8192); steps whose keys or partners lie in other tiles run the pieces of [`TiledShape`].
use super::shapes::{Tokens256Msa128, Tokens256Msa8192};
use super::{
    Input, LAYERS, LayerWeights, ModuleWeights, RESIDUE_CLASSES, RequestFeatures, Shape, upload_f32,
};
use crate::host::pairformer::tiled_layer::{
    TiledPairParameters, TiledPairformerMasks, TiledPairformerScratch, run_tiled_pair_layer,
};
use crate::host::tiled::{TILE, TiledPair, TiledSingle, tile_count};
use crate::host::values::HbmValues;
use crate::tokens256_msa128::{
    H as Heads, I as PairQuery, J as PairKey, SoftmaxStatistic, StatisticLanes, Z as BiasChannels,
    pair_softmax_statistics, pair_softmax_weights,
};
use eyre::{Result, ensure};
use furiosa_opt_std::prelude::*;

/// The steps of an MSA layer whose keys or partners lie in other tiles: [`Shape::pair_weighted_averaging`] and
/// [`Shape::outer_product_mean`] split at those points, each piece in the same kernel order as the whole.
pub(super) trait TiledShape: Shape {
    type Values;
    type Gates;
    type AveragingWeights: M;
    type QueryOperands;
    type PartnerOperands;

    async fn averaging_front(
        device: &mut Device,
        layer: &LayerWeights<Self>,
        sequences: &Self::Sequences,
    ) -> Result<(Self::Values, Self::Gates)>;

    /// The averaging logits `proj_z(norm_z(z))` of one pair tile `[query, key, 128]` (8 heads, padded).
    async fn pair_bias(
        device: &mut Device,
        layer: &LayerWeights<Self>,
        pair: &HbmTensor<f32, m![1], Self::Pairs>,
    ) -> Result<PairBias>;

    async fn add_average(
        device: &mut Device,
        layer: &LayerWeights<Self>,
        sequences: &Self::Sequences,
        weights: &HbmTensor<bf16, m![1], Self::AveragingWeights>,
        values: &Self::Values,
        gates: &Self::Gates,
    ) -> Result<Self::Sequences>;

    async fn operands(
        device: &mut Device,
        layer: &LayerWeights<Self>,
        sequences: &Self::Sequences,
        mask: &HbmTensor<f32, m![1], Self::SequenceMask>,
    ) -> Result<(Self::QueryOperands, Self::PartnerOperands)>;

    async fn add_product(
        device: &mut Device,
        layer: &LayerWeights<Self>,
        query: &Self::QueryOperands,
        partner: &Self::PartnerOperands,
        pair: &HbmTensor<f32, m![1], Self::Pairs>,
    ) -> Result<HbmTensor<f32, m![1], Self::Pairs>>;
}

pub(super) type PairBias = HbmTensor<bf16, m![1], m![PairQuery, PairKey, BiasChannels]>;

type PairMask = HbmTensor<f32, m![1], m![PairQuery, PairKey]>;

struct ShapeWeights<S: Shape> {
    input: Input<S>,
    layers: Vec<LayerWeights<S>>,
}

impl<S: Shape> ShapeWeights<S> {
    async fn load(device: &mut Device, weights: &ModuleWeights) -> Result<Self> {
        let input = Input::load(device, weights).await?;
        let mut layers = Vec::with_capacity(LAYERS);
        for index in 0..LAYERS {
            layers.push(LayerWeights::load(device, weights, index).await?);
        }
        Ok(Self { input, layers })
    }
}

pub struct ShapeRequest<S: Shape> {
    features: Vec<HbmTensor<f32, m![1], S::Features>>,
    sequence_mask: Vec<HbmTensor<f32, m![1], S::SequenceMask>>,
    /// The averaging softmax mask of each query and key tile pair `[query, key]`: `0` for a pair of real tokens,
    /// `−10⁶` for a pair with padding, `−10²⁹` outside the logical tokens.
    softmax_mask: Vec<Vec<PairMask>>,
    /// The softmax statistics before the first key tile: the running maximum `−10³⁰`, the running sum `0`.
    initial_statistics: (SoftmaxStatistic, SoftmaxStatistic),
}

impl<S: Shape> ShapeRequest<S> {
    async fn prepare(device: &mut Device, request: &RequestFeatures<'_>) -> Result<Self> {
        let token_count = request.tokens();
        let tiles = tile_count(token_count);
        let msa = request.feature("msa")?;
        let depth = msa.len() / token_count;
        ensure!(
            depth <= S::DEPTH,
            "MSA shape of {} rows; received {depth} rows",
            S::DEPTH
        );
        let deletion = request.feature("has_deletion")?;
        let deletion_value = request.feature("deletion_value")?;
        let paired = request.feature("msa_paired")?;
        let msa_mask = request.feature("msa_mask")?;
        let token_mask = request.feature("token_pad_mask")?;
        ensure!(
            msa_mask
                .iter()
                .chain(&token_mask)
                .all(|value| *value == 0. || *value == 1.),
            "binary masks required"
        );
        let mut features = Vec::with_capacity(tiles);
        let mut sequence_mask = Vec::with_capacity(tiles);
        for tile in 0..tiles {
            let first = tile * TILE;
            let valid = token_count.saturating_sub(first).min(TILE);
            let mut tile_features = vec![0.; S::DEPTH * TILE * 64];
            let mut tile_mask = vec![0.; S::DEPTH * TILE * 8];
            for row in 0..depth {
                for local in 0..valid {
                    let source = row * token_count + first + local;
                    let offset = (row * TILE + local) * 64;
                    let class = msa[source] as usize;
                    ensure!(class < RESIDUE_CLASSES, "MSA token {class}");
                    tile_features[offset + class] = 1.;
                    tile_features[offset + RESIDUE_CLASSES] = deletion[source];
                    tile_features[offset + RESIDUE_CLASSES + 1] = deletion_value[source];
                    tile_features[offset + RESIDUE_CLASSES + 2] = paired[source];
                    tile_mask[(row * TILE + local) * 8..(row * TILE + local + 1) * 8]
                        .fill(msa_mask[source]);
                }
            }
            features.push(upload_f32(device, tile_features).await?);
            sequence_mask.push(upload_f32(device, tile_mask).await?);
        }
        let mut softmax_mask = Vec::with_capacity(tiles);
        for query_tile in 0..tiles {
            let mut row = Vec::with_capacity(tiles);
            for key_tile in 0..tiles {
                let mut mask = vec![-1e29f32; TILE * TILE];
                let (query_first, key_first) = (query_tile * TILE, key_tile * TILE);
                for query in 0..token_count.saturating_sub(query_first).min(TILE) {
                    for key in 0..token_count.saturating_sub(key_first).min(TILE) {
                        let both = token_mask[query_first + query] * token_mask[key_first + key];
                        mask[query * TILE + key] = (1. - both) * -1e6;
                    }
                }
                row.push(upload_f32(device, mask).await?);
            }
            softmax_mask.push(row);
        }
        let statistic_values = PairQuery::SIZE * Heads::SIZE * StatisticLanes::SIZE;
        let initial_statistics = (
            upload_f32(device, vec![-1e30f32; statistic_values]).await?,
            upload_f32(device, vec![0f32; statistic_values]).await?,
        );
        Ok(Self {
            features,
            sequence_mask,
            softmax_mask,
            initial_statistics,
        })
    }
}

pub enum TiledMsaRequest {
    Shallow(ShapeRequest<Tokens256Msa128>),
    Deep(ShapeRequest<Tokens256Msa8192>),
}

impl TiledMsaRequest {
    pub async fn prepare(device: &mut Device, request: &RequestFeatures<'_>) -> Result<Self> {
        let depth = request.feature("msa")?.len() / request.tokens();
        Ok(if depth <= Tokens256Msa128::DEPTH {
            Self::Shallow(ShapeRequest::prepare(device, request).await?)
        } else {
            Self::Deep(ShapeRequest::prepare(device, request).await?)
        })
    }
}

/// 256-token tiled MSA module: both shapes' weights, and the four layers' pair-only Pairformer layers, which do not
/// depend on the depth.
pub struct TiledMsa {
    shallow: ShapeWeights<Tokens256Msa128>,
    deep: ShapeWeights<Tokens256Msa8192>,
    pair_layers: Vec<TiledPairParameters>,
}

impl TiledMsa {
    pub async fn load(device: &mut Device, weights: &ModuleWeights) -> Result<Self> {
        let mut pair_layers = Vec::with_capacity(LAYERS);
        for index in 0..LAYERS {
            let source = weights.layer(format!("layers.{index}.pairformer_layer"));
            pair_layers.push(TiledPairParameters::load(device, &source).await?);
        }
        Ok(Self {
            shallow: ShapeWeights::load(device, weights).await?,
            deep: ShapeWeights::load(device, weights).await?,
            pair_layers,
        })
    }

    /// Runs the 4-layer tiled MSA module over `(single, pair)` and returns its output and its input, which the trunk
    /// adds (`z + msa_module(z)`), as the static `run_msa` does.
    pub async fn forward(
        &self,
        device: &mut Device,
        request: &TiledMsaRequest,
        single: &TiledSingle,
        pair: TiledPair,
        scratch: &mut TiledPairformerScratch,
        masks: &TiledPairformerMasks,
    ) -> Result<(TiledPair, TiledPair)> {
        match request {
            TiledMsaRequest::Shallow(request) => {
                forward(
                    device,
                    &self.shallow,
                    &self.pair_layers,
                    request,
                    single,
                    pair,
                    scratch,
                    masks,
                )
                .await
            }
            TiledMsaRequest::Deep(request) => {
                forward(
                    device,
                    &self.deep,
                    &self.pair_layers,
                    request,
                    single,
                    pair,
                    scratch,
                    masks,
                )
                .await
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn forward<S: TiledShape>(
    device: &mut Device,
    weights: &ShapeWeights<S>,
    pair_layers: &[TiledPairParameters],
    request: &ShapeRequest<S>,
    single: &TiledSingle,
    pair: TiledPair,
    scratch: &mut TiledPairformerScratch,
    masks: &TiledPairformerMasks,
) -> Result<(TiledPair, TiledPair)> {
    let tiles = pair.tile_count();
    let logical_tokens = pair.logical_tokens;
    let to_shape = |pair: TiledPair| -> Vec<Vec<HbmTensor<f32, m![1], S::Pairs>>> {
        pair.tiles
            .into_iter()
            .map(|row| row.into_iter().map(|tile| tile.relabel()).collect())
            .collect()
    };
    let to_stack = |grid: Vec<Vec<HbmTensor<f32, m![1], S::Pairs>>>| TiledPair {
        logical_tokens,
        tiles: grid
            .into_iter()
            .map(|row| row.into_iter().map(|tile| tile.relabel()).collect())
            .collect(),
    };
    // The module's input, kept from the first layer's outer-product add, the first step that replaces its tiles.
    let mut input = None;
    let mut grid = to_shape(pair);

    let mut sequences = Vec::with_capacity(tiles);
    for (features, single_tile) in request.features.iter().zip(&single.tiles) {
        sequences.push(
            S::embed(
                device,
                &weights.input,
                features,
                single_tile.view_as::<S::Single>(),
            )
            .await?,
        );
    }

    for (layer, pair_layer) in weights.layers.iter().zip(pair_layers) {
        let mut values = Vec::with_capacity(tiles);
        let mut gates = Vec::with_capacity(tiles);
        for tile_sequences in &sequences {
            let (tile_values, tile_gates) =
                S::averaging_front(device, layer, tile_sequences).await?;
            values.push(tile_values);
            gates.push(tile_gates);
        }
        for query_tile in 0..tiles {
            let mut biases = Vec::with_capacity(tiles);
            for pair_tile in &grid[query_tile] {
                biases.push(S::pair_bias(device, layer, pair_tile).await?);
            }
            let masks = &request.softmax_mask[query_tile];
            let (initial_max, initial_sum) = &request.initial_statistics;
            let (mut maximum, mut sum) =
                launch(pair_softmax_statistics, (&mut *device, &biases[0], &masks[0], initial_max, initial_sum)).await?;
            for (bias, mask) in biases.iter().zip(masks).skip(1) {
                (maximum, sum) = launch(pair_softmax_statistics, (&mut *device, bias, mask, &maximum, &sum)).await?;
            }
            for (key_tile, (bias, mask)) in biases.iter().zip(masks).enumerate() {
                let key_weights: HbmTensor<bf16, m![1], S::AveragingWeights> =
                    launch(pair_softmax_weights, (&mut *device, bias, mask, &maximum, &sum)).await?.relabel();
                sequences[query_tile] = S::add_average(
                    device,
                    layer,
                    &sequences[query_tile],
                    &key_weights,
                    &values[key_tile],
                    &gates[query_tile],
                )
                .await?;
            }
        }
        drop((values, gates));

        let mut transitioned = Vec::with_capacity(tiles);
        for tile_sequences in sequences {
            transitioned.push(S::transition(device, layer, tile_sequences, TILE).await?);
        }
        sequences = transitioned;

        let mut query_operands = Vec::with_capacity(tiles);
        let mut partner_operands = Vec::with_capacity(tiles);
        for (tile_sequences, mask) in sequences.iter().zip(&request.sequence_mask) {
            let (query, partner) = S::operands(device, layer, tile_sequences, mask).await?;
            query_operands.push(query);
            partner_operands.push(partner);
        }
        let mut updated = Vec::with_capacity(tiles);
        for (query_tile, row) in grid.iter().enumerate() {
            let mut updated_row = Vec::with_capacity(tiles);
            for (partner_tile, pair_tile) in row.iter().enumerate() {
                let (query, partner) =
                    (&query_operands[query_tile], &partner_operands[partner_tile]);
                updated_row.push(S::add_product(device, layer, query, partner, pair_tile).await?);
            }
            updated.push(updated_row);
        }
        let previous = std::mem::replace(&mut grid, updated);
        if input.is_none() {
            input = Some(to_stack(previous));
        }

        grid = to_shape(
            run_tiled_pair_layer(device, pair_layer, scratch, to_stack(grid), masks).await?,
        );
    }

    Ok((to_stack(grid), input.expect("the MSA module has layers")))
}
