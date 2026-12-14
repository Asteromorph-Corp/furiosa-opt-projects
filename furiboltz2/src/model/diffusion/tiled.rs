//! The 256-token tiled path (`N = 256 * k`, `N > 512`): the pair conditioning and the 24 token layers over `k` tiles of
//! `[256, 768]`, with no per-step HBM allocations.
#![allow(dead_code)]

use super::precision::{Denoiser, Faithful, Fast};
use super::scratch::Relabel;
use super::shape::{ConditionedPair, LayerBias};
use super::weights::{FaithfulWeights, PairConditioner, Weights};
use crate::host::tiled::{TILE, TiledPair, tile_count};
use crate::host::values::{upload, zeros_bf16, zeros_f32};
use crate::model::trunk::PairRows;
use eyre::Result;
use fb_k_diffusion::kernel::ops_diffusion_step::Track;
use fb_k_diffusion::transformer::n256::{Key, Tok};
use fb_k_diffusion::transformer::Mask;
use fb_k_diffusion::transformer::tiled256::{self as k, AccTile, HeadTile, StatTile, TiledPrecision};
use fb_prim::nn::precision::Halves;
use fb_prim::shape::tokens256::Tokens as DiffTokens256;
use furiosa_opt_std::prelude::*;

/// Initial running max (`-1e30`, finite so `init - new_max` never yields `NaN` and `exp(...) == 0`).
const INIT_MAX: f32 = -1.0e30;

pub struct TiledDiffusionPair {
    pub logical_tokens: usize,
    pub conditioned_pair: Vec<Vec<ConditionedPair<DiffTokens256>>>,
    pub layer_biases: Vec<Vec<LayerBias<DiffTokens256>>>,
}

impl TiledDiffusionPair {
    pub async fn condition(
        device: &mut Device,
        conditioner: &PairConditioner,
        pair: &TiledPair,
        relative: &[Vec<PairRows<crate::host::pairformer::Tokens256, bf16>>],
    ) -> Result<Self> {
        let tiles = pair.tile_count();
        let mut conditioned_pair = Vec::with_capacity(tiles);
        let mut layer_biases = Vec::with_capacity(tiles);
        for ti in 0..tiles {
            let mut p_row = Vec::with_capacity(tiles);
            let mut b_row = Vec::with_capacity(tiles);
            for tj in 0..tiles {
                let z_view = unsafe { pair.tiles[ti][tj].view().reshape() };
                let rel_view = unsafe { relative[ti][tj].view().reshape() };
                let (cond_p, bias) = conditioner
                    .condition::<DiffTokens256>(device, z_view, rel_view)
                    .await?;
                p_row.push(cond_p);
                b_row.push(unsafe { bias.relabel() });
            }
            conditioned_pair.push(p_row);
            layer_biases.push(b_row);
        }
        Ok(Self {
            logical_tokens: pair.logical_tokens,
            conditioned_pair,
            layer_biases,
        })
    }
}

/// A precision's launches of the tiled token layer ([`fb_k_diffusion::transformer::tiled256::TiledPrecision`]).
#[allow(async_fn_in_trait)]
pub trait TiledDenoiser: Denoiser<DiffTokens256> + TiledPrecision {
    async fn projected_tile(device: &mut Device) -> Result<Self::ProjectedTile>;
    async fn key_tile(device: &mut Device) -> Result<Self::KeyTile>;
    async fn project_tile(
        device: &mut Device,
        a: &Track<Tok>,
        s: &Track<Tok>,
        layer: usize,
        weights: &Weights<DiffTokens256>,
        own: &Self::Weights,
        projections: &mut TileProjections<Self>,
    ) -> Result<()>;
    async fn attend_online_step(
        device: &mut Device,
        operands: (&Self::ProjectedTile, &Self::KeyTile, &Self::KeyTile),
        bias: &LayerBias<DiffTokens256>,
        layer_index: &HbmScalar<usize>,
        mask: &Mask<Key>,
        previous: (&AccTile, &StatTile, &StatTile),
        next: (&mut AccTile, &mut StatTile, &mut StatTile),
    ) -> Result<()>;
    async fn finish_and_transition(
        device: &mut Device,
        rows: (&Track<Tok>, &Track<Tok>),
        gates: &Self::ProjectedTile,
        state: (&AccTile, &StatTile),
        layer: usize,
        weights: &Weights<DiffTokens256>,
        own: &Self::Weights,
        out: &mut Track<Tok>,
    ) -> Result<()>;
}

pub struct TileProjections<D: TiledPrecision> {
    queries: D::ProjectedTile,
    keys: D::KeyTile,
    values: D::KeyTile,
    gates: D::ProjectedTile,
}

impl TiledDenoiser for Fast {
    async fn projected_tile(device: &mut Device) -> Result<HeadTile> {
        zeros_bf16(device).await
    }
    async fn key_tile(device: &mut Device) -> Result<HeadTile> {
        zeros_bf16(device).await
    }
    async fn project_tile(
        device: &mut Device,
        a: &Track<Tok>,
        s: &Track<Tok>,
        layer: usize,
        weights: &Weights<DiffTokens256>,
        _: &(),
        projections: &mut TileProjections<Self>,
    ) -> Result<()> {
        let layer = &weights.token.layers[layer];
        let TileProjections { queries, keys, values, gates } = projections;
        Ok(launch(k::project_tile, (device, a, s, &layer.weights, &layer.conditioning, queries, keys, values, gates)).await?)
    }
    async fn attend_online_step(
        device: &mut Device,
        (queries, keys, values): (&HeadTile, &HeadTile, &HeadTile),
        bias: &LayerBias<DiffTokens256>,
        layer_index: &HbmScalar<usize>,
        mask: &Mask<Key>,
        (accumulator, row_max, row_sum): (&AccTile, &StatTile, &StatTile),
        (next_accumulator, next_row_max, next_row_sum): (&mut AccTile, &mut StatTile, &mut StatTile),
    ) -> Result<()> {
        let arguments = (
            device,
            queries,
            keys,
            values,
            bias,
            layer_index,
            mask,
            accumulator,
            row_max,
            row_sum,
            next_accumulator,
            next_row_max,
            next_row_sum,
        );
        Ok(launch(k::attend_online_step, arguments).await?)
    }
    async fn finish_and_transition(
        device: &mut Device,
        (a, s): (&Track<Tok>, &Track<Tok>),
        gates: &HeadTile,
        (accumulator, row_sum): (&AccTile, &StatTile),
        layer: usize,
        weights: &Weights<DiffTokens256>,
        _: &(),
        out: &mut Track<Tok>,
    ) -> Result<()> {
        let layer = &weights.token.layers[layer];
        let arguments = (device, a, s, gates, accumulator, row_sum, &layer.weights, &layer.conditioning, out);
        Ok(launch(k::finish_and_transition, arguments).await?)
    }
}

impl TiledDenoiser for Faithful {
    async fn projected_tile(device: &mut Device) -> Result<AccTile> {
        zeros_f32(device).await
    }
    async fn key_tile(device: &mut Device) -> Result<Halves<HeadTile>> {
        Ok(Halves { high: zeros_bf16(device).await?, low: zeros_bf16(device).await? })
    }
    async fn project_tile(
        device: &mut Device,
        a: &Track<Tok>,
        s: &Track<Tok>,
        layer: usize,
        _: &Weights<DiffTokens256>,
        own: &FaithfulWeights<DiffTokens256>,
        projections: &mut TileProjections<Self>,
    ) -> Result<()> {
        let TileProjections { queries, keys, values, gates } = projections;
        let arguments = (device, a, s, &own.layers[layer], queries, keys, values, gates);
        Ok(launch(k::faithful_project_tile, arguments).await?)
    }
    async fn attend_online_step(
        device: &mut Device,
        (queries, keys, values): (&AccTile, &Halves<HeadTile>, &Halves<HeadTile>),
        bias: &LayerBias<DiffTokens256>,
        layer_index: &HbmScalar<usize>,
        mask: &Mask<Key>,
        (accumulator, row_max, row_sum): (&AccTile, &StatTile, &StatTile),
        (next_accumulator, next_row_max, next_row_sum): (&mut AccTile, &mut StatTile, &mut StatTile),
    ) -> Result<()> {
        let arguments = (
            device,
            queries,
            keys,
            values,
            bias,
            layer_index,
            mask,
            accumulator,
            row_max,
            row_sum,
            next_accumulator,
            next_row_max,
            next_row_sum,
        );
        Ok(launch(k::faithful_attend_online_step, arguments).await?)
    }
    async fn finish_and_transition(
        device: &mut Device,
        (a, s): (&Track<Tok>, &Track<Tok>),
        gates: &AccTile,
        (accumulator, row_sum): (&AccTile, &StatTile),
        layer: usize,
        _: &Weights<DiffTokens256>,
        own: &FaithfulWeights<DiffTokens256>,
        out: &mut Track<Tok>,
    ) -> Result<()> {
        let arguments = (device, a, s, gates, accumulator, row_sum, &own.layers[layer], out);
        Ok(launch(k::faithful_finish_and_transition, arguments).await?)
    }
}

/// Reusable HBM scratch for the tiled token transformer at precision `D`.
pub struct TiledTokenTransformerScratch<D: TiledPrecision> {
    projections: Vec<TileProjections<D>>,
    init_acc: AccTile,
    init_max: StatTile,
    init_sum: StatTile,
    acc_ping: AccTile,
    acc_pong: AccTile,
    max_ping: StatTile,
    max_pong: StatTile,
    sum_ping: StatTile,
    sum_pong: StatTile,
    out_tiles: Vec<Option<Track<Tok>>>,
    layer_indices: Vec<HbmScalar<usize>>,
}

impl<D: TiledDenoiser> TiledTokenTransformerScratch<D> {
    pub async fn new(device: &mut Device, tile_count: usize) -> Result<Self> {
        let mut projections = Vec::with_capacity(tile_count);
        let mut out_tiles = Vec::with_capacity(tile_count);
        for _ in 0..tile_count {
            projections.push(TileProjections {
                queries: D::projected_tile(device).await?,
                keys: D::key_tile(device).await?,
                values: D::key_tile(device).await?,
                gates: D::projected_tile(device).await?,
            });
            out_tiles.push(Some(zeros_f32(device).await?));
        }
        let stat_len = StatTile::size() / std::mem::size_of::<f32>();
        let init_max = upload(device, vec![INIT_MAX; stat_len]).await?;
        let mut layer_indices = Vec::with_capacity(24);
        for layer_idx in 0..24 {
            layer_indices.push(HbmScalar::from_host(layer_idx, &mut device.pdma).await?);
        }
        Ok(Self {
            projections,
            init_acc: zeros_f32(device).await?,
            init_max,
            init_sum: zeros_f32(device).await?,
            acc_ping: zeros_f32(device).await?,
            acc_pong: zeros_f32(device).await?,
            max_ping: zeros_f32(device).await?,
            max_pong: zeros_f32(device).await?,
            sum_ping: zeros_f32(device).await?,
            sum_pong: zeros_f32(device).await?,
            out_tiles,
            layer_indices,
        })
    }
}

pub async fn build_tiled_key_masks(
    device: &mut Device,
    logical_tokens: usize,
) -> Result<Vec<Mask<Key>>> {
    let tiles = tile_count(logical_tokens);
    let mut masks = Vec::with_capacity(tiles);
    for ti in 0..tiles {
        let valid = logical_tokens.saturating_sub(ti * TILE).min(TILE);
        let mut host = vec![0.0f32; TILE];
        host[..valid].fill(1.0);
        masks.push(upload(device, host).await?);
    }
    Ok(masks)
}

/// Runs one layer of the tiled token transformer at precision `D` over `k` token tiles.
#[allow(clippy::too_many_arguments)]
pub async fn run_tiled_token_transformer_layer<D: TiledDenoiser>(
    device: &mut Device,
    layer_idx: usize,
    a_tiles: Vec<Track<Tok>>,
    s_tiles: &[Track<Tok>],
    bias_grid: &[Vec<LayerBias<DiffTokens256>>],
    key_masks: &[Mask<Key>],
    weights: &Weights<DiffTokens256>,
    own: &D::Weights,
    scratch: &mut TiledTokenTransformerScratch<D>,
) -> Result<Vec<Track<Tok>>> {
    let tiles = a_tiles.len();
    let layer_scalar = &scratch.layer_indices[layer_idx];

    for ti in 0..tiles {
        D::project_tile(device, &a_tiles[ti], &s_tiles[ti], layer_idx, weights, own, &mut scratch.projections[ti]).await?;
    }

    let mut next_a = Vec::with_capacity(tiles);
    for (tq, a_tile) in a_tiles.into_iter().enumerate() {
        for tk in 0..tiles {
            let operands =
                (&scratch.projections[tq].queries, &scratch.projections[tk].keys, &scratch.projections[tk].values);
            let (bias, mask) = (&bias_grid[tq][tk], &key_masks[tk]);
            if tk == 0 {
                D::attend_online_step(
                    device,
                    operands,
                    bias,
                    layer_scalar,
                    mask,
                    (&scratch.init_acc, &scratch.init_max, &scratch.init_sum),
                    (&mut scratch.acc_ping, &mut scratch.max_ping, &mut scratch.sum_ping),
                )
                .await?;
            } else if tk % 2 == 1 {
                D::attend_online_step(
                    device,
                    operands,
                    bias,
                    layer_scalar,
                    mask,
                    (&scratch.acc_ping, &scratch.max_ping, &scratch.sum_ping),
                    (&mut scratch.acc_pong, &mut scratch.max_pong, &mut scratch.sum_pong),
                )
                .await?;
            } else {
                D::attend_online_step(
                    device,
                    operands,
                    bias,
                    layer_scalar,
                    mask,
                    (&scratch.acc_pong, &scratch.max_pong, &scratch.sum_pong),
                    (&mut scratch.acc_ping, &mut scratch.max_ping, &mut scratch.sum_ping),
                )
                .await?;
            }
        }

        let (final_acc, final_sum) = if tiles % 2 == 1 {
            (&scratch.acc_ping, &scratch.sum_ping)
        } else {
            (&scratch.acc_pong, &scratch.sum_pong)
        };
        let mut out_tile = scratch.out_tiles[tq].take().expect("out_tile present");
        D::finish_and_transition(
            device,
            (&a_tile, &s_tiles[tq]),
            &scratch.projections[tq].gates,
            (final_acc, final_sum),
            layer_idx,
            weights,
            own,
            &mut out_tile,
        )
        .await?;
        scratch.out_tiles[tq] = Some(a_tile);
        next_a.push(out_tile);
    }

    Ok(next_a)
}
