//! Host driver for 256-token tiled online-softmax `AttentionPairBias` (`N = 256 * k`, `N > 512`), running `tiled256`'s
//! `project_single`, `attend_online_step` and `finish` kernels.
#![allow(dead_code)]

use super::NamedWeights;
use super::sublayers::SingleAttentionWeights;
use crate::host::tiled::{TiledPair, TiledSingle};
use crate::host::values::{HbmValues, upload, zeros_bf16, zeros_f32};
use crate::pairformer::attention_pair_bias::tiled256::{
    self as k, AccTile, Channels, Key, Outputs, PairChannels, Pairs, ProjTile, Query, StatTile,
    Tokens,
};
use crate::pairformer::residual_stream::{pair256, single256};
use eyre::Result;
use furiosa_opt_std::prelude::*;
use std::sync::Arc;

pub type TiledAttentionPairBiasParams = SingleAttentionWeights;

pub type TokenMaskTile = HbmTensor<f32, m![1], m![Key]>;

/// Initial running max: finite, so `init - new_max` never produces `NaN`.
const INIT_MAX: f32 = -1.0e30;

pub struct TiledAttentionPairBiasScratch {
    proj_tiles: Vec<ProjTile>,
    init_acc: AccTile,
    init_max: StatTile,
    init_sum: StatTile,
    acc_ping: AccTile,
    acc_pong: AccTile,
    max_ping: StatTile,
    max_pong: StatTile,
    sum_ping: StatTile,
    sum_pong: StatTile,
    out_tiles: Vec<Option<HbmTensor<f32, m![1], m![Query, Outputs]>>>,
}

impl TiledAttentionPairBiasParams {
    pub async fn load_tiled(device: &mut Device, source: &impl NamedWeights) -> Result<Arc<Self>> {
        Ok(Arc::new(Self::new(device, source).await?))
    }
}

impl TiledAttentionPairBiasScratch {
    pub async fn new(device: &mut Device, tile_count: usize) -> Result<Self> {
        let mut proj_tiles = Vec::with_capacity(tile_count);
        let mut out_tiles = Vec::with_capacity(tile_count);
        for _ in 0..tile_count {
            proj_tiles.push(zeros_bf16(device).await?);
            out_tiles.push(Some(zeros_f32(device).await?));
        }
        let stat_len = StatTile::size() / std::mem::size_of::<f32>();
        let init_max = upload(device, vec![INIT_MAX; stat_len]).await?;
        Ok(Self {
            proj_tiles,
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
        })
    }
}

/// Runs tiled `AttentionPairBias`; returns the updated single and the unmodified pair.
pub async fn run_tiled_attention_pair_bias(
    device: &mut Device,
    params: &TiledAttentionPairBiasParams,
    scratch: &mut TiledAttentionPairBiasScratch,
    single: TiledSingle,
    pair: TiledPair,
    token_masks: &[TokenMaskTile],
) -> Result<(TiledSingle, TiledPair)> {
    let tiles = single.tile_count();
    let logical_tokens = single.logical_tokens;

    let mut single_tiles: Vec<Option<single256::State>> =
        single.tiles.into_iter().map(Some).collect();
    let mut pair_grid: Vec<Vec<Option<pair256::State>>> = pair
        .tiles
        .into_iter()
        .map(|row| row.into_iter().map(Some).collect())
        .collect();

    for tile_idx in 0..tiles {
        let s_tile = single_tiles[tile_idx]
            .take()
            .expect("single tile present");
        let s_view: HbmTensor<f32, m![1], m![Tokens, Channels]> = s_tile.relabel();
        launch(
            k::project_single,
            (
                &mut *device,
                &s_view,
                &params.single_norm_weight,
                &params.single_norm_bias,
                &params.proj_qkvg,
                &params.proj_q_bias,
                &mut scratch.proj_tiles[tile_idx],
            ),
        )
        .await?;
        single_tiles[tile_idx] = Some(s_view.relabel());
    }

    let mut out_tiles = Vec::with_capacity(tiles);
    for tq in 0..tiles {
        for tk in 0..tiles {
            let p_tile = pair_grid[tq][tk].take().expect("pair tile present");
            let p_view: HbmTensor<f32, m![1], m![Pairs, PairChannels]> = p_tile.relabel();
            if tk == 0 {
                launch(
                    k::attend_online_step,
                    (
                        &mut *device,
                        &scratch.proj_tiles[tq],
                        &scratch.proj_tiles[tk],
                        &p_view,
                        &token_masks[tk],
                        &params.pair_norm_weight,
                        &params.pair_norm_bias,
                        &params.proj_pair_bias,
                        &scratch.init_acc,
                        &scratch.init_max,
                        &scratch.init_sum,
                        &mut scratch.acc_ping,
                        &mut scratch.max_ping,
                        &mut scratch.sum_ping,
                    ),
                )
                .await?;
            } else if tk % 2 == 1 {
                launch(
                    k::attend_online_step,
                    (
                        &mut *device,
                        &scratch.proj_tiles[tq],
                        &scratch.proj_tiles[tk],
                        &p_view,
                        &token_masks[tk],
                        &params.pair_norm_weight,
                        &params.pair_norm_bias,
                        &params.proj_pair_bias,
                        &scratch.acc_ping,
                        &scratch.max_ping,
                        &scratch.sum_ping,
                        &mut scratch.acc_pong,
                        &mut scratch.max_pong,
                        &mut scratch.sum_pong,
                    ),
                )
                .await?;
            } else {
                launch(
                    k::attend_online_step,
                    (
                        &mut *device,
                        &scratch.proj_tiles[tq],
                        &scratch.proj_tiles[tk],
                        &p_view,
                        &token_masks[tk],
                        &params.pair_norm_weight,
                        &params.pair_norm_bias,
                        &params.proj_pair_bias,
                        &scratch.acc_pong,
                        &scratch.max_pong,
                        &scratch.sum_pong,
                        &mut scratch.acc_ping,
                        &mut scratch.max_ping,
                        &mut scratch.sum_ping,
                    ),
                )
                .await?;
            }
            pair_grid[tq][tk] = Some(p_view.relabel());
        }

        let (final_acc, final_sum) = if tiles % 2 == 1 {
            (&scratch.acc_ping, &scratch.sum_ping)
        } else {
            (&scratch.acc_pong, &scratch.sum_pong)
        };
        let s_tile = single_tiles[tq].take().expect("single tile present");
        let s_view: HbmTensor<f32, m![1], m![Tokens, Channels]> = s_tile.relabel();
        let mut out_tile = scratch.out_tiles[tq].take().expect("out_tile present");
        launch(
            k::finish,
            (
                &mut *device,
                &s_view,
                &scratch.proj_tiles[tq],
                final_acc,
                final_sum,
                &params.proj_out,
                &mut out_tile,
            ),
        )
        .await?;
        scratch.out_tiles[tq] = Some(s_view.relabel());
        out_tiles.push(out_tile.relabel());
    }

    let updated_single = TiledSingle {
        logical_tokens,
        tiles: out_tiles,
    };
    let restored_pair = TiledPair {
        logical_tokens,
        tiles: pair_grid
            .into_iter()
            .map(|row| row.into_iter().map(Option::unwrap).collect())
            .collect(),
    };
    Ok((updated_single, restored_pair))
}
