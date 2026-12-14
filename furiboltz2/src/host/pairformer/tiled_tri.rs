//! Host driver for 256-token tiled `TriangleMultiplication` (`N = 256 * k`, `N > 512`), running `tiled256`'s
//! `front_out`/`front_in`, FP32 `contract_accumulate` and `epilogue` kernels. Every tile's `b` projection is computed
//! once and kept, since each output row contracts with every row's `b`.
#![allow(dead_code)]

use super::sublayers::SingleLaunchTriangleParams;
use super::{Direction, NamedWeights};
use crate::host::tiled::TiledPair;
use crate::host::values::{HbmValues, zeros_bf16, zeros_f32};
use crate::pairformer::residual_stream::pair256;
use crate::pairformer::triangle_multiplication::tiled256::{
    self as k, C, F, I, J, K, T, TileAcc,
};
use eyre::Result;
use furiosa_opt_std::prelude::*;
use std::sync::Arc;

pub type TiledTriangleParams = SingleLaunchTriangleParams<F, T, C>;

pub type OutgoingMaskTile = HbmTensor<f32, m![1], m![I, K, 1 # 8]>;

pub type IncomingMaskTile = HbmTensor<f32, m![1], m![K, I, 1 # 8]>;

pub struct TiledTriangleScratch {
    a_tiles: Vec<Option<HbmTensor<bf16, m![1], m![C, I, K]>>>,
    gate_tiles: Vec<HbmTensor<bf16, m![1], m![I, K, C]>>,
    b_cache: Vec<Vec<Option<HbmTensor<bf16, m![1], m![C, I, K]>>>>,
    remote_a: Option<HbmTensor<bf16, m![1], m![C, I, K]>>,
    remote_b: Option<HbmTensor<bf16, m![1], m![C, I, K]>>,
    remote_gate: HbmTensor<bf16, m![1], m![I, K, C]>,
    acc: TileAcc,
}

impl TiledTriangleParams {
    pub async fn load_tiled(
        device: &mut Device,
        source: &impl NamedWeights,
        name: &str,
    ) -> Result<Arc<Self>> {
        Ok(Arc::new(Self::new(device, source, name).await?))
    }
}

impl TiledTriangleScratch {
    pub async fn new(device: &mut Device, tile_count: usize) -> Result<Self> {
        let mut a_tiles = Vec::with_capacity(tile_count);
        let mut gate_tiles = Vec::with_capacity(tile_count);
        let mut b_cache = Vec::with_capacity(tile_count);
        for _ in 0..tile_count {
            a_tiles.push(Some(zeros_bf16(device).await?));
            gate_tiles.push(zeros_bf16(device).await?);
            let mut row = Vec::with_capacity(tile_count);
            for _ in 0..tile_count {
                row.push(Some(zeros_bf16(device).await?));
            }
            b_cache.push(row);
        }
        Ok(Self {
            a_tiles,
            gate_tiles,
            b_cache,
            remote_a: Some(zeros_bf16(device).await?),
            remote_b: Some(zeros_bf16(device).await?),
            remote_gate: zeros_bf16(device).await?,
            acc: zeros_f32(device).await?,
        })
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_front_out(
    device: &mut Device,
    params: &TiledTriangleParams,
    tile: pair256::State,
    mask: &OutgoingMaskTile,
    a: &mut HbmTensor<bf16, m![1], m![C, I, K]>,
    b: &mut HbmTensor<bf16, m![1], m![C, I, K]>,
    gate: &mut HbmTensor<bf16, m![1], m![I, K, C]>,
) -> Result<pair256::State> {
    let z: HbmTensor<f32, m![1], m![I, K, F]> = tile.relabel();
    launch(
        k::front_out,
        (
            &mut *device,
            &z,
            &params.norm_in_weight,
            &params.norm_in_bias,
            &params.front,
            &params.gate_out,
            mask,
            a,
            b,
            gate,
        ),
    )
    .await?;
    Ok(z.relabel())
}

#[allow(clippy::too_many_arguments)]
async fn run_front_in(
    device: &mut Device,
    params: &TiledTriangleParams,
    tile: pair256::State,
    mask: &IncomingMaskTile,
    a: HbmTensor<bf16, m![1], m![C, I, K]>,
    b: HbmTensor<bf16, m![1], m![C, I, K]>,
    gate: &mut HbmTensor<bf16, m![1], m![I, K, C]>,
) -> Result<(
    pair256::State,
    HbmTensor<bf16, m![1], m![C, I, K]>,
    HbmTensor<bf16, m![1], m![C, I, K]>,
)> {
    let z: HbmTensor<f32, m![1], m![I, K, F]> = tile.relabel();
    let mut a_in: HbmTensor<bf16, m![1], m![C, K, I]> = a.relabel();
    let mut b_in: HbmTensor<bf16, m![1], m![C, K, I]> = b.relabel();
    launch(
        k::front_in,
        (
            &mut *device,
            &z,
            &params.norm_in_weight,
            &params.norm_in_bias,
            &params.front,
            &params.gate_out,
            mask,
            &mut a_in,
            &mut b_in,
            gate,
        ),
    )
    .await?;
    Ok((z.relabel(), a_in.relabel(), b_in.relabel()))
}

async fn run_epilogue(
    device: &mut Device,
    params: &TiledTriangleParams,
    tile: pair256::State,
    acc: &TileAcc,
    gate: &HbmTensor<bf16, m![1], m![I, K, C]>,
    out_tile: pair256::State,
) -> Result<(pair256::State, pair256::State)> {
    let z: HbmTensor<f32, m![1], m![I, K, F]> = tile.relabel();
    let mut output: HbmTensor<f32, m![1], m![I, J, C]> = out_tile.relabel();
    launch(
        k::epilogue,
        (
            &mut *device,
            &z,
            acc,
            gate,
            &params.norm_out_weight,
            &params.norm_out_bias,
            &params.proj_out,
            &mut output,
        ),
    )
    .await?;
    Ok((z.relabel(), output.relabel()))
}

/// Runs tiled `TriangleMultiplication` (`Outgoing` or `Incoming`), writing the FP32 residual update into `out_pair`.
#[allow(clippy::too_many_arguments)]
pub async fn run_tiled_triangle_multiplication(
    device: &mut Device,
    params: &TiledTriangleParams,
    scratch: &mut TiledTriangleScratch,
    pair: TiledPair,
    out_pair: TiledPair,
    outgoing_masks: &[Vec<OutgoingMaskTile>],
    incoming_masks: &[Vec<IncomingMaskTile>],
    direction: Direction,
) -> Result<(TiledPair, TiledPair)> {
    let tiles = pair.tile_count();
    let logical_tokens = pair.logical_tokens;
    let mut grid: Vec<Vec<Option<pair256::State>>> = pair
        .tiles
        .into_iter()
        .map(|row| row.into_iter().map(Some).collect())
        .collect();
    let mut out_grid: Vec<Vec<Option<pair256::State>>> = out_pair
        .tiles
        .into_iter()
        .map(|row| row.into_iter().map(Some).collect())
        .collect();

    match direction {
        Direction::Outgoing => {
            for tj in 0..tiles {
                for tk in 0..tiles {
                    let tile = grid[tj][tk].take().expect("pair tile present");
                    let restored = run_front_out(
                        device,
                        params,
                        tile,
                        &outgoing_masks[tj][tk],
                        scratch.remote_a.as_mut().expect("remote_a present"),
                        scratch.b_cache[tj][tk].as_mut().expect("cached b present"),
                        &mut scratch.remote_gate,
                    )
                    .await?;
                    grid[tj][tk] = Some(restored);
                }
            }
            for ti in 0..tiles {
                for tk in 0..tiles {
                    let tile = grid[ti][tk].take().expect("pair tile present");
                    let restored = run_front_out(
                        device,
                        params,
                        tile,
                        &outgoing_masks[ti][tk],
                        scratch.a_tiles[tk].as_mut().expect("a_tile present"),
                        scratch.remote_b.as_mut().expect("remote_b present"),
                        &mut scratch.gate_tiles[tk],
                    )
                    .await?;
                    grid[ti][tk] = Some(restored);
                }
                for tj in 0..tiles {
                    for tk in 0..tiles {
                        let a_ref = scratch.a_tiles[tk].as_ref().expect("a_tile present");
                        let b_ref = scratch.b_cache[tj][tk].as_ref().expect("cached b present");
                        if tk == 0 {
                            launch(k::contract_init, (&mut *device, a_ref, b_ref, &mut scratch.acc)).await?;
                        } else {
                            launch(k::contract_accumulate, (&mut *device, a_ref, b_ref, &mut scratch.acc))
                                .await?;
                        }
                    }
                    let tile = grid[ti][tj].take().expect("pair tile present");
                    let out_tile = out_grid[ti][tj].take().expect("output tile present");
                    let (restored, updated) = run_epilogue(
                        device,
                        params,
                        tile,
                        &scratch.acc,
                        &scratch.gate_tiles[tj],
                        out_tile,
                    )
                    .await?;
                    grid[ti][tj] = Some(restored);
                    out_grid[ti][tj] = Some(updated);
                }
            }
        }
        Direction::Incoming => {
            for tk in 0..tiles {
                for tj in 0..tiles {
                    let tile = grid[tk][tj].take().expect("pair tile present");
                    let unused_a = scratch.remote_a.take().expect("remote_a present");
                    let cached_b = scratch.b_cache[tk][tj].take().expect("cached b present");
                    let (restored, unused_a, cached_b) = run_front_in(
                        device,
                        params,
                        tile,
                        &incoming_masks[tk][tj],
                        unused_a,
                        cached_b,
                        &mut scratch.remote_gate,
                    )
                    .await?;
                    grid[tk][tj] = Some(restored);
                    scratch.remote_a = Some(unused_a);
                    scratch.b_cache[tk][tj] = Some(cached_b);
                }
            }
            for ti in 0..tiles {
                for tk in 0..tiles {
                    let tile = grid[tk][ti].take().expect("pair tile present");
                    let a_buf = scratch.a_tiles[tk].take().expect("a_tile present");
                    let b_buf = scratch.remote_b.take().expect("remote_b present");
                    let (restored, a_out, b_out) = run_front_in(
                        device,
                        params,
                        tile,
                        &incoming_masks[tk][ti],
                        a_buf,
                        b_buf,
                        &mut scratch.remote_gate,
                    )
                    .await?;
                    grid[tk][ti] = Some(restored);
                    scratch.a_tiles[tk] = Some(a_out);
                    scratch.remote_b = Some(b_out);
                }
                for tj in 0..tiles {
                    for tk in 0..tiles {
                        let a_ref = scratch.a_tiles[tk].as_ref().expect("a_tile present");
                        let b_ref = scratch.b_cache[tk][tj].as_ref().expect("cached b present");
                        if tk == 0 {
                            launch(k::contract_init, (&mut *device, a_ref, b_ref, &mut scratch.acc)).await?;
                        } else {
                            launch(k::contract_accumulate, (&mut *device, a_ref, b_ref, &mut scratch.acc))
                                .await?;
                        }
                    }
                    let tile = grid[ti][tj].take().expect("pair tile present");
                    let ra = scratch.remote_a.take().expect("remote_a present");
                    let rb = scratch.remote_b.take().expect("remote_b present");
                    let (tile, ra_out, rb_out) = run_front_in(
                        device,
                        params,
                        tile,
                        &incoming_masks[ti][tj],
                        ra,
                        rb,
                        &mut scratch.remote_gate,
                    )
                    .await?;
                    scratch.remote_a = Some(ra_out);
                    scratch.remote_b = Some(rb_out);
                    let out_tile = out_grid[ti][tj].take().expect("output tile present");
                    let (restored, updated) = run_epilogue(
                        device,
                        params,
                        tile,
                        &scratch.acc,
                        &scratch.remote_gate,
                        out_tile,
                    )
                    .await?;
                    grid[ti][tj] = Some(restored);
                    out_grid[ti][tj] = Some(updated);
                }
            }
        }
    }

    let restored = TiledPair {
        logical_tokens,
        tiles: grid
            .into_iter()
            .map(|row| row.into_iter().map(|t| t.expect("tile restored")).collect())
            .collect(),
    };
    let updated = TiledPair {
        logical_tokens,
        tiles: out_grid
            .into_iter()
            .map(|row| row.into_iter().map(|t| t.expect("tile updated")).collect())
            .collect(),
    };
    Ok((restored, updated))
}
