//! Host driver for 256-token tiled online-softmax `TriangleAttention` (`N = 256 * k`, `N > 512`), running `tiled256`'s
//! `project_bias_*`, `project_qkvg_*`, `attend_online_step` and `finish_*` kernels.
#![allow(dead_code)]

use super::sublayers::WaveTriangleAttentionWeights;
use super::{NamedWeights, Node};
use crate::host::tiled::TiledPair;
use crate::host::values::{HbmValues, upload, zeros_bf16, zeros_f32};
use crate::pairformer::residual_stream::pair256;
use crate::pairformer::triangle_attention::tiled256::{
    self as k, AccTile, BiasTile, C, D, GateTile, H, I, J, K, KTile, L8, O, P4, QTile, StatTile,
    VTile,
};
use eyre::Result;
use furiosa_opt_std::prelude::*;
use std::sync::Arc;

pub type TiledTriangleAttentionParams =
    WaveTriangleAttentionWeights<C, H, P4, D, m![H, L8, C], O>;

pub type AttentionMaskTile = HbmTensor<f32, m![1], m![I, K]>;

/// Initial running max: finite, so `init - new_max` never produces `NaN`.
const INIT_MAX: f32 = -1.0e30;

pub struct TiledTriangleAttentionScratch {
    bias_tiles: Vec<Vec<BiasTile>>,
    q_row: Vec<QTile>,
    k_row: Vec<KTile>,
    v_row: Vec<VTile>,
    gate_row: Vec<GateTile>,
    init_acc: AccTile,
    init_max: StatTile,
    init_sum: StatTile,
    acc_ping: AccTile,
    acc_pong: AccTile,
    max_ping: StatTile,
    max_pong: StatTile,
    sum_ping: StatTile,
    sum_pong: StatTile,
}

impl TiledTriangleAttentionParams {
    pub async fn load_tiled(
        device: &mut Device,
        source: &impl NamedWeights,
        node: Node,
    ) -> Result<Arc<Self>> {
        let is_ending = matches!(node, Node::Ending);
        let weights = Self::new_with_bias_pad(device, source, is_ending, |original| {
            let mut padded = vec![0.0f32; H::SIZE * L8::SIZE * C::SIZE];
            for head in 0..H::SIZE {
                let src = &original[head * C::SIZE..(head + 1) * C::SIZE];
                let dst_offset = head * L8::SIZE * C::SIZE;
                padded[dst_offset..dst_offset + C::SIZE].copy_from_slice(src);
            }
            padded
        })
        .await?;
        Ok(Arc::new(weights))
    }
}

impl TiledTriangleAttentionScratch {
    pub async fn new(device: &mut Device, tile_count: usize) -> Result<Self> {
        let mut bias_tiles = Vec::with_capacity(tile_count);
        for _ in 0..tile_count {
            let mut row = Vec::with_capacity(tile_count);
            for _ in 0..tile_count {
                row.push(zeros_bf16(device).await?);
            }
            bias_tiles.push(row);
        }
        let mut q_row = Vec::with_capacity(tile_count);
        let mut k_row = Vec::with_capacity(tile_count);
        let mut v_row = Vec::with_capacity(tile_count);
        let mut gate_row = Vec::with_capacity(tile_count);
        for _ in 0..tile_count {
            q_row.push(zeros_bf16(device).await?);
            k_row.push(zeros_bf16(device).await?);
            v_row.push(zeros_bf16(device).await?);
            gate_row.push(zeros_bf16(device).await?);
        }
        let stat_len = StatTile::size() / std::mem::size_of::<f32>();
        let init_max = upload(device, vec![INIT_MAX; stat_len]).await?;
        Ok(Self {
            bias_tiles,
            q_row,
            k_row,
            v_row,
            gate_row,
            init_acc: zeros_f32(device).await?,
            init_max,
            init_sum: zeros_f32(device).await?,
            acc_ping: zeros_f32(device).await?,
            acc_pong: zeros_f32(device).await?,
            max_ping: zeros_f32(device).await?,
            max_pong: zeros_f32(device).await?,
            sum_ping: zeros_f32(device).await?,
            sum_pong: zeros_f32(device).await?,
        })
    }
}

async fn run_project_bias(
    device: &mut Device,
    params: &TiledTriangleAttentionParams,
    tile: pair256::State,
    node: Node,
    bias_out: &mut BiasTile,
) -> Result<pair256::State> {
    match node {
        Node::Starting => {
            let z: HbmTensor<f32, m![1], m![I, J, C]> = tile.relabel();
            launch(
                k::project_bias_starting,
                (
                    &mut *device,
                    &z,
                    &params.norm_weight,
                    &params.norm_bias,
                    &params.proj_bias,
                    bias_out,
                ),
            )
            .await?;
            Ok(z.relabel())
        }
        Node::Ending => {
            let z: HbmTensor<f32, m![1], m![J, I, C]> = tile.relabel();
            launch(
                k::project_bias_ending,
                (
                    &mut *device,
                    &z,
                    &params.norm_weight,
                    &params.norm_bias,
                    &params.proj_bias,
                    bias_out,
                ),
            )
            .await?;
            Ok(z.relabel())
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_project_qkvg(
    device: &mut Device,
    params: &TiledTriangleAttentionParams,
    tile: pair256::State,
    node: Node,
    q_out: &mut QTile,
    k_out: &mut KTile,
    v_out: &mut VTile,
    gate_out: &mut GateTile,
) -> Result<pair256::State> {
    match node {
        Node::Starting => {
            let z: HbmTensor<f32, m![1], m![I, J, C]> = tile.relabel();
            launch(
                k::project_qkvg_starting,
                (
                    &mut *device,
                    &z,
                    &params.norm_weight,
                    &params.norm_bias,
                    &params.proj_qkgv,
                    q_out,
                    k_out,
                    v_out,
                    gate_out,
                ),
            )
            .await?;
            Ok(z.relabel())
        }
        Node::Ending => {
            let z: HbmTensor<f32, m![1], m![J, I, C]> = tile.relabel();
            launch(
                k::project_qkvg_ending,
                (
                    &mut *device,
                    &z,
                    &params.norm_weight,
                    &params.norm_bias,
                    &params.proj_qkgv,
                    q_out,
                    k_out,
                    v_out,
                    gate_out,
                ),
            )
            .await?;
            Ok(z.relabel())
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_finish(
    device: &mut Device,
    params: &TiledTriangleAttentionParams,
    tile: pair256::State,
    acc: &AccTile,
    row_sum: &StatTile,
    gate: &GateTile,
    out_tile: pair256::State,
    node: Node,
) -> Result<(pair256::State, pair256::State)> {
    match node {
        Node::Starting => {
            let z: HbmTensor<f32, m![1], m![I, J, C]> = tile.relabel();
            let mut out: HbmTensor<f32, m![1], m![I, J, O]> = out_tile.relabel();
            launch(
                k::finish_starting,
                (
                    &mut *device,
                    &z,
                    acc,
                    row_sum,
                    gate,
                    &params.proj_out,
                    &mut out,
                ),
            )
            .await?;
            Ok((z.relabel(), out.relabel()))
        }
        Node::Ending => {
            let z: HbmTensor<f32, m![1], m![J, I, C]> = tile.relabel();
            let mut out: HbmTensor<f32, m![1], m![J, I, O]> = out_tile.relabel();
            launch(
                k::finish_ending,
                (
                    &mut *device,
                    &z,
                    acc,
                    row_sum,
                    gate,
                    &params.proj_out,
                    &mut out,
                ),
            )
            .await?;
            Ok((z.relabel(), out.relabel()))
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn launch_attend_step(
    device: &mut Device,
    q_tile: &QTile,
    k_tile: &KTile,
    v_tile: &VTile,
    bias_tile: &BiasTile,
    mask_tile: &AttentionMaskTile,
    prev_acc: &AccTile,
    prev_max: &StatTile,
    prev_sum: &StatTile,
    next_acc: &mut AccTile,
    next_max: &mut StatTile,
    next_sum: &mut StatTile,
) -> Result<()> {
    launch(
        k::attend_online_w0_h0,
        (
            &mut *device,
            q_tile,
            k_tile,
            v_tile,
            bias_tile,
            mask_tile,
            prev_acc,
            prev_max,
            prev_sum,
            &mut *next_acc,
            &mut *next_max,
            &mut *next_sum,
        ),
    )
    .await?;
    launch(
        k::attend_online_w0_h1,
        (
            &mut *device,
            q_tile,
            k_tile,
            v_tile,
            bias_tile,
            mask_tile,
            prev_acc,
            prev_max,
            prev_sum,
            &mut *next_acc,
            &mut *next_max,
            &mut *next_sum,
        ),
    )
    .await?;
    launch(
        k::attend_online_w1_h0,
        (
            &mut *device,
            q_tile,
            k_tile,
            v_tile,
            bias_tile,
            mask_tile,
            prev_acc,
            prev_max,
            prev_sum,
            &mut *next_acc,
            &mut *next_max,
            &mut *next_sum,
        ),
    )
    .await?;
    launch(
        k::attend_online_w1_h1,
        (
            &mut *device,
            q_tile,
            k_tile,
            v_tile,
            bias_tile,
            mask_tile,
            prev_acc,
            prev_max,
            prev_sum,
            next_acc,
            next_max,
            next_sum,
        ),
    )
    .await?;
    Ok(())
}

/// Runs tiled `TriangleAttention` (`Starting` or `Ending`) into `out_pair`; returns `(original_pair, updated_pair)`.
/// For `Node::Starting`, `mask_tiles[ti][tk]` is the pair mask `[i, k]`.
/// For `Node::Ending`, `mask_tiles[ti][tk]` is the transposed pair mask `mask_T[i, k] = mask[k, i]`.
pub async fn run_tiled_triangle_attention(
    device: &mut Device,
    params: &TiledTriangleAttentionParams,
    scratch: &mut TiledTriangleAttentionScratch,
    pair: TiledPair,
    out_pair: TiledPair,
    mask_tiles: &[Vec<AttentionMaskTile>],
    node: Node,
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

    for tj in 0..tiles {
        for tk in 0..tiles {
            let (phys_r, phys_c) = match node {
                Node::Starting => (tj, tk),
                Node::Ending => (tk, tj),
            };
            let tile = grid[phys_r][phys_c].take().expect("pair tile present");
            let restored =
                run_project_bias(device, params, tile, node, &mut scratch.bias_tiles[tj][tk])
                    .await?;
            grid[phys_r][phys_c] = Some(restored);
        }
    }

    for ti in 0..tiles {
        for tk in 0..tiles {
            let (phys_r, phys_c) = match node {
                Node::Starting => (ti, tk),
                Node::Ending => (tk, ti),
            };
            let tile = grid[phys_r][phys_c].take().expect("pair tile present");
            let restored = run_project_qkvg(
                device,
                params,
                tile,
                node,
                &mut scratch.q_row[tk],
                &mut scratch.k_row[tk],
                &mut scratch.v_row[tk],
                &mut scratch.gate_row[tk],
            )
            .await?;
            grid[phys_r][phys_c] = Some(restored);
        }

        for tj in 0..tiles {
            for tk in 0..tiles {
                if tk == 0 {
                    launch_attend_step(
                        device,
                        &scratch.q_row[tj],
                        &scratch.k_row[tk],
                        &scratch.v_row[tk],
                        &scratch.bias_tiles[tj][tk],
                        &mask_tiles[ti][tk],
                        &scratch.init_acc,
                        &scratch.init_max,
                        &scratch.init_sum,
                        &mut scratch.acc_ping,
                        &mut scratch.max_ping,
                        &mut scratch.sum_ping,
                    )
                    .await?;
                } else if tk % 2 == 1 {
                    launch_attend_step(
                        device,
                        &scratch.q_row[tj],
                        &scratch.k_row[tk],
                        &scratch.v_row[tk],
                        &scratch.bias_tiles[tj][tk],
                        &mask_tiles[ti][tk],
                        &scratch.acc_ping,
                        &scratch.max_ping,
                        &scratch.sum_ping,
                        &mut scratch.acc_pong,
                        &mut scratch.max_pong,
                        &mut scratch.sum_pong,
                    )
                    .await?;
                } else {
                    launch_attend_step(
                        device,
                        &scratch.q_row[tj],
                        &scratch.k_row[tk],
                        &scratch.v_row[tk],
                        &scratch.bias_tiles[tj][tk],
                        &mask_tiles[ti][tk],
                        &scratch.acc_pong,
                        &scratch.max_pong,
                        &scratch.sum_pong,
                        &mut scratch.acc_ping,
                        &mut scratch.max_ping,
                        &mut scratch.sum_ping,
                    )
                    .await?;
                }
            }

            let (final_acc, final_sum) = if tiles % 2 == 1 {
                (&scratch.acc_ping, &scratch.sum_ping)
            } else {
                (&scratch.acc_pong, &scratch.sum_pong)
            };
            let (phys_r, phys_c) = match node {
                Node::Starting => (ti, tj),
                Node::Ending => (tj, ti),
            };
            let tile = grid[phys_r][phys_c].take().expect("pair tile present");
            let out_tile = out_grid[phys_r][phys_c]
                .take()
                .expect("output tile present");
            let (restored, updated) = run_finish(
                device,
                params,
                tile,
                final_acc,
                final_sum,
                &scratch.gate_row[tj],
                out_tile,
                node,
            )
            .await?;
            grid[phys_r][phys_c] = Some(restored);
            out_grid[phys_r][phys_c] = Some(updated);
        }
    }

    let original = TiledPair {
        logical_tokens,
        tiles: grid
            .into_iter()
            .map(|row| row.into_iter().map(Option::unwrap).collect())
            .collect(),
    };
    let updated = TiledPair {
        logical_tokens,
        tiles: out_grid
            .into_iter()
            .map(|row| row.into_iter().map(Option::unwrap).collect())
            .collect(),
    };
    Ok((original, updated))
}
