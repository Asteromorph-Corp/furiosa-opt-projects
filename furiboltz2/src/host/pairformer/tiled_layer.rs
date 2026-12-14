//! Full 256-token tiled Pairformer layer (`N = 256 * k`, `N > 512`) over [`TiledSingle`] and [`TiledPair`].
#![allow(dead_code)]

use super::sublayers::{PairTransitionWeights, SingleTransitionWeights};
use super::tiled_apb::{
    TiledAttentionPairBiasParams, TiledAttentionPairBiasScratch, TokenMaskTile,
    run_tiled_attention_pair_bias,
};
use super::tiled_att::{
    AttentionMaskTile, TiledTriangleAttentionParams, TiledTriangleAttentionScratch,
    run_tiled_triangle_attention,
};
use super::tiled_tri::{
    IncomingMaskTile, OutgoingMaskTile, TiledTriangleParams, TiledTriangleScratch,
    run_tiled_triangle_multiplication,
};
use super::{Direction, NamedWeights, Node, expand_triangle_masks, upload_f32};
use crate::host::tiled::{
    TILE, TiledPair, TiledSingle, pack_pair_mask_tiles, pack_token_mask_tiles,
};
use crate::host::values::HbmValues;
use crate::ops_transition_integration::single_shard256_f32 as ts_kernel;
use crate::ops_transition_layer::n256 as tz_kernel;
use eyre::Result;
use furiosa_opt_std::prelude::*;
use std::sync::Arc;

pub type TiledPairTransitionParams =
    PairTransitionWeights<tz_kernel::P, tz_kernel::C, tz_kernel::H>;

pub type TiledSingleTransitionParams = SingleTransitionWeights<ts_kernel::C, ts_kernel::H>;

pub struct TiledPairParameters {
    pub tri_mul_out: Arc<TiledTriangleParams>,
    pub tri_mul_in: Arc<TiledTriangleParams>,
    pub tri_att_start: Arc<TiledTriangleAttentionParams>,
    pub tri_att_end: Arc<TiledTriangleAttentionParams>,
    pub transition_z: Arc<TiledPairTransitionParams>,
}

pub struct TiledLayerParameters {
    pub pair: TiledPairParameters,
    pub attention: Arc<TiledAttentionPairBiasParams>,
    pub transition_s: Arc<TiledSingleTransitionParams>,
}

impl TiledPairParameters {
    pub async fn load(device: &mut Device, source: &impl NamedWeights) -> Result<Self> {
        Ok(Self {
            tri_mul_out: TiledTriangleParams::load_tiled(device, source, "tri_mul_out").await?,
            tri_mul_in: TiledTriangleParams::load_tiled(device, source, "tri_mul_in").await?,
            tri_att_start: TiledTriangleAttentionParams::load_tiled(device, source, Node::Starting)
                .await?,
            tri_att_end: TiledTriangleAttentionParams::load_tiled(device, source, Node::Ending)
                .await?,
            transition_z: Arc::new(TiledPairTransitionParams::new(device, source).await?),
        })
    }
}

impl TiledLayerParameters {
    pub async fn load(device: &mut Device, source: &impl NamedWeights) -> Result<Self> {
        Ok(Self {
            pair: TiledPairParameters::load(device, source).await?,
            attention: TiledAttentionPairBiasParams::load_tiled(device, source).await?,
            transition_s: Arc::new(TiledSingleTransitionParams::new(device, source).await?),
        })
    }
}

pub struct TiledPairformerMasks {
    pub logical_tokens: usize,
    pub token_masks: Vec<TokenMaskTile>,
    pub att_start_masks: Vec<Vec<AttentionMaskTile>>,
    pub att_end_masks: Vec<Vec<AttentionMaskTile>>,
    pub tri_outgoing_masks: Vec<Vec<OutgoingMaskTile>>,
    pub tri_incoming_masks: Vec<Vec<IncomingMaskTile>>,
}

impl TiledPairformerMasks {
    pub async fn upload(
        device: &mut Device,
        token_mask: &[f32],
        pair_mask: &[f32],
        attention_mask: &[f32],
        logical_tokens: usize,
    ) -> Result<Self> {
        let token_host_tiles = pack_token_mask_tiles(token_mask, logical_tokens)?;
        let tiles = token_host_tiles.len();
        let mut token_masks = Vec::with_capacity(tiles);
        for host_tile in token_host_tiles {
            token_masks.push(upload_f32(device, host_tile).await?);
        }

        let pair_host_tiles = pack_pair_mask_tiles(pair_mask, logical_tokens)?;
        let att_host_tiles = pack_pair_mask_tiles(attention_mask, logical_tokens)?;

        let mut att_start_masks = Vec::with_capacity(tiles);
        let mut att_end_masks = Vec::with_capacity(tiles);
        let mut tri_outgoing_masks = Vec::with_capacity(tiles);
        let mut tri_incoming_masks = Vec::with_capacity(tiles);

        for ti in 0..tiles {
            let mut start_row = Vec::with_capacity(tiles);
            let mut end_row = Vec::with_capacity(tiles);
            let mut out_row = Vec::with_capacity(tiles);
            let mut in_row = Vec::with_capacity(tiles);
            for tj in 0..tiles {
                start_row.push(upload_f32(device, att_host_tiles[ti][tj].clone()).await?);
                let src_t = &att_host_tiles[tj][ti];
                let mut transposed = vec![0.0f32; TILE * TILE];
                for r in 0..TILE {
                    for c in 0..TILE {
                        transposed[r * TILE + c] = src_t[c * TILE + r];
                    }
                }
                end_row.push(upload_f32(device, transposed).await?);

                let (outgoing, incoming) = expand_triangle_masks(&pair_host_tiles[ti][tj], TILE);
                out_row.push(upload_f32(device, outgoing).await?);
                in_row.push(upload_f32(device, incoming).await?);
            }
            att_start_masks.push(start_row);
            att_end_masks.push(end_row);
            tri_outgoing_masks.push(out_row);
            tri_incoming_masks.push(in_row);
        }

        Ok(Self {
            logical_tokens,
            token_masks,
            att_start_masks,
            att_end_masks,
            tri_outgoing_masks,
            tri_incoming_masks,
        })
    }
}

/// Reusable HBM scratch buffers shared across all layers of a tiled Pairformer stack.
pub struct TiledPairformerScratch {
    pub tri: TiledTriangleScratch,
    pub att: TiledTriangleAttentionScratch,
    pub apb: TiledAttentionPairBiasScratch,
    pub out_pair: Option<TiledPair>,
}

impl TiledPairformerScratch {
    pub async fn new(device: &mut Device, tile_count: usize) -> Result<Self> {
        Ok(Self {
            tri: TiledTriangleScratch::new(device, tile_count).await?,
            att: TiledTriangleAttentionScratch::new(device, tile_count).await?,
            apb: TiledAttentionPairBiasScratch::new(device, tile_count).await?,
            out_pair: Some(TiledPair::zeros(device, tile_count * TILE).await?),
        })
    }
}

/// Runs the pair-track sublayers on a `TiledPair` without per-sublayer HBM allocations.
pub async fn run_tiled_pair_layer(
    device: &mut Device,
    params: &TiledPairParameters,
    scratch: &mut TiledPairformerScratch,
    pair: TiledPair,
    masks: &TiledPairformerMasks,
) -> Result<TiledPair> {
    let out_pair = scratch.out_pair.take().expect("out_pair scratch present");
    let (out_pair, pair) = run_tiled_triangle_multiplication(
        device,
        &params.tri_mul_out,
        &mut scratch.tri,
        pair,
        out_pair,
        &masks.tri_outgoing_masks,
        &masks.tri_incoming_masks,
        Direction::Outgoing,
    )
    .await?;
    let (out_pair, pair) = run_tiled_triangle_multiplication(
        device,
        &params.tri_mul_in,
        &mut scratch.tri,
        pair,
        out_pair,
        &masks.tri_outgoing_masks,
        &masks.tri_incoming_masks,
        Direction::Incoming,
    )
    .await?;
    let (out_pair, pair) = run_tiled_triangle_attention(
        device,
        &params.tri_att_start,
        &mut scratch.att,
        pair,
        out_pair,
        &masks.att_start_masks,
        Node::Starting,
    )
    .await?;
    let (out_pair, pair) = run_tiled_triangle_attention(
        device,
        &params.tri_att_end,
        &mut scratch.att,
        pair,
        out_pair,
        &masks.att_end_masks,
        Node::Ending,
    )
    .await?;
    scratch.out_pair = Some(out_pair);

    use tz_kernel::{C, R};
    let tz = &params.transition_z;
    let logical_tokens = pair.logical_tokens;
    let mut updated_tiles = Vec::with_capacity(pair.tiles.len());
    for row in pair.tiles {
        let mut updated_row = Vec::with_capacity(row.len());
        for tile in row {
            let rows: HbmTensor<f32, m![1], m![R, C]> = tile.relabel();
            let out = launch(
                tz_kernel::forward_cached_amp,
                (&mut *device, &rows, &tz.norm, &tz.fc1, &tz.fc2, &tz.fc3),
            )
            .await?;
            updated_row.push(out.relabel());
        }
        updated_tiles.push(updated_row);
    }

    Ok(TiledPair {
        logical_tokens,
        tiles: updated_tiles,
    })
}

pub async fn run_tiled_pairformer_layer(
    device: &mut Device,
    params: &TiledLayerParameters,
    scratch: &mut TiledPairformerScratch,
    single: TiledSingle,
    pair: TiledPair,
    masks: &TiledPairformerMasks,
) -> Result<(TiledSingle, TiledPair)> {
    let pair = run_tiled_pair_layer(device, &params.pair, scratch, pair, masks).await?;
    let (single, pair) = run_tiled_attention_pair_bias(
        device,
        &params.attention,
        &mut scratch.apb,
        single,
        pair,
        &masks.token_masks,
    )
    .await?;

    use ts_kernel::{C, R};
    let ts = &params.transition_s;
    let logical_tokens = single.logical_tokens;
    let mut updated_single_tiles = Vec::with_capacity(single.tiles.len());
    for tile in single.tiles {
        let rows: HbmTensor<f32, m![1], m![R, C]> = tile.relabel();
        let out = launch(
            ts_kernel::forward_residual,
            (
                &mut *device,
                &rows,
                &ts.norm_weight,
                &ts.norm_bias,
                &ts.fc1,
                &ts.fc2,
                &ts.fc3,
            ),
        )
        .await?;
        updated_single_tiles.push(out.relabel());
    }

    Ok((
        TiledSingle {
            logical_tokens,
            tiles: updated_single_tiles,
        },
        pair,
    ))
}

/// Deterministic pseudo-random `NamedWeights` with Boltz-2's Pairformer layer shapes, for checks without a checkpoint.
struct SyntheticLayerWeights {
    seed: u64,
}

impl SyntheticLayerWeights {
    fn fill(&self, name: &str, len: usize) -> Vec<f32> {
        let mut state = self.seed ^ 0x9e37_79b9_7f4a_7c15;
        for byte in name.bytes() {
            state = state.wrapping_mul(0x1000_0000_01b3) ^ u64::from(byte);
        }
        let is_norm_weight = name.ends_with("norm.weight")
            || name.ends_with("norm_in.weight")
            || name.ends_with("norm_out.weight")
            || name.ends_with("layer_norm.weight")
            || name.ends_with("pre_norm_s.weight")
            || name.ends_with("proj_z.0.weight");
        let is_bias = name.ends_with(".bias");
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let unit = ((state >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
                if is_norm_weight {
                    1.0 + 0.05 * unit
                } else if is_bias {
                    0.02 * unit
                } else {
                    0.04 * unit
                }
            })
            .collect()
    }
}

impl NamedWeights for SyntheticLayerWeights {
    fn weight(&self, name: &str) -> Result<crate::host::fixtures::Tensor> {
        let shape = super::layer_parameter_shapes()
            .into_iter()
            .find(|(candidate, _)| *candidate == name)
            .map(|(_, shape)| shape)
            .ok_or_else(|| eyre::eyre!("unknown pairformer weight: {name}"))?;
        let len: usize = shape.iter().product();
        Ok(crate::host::fixtures::Tensor {
            shape,
            values: self.fill(name, len),
        })
    }
}

fn make_deterministic_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let unit = ((state >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            unit * scale
        })
        .collect()
}

fn diff_stats(reference: &[f32], candidate: &[f32]) -> (f32, f32, f32, f64) {
    assert_eq!(reference.len(), candidate.len());
    let mut max_abs = 0.0f32;
    let mut sum_abs = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    for (&ref_v, &cand_v) in reference.iter().zip(candidate.iter()) {
        let diff = (ref_v - cand_v).abs();
        if diff > max_abs {
            max_abs = diff;
        }
        sum_abs += f64::from(diff);
        sum_sq += f64::from(diff) * f64::from(diff);
        dot += f64::from(ref_v) * f64::from(cand_v);
        norm_a += f64::from(ref_v) * f64::from(ref_v);
        norm_b += f64::from(cand_v) * f64::from(cand_v);
    }
    let n = reference.len().max(1) as f64;
    let cosine = dot / (norm_a.sqrt() * norm_b.sqrt()).max(1e-12);
    (
        max_abs,
        (sum_abs / n) as f32,
        (sum_sq / n).sqrt() as f32,
        cosine,
    )
}

/// Live NPU parity check of `TiledPairformerLayer` against static `Tokens512`, then larger tiled runs.
pub async fn run_tiled_pairformer_parity_check() -> Result<()> {
    use super::{Bucket, Layer, Masks, Tokens512};
    use std::time::Instant;

    let mut device =
        Device::new(crate::pairformer::triangle_multiplication::tiled256::front_out.topology())?;

    let source = SyntheticLayerWeights { seed: 42 };
    let static_params = Arc::new(Tokens512::load(&mut device, &source).await?);
    let tiled_params = TiledLayerParameters::load(&mut device, &source).await?;

    let logical = 480usize;
    let padded = 512usize;
    let single_host = make_deterministic_vec(101, logical * 384, 0.5);
    let pair_host = make_deterministic_vec(202, logical * logical * 128, 0.5);

    let mut single_512_in = vec![0.0f32; padded * 384];
    single_512_in[..logical * 384].copy_from_slice(&single_host);
    let mut pair_512_in = vec![0.0f32; padded * padded * 128];
    for r in 0..logical {
        let src = r * logical * 128;
        let dst = r * padded * 128;
        pair_512_in[dst..dst + logical * 128].copy_from_slice(&pair_host[src..src + logical * 128]);
    }
    let token_mask_logical = vec![1.0f32; logical];
    let pair_mask_logical = vec![1.0f32; logical * logical];
    let static_masks =
        Masks::<Tokens512>::upload(&mut device, &token_mask_logical, &pair_mask_logical, logical)
            .await?;
    let mut static_layer = Layer::<Tokens512>::from_parameters(&mut device, static_params).await?;
    let (s512, z512) = Tokens512::upload(&mut device, &single_512_in, &pair_512_in).await?;
    let t0 = Instant::now();
    let (s512_out, z512_out) = static_layer
        .forward(&mut device, s512, z512, &static_masks)
        .await?;
    let static_ms = t0.elapsed().as_secs_f64() * 1e3;
    use crate::pairformer::residual_stream::{pair512::Values as Pair512Values, single512::Values as Single512Values};
    let s512_host = s512_out
        .to_host::<m![Single512Values]>(&mut device.pdma)
        .await?
        .into_vec();
    let z512_host = z512_out
        .to_host::<m![Pair512Values]>(&mut device.pdma)
        .await?
        .into_vec();

    let tiled_masks = TiledPairformerMasks::upload(
        &mut device,
        &token_mask_logical,
        &pair_mask_logical,
        &pair_mask_logical,
        logical,
    )
    .await?;
    let mut scratch2 = TiledPairformerScratch::new(&mut device, 2).await?;
    let s_tiled = TiledSingle::upload_from_host(&mut device, &single_host, logical).await?;
    let z_tiled = TiledPair::upload_from_host(&mut device, &pair_host, logical).await?;
    let t1 = Instant::now();
    let (s_tiled_out, z_tiled_out) = run_tiled_pairformer_layer(
        &mut device,
        &tiled_params,
        &mut scratch2,
        s_tiled,
        z_tiled,
        &tiled_masks,
    )
    .await?;
    let tiled_cold_ms = t1.elapsed().as_secs_f64() * 1e3;
    let s_tiled_host = s_tiled_out.download_to_host(&mut device).await?;
    let z_tiled_host = z_tiled_out.download_to_host(&mut device).await?;

    let t2 = Instant::now();
    let (_s_warm, _z_warm) = run_tiled_pairformer_layer(
        &mut device,
        &tiled_params,
        &mut scratch2,
        s_tiled_out,
        z_tiled_out,
        &tiled_masks,
    )
    .await?;
    let tiled_warm_ms = t2.elapsed().as_secs_f64() * 1e3;

    let s512_logical = &s512_host[..logical * 384];
    let mut z512_logical = Vec::with_capacity(logical * logical * 128);
    for r in 0..logical {
        let off = r * padded * 128;
        z512_logical.extend_from_slice(&z512_host[off..off + logical * 128]);
    }

    let (s_max, s_mean, s_rmse, s_cos) = diff_stats(s512_logical, &s_tiled_host);
    let (z_max, z_mean, z_rmse, z_cos) = diff_stats(&z512_logical, &z_tiled_host);
    println!(
        "[PARITY N=512 logical={logical}] static={static_ms:.2}ms tiled_cold(2x2)={tiled_cold_ms:.2}ms tiled_warm(2x2)={tiled_warm_ms:.2}ms warm_ratio={:.2}x",
        tiled_warm_ms / static_ms.max(1e-6)
    );
    println!(
        "  single: max_abs={s_max:.6} mean_abs={s_mean:.6} rmse={s_rmse:.6} cosine={s_cos:.8}"
    );
    println!(
        "  pair:   max_abs={z_max:.6} mean_abs={z_mean:.6} rmse={z_rmse:.6} cosine={z_cos:.8}"
    );
    eyre::ensure!(
        s_tiled_host.iter().all(|v| v.is_finite()) && z_tiled_host.iter().all(|v| v.is_finite()),
        "non-finite output at N=512"
    );
    eyre::ensure!(
        s_cos > 0.9999 && z_cos > 0.9999,
        "parity cosine too low: single={s_cos}, pair={z_cos}"
    );

    for &n_tokens in &[768usize, 1024usize] {
        let tiles = n_tokens / TILE;
        let s_host = make_deterministic_vec(303 + n_tokens as u64, n_tokens * 384, 0.5);
        let z_host = make_deterministic_vec(404 + n_tokens as u64, n_tokens * n_tokens * 128, 0.5);
        let tok_mask = vec![1.0f32; n_tokens];
        let p_mask = vec![1.0f32; n_tokens * n_tokens];
        let masks = TiledPairformerMasks::upload(
            &mut device,
            &tok_mask,
            &p_mask,
            &p_mask,
            n_tokens,
        )
        .await?;
        let mut scratch = TiledPairformerScratch::new(&mut device, tiles).await?;
        let s_in = TiledSingle::upload_from_host(&mut device, &s_host, n_tokens).await?;
        let z_in = TiledPair::upload_from_host(&mut device, &z_host, n_tokens).await?;
        let start = Instant::now();
        let (s_out, z_out) = run_tiled_pairformer_layer(
            &mut device,
            &tiled_params,
            &mut scratch,
            s_in,
            z_in,
            &masks,
        )
        .await?;
        let elapsed_ms = start.elapsed().as_secs_f64() * 1e3;
        let s_dl = s_out.download_to_host(&mut device).await?;
        let z_dl = z_out.download_to_host(&mut device).await?;
        let finite = s_dl.iter().all(|v| v.is_finite()) && z_dl.iter().all(|v| v.is_finite());
        println!(
            "[BENCH N={n_tokens} ({tiles}x{tiles} tiles)] 1-layer={elapsed_ms:.2}ms finite={finite}"
        );
        eyre::ensure!(finite, "non-finite output at N={n_tokens}");
    }

    Ok(())
}
