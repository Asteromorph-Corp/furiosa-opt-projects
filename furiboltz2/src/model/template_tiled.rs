//! 256-token tiled `TemplateV2Module` (`N = 256 * k`, `N > 512`): the Boltz-2 template computation over a `k × k`
//! [`TiledPair`] on the existing `fb_k_template` tile kernels and [`run_tiled_pair_layer`] with [`Widened`] weights.
#![allow(dead_code)]

use crate::host::pairformer::tiled_layer::{
    TiledPairParameters, TiledPairformerMasks, TiledPairformerScratch, run_tiled_pair_layer,
};
use crate::host::tiled::{TILE, TiledPair, tile_count};
use crate::host::values::HbmValues;
use crate::model::msa::{ModuleWeights, Norm, RequestFeatures, upload_bf16, upload_f32};
use crate::model::template::Widened;
use crate::pairformer::residual_stream::pair256;
use crate::tokens256_msa128::linear_128_to_128::{
    self as msa_proj, K as MsaPairInputs256, O as MsaPairOutputs256, R as MsaPairRows256,
};
use crate::tokens256_msa128::{self as msa_pairs, Z as MsaPairChannels256};
use eyre::{Result, ensure};
use fb_k_template::template::{Channels, Copies, Feature, FeatureInputs, PairFeatures};
use fb_k_template::tokens256::{self, Pairs as TemplatePairs256};
use fb_k_template::PairChannels;
use furiosa_opt_std::prelude::*;

const CHANNELS: usize = 64;
const WIDE: usize = 2 * CHANNELS;
const RESIDUE_CLASSES: usize = 33;
const LAYERS: usize = 2;
const GEOMETRY_FEATURES: usize = 109;

type Weight<Mapping> = HbmTensor<bf16, m![1], Mapping>;
type Scalar = HbmTensor<f32, m![1], m![1 # 8]>;

fn repeat_rows(
    source: &[f32],
    rows: usize,
    columns: usize,
    wide_rows: usize,
    wide_columns: usize,
) -> Vec<f32> {
    let mut wide = vec![0.; wide_rows * wide_columns];
    for row in 0..wide_rows {
        let from = (row % rows) * columns;
        wide[row * wide_columns..row * wide_columns + columns]
            .copy_from_slice(&source[from..from + columns]);
    }
    wide
}

pub struct TiledTemplateRequest {
    pub active: bool,
    geometry: Vec<Vec<Vec<PairFeatures<tokens256::Pairs>>>>,
    valid: Vec<Scalar>,
    count: Scalar,
    zero: tokens256::TemplateState,
}

impl TiledTemplateRequest {
    pub async fn prepare(
        device: &mut Device,
        request: &RequestFeatures<'_>,
    ) -> Result<Self> {
        let n = request.tokens();
        let tiles = tile_count(n);
        let classes = request.tensor("template_restype")?;
        let templates = classes.shape[1];
        ensure!(
            templates > 0,
            "the template axis holds the upstream dummy or active entries"
        );
        let mask = request.feature("template_mask")?;
        let mut active_flags = Vec::with_capacity(templates);
        let mut count = 0.0f32;
        for template in 0..templates {
            let active = mask[template * n..(template + 1) * n]
                .iter()
                .any(|x| *x != 0.);
            count += f32::from(active);
            active_flags.push(active);
        }

        let zero = upload_f32(device, vec![0.0f32; TILE * TILE * Channels::SIZE]).await?;
        if count == 0.0 {
            return Ok(Self {
                active: false,
                geometry: Vec::new(),
                valid: Vec::new(),
                count: upload_f32(device, vec![1.0f32; 8]).await?,
                zero,
            });
        }

        let rotation = request.feature("template_frame_rot")?;
        let translation = request.feature("template_frame_t")?;
        let ca = request.feature("template_ca")?;
        let cb = request.feature("template_cb")?;
        let cb_mask = request.feature("template_mask_cb")?;
        let frame_mask = request.feature("template_mask_frame")?;
        let chains = request.feature("visibility_ids")?;

        let mut geometry = Vec::with_capacity(templates);
        let mut valid = Vec::with_capacity(templates);
        for (template, &active) in active_flags.iter().enumerate() {
            valid.push(upload_f32(device, vec![f32::from(active); 8]).await?);
            let mut grid = Vec::with_capacity(tiles);
            for ti in 0..tiles {
                let row_start = ti * TILE;
                let valid_rows = n.saturating_sub(row_start).min(TILE);
                let mut row_tiles = Vec::with_capacity(tiles);
                for tj in 0..tiles {
                    let col_start = tj * TILE;
                    let valid_cols = n.saturating_sub(col_start).min(TILE);
                    let mut packed = vec![0.0f32; TILE * TILE * Feature::SIZE];
                    for li in 0..valid_rows {
                        let i = row_start + li;
                        let ii = template * n + i;
                        let classes_i = &classes.values
                            [ii * RESIDUE_CLASSES..(ii + 1) * RESIDUE_CLASSES];
                        for lj in 0..valid_cols {
                            let j = col_start + lj;
                            let jj = template * n + j;
                            let row = &mut packed[(li * TILE + lj) * Feature::SIZE
                                ..(li * TILE + lj + 1) * Feature::SIZE];
                            row[0..3].copy_from_slice(&cb[ii * 3..(ii + 1) * 3]);
                            row[3..6].copy_from_slice(&cb[jj * 3..(jj + 1) * 3]);
                            row[6..9].copy_from_slice(&ca[ii * 3..(ii + 1) * 3]);
                            row[9..12].copy_from_slice(&translation[jj * 3..(jj + 1) * 3]);
                            row[12..21].copy_from_slice(&rotation[jj * 9..(jj + 1) * 9]);
                            row[21] = cb_mask[ii];
                            row[22] = cb_mask[jj];
                            row[23] = frame_mask[ii];
                            row[24] = frame_mask[jj];
                            row[25] = chains[ii];
                            row[26] = chains[jj];
                            row[27..60].copy_from_slice(classes_i);
                            row[60..93].copy_from_slice(
                                &classes.values[jj * RESIDUE_CLASSES..(jj + 1) * RESIDUE_CLASSES],
                            );
                        }
                    }
                    let doubled: Vec<f32> = packed
                        .into_iter()
                        .flat_map(|v| [v; Copies::SIZE])
                        .collect();
                    row_tiles.push(upload_f32(device, doubled).await?);
                }
                grid.push(row_tiles);
            }
            geometry.push(grid);
        }

        Ok(Self {
            active: true,
            geometry,
            valid,
            count: upload_f32(device, vec![count.max(1.0); 8]).await?,
            zero,
        })
    }
}

pub struct TiledTemplate {
    pair_norm: Norm<m![MsaPairChannels256]>,
    template_norm: Norm<m![Channels]>,
    pair_projection: Weight<m![MsaPairOutputs256, MsaPairInputs256]>,
    geometry_projection: Weight<m![PairChannels, FeatureInputs]>,
    output: Weight<m![PairChannels, Channels]>,
    pair_layers: Vec<TiledPairParameters>,
}

impl TiledTemplate {
    pub async fn load(device: &mut Device, weights: &ModuleWeights) -> Result<Self> {
        let pair = weights.weight("z_proj.weight")?;
        let geometry = weights.weight("a_proj.weight")?;
        ensure!(
            pair.len() == CHANNELS * WIDE && geometry.len() == CHANNELS * GEOMETRY_FEATURES,
            "TemplateV2 projection shapes"
        );
        let pair = repeat_rows(&pair, CHANNELS, WIDE, WIDE, WIDE);
        let mut wide_geometry = vec![0.; WIDE * FeatureInputs::SIZE];
        for row in 0..WIDE {
            for feature in 0..GEOMETRY_FEATURES {
                wide_geometry[row * FeatureInputs::SIZE + feature * Copies::SIZE] =
                    geometry[(row % CHANNELS) * GEOMETRY_FEATURES + feature];
            }
        }
        let mut pair_layers = Vec::with_capacity(LAYERS);
        for index in 0..LAYERS {
            let widened = Widened::new(weights, format!("pairformer.layers.{index}"));
            pair_layers.push(TiledPairParameters::load(device, &widened).await?);
        }
        Ok(Self {
            pair_norm: Norm::load(device, weights, "z_norm").await?,
            template_norm: Norm::load(device, weights, "v_norm").await?,
            pair_projection: upload_bf16(device, pair).await?,
            geometry_projection: upload_bf16(device, wide_geometry).await?,
            output: upload_bf16(device, weights.weight("u_proj.weight")?).await?,
            pair_layers,
        })
    }

    pub async fn forward(
        &self,
        device: &mut Device,
        request: &TiledTemplateRequest,
        z: TiledPair,
        scratch: &mut TiledPairformerScratch,
        masks: &TiledPairformerMasks,
    ) -> Result<TiledPair> {
        if !request.active {
            return Ok(z);
        }
        let tiles = z.tile_count();
        let logical_tokens = z.logical_tokens;

        let mut z_proj_grid: Vec<Vec<tokens256::PairUpdate>> = Vec::with_capacity(tiles);
        let mut z_tiles = Vec::with_capacity(tiles);
        for row in z.tiles {
            let mut proj_row = Vec::with_capacity(tiles);
            let mut z_row = Vec::with_capacity(tiles);
            for tile in row {
                let z_msa: msa_pairs::PairState = tile.relabel();
                let normalized = launch(
                    msa_pairs::norm_pairs,
                    (
                        &mut *device,
                        &z_msa,
                        &self.pair_norm.weight,
                        &self.pair_norm.bias,
                    ),
                )
                .await?;
                let normalized: Weight<m![MsaPairRows256, MsaPairInputs256]> = normalized.relabel();
                let projected = launch(
                    msa_proj::forward,
                    (&mut *device, &normalized, &self.pair_projection),
                )
                .await?;
                proj_row.push(projected.relabel());
                z_row.push(z_msa.relabel());
            }
            z_proj_grid.push(proj_row);
            z_tiles.push(z_row);
        }

        let mut sum_grid: Option<Vec<Vec<tokens256::TemplateState>>> = None;
        for (template_idx, geom_grid) in request.geometry.iter().enumerate() {
            let mut z_prime_tiles: Vec<Vec<pair256::State>> = Vec::with_capacity(tiles);
            let mut z_prime_orig: Vec<Vec<pair256::State>> = Vec::with_capacity(tiles);
            for ti in 0..tiles {
                let mut zp_row = Vec::with_capacity(tiles);
                let mut zp_orig_row = Vec::with_capacity(tiles);
                for tj in 0..tiles {
                    let geom = &geom_grid[ti][tj];
                    let f1 = launch(tokens256::distance_bins, (&mut *device, geom)).await?;
                    let f2 = launch(tokens256::frame_features, (&mut *device, geom, &f1)).await?;
                    let f3 =
                        launch(tokens256::residue_features, (&mut *device, geom, &f2)).await?;
                    let f3: Weight<m![TemplatePairs256, FeatureInputs]> = f3.relabel();
                    let geom_proj = launch(
                        tokens256::project_features,
                        (&mut *device, &f3, &self.geometry_projection),
                    )
                    .await?;
                    let geom_proj: tokens256::PairUpdate = geom_proj.relabel();
                    let zp = launch(
                        tokens256::add_projections,
                        (&mut *device, &z_proj_grid[ti][tj], &geom_proj),
                    )
                    .await?;
                    let zp_copy = launch(tokens256::copy_pairs, (&mut *device, &zp)).await?;
                    zp_row.push(zp_copy.relabel());
                    zp_orig_row.push(zp.relabel());
                }
                z_prime_tiles.push(zp_row);
                z_prime_orig.push(zp_orig_row);
            }

            let mut z_t = TiledPair {
                logical_tokens,
                tiles: z_prime_tiles,
            };
            for layer in &self.pair_layers {
                z_t = run_tiled_pair_layer(device, layer, scratch, z_t, masks).await?;
            }

            let prev_sum = sum_grid.take();
            let mut next_sum = Vec::with_capacity(tiles);
            for (ti, (orig_row, upd_row)) in z_prime_orig.into_iter().zip(z_t.tiles).enumerate() {
                let mut sum_row = Vec::with_capacity(tiles);
                for (tj, (orig, upd)) in orig_row.into_iter().zip(upd_row).enumerate() {
                    let orig_t: tokens256::PairState = orig.relabel();
                    let upd_t: tokens256::PairState = upd.relabel();
                    let added = launch(tokens256::add_pairs, (&mut *device, &orig_t, &upd_t)).await?;
                    let first = launch(tokens256::first_channels, (&mut *device, &added)).await?;
                    let normed = launch(
                        tokens256::normalize,
                        (
                            &mut *device,
                            &first,
                            &self.template_norm.weight,
                            &self.template_norm.bias,
                        ),
                    )
                    .await?;
                    let base = match &prev_sum {
                        Some(grid) => &grid[ti][tj],
                        None => &request.zero,
                    };
                    let acc = launch(
                        tokens256::accumulate,
                        (&mut *device, base, &normed, &request.valid[template_idx]),
                    )
                    .await?;
                    sum_row.push(acc);
                }
                next_sum.push(sum_row);
            }
            sum_grid = Some(next_sum);
        }

        let sum_grid = sum_grid.expect("active template has at least one template");
        let mut out_tiles = Vec::with_capacity(tiles);
        for (z_row, sum_row) in z_tiles.into_iter().zip(sum_grid) {
            let mut out_row = Vec::with_capacity(tiles);
            for (z_tile, sum_tile) in z_row.into_iter().zip(sum_row) {
                let mean =
                    launch(tokens256::mean_relu, (&mut *device, &sum_tile, &request.count)).await?;
                let mean: Weight<m![TemplatePairs256, Channels]> = mean.relabel();
                let update =
                    launch(tokens256::project_output, (&mut *device, &mean, &self.output)).await?;
                let update: pair256::Update = update.relabel();
                let updated = launch(pair256::add, (&mut *device, &z_tile, &update)).await?;
                out_row.push(updated);
            }
            out_tiles.push(out_row);
        }

        Ok(TiledPair {
            logical_tokens,
            tiles: out_tiles,
        })
    }
}
