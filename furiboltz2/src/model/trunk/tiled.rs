//! 256-token tiled Boltz-2 trunk (`N = 256 * k`, `N > 512`): the complete trunk sequence over [`TiledSingle`] and
//! [`TiledPair`], on the existing `Tokens256` kernels and the `tiled256` Pairformer family.
#![allow(dead_code)]

use super::inputs::feature;
use super::{Indices, LAYERS, PairRows, Rows, TrunkBucket, TrunkWeights, upload, upload_indices};
use crate::host::pairformer::tiled_layer::{
    TiledLayerParameters, TiledPairformerMasks, TiledPairformerScratch, run_tiled_pairformer_layer,
};
use crate::host::pairformer::{ArchiveLayer, Tokens256};
use crate::host::tiled::{TILE, TiledPair, TiledSingle, tile_count};
use crate::host::values::HbmValues;
use crate::kernel::ops_trunk::{self as kernels, PairChannels, Projected};
use crate::model::contact::{self, Contacts};
use crate::model::features::FeatureBundle;
use crate::model::msa::tiled::{TiledMsa, TiledMsaRequest};
use crate::model::msa::{ModuleWeights, RequestFeatures};
use crate::model::pipeline as p;
use crate::model::template_tiled::{TiledTemplate, TiledTemplateRequest};
use crate::model::weights::WeightArchive;
use eyre::{Result, ensure};
use furiosa_opt_std::prelude::*;

pub struct TiledTrunkState {
    pub logical_tokens: usize,
    pub passes: usize,
    pub single: TiledSingle,
    pub pair: TiledPair,
    pub relative: Vec<Vec<PairRows<Tokens256, bf16>>>,
    pub distogram: Vec<Vec<Rows<<Tokens256 as TrunkBucket>::Pairs, kernels::distogram::Outputs, bf16>>>,
}

pub struct TiledTrunk {
    weights: TrunkWeights<Tokens256>,
    contact_weights: contact::Weights,
    template: Option<TiledTemplate>,
    msa: TiledMsa,
    pairformer_layers: Vec<TiledLayerParameters>,
}

impl TiledTrunk {
    pub async fn load(device: &mut Device, archive: &WeightArchive) -> Result<Self> {
        let (weights, _stats) = TrunkWeights::<Tokens256>::load(device, archive).await?;
        let (contact_weights, _) = contact::pack(device, archive, "").await?;

        let template_archive = ModuleWeights::from_archive(archive, "template_module.")?;
        let template = if template_archive.is_empty() {
            None
        } else {
            Some(TiledTemplate::load(device, &template_archive).await?)
        };

        let msa_archive = ModuleWeights::from_archive(archive, "msa_module.")?;
        let msa = TiledMsa::load(device, &msa_archive).await?;

        let mut pairformer_layers = Vec::with_capacity(LAYERS.1);
        for index in 0..LAYERS.1 {
            let prefix = format!("{}.{index}", LAYERS.0);
            let source = ArchiveLayer {
                archive,
                prefix: &prefix,
            };
            pairformer_layers.push(TiledLayerParameters::load(device, &source).await?);
        }

        Ok(Self {
            weights,
            contact_weights,
            template,
            msa,
            pairformer_layers,
        })
    }

    pub async fn forward(
        &self,
        device: &mut Device,
        features: &FeatureBundle,
        embedding: &TiledSingle,
        recycles: usize,
    ) -> Result<TiledTrunkState> {
        ensure!(recycles <= 10, "supported recycling steps 0..10");
        let n = features.lengths.tokens;
        ensure!(n == embedding.logical_tokens, "trunk embedding token count mismatch");
        let tiles = tile_count(n);

        let token_mask = feature(features, "token_pad_mask")?;
        let pair_mask: Vec<f32> = token_mask
            .iter()
            .flat_map(|a| token_mask.iter().map(move |b| a * b))
            .collect();
        let masks =
            TiledPairformerMasks::upload(device, &token_mask, &pair_mask, &pair_mask, n).await?;
        let mut scratch = TiledPairformerScratch::new(device, tiles).await?;

        let contacts = Contacts::from_features(
            n,
            &feature(features, "contact_conditioning")?,
            &feature(features, "contact_threshold")?,
            p::StageId::Trunk,
        )?;
        let req_features = RequestFeatures::new(features);
        let template_req = if self.template.is_some() {
            Some(TiledTemplateRequest::prepare(device, &req_features).await?)
        } else {
            ensure!(
                feature(features, "template_mask")?
                    .iter()
                    .all(|x| *x == 0.),
                "active template needs the template module"
            );
            None
        };
        let msa_req = TiledMsaRequest::prepare(device, &req_features).await?;

        let mut s_init: Vec<Rows<<Tokens256 as TrunkBucket>::Tokens, Projected, bf16>> =
            Vec::with_capacity(tiles);
        let mut a_tiles: Vec<Rows<<Tokens256 as TrunkBucket>::Tokens, PairChannels, bf16>> =
            Vec::with_capacity(tiles);
        let mut b_tiles: Vec<Rows<<Tokens256 as TrunkBucket>::Partners, PairChannels, bf16>> =
            Vec::with_capacity(tiles);
        for ti in 0..tiles {
            use crate::pairformer::residual_stream::single256::Values as Single256Values;
            let host = embedding.tiles[ti]
                .to_host::<m![Single256Values]>(&mut device.pdma)
                .await?
                .into_vec();
            let emb_owned: Rows<<Tokens256 as TrunkBucket>::Tokens, kernels::SingleChannels> =
                crate::host::values::upload(device, host).await?;
            s_init.push(
                Tokens256::single_projection(device, &emb_owned, &self.weights.s_init).await?,
            );
            a_tiles.push(
                Tokens256::pair_projection(device, &emb_owned, &self.weights.z_init_1).await?,
            );
            b_tiles.push(
                Tokens256::pair_projection(device, &emb_owned, &self.weights.z_init_2)
                    .await?
                    .relabel(),
            );
        }

        let zero_contact;
        let contact_vec = match contacts {
            None => &self.weights.contact_unspecified,
            Some(_) => {
                zero_contact = upload(device, vec![0.0f32; PairChannels::SIZE]).await?;
                &zero_contact
            }
        };
        let contact_table = match &contacts {
            Some(c) => Some(c.table(device, &self.contact_weights).await?),
            None => None,
        };
        let contact_offsets_all = contacts.as_ref().map(|c| c.offsets(tiles * TILE));

        let rel_host_grid = build_relative_feature_tiles(features, n)?;
        let (bond_off_grid, type_off_grid) = build_bond_offset_tiles(features, n)?;

        let mut z_init_tiles = Vec::with_capacity(tiles);
        let mut relative_tiles = Vec::with_capacity(tiles);
        for ti in 0..tiles {
            let mut z_row = Vec::with_capacity(tiles);
            let mut rel_row = Vec::with_capacity(tiles);
            for tj in 0..tiles {
                let rel_in: Rows<<Tokens256 as TrunkBucket>::Pairs, kernels::relative::Inputs> =
                    upload(device, rel_host_grid[ti][tj].clone()).await?;
                let rel_bf16: PairRows<Tokens256, bf16> =
                    Tokens256::relative(device, &rel_in, &self.weights.relative)
                        .await?
                        .relabel();
                let bonds_dev = (
                    upload_indices(device, bond_off_grid[ti][tj].clone()).await?,
                    upload_indices(device, type_off_grid[ti][tj].clone()).await?,
                );
                let a_clone = upload_bf16_clone(device, &a_tiles[ti]).await?;
                let b_clone = upload_bf16_clone(device, &b_tiles[tj]).await?;
                let (mut z_tile, rel_back) = Tokens256::initial_pair(
                    device,
                    a_clone,
                    b_clone,
                    rel_bf16,
                    &self.weights.bonds,
                    &bonds_dev,
                    contact_vec,
                )
                .await?;
                if let (Some(table), Some(all_off)) = (&contact_table, &contact_offsets_all) {
                    let padded = tiles * TILE;
                    let mut tile_off = vec![0i32; TILE * TILE];
                    for li in 0..TILE {
                        let src = (ti * TILE + li) * padded + tj * TILE;
                        tile_off[li * TILE..(li + 1) * TILE]
                            .copy_from_slice(&all_off[src..src + TILE]);
                    }
                    let offsets: Indices<<Tokens256 as TrunkBucket>::Pairs> =
                        upload_indices(device, tile_off).await?;
                    let contact_rows = Tokens256::gather_contacts(device, table, &offsets).await?;
                    z_tile = Tokens256::add_pairs(device, &z_tile, &contact_rows.relabel()).await?;
                }
                z_row.push(HbmValues::relabeled(z_tile));
                rel_row.push(rel_back);
            }
            z_init_tiles.push(z_row);
            relative_tiles.push(rel_row);
        }
        let z_init = TiledPair {
            logical_tokens: n,
            tiles: z_init_tiles,
        };

        let mut s = TiledSingle::zeros(device, n).await?;
        let mut z = TiledPair::zeros(device, n).await?;
        let mut distogram = None;

        for pass in 0..=recycles {
            let (s_w, s_b) = &self.weights.s_norm;
            let mut recycled_s_tiles = Vec::with_capacity(tiles);
            for (ti, s_tile) in s.tiles.into_iter().enumerate() {
                let s_norm = Tokens256::norm_single(device, &s_tile.relabel(), s_w, s_b).await?;
                let s_upd =
                    Tokens256::single_projection(device, &s_norm, &self.weights.s_recycle).await?;
                let s_rec = Tokens256::add_single(device, &s_init[ti], &s_upd).await?;
                recycled_s_tiles.push(HbmValues::relabeled(s_rec));
            }
            let recycled_s = TiledSingle {
                logical_tokens: n,
                tiles: recycled_s_tiles,
            };

            let (z_w, z_b) = &self.weights.z_norm;
            let mut recycled_z_tiles = Vec::with_capacity(tiles);
            for (ti, z_row) in z.tiles.into_iter().enumerate() {
                let mut rec_row = Vec::with_capacity(tiles);
                for (tj, z_tile) in z_row.into_iter().enumerate() {
                    let z_norm =
                        Tokens256::norm_pair(device, &z_tile.relabel(), z_w, z_b).await?;
                    let z_upd =
                        Tokens256::pair_recycling(device, &z_norm, &self.weights.z_recycle).await?;
                    let z_rec =
                        Tokens256::add_pair_update(device, &z_init.tiles[ti][tj], z_upd).await?;
                    rec_row.push(z_rec);
                }
                recycled_z_tiles.push(rec_row);
            }
            let mut recycled_z = TiledPair {
                logical_tokens: n,
                tiles: recycled_z_tiles,
            };

            if let (Some(template), Some(req)) = (&self.template, &template_req) {
                recycled_z = template
                    .forward(device, req, recycled_z, &mut scratch, &masks)
                    .await?;
            }
            // `z + msa_module(z)` (boltz2.py:474), as the static trunk adds them (`trunk/mod.rs`).
            let (update, parent) = self
                .msa
                .forward(device, &msa_req, embedding, recycled_z, &mut scratch, &masks)
                .await?;
            let mut summed = Vec::with_capacity(tiles);
            for (parent_row, update_row) in parent.tiles.into_iter().zip(update.tiles) {
                let mut row = Vec::with_capacity(tiles);
                for (parent_tile, update_tile) in parent_row.into_iter().zip(update_row) {
                    let sum =
                        Tokens256::add_pairs(device, &parent_tile.relabel(), &update_tile.relabel()).await?;
                    row.push(HbmValues::relabeled(sum));
                }
                summed.push(row);
            }
            recycled_z = TiledPair {
                logical_tokens: n,
                tiles: summed,
            };

            s = recycled_s;
            z = recycled_z;
            for layer in &self.pairformer_layers {
                (s, z) = run_tiled_pairformer_layer(device, layer, &mut scratch, s, z, &masks)
                    .await?;
            }

            if pass == recycles {
                let z_host = z.download_to_host(device).await?;
                let (d_w, d_b) = &self.weights.distogram;
                let mut dist_grid = Vec::with_capacity(tiles);
                for ti in 0..tiles {
                    let mut dist_row = Vec::with_capacity(tiles);
                    let r0 = ti * TILE;
                    let valid_r = n.saturating_sub(r0).min(TILE);
                    for tj in 0..tiles {
                        let c0 = tj * TILE;
                        let valid_c = n.saturating_sub(c0).min(TILE);
                        let mut sym_tile = vec![0.0f32; TILE * TILE * PairChannels::SIZE];
                        for li in 0..valid_r {
                            let i = r0 + li;
                            for lj in 0..valid_c {
                                let j = c0 + lj;
                                let src_ij = (i * n + j) * PairChannels::SIZE;
                                let src_ji = (j * n + i) * PairChannels::SIZE;
                                let dst = (li * TILE + lj) * PairChannels::SIZE;
                                for c in 0..PairChannels::SIZE {
                                    sym_tile[dst + c] = z_host[src_ij + c] + z_host[src_ji + c];
                                }
                            }
                        }
                        let sym_dev: Rows<<Tokens256 as TrunkBucket>::Pairs, PairChannels> =
                            upload(device, sym_tile).await?;
                        dist_row.push(Tokens256::distogram(device, &sym_dev, d_w, d_b).await?);
                    }
                    dist_grid.push(dist_row);
                }
                distogram = Some(dist_grid);
            }
        }

        Ok(TiledTrunkState {
            logical_tokens: n,
            passes: recycles + 1,
            single: s,
            pair: z,
            relative: relative_tiles,
            distogram: distogram.expect("final pass computes distogram"),
        })
    }
}

async fn upload_bf16_clone<Mapping: M>(
    device: &mut Device,
    src: &HbmTensor<bf16, m![1], Mapping>,
) -> Result<HbmTensor<bf16, m![1], Mapping>> {
    let host = src.to_host::<Mapping>(&mut device.pdma).await?.into_vec();
    crate::host::values::upload(device, host).await
}

fn build_relative_feature_tiles(features: &FeatureBundle, n: usize) -> Result<Vec<Vec<Vec<f32>>>> {
    let residue = feature(features, "residue_index")?;
    let token = feature(features, "token_index")?;
    let chain = feature(features, "asym_id")?;
    let entity = feature(features, "entity_id")?;
    let symmetry = feature(features, "sym_id")?;
    let cyclic = feature(features, "cyclic_period")?;
    let tiles = tile_count(n);
    let mut grid = Vec::with_capacity(tiles);
    for ti in 0..tiles {
        let r0 = ti * TILE;
        let valid_r = n.saturating_sub(r0).min(TILE);
        let mut row_tiles = Vec::with_capacity(tiles);
        for tj in 0..tiles {
            let c0 = tj * TILE;
            let valid_c = n.saturating_sub(c0).min(TILE);
            let mut out = vec![0.0f32; TILE * TILE * 160];
            for li in 0..valid_r {
                let i = r0 + li;
                for lj in 0..valid_c {
                    let j = c0 + lj;
                    let same_chain = chain[i] == chain[j];
                    let same_residue = residue[i] == residue[j];
                    let same_entity = entity[i] == entity[j];
                    let period = if cyclic[j] > 0. { cyclic[j] } else { 10000. };
                    let offset = residue[i] - residue[j];
                    let offset = offset - period * (offset / period).round_ties_even();
                    let residue_bin = if same_chain {
                        (offset + 32.).clamp(0., 64.) as usize
                    } else {
                        65
                    };
                    let token_bin = if same_chain && same_residue {
                        (token[i] - token[j] + 32.).clamp(0., 64.) as usize
                    } else {
                        65
                    };
                    let chain_bin = if same_entity {
                        (symmetry[i] - symmetry[j] + 2.).clamp(0., 4.) as usize
                    } else {
                        5
                    };
                    let row = (li * TILE + lj) * 160;
                    out[row + residue_bin] = 1.;
                    out[row + 66 + token_bin] = 1.;
                    out[row + 132] = f32::from(same_entity);
                    out[row + 133 + chain_bin] = 1.;
                }
            }
            row_tiles.push(out);
        }
        grid.push(row_tiles);
    }
    Ok(grid)
}

fn build_bond_offset_tiles(
    features: &FeatureBundle,
    n: usize,
) -> Result<(Vec<Vec<Vec<i32>>>, Vec<Vec<Vec<i32>>>)> {
    let bonds = feature(features, "token_bonds")?;
    let types = feature(features, "type_bonds")?;
    ensure!(
        bonds.len() == n * n && types.len() == n * n,
        "bond feature shape"
    );
    ensure!(
        bonds.iter().all(|x| *x == 0. || *x == 1.)
            && types
                .iter()
                .all(|x| *x >= 0. && *x <= 6. && x.fract() == 0.),
        "native binary/type bond domain"
    );
    let tiles = tile_count(n);
    let mut bond_grid = Vec::with_capacity(tiles);
    let mut type_grid = Vec::with_capacity(tiles);
    for ti in 0..tiles {
        let r0 = ti * TILE;
        let valid_r = n.saturating_sub(r0).min(TILE);
        let mut b_row = Vec::with_capacity(tiles);
        let mut t_row = Vec::with_capacity(tiles);
        for tj in 0..tiles {
            let c0 = tj * TILE;
            let valid_c = n.saturating_sub(c0).min(TILE);
            let mut b_tile = vec![0i32; TILE * TILE];
            let mut t_tile = vec![0i32; TILE * TILE];
            for li in 0..valid_r {
                let i = r0 + li;
                for lj in 0..valid_c {
                    let j = c0 + lj;
                    b_tile[li * TILE + lj] = bonds[i * n + j] as i32 * 128 * 2;
                    t_tile[li * TILE + lj] = types[i * n + j] as i32 * 128 * 4;
                }
            }
            b_row.push(b_tile);
            t_row.push(t_tile);
        }
        bond_grid.push(b_row);
        type_grid.push(t_row);
    }
    Ok((bond_grid, type_grid))
}
