//! 256-token tiled `ConfidenceModule` (`N = 256 * k`, `N > 512`) over [`TiledSingle`] and [`TiledPair`]: conditioning,
//! the 8-layer Pairformer stack ([`run_tiled_pairformer_layer`]) and the heads, all on existing `Tokens256` kernels.
#![allow(dead_code)]

use super::bucket::{ConfidenceBucket, PairAxis, PartnerAxis, TokenAxis};
use super::weights::ConfidenceWeights;
use crate::host::pairformer::tiled_layer::{
    TiledLayerParameters, TiledPairformerMasks, TiledPairformerScratch, run_tiled_pairformer_layer,
};
use crate::host::pairformer::{ArchiveLayer, Tokens256};
use crate::host::tiled::{TILE, TiledPair, TiledSingle, tile_count};
use crate::host::values::{HbmValues, upload};
use crate::kernel::ops_trunk::{PairChannels, SingleChannels, relative};
use crate::model::contact::{self, Contacts};
use crate::model::pipeline::StageId;
use crate::model::trunk::{Indices, PairRows, Rows, TrunkBucket};
use crate::model::weights::WeightArchive;
use eyre::{Result, ensure};
use fb_k_confidence::heads::{BinValues, Bins, ChainMask};
use furiosa_opt_std::prelude::*;

const CONFIDENCE_LAYERS: usize = 8;
const CONFIDENCE_PREFIX: &str = "confidence_module.pairformer_stack.layers";

type ConfTokens256 = TokenAxis<Tokens256>;
type ConfPairs256 = PairAxis<Tokens256>;
type ConfPartners256 = PartnerAxis<Tokens256>;

pub struct TiledConfidenceMaps {
    pub logical_tokens: usize,
    pub plddt: Vec<f32>,
    pub pae: Vec<f32>,
    pub pde: Vec<f32>,
    pub tm_expected: Vec<f32>,
    pub prob_contact: Vec<f32>,
}

pub struct TiledConfidence {
    pairformer_layers: Vec<TiledLayerParameters>,
}

impl TiledConfidence {
    pub async fn load(device: &mut Device, archive: &WeightArchive) -> Result<Self> {
        let mut pairformer_layers = Vec::with_capacity(CONFIDENCE_LAYERS);
        for index in 0..CONFIDENCE_LAYERS {
            let prefix = format!("{CONFIDENCE_PREFIX}.{index}");
            let source = ArchiveLayer {
                archive,
                prefix: &prefix,
            };
            pairformer_layers.push(TiledLayerParameters::load(device, &source).await?);
        }
        Ok(Self { pairformer_layers })
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn forward_sample(
        &self,
        device: &mut Device,
        w: &ConfidenceWeights<'_>,
        s_inputs: &TiledSingle,
        s_trunk: &TiledSingle,
        z_trunk: &TiledPair,
        distogram_tiles: &[Vec<Rows<<Tokens256 as TrunkBucket>::Pairs, Bins, bf16>>],
        rel_feature_tiles: &[Vec<Vec<f32>>],
        bond_tiles: &[Vec<Vec<f32>>],
        bond_type_tiles: &[Vec<Vec<i32>>],
        contact_kind_tiles: &[Vec<Vec<i32>>],
        contacts: Option<(&contact::Table, &[Vec<Vec<i32>>])>,
        representatives: &[[f32; 3]],
        chain_ids: &[i32],
        tm_weights: &BinValues,
        scratch: &mut TiledPairformerScratch,
        masks: &TiledPairformerMasks,
    ) -> Result<TiledConfidenceMaps> {
        let n = s_trunk.logical_tokens;
        let tiles = tile_count(n);
        ensure!(
            representatives.len() == n && chain_ids.len() == n,
            "tiled confidence representative/chain length mismatch"
        );

        let mut s_cond_tiles = Vec::with_capacity(tiles);
        let mut a_tiles = Vec::with_capacity(tiles);
        let mut b_tiles = Vec::with_capacity(tiles);
        let mut left_tiles = Vec::with_capacity(tiles);
        let mut right_tiles = Vec::with_capacity(tiles);

        for ti in 0..tiles {
            use crate::pairformer::residual_stream::single256::Values as Single256Values;
            let si_host = s_inputs.tiles[ti]
                .to_host::<m![Single256Values]>(&mut device.pdma)
                .await?
                .into_vec();
            let si_rows: Rows<<Tokens256 as TrunkBucket>::Tokens, SingleChannels> =
                upload(device, si_host).await?;
            let s_host = s_trunk.tiles[ti]
                .to_host::<m![Single256Values]>(&mut device.pdma)
                .await?
                .into_vec();
            let s_rows: Rows<<Tokens256 as TrunkBucket>::Tokens, SingleChannels> =
                upload(device, s_host).await?;

            let si_norm = Tokens256::normalize_single(
                device,
                &si_rows,
                w.s_inputs_norm.weight,
                w.s_inputs_norm.bias,
            )
            .await?;
            let s_norm =
                Tokens256::normalize_single(device, &s_rows, w.s_norm.weight, w.s_norm.bias)
                    .await?;
            let upd = Tokens256::single_projection(device, &si_norm, w.s_input_to_s).await?;
            let s_tile = Tokens256::add_single_update(device, s_norm, upd).await?;
            s_cond_tiles.push(s_tile);

            a_tiles.push(Tokens256::pair_projection(device, &si_norm, w.s_to_z).await?);
            b_tiles.push(Tokens256::pair_projection(device, &si_norm, w.s_to_z_transpose).await?);
            left_tiles.push(Tokens256::pair_projection(device, &si_norm, w.s_to_z_prod_in1).await?);
            right_tiles
                .push(Tokens256::pair_projection(device, &si_norm, w.s_to_z_prod_in2).await?);
        }

        let mut z_cond_tiles = Vec::with_capacity(tiles);
        for ti in 0..tiles {
            let r0 = ti * TILE;
            let valid_r = n.saturating_sub(r0).min(TILE);
            let a_c = a_tiles[ti].relabel_clone(device).await?;
            let a_bcast = Tokens256::broadcast_rows(device, &a_c).await?;
            let mut z_row = Vec::with_capacity(tiles);
            for tj in 0..tiles {
                let c0 = tj * TILE;
                let valid_c = n.saturating_sub(c0).min(TILE);
                use crate::pairformer::residual_stream::pair256::Values as Pair256Values;
                let z_host = z_trunk.tiles[ti][tj]
                    .to_host::<m![Pair256Values]>(&mut device.pdma)
                    .await?
                    .into_vec();
                let z_rows: Rows<<Tokens256 as TrunkBucket>::Pairs, PairChannels> =
                    upload(device, z_host).await?;
                let z_norm =
                    Tokens256::normalize_pair(device, &z_rows, w.z_norm.weight, w.z_norm.bias)
                        .await?;
                let rel_in: Rows<<Tokens256 as TrunkBucket>::Pairs, relative::Inputs> =
                    upload(device, rel_feature_tiles[ti][tj].clone()).await?;
                let rel = Tokens256::relative(device, &rel_in, w.rel_pos).await?;
                let z = Tokens256::add_pair_update(
                    device,
                    &HbmValues::relabeled(z_norm),
                    rel.relabel(),
                )
                .await?;

                let bonds_in: Rows<<Tokens256 as TrunkBucket>::Pairs, PairChannels> =
                    upload(device, bond_tiles[ti][tj].clone()).await?;
                let bonds = Tokens256::pair_recycling(device, &bonds_in, w.token_bonds).await?;
                let z = Tokens256::add_pair_update(device, &z, bonds).await?;

                let bt_in = upload(device, bond_type_tiles[ti][tj].clone()).await?;
                let bt = Tokens256::embed_bins(device, w.token_bonds_type, &bt_in).await?;
                let z: PairRows<Tokens256> =
                    Tokens256::add_pairs(device, &z.relabel(), &bt.relabel()).await?;

                // Contact conditioning as the static confidence (`ContactInputs::Active`): the request's encoded table
                // with any constrained or unselected pair, else the inactive kind's row.
                let z = match contacts {
                    Some((table, offsets)) => {
                        let offsets: Indices<<Tokens256 as TrunkBucket>::Pairs> =
                            upload(device, offsets[ti][tj].clone()).await?;
                        let rows = Tokens256::gather_contacts(device, table, &offsets).await?;
                        Tokens256::add_pairs(device, &z, &rows.relabel()).await?
                    }
                    None => {
                        let kinds = upload(device, contact_kind_tiles[ti][tj].clone()).await?;
                        let rows = Tokens256::embed_bins(device, w.inactive_contacts, &kinds).await?;
                        Tokens256::add_pairs(device, &z, &rows.relabel()).await?
                    }
                };

                let b_c = b_tiles[tj].relabel_clone(device).await?;
                let b_bcast = Tokens256::broadcast_columns(device, &b_c).await?;
                let a_upd = a_bcast.relabel_clone(device).await?;
                let z = Tokens256::add_pair_update(device, &HbmValues::relabeled(z), a_upd).await?;
                let z = Tokens256::add_pair_update(device, &z, b_bcast.relabel()).await?;

                let left_c = left_tiles[ti].relabel_clone(device).await?;
                let right_c = right_tiles[tj].relabel_clone(device).await?;
                let prod = Tokens256::outer_product(device, &left_c, &right_c).await?;
                let prod =
                    Tokens256::pair_recycling(device, &prod.relabel(), w.s_to_z_prod_out).await?;
                let z = Tokens256::add_pair_update(device, &z, prod).await?;

                let mut dist_host = vec![0.0f32; TILE * TILE];
                for li in 0..valid_r {
                    let pi = representatives[r0 + li];
                    let pi = [
                        bf16::from_f32(pi[0]).to_f32(),
                        bf16::from_f32(pi[1]).to_f32(),
                        bf16::from_f32(pi[2]).to_f32(),
                    ];
                    for lj in 0..valid_c {
                        let pj = representatives[c0 + lj];
                        let pj = [
                            bf16::from_f32(pj[0]).to_f32(),
                            bf16::from_f32(pj[1]).to_f32(),
                            bf16::from_f32(pj[2]).to_f32(),
                        ];
                        let dx = pi[0] - pj[0];
                        let dy = pi[1] - pj[1];
                        let dz = pi[2] - pj[2];
                        dist_host[li * TILE + lj] = (dx * dx + dy * dy + dz * dz).sqrt();
                    }
                }
                let dist_dev = upload(device, dist_host).await?;
                let bins = Tokens256::distance_bins(device, &dist_dev, w.boundaries).await?;
                let emb =
                    Tokens256::embed_bins(device, w.dist_bin_pairwise_embed, &bins).await?;
                let z = Tokens256::add_pairs(device, &z.relabel(), &emb.relabel()).await?;
                z_row.push(HbmValues::relabeled(z));
            }
            z_cond_tiles.push(z_row);
        }

        let mut s = TiledSingle {
            logical_tokens: n,
            tiles: s_cond_tiles,
        };
        let mut z = TiledPair {
            logical_tokens: n,
            tiles: z_cond_tiles,
        };
        for layer in &self.pairformer_layers {
            (s, z) =
                run_tiled_pairformer_layer(device, layer, scratch, s, z, masks).await?;
        }

        let mut plddt = vec![0.0f32; n];
        for (ti, s_tile) in s.tiles.into_iter().enumerate() {
            let s_rows = s_tile.relabel();
            let logits = Tokens256::token_logits(device, &s_rows, w.heads.to_plddt_logits).await?;
            let exp = Tokens256::token_expectation(
                device,
                &logits,
                w.heads.plddt_offset,
                w.heads.plddt_midpoints,
            )
            .await?;
            let host = exp
                .to_host::<m![ConfTokens256]>(&mut device.pdma)
                .await?
                .into_vec();
            let start = ti * TILE;
            let valid = n.saturating_sub(start).min(TILE);
            plddt[start..start + valid].copy_from_slice(&host[..valid]);
        }

        let z_host = z.download_to_host(device).await?;
        let mut pae = vec![0.0f32; n * n];
        let mut pde = vec![0.0f32; n * n];
        let mut tm_expected = vec![0.0f32; n * n];
        let mut prob_contact = vec![0.0f32; n * n];

        for ti in 0..tiles {
            let r0 = ti * TILE;
            let valid_r = n.saturating_sub(r0).min(TILE);
            for tj in 0..tiles {
                let c0 = tj * TILE;
                let valid_c = n.saturating_sub(c0).min(TILE);
                let mut same_host = vec![0.0f32; TILE * TILE];
                let mut diff_host = vec![0.0f32; TILE * TILE];
                let mut sym_host = vec![0.0f32; TILE * TILE * PairChannels::SIZE];
                for li in 0..valid_r {
                    let i = r0 + li;
                    for lj in 0..valid_c {
                        let j = c0 + lj;
                        let is_same = chain_ids[i] == chain_ids[j];
                        same_host[li * TILE + lj] = f32::from(is_same);
                        diff_host[li * TILE + lj] = f32::from(!is_same);
                        let src_ij = (i * n + j) * PairChannels::SIZE;
                        let src_ji = (j * n + i) * PairChannels::SIZE;
                        let dst = (li * TILE + lj) * PairChannels::SIZE;
                        for c in 0..PairChannels::SIZE {
                            sym_host[dst + c] = z_host[src_ij + c] + z_host[src_ji + c];
                        }
                    }
                }
                let same: ChainMask<PairAxis<Tokens256>> = upload(device, same_host).await?;
                let different: ChainMask<PairAxis<Tokens256>> = upload(device, diff_host).await?;

                let z_rows: Rows<<Tokens256 as TrunkBucket>::Pairs, PairChannels> =
                    z.tiles[ti][tj].relabel_clone(device).await?;
                let pae_intra = Tokens256::distogram(
                    device,
                    &z_rows,
                    w.heads.to_pae_intra_logits,
                    w.heads.zero_bias,
                )
                .await?;
                let pae_inter = Tokens256::distogram(
                    device,
                    &z_rows,
                    w.heads.to_pae_inter_logits,
                    w.heads.zero_bias,
                )
                .await?;
                let pae_logits = Tokens256::chain_selected_logits(
                    device,
                    &pae_intra.relabel(),
                    &pae_inter.relabel(),
                    &same,
                    &different,
                )
                .await?;

                let sym_dev: Rows<<Tokens256 as TrunkBucket>::Pairs, PairChannels> =
                    upload(device, sym_host).await?;
                let pde_intra = Tokens256::distogram(
                    device,
                    &sym_dev,
                    w.heads.to_pde_intra_logits,
                    w.heads.zero_bias,
                )
                .await?;
                let pde_inter = Tokens256::distogram(
                    device,
                    &sym_dev,
                    w.heads.to_pde_inter_logits,
                    w.heads.zero_bias,
                )
                .await?;
                let pde_logits = Tokens256::chain_selected_logits(
                    device,
                    &pde_intra.relabel(),
                    &pde_inter.relabel(),
                    &same,
                    &different,
                )
                .await?;

                let pae_tile = Tokens256::pair_expectation(
                    device,
                    &pae_logits,
                    w.heads.zeros,
                    w.heads.pair_midpoints,
                )
                .await?
                .to_host::<m![ConfPairs256]>(&mut device.pdma)
                .await?
                .into_vec();
                let tm_tile = Tokens256::pair_expectation(
                    device,
                    &pae_logits,
                    w.heads.zeros,
                    tm_weights,
                )
                .await?
                .to_host::<m![ConfPairs256]>(&mut device.pdma)
                .await?
                .into_vec();
                let pde_tile = Tokens256::pair_expectation(
                    device,
                    &pde_logits,
                    w.heads.zeros,
                    w.heads.pair_midpoints,
                )
                .await?
                .to_host::<m![ConfPairs256]>(&mut device.pdma)
                .await?
                .into_vec();
                let dist_copy = Tokens256::copy_distogram(
                    device,
                    distogram_tiles[ti][tj].view_as(),
                )
                .await?;
                let contact_tile = Tokens256::contact_expectation(
                    device,
                    &dist_copy,
                    w.heads.zeros,
                    w.heads.contact_bins,
                )
                .await?;
                // `round_contact` keeps the `[tokens, partners]` map, as the static heads relabel it.
                let contact_tile = Tokens256::round_contact(device, &contact_tile.relabel())
                    .await?
                    .to_host::<m![ConfTokens256, ConfPartners256]>(&mut device.pdma)
                    .await?
                    .into_vec();

                for li in 0..valid_r {
                    let i = r0 + li;
                    let src = li * TILE;
                    let dst = i * n + c0;
                    pae[dst..dst + valid_c].copy_from_slice(&pae_tile[src..src + valid_c]);
                    pde[dst..dst + valid_c].copy_from_slice(&pde_tile[src..src + valid_c]);
                    tm_expected[dst..dst + valid_c].copy_from_slice(&tm_tile[src..src + valid_c]);
                    prob_contact[dst..dst + valid_c]
                        .copy_from_slice(&contact_tile[src..src + valid_c]);
                }
            }
        }

        Ok(TiledConfidenceMaps {
            logical_tokens: n,
            plddt,
            pae,
            pde,
            tm_expected,
            prob_contact,
        })
    }

    pub async fn forward_batch(
        &self,
        device: &mut Device,
        cache: &crate::model::runtime::ParameterCache,
        features: &crate::api::FeatureBundle,
        s_inputs: &TiledSingle,
        trunk: &crate::model::trunk::tiled::TiledTrunkState,
        samples: &[Vec<[f32; 3]>],
    ) -> Result<TiledConfidenceBatch> {
        use super::request::integers;
        use crate::kernel::ops_trunk::distogram::Outputs as DistOutputs;
        use crate::model::input_embedding as e;

        type TrunkPairs256 = <Tokens256 as TrunkBucket>::Pairs;

        let n = features.lengths.tokens;
        let atoms = features.lengths.physical_atoms;
        let tiles = tile_count(n);
        let weights = ConfidenceWeights::from_cache(cache)?;

        let pad = e::floats(features, "token_pad_mask")?;
        let asym = integers(features, "asym_id")?;
        let mol_type = integers(features, "mol_type")?;
        let residue = e::floats(features, "residue_index")?;
        let token_idx = e::floats(features, "token_index")?;
        let entity = e::floats(features, "entity_id")?;
        let symmetry = e::floats(features, "sym_id")?;
        let cyclic = e::floats(features, "cyclic_period")?;
        let bonds = e::floats(features, "token_bonds")?;
        let type_bonds = integers(features, "type_bonds")?;
        let contact_cond = e::floats(features, "contact_conditioning")?;
        let rep_selectors = integers(features, "token_to_rep_atom")?;
        let frames_idx = integers(features, "frames_idx")?;

        ensure!(
            rep_selectors.len() == n * atoms,
            "token_to_rep_atom shape mismatch"
        );
        let mut rep_atom: Vec<Option<usize>> = vec![None; n];
        for i in 0..n {
            for a in 0..atoms {
                if rep_selectors[i * atoms + a] != 0 {
                    rep_atom[i] = Some(a);
                    break;
                }
            }
        }

        let mut rel_feature_tiles = Vec::with_capacity(tiles);
        let mut bond_tiles = Vec::with_capacity(tiles);
        let mut bond_type_tiles = Vec::with_capacity(tiles);
        let mut contact_kind_tiles = Vec::with_capacity(tiles);
        let mut distogram_tiles = Vec::with_capacity(tiles);

        for ti in 0..tiles {
            let r0 = ti * TILE;
            let valid_r = n.saturating_sub(r0).min(TILE);
            let mut rel_row = Vec::with_capacity(tiles);
            let mut bond_row = Vec::with_capacity(tiles);
            let mut bt_row = Vec::with_capacity(tiles);
            let mut ck_row = Vec::with_capacity(tiles);
            let mut dist_row = Vec::with_capacity(tiles);
            for tj in 0..tiles {
                let c0 = tj * TILE;
                let valid_c = n.saturating_sub(c0).min(TILE);
                let mut rel = vec![0.0f32; TILE * TILE * 160];
                let mut b_tile = vec![0.0f32; TILE * TILE * PairChannels::SIZE];
                let mut bt_tile = vec![0i32; TILE * TILE];
                let mut ck_tile = vec![0i32; TILE * TILE];
                for li in 0..valid_r {
                    let i = r0 + li;
                    for lj in 0..valid_c {
                        let j = c0 + lj;
                        let same_chain = asym[i] == asym[j];
                        let same_residue = residue[i] == residue[j];
                        let same_entity = entity[i] == entity[j];
                        let period = if cyclic[j] > 0.0 { cyclic[j] } else { 10000.0 };
                        let offset = residue[i] - residue[j];
                        let offset = offset - period * (offset / period).round_ties_even();
                        let residue_bin = if same_chain {
                            (offset + 32.0).clamp(0.0, 64.0) as usize
                        } else {
                            65
                        };
                        let token_bin = if same_chain && same_residue {
                            (token_idx[i] - token_idx[j] + 32.0).clamp(0.0, 64.0) as usize
                        } else {
                            65
                        };
                        let chain_bin = if same_entity {
                            (symmetry[i] - symmetry[j] + 2.0).clamp(0.0, 4.0) as usize
                        } else {
                            5
                        };
                        let pair_idx = li * TILE + lj;
                        let r_base = pair_idx * 160;
                        rel[r_base + residue_bin] = 1.0;
                        rel[r_base + 66 + token_bin] = 1.0;
                        rel[r_base + 132] = f32::from(same_entity);
                        rel[r_base + 133 + chain_bin] = 1.0;

                        b_tile[pair_idx * PairChannels::SIZE] = bonds[i * n + j];
                        bt_tile[pair_idx] = (type_bonds[i * n + j] as usize * 128 * 4) as i32;
                        let unselected = contact_cond[(i * n + j) * 5 + 1] != 0.0;
                        ck_tile[pair_idx] = if unselected { 128 * 4 } else { 0 };
                    }
                }
                rel_row.push(rel);
                bond_row.push(b_tile);
                bt_row.push(bt_tile);
                ck_row.push(ck_tile);
                let dist_host = trunk.distogram[ti][tj]
                    .to_host::<m![TrunkPairs256, DistOutputs]>(&mut device.pdma)
                    .await?
                    .into_vec();
                dist_row.push(upload(device, dist_host).await?);
            }
            rel_feature_tiles.push(rel_row);
            bond_tiles.push(bond_row);
            bond_type_tiles.push(bt_row);
            contact_kind_tiles.push(ck_row);
            distogram_tiles.push(dist_row);
        }

        let contacts = Contacts::from_features(
            n,
            &contact_cond,
            &e::floats(features, "contact_threshold")?,
            StageId::Confidence,
        )?;
        let contact_table = match &contacts {
            Some(c) => Some(c.table(device, weights.contacts).await?),
            None => None,
        };
        let contact_offset_tiles: Option<Vec<Vec<Vec<i32>>>> = contacts.as_ref().map(|contacts| {
            let padded = tiles * TILE;
            let offsets = contacts.offsets(padded);
            (0..tiles)
                .map(|tile_row| {
                    (0..tiles)
                        .map(|tile_column| {
                            (0..TILE)
                                .flat_map(|row| {
                                    let start = (tile_row * TILE + row) * padded + tile_column * TILE;
                                    offsets[start..start + TILE].to_vec()
                                })
                                .collect()
                        })
                        .collect()
                })
                .collect()
        });
        let (_, token_features) = e::unpack_features(features, false)?;

        let valid_tokens = pad.iter().sum::<f32>();
        let d0 = 1.24f32 * (valid_tokens.max(19.0) - 15.0).powf(1.0 / 3.0) - 1.8;
        let tm_weights_host: Vec<f32> = (0..64)
            .map(|bin| {
                let x = ((bin as f32 + 0.5) * 0.5) / d0;
                1.0 / (1.0 + x * x)
            })
            .collect();
        let tm_weights: BinValues = upload(device, tm_weights_host).await?;

        let pair_mask: Vec<f32> = pad
            .iter()
            .flat_map(|a| pad.iter().map(move |b| a * b))
            .collect();
        let masks = TiledPairformerMasks::upload(device, &pad, &pair_mask, &pair_mask, n).await?;
        let mut scratch = TiledPairformerScratch::new(device, tiles).await?;
        let chain_ids_i32: Vec<i32> = asym.iter().map(|&c| c as i32).collect();

        let mut unique_chains: Vec<i64> = Vec::new();
        for &c in &asym {
            if !unique_chains.contains(&c) {
                unique_chains.push(c);
            }
        }

        let mut outputs = Vec::with_capacity(samples.len());
        let mut plddt_scores = Vec::with_capacity(samples.len());
        let mut ptm_scores = Vec::with_capacity(samples.len());
        let mut iptm_scores = Vec::with_capacity(samples.len());

        for coords in samples {
            let reps: Vec<[f32; 3]> = (0..n)
                .map(|i| rep_atom[i].map_or([0.0; 3], |a| coords[a]))
                .collect();
            let maps = self
                .forward_sample(
                    device,
                    &weights,
                    s_inputs,
                    &trunk.single,
                    &trunk.pair,
                    &distogram_tiles,
                    &rel_feature_tiles,
                    &bond_tiles,
                    &bond_type_tiles,
                    &contact_kind_tiles,
                    contact_table.as_ref().zip(contact_offset_tiles.as_deref()),
                    &reps,
                    &chain_ids_i32,
                    &tm_weights,
                    &mut scratch,
                    &masks,
                )
                .await?;

            // Valid frames for pTM (`compute_frame_pred`, `compute_collinear_mask`), ligand frames from this sample.
            let frames =
                predicted_frames(&frames_idx, coords, &asym, &mol_type, &pad, &token_features.atom_token);
            let valid_frame: Vec<f32> = (0..n)
                .map(|token| {
                    let inside = frames[token].iter().all(|&atom| atom < coords.len());
                    f32::from(pad[token] != 0.0 && inside && frame_valid(coords, frames[token]))
                })
                .collect();

            let globals = compute_global_scores(
                &maps,
                &reps,
                &pad,
                &asym,
                &mol_type,
                &valid_frame,
                &unique_chains,
            );
            plddt_scores.push(globals.complex_plddt);
            ptm_scores.push(globals.ptm);
            iptm_scores.push(globals.iptm);
            outputs.push(TiledConfidenceSample { maps, globals });
        }

        let use_iptm = iptm_scores.iter().any(|&v| v > 0.0);
        let ranking: Vec<f32> = (0..samples.len())
            .map(|s| {
                let tm = if use_iptm { iptm_scores[s] } else { ptm_scores[s] };
                (4.0 * plddt_scores[s] + tm) / 5.0
            })
            .collect();

        Ok(TiledConfidenceBatch { outputs, ranking })
    }
}

pub struct TiledGlobalScores {
    pub ptm: f32,
    pub iptm: f32,
    pub ligand_iptm: f32,
    pub protein_iptm: f32,
    pub complex_plddt: f32,
    pub complex_iplddt: f32,
    pub complex_pde: f32,
    pub complex_ipde: f32,
    pub pair_chains_iptm: std::collections::BTreeMap<i64, std::collections::BTreeMap<i64, f32>>,
}

pub struct TiledConfidenceSample {
    pub maps: TiledConfidenceMaps,
    pub globals: TiledGlobalScores,
}

pub struct TiledConfidenceBatch {
    pub outputs: Vec<TiledConfidenceSample>,
    pub ranking: Vec<f32>,
}

/// Upstream's predicted frames at inference (`compute_frame_pred`): each ligand chain of at least three atoms frames
/// every atom by the chain's nearest and second-nearest atoms in the sample, `(nearest, atom, second)`; other tokens
/// keep `frames_idx`. Chains go in ascending `asym_id` with running token and atom cursors, as upstream walks them.
fn predicted_frames(
    frames_idx: &[i64],
    coords: &[[f32; 3]],
    asym: &[i64],
    mol_type: &[i64],
    pad: &[f32],
    atom_token: &[Option<usize>],
) -> Vec<[usize; 3]> {
    const NONPOLYMER: i64 = 3;
    let token_count = asym.len();
    let mut frames: Vec<[usize; 3]> = frames_idx
        .chunks_exact(3)
        .map(|frame| [frame[0] as usize, frame[1] as usize, frame[2] as usize])
        .collect();
    let mut chain_ids = asym.to_vec();
    chain_ids.sort_unstable();
    chain_ids.dedup();
    let (mut token_cursor, mut atom_cursor) = (0, 0);
    for chain in chain_ids {
        let chain_tokens = (0..token_count).filter(|&token| pad[token] != 0.0 && asym[token] == chain).count();
        let chain_atoms: Vec<usize> = (0..atom_token.len())
            .filter(|&atom| atom_token[atom].is_some_and(|token| asym[token] == chain))
            .collect();
        if token_cursor < token_count && mol_type[token_cursor] == NONPOLYMER && chain_atoms.len() >= 3 {
            let distance = |from: usize, to: usize| {
                let (start, end) = (coords[from], coords[to]);
                ((start[0] - end[0]).powi(2) + (start[1] - end[1]).powi(2) + (start[2] - end[2]).powi(2)).sqrt()
            };
            for (position, &atom) in chain_atoms.iter().enumerate() {
                if token_cursor + position >= token_count {
                    break;
                }
                let mut nearest: Vec<usize> = (0..chain_atoms.len()).collect();
                nearest.sort_by(|&left, &right| {
                    distance(atom, chain_atoms[left]).total_cmp(&distance(atom, chain_atoms[right]))
                });
                frames[token_cursor + position] =
                    [atom_cursor + nearest[1], atom_cursor + nearest[0], atom_cursor + nearest[2]];
            }
        }
        token_cursor += chain_tokens;
        atom_cursor += chain_atoms.len();
    }
    frames
}

/// `compute_collinear_mask` of frame `(a, b, c)`: `b − a` and `b − c` longer than 0.01 Å and `|cos| < 0.9063` after
/// normalising by `‖v‖ + 1e-6`.
fn frame_valid(coords: &[[f32; 3]], [first, center, last]: [usize; 3]) -> bool {
    let edge = |from: usize| [0, 1, 2].map(|axis| coords[center][axis] - coords[from][axis]);
    let (first_edge, last_edge) = (edge(first), edge(last));
    let length = |vector: [f32; 3]| (vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]).sqrt();
    let (first_length, last_length) = (length(first_edge), length(last_edge));
    let cosine = (0..3)
        .map(|axis| first_edge[axis] / (first_length + 1e-6) * (last_edge[axis] / (last_length + 1e-6)))
        .sum::<f32>();
    cosine.abs() < 0.9063 && first_length > 1e-2 && last_length > 1e-2
}

fn compute_global_scores(
    maps: &TiledConfidenceMaps,
    reps: &[[f32; 3]],
    pad: &[f32],
    asym: &[i64],
    mol_type: &[i64],
    valid_frame: &[f32],
    unique_chains: &[i64],
) -> TiledGlobalScores {
    use std::collections::BTreeMap;
    let n = maps.logical_tokens;
    let (protein, ligand) = (0i64, 3i64);

    let mut pl_num = 0.0f32;
    let mut pl_den = 0.0f32;
    for i in 0..n {
        pl_num += maps.plddt[i] * pad[i];
        pl_den += pad[i];
    }
    let complex_plddt = if pl_den > 0.0 { pl_num / pl_den } else { 0.0 };

    // Interface pLDDT (`confidencev2.py`): ligand tokens weigh 20, polymer tokens within 8 Å of another chain's token
    // 10, the other polymer tokens 1.
    let mut weighted_plddt = 0.0f32;
    let mut total_weight = 0.0f32;
    for token in 0..n {
        let interface = mol_type[token] != ligand
            && (0..n).any(|other| {
                let separation = (0..3).map(|axis| (reps[token][axis] - reps[other][axis]).powi(2)).sum::<f32>();
                asym[token] != asym[other] && separation.sqrt() < 8.0
            });
        let weight = if mol_type[token] == ligand {
            20.0
        } else if interface {
            10.0
        } else {
            1.0
        };
        weighted_plddt += maps.plddt[token] * pad[token] * weight;
        total_weight += pad[token] * weight;
    }
    let complex_iplddt = weighted_plddt / total_weight;

    let (mut pde_num, mut pde_den) = (0.0f32, 0.0f32);
    let (mut ipde_num, mut ipde_den) = (0.0f32, 0.0f32);
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let m = pad[i] * pad[j];
            if m == 0.0 {
                continue;
            }
            let idx = i * n + j;
            let w = m * maps.prob_contact[idx];
            pde_num += maps.pde[idx] * w;
            pde_den += w;
            if asym[i] != asym[j] {
                ipde_num += maps.pde[idx] * w;
                ipde_den += w;
            }
        }
    }
    let complex_pde = if pde_den > 0.0 { pde_num / pde_den } else { 0.0 };
    let complex_ipde = ipde_num / (ipde_den + 1e-5);

    let tm_over = |mask_fn: &dyn Fn(usize, usize) -> bool| -> f32 {
        let mut best = 0.0f32;
        for i in 0..n {
            if valid_frame[i] == 0.0 {
                continue;
            }
            let mut num = 0.0f32;
            let mut den = 0.0f32;
            for j in 0..n {
                if pad[i] != 0.0 && pad[j] != 0.0 && mask_fn(i, j) {
                    num += maps.tm_expected[i * n + j];
                    den += 1.0;
                }
            }
            let score = num / (den + 1e-5);
            if score > best {
                best = score;
            }
        }
        best
    };

    let ptm = tm_over(&|_, _| true);
    let iptm = tm_over(&|i, j| asym[i] != asym[j]);
    let ligand_iptm = tm_over(&|i, j| {
        asym[i] != asym[j]
            && ((mol_type[i] == ligand && mol_type[j] == protein)
                || (mol_type[i] == protein && mol_type[j] == ligand))
    });
    let protein_iptm =
        tm_over(&|i, j| asym[i] != asym[j] && mol_type[i] == protein && mol_type[j] == protein);

    let mut pair_chains_iptm = BTreeMap::new();
    for &col_c in unique_chains {
        let mut rows = BTreeMap::new();
        for &row_c in unique_chains {
            let val = tm_over(&|i, j| asym[i] == row_c && asym[j] == col_c);
            rows.insert(row_c, val);
        }
        pair_chains_iptm.insert(col_c, rows);
    }

    TiledGlobalScores {
        ptm,
        iptm,
        ligand_iptm,
        protein_iptm,
        complex_plddt,
        complex_iplddt,
        complex_pde,
        complex_ipde,
        pair_chains_iptm,
    }
}

trait RelabelClone<D: MaterializableScalar, Mapping: M> {
    async fn relabel_clone<Target: M>(
        &self,
        device: &mut Device,
    ) -> Result<HbmTensor<D, m![1], Target>>;
}

impl<D: MaterializableScalar, Mapping: M> RelabelClone<D, Mapping>
    for HbmTensor<D, m![1], Mapping>
{
    async fn relabel_clone<Target: M>(
        &self,
        device: &mut Device,
    ) -> Result<HbmTensor<D, m![1], Target>> {
        let host = self.to_host::<Mapping>(&mut device.pdma).await?.into_vec();
        upload(device, host).await
    }
}
