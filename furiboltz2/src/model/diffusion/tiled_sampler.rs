//! The tiled EDM diffusion sampler for `N > 512` and any atom count divisible by 32: the pair conditioning, the token
//! layers and the atom attention run on the device in tiles and chunks; the coordinate augmentation, rigid alignment
//! and Euler update run in FP32 on the host.
use super::atoms::LayerRows;
use super::conditioning::WindowConditioning;
use super::precision::{AtomDenoiser, ChunkTokenRows, Denoiser};
use fb_prim::nn::precision::Precision;
use super::sampler::{Params, boltz2_schedule};
use super::scratch::{Relabel, SameBytes};
use super::stage::Draws;
use super::shape::{
    AtomRows, AtomTokens, AtomUpdate, Chip, ConditionedPair, EncoderRows, Single,
    TokenAtoms, TokenBucket, TokenToAtomRows, Track, WindowTokens, Windows128, upload, zeros,
};
use super::tiled::{
    TiledDenoiser, TiledDiffusionPair, TiledTokenTransformerScratch, build_tiled_key_masks,
    run_tiled_token_transformer_layer,
};
use super::weights::{PairConditioner, Weights};
use crate::api::{DrawTape, FeatureBundle};
use crate::host::tiled::{TILE, TiledSingle, tile_count};
use crate::kernel::ops_atom::{BridgeChannels, TokenAtoms as TokenAtomSlots};
use crate::kernel::tiled_chunks::TiledChunks;
use crate::model::atom::{self, STREAM_HALO, StreamChunk, TokenFeatures, W};
use crate::model::guidance::steering::{FkRun, fk_event};
use crate::model::guidance::{dump, host::{HostGuide, HostSteering}};
use crate::model::input_embedding;
use crate::model::pipeline::PassOptions;
use crate::model::runtime::ParameterCache;
use crate::model::trunk::tiled::TiledTrunkState;
use eyre::{Result, ensure};
use fb_k_diffusion::kernel::ops_diffusion_attention::window::{
    Channels as AtomCh, Query as AtomQuery,
};
use fb_k_diffusion::sampler::chunks::{
    self as glue, Channels as ChunkChannels, Query as ChunkQuery, TiledChunkRows, TiledChunks as SkipSlots,
    Window as ChunkWindow,
};
use fb_k_diffusion::kernel::ops_diffusion_step_layout::Ach;
use fb_k_diffusion::transformer::n256::{Key as DiffKey256, Tok as DiffTok256};
use fb_prim::shape::tokens256::Tokens as DiffTokens256;
use fb_prim::shape::tokens512::Tokens as DiffTokens512;
use furiosa_opt_std::prelude::*;
use std::collections::HashMap;

/// Maximum distinct tokens a single atom chunk may reference (fits `Tokens512` conditioning).
const MAX_CHUNK_TOKENS: usize = 512;

/// One streamed atom chunk with its local `0..local_n` token remapping (`local_n <= 512`).
struct TiledAtomChunk<D: AtomDenoiser> {
    plan: StreamChunk,
    span: usize,
    global_tokens: Vec<usize>,
    windows: WindowConditioning<Windows128, D>,
    slot: HbmScalar<usize>,
    skip_rows: HbmTensor<i32, Chip, m![ChunkWindow, ChunkQuery]>,
}

/// The chunk-major skip rows `[SkipSlots, Window, Query, 128]` of every chunk's encoder, also read as
/// `[SkipSlots · 4096, 128]`; the last tile is zero.
type SkipTable = SameBytes<
    HbmTensor<f32, Chip, m![SkipSlots, ChunkWindow, ChunkQuery, ChunkChannels]>,
    HbmTensor<f32, Chip, m![TiledChunkRows, ChunkChannels]>,
>;

type TokenRowTable<D> = ChunkTokenRows<TiledChunks, D>;

/// The windows a chunk reads from its start: up to `STREAM_HALO` windows past its interior, as [`atom::stream_plan`]'s
/// chunks span; a split chunk reads only that much.
fn chunk_span(chunk: &StreamChunk, total_windows: usize) -> usize {
    (chunk.interior.end + STREAM_HALO).min(total_windows) - chunk.start
}

/// Builds a stream plan of windows where every chunk has ≤128 windows and touches ≤512 distinct tokens.
fn build_chunk_plan(a_up: usize, tokens: &TokenFeatures) -> Vec<StreamChunk> {
    let total_windows = a_up / W;
    let bucket = <Windows128 as AxisName>::SIZE;
    let count_distinct = |start_w: usize, end_w: usize| -> usize {
        let mut seen = std::collections::HashSet::new();
        let lo = start_w * W;
        let hi = (end_w * W).min(a_up);
        for tok in tokens.atom_token[lo..hi].iter().flatten() {
            seen.insert(*tok);
        }
        seen.len()
    };

    let base = atom::stream_plan(total_windows, bucket);
    let mut out = Vec::new();
    for ch in base {
        let ch_end = (ch.start + bucket).min(total_windows);
        if count_distinct(ch.start, ch_end) <= MAX_CHUNK_TOKENS {
            out.push(ch);
        } else {
            let mut lo = ch.interior.start;
            while lo < ch.interior.end {
                let start = lo.saturating_sub(STREAM_HALO);
                let mut hi = (lo + 1).min(ch.interior.end);
                while hi < ch.interior.end {
                    let next_hi = hi + 1;
                    let span_end = (next_hi + STREAM_HALO).min(total_windows);
                    if span_end - start > bucket || count_distinct(start, span_end) > MAX_CHUNK_TOKENS
                    {
                        break;
                    }
                    hi = next_hi;
                }
                out.push(StreamChunk {
                    start,
                    interior: lo..hi,
                });
                lo = hi;
            }
        }
    }
    out
}

/// Runs the tiled conditioning and EDM sampling loop for `N > 512` with the score model at precision `D`, returning
/// `pass.samples` coordinate arrays of `a_up` points. `validation` is a draw tape replayed instead of the pass seed's.
pub async fn sample_tiled<D: TiledDenoiser>(
    device: &mut Device,
    cache: &ParameterCache,
    features: &FeatureBundle,
    s_inputs: &TiledSingle,
    trunk: &TiledTrunkState,
    pass: &PassOptions,
    validation: &Option<DrawTape>,
) -> Result<Vec<Vec<[f32; 3]>>> {
    ensure!(
        (2..=256).contains(&pass.sampling_steps),
        "sampling steps must be 2..=256"
    );
    ensure!((1..=16).contains(&pass.samples), "1..=16 candidates per pass");

    let (atoms, tokens) = input_embedding::unpack_features(features, false)?;
    let n = tokens.n;
    let a_up = atoms.a_up;
    let num_tiles = tile_count(n);
    ensure!(a_up.is_multiple_of(W), "atoms must be a multiple of 32");

    let pair_conditioner =
        cache.get::<PairConditioner>(&super::pair_slot::<DiffTokens256>())?;
    let weights = cache.get::<Weights<DiffTokens256>>(DiffTokens256::SLOT)?;
    let own = D::weights(cache)?;

    let diff_pair =
        TiledDiffusionPair::condition(device, pair_conditioner, &trunk.pair, &trunk.relative)
            .await?;

    let mut s0_tiles = Vec::with_capacity(num_tiles);
    for ti in 0..num_tiles {
        let s_trunk_host_tile = download_single_tile(device, &trunk.single.tiles[ti]).await?;
        let s_trunk_tile: Single<DiffTokens256> = upload(device, s_trunk_host_tile).await?;
        let s_in_host_tile = download_single_tile(device, &s_inputs.tiles[ti]).await?;
        let s_in_tile: Single<DiffTokens256> = upload(device, s_in_host_tile).await?;
        let s_cat = DiffTokens256::concat_single(device, &s_trunk_tile, &s_in_tile).await?;
        s0_tiles.push(D::embed_single(device, &s_cat, weights, own).await?);
    }

    let s_trunk_host = trunk.single.download_to_host(device).await?;
    let cond_pair_host = download_conditioned_pair_grid(device, &diff_pair, n).await?;

    let windows_size = <Windows128 as AxisName>::SIZE;
    let plan = build_chunk_plan(a_up, &tokens);
    // The encoder's rows stay on the device in chunk-major tables, as in `chunks.rs`; the last skip tile stays zero.
    ensure!(
        plan.len() < SkipSlots::SIZE && plan.len() <= TiledChunks::SIZE,
        "{} atom chunks; the tiled sampler's tables hold {}",
        plan.len(),
        SkipSlots::SIZE - 1
    );
    let skip_offsets = atom::stream_rows(&plan, a_up, windows_size, 128 * 4);
    let zero_skip_row = ((SkipSlots::SIZE - 1) * windows_size * W * 128 * 4) as i32;
    let (pool_index, pool_weights) =
        atom::pool_tables_streamed(
            &tokens,
            num_tiles * TILE,
            &plan,
            windows_size,
            BridgeChannels::SIZE * size_of::<<D as Precision>::Stored>(),
            D::autocast_operand,
        );
    let token_slots = TILE * TokenAtomSlots::SIZE;
    let mut tile_pool_index: Vec<TokenAtoms<i32, Windows128, DiffTokens256>> = Vec::with_capacity(num_tiles);
    let mut tile_pool_weights: Vec<TokenAtoms<f32, Windows128, DiffTokens256>> = Vec::with_capacity(num_tiles);
    for ti in 0..num_tiles {
        let tile = ti * token_slots..(ti + 1) * token_slots;
        tile_pool_index.push(upload(device, pool_index[tile.clone()].to_vec()).await?);
        tile_pool_weights.push(upload(device, pool_weights[tile].to_vec()).await?);
    }
    let mut chunks = Vec::with_capacity(plan.len());
    for (chunk_index, ch) in plan.into_iter().enumerate() {
        let span = chunk_span(&ch, a_up / W);
        let chunk_atoms = atoms.chunk(ch.start, span);
        let chunk_tokens_raw = tokens.chunk(ch.start, span);
        let mut distinct: Vec<usize> = chunk_tokens_raw
            .atom_token
            .iter()
            .flatten()
            .copied()
            .collect();
        distinct.sort_unstable();
        distinct.dedup();
        ensure!(
            distinct.len() <= MAX_CHUNK_TOKENS,
            "chunk distinct tokens {} > {MAX_CHUNK_TOKENS}",
            distinct.len()
        );
        let tok_map: HashMap<usize, usize> = distinct
            .iter()
            .enumerate()
            .map(|(local, &global)| (global, local))
            .collect();

        let remapped_atom_token: Vec<Option<usize>> = chunk_tokens_raw
            .atom_token
            .iter()
            .map(|opt| opt.map(|g| tok_map[&g]))
            .collect();
        let remapped_tokens = TokenFeatures {
            n: distinct.len(),
            atom_token: remapped_atom_token,
            res_type: vec![],
            profile: vec![],
            deletion_mean: vec![],
            method: vec![],
            modified: vec![],
            cyclic_period: vec![],
            mol_type: vec![],
        };

        let mut s_local_host = vec![0.0f32; MAX_CHUNK_TOKENS * 384];
        for (local, &global) in distinct.iter().enumerate() {
            s_local_host[local * 384..(local + 1) * 384]
                .copy_from_slice(&s_trunk_host[global * 384..(global + 1) * 384]);
        }
        let mut z_local_host = vec![bf16::from_f32(0.0); MAX_CHUNK_TOKENS * MAX_CHUNK_TOKENS * 128];
        for (li, &gi) in distinct.iter().enumerate() {
            for (lj, &gj) in distinct.iter().enumerate() {
                let src = (gi * n + gj) * 128;
                let dst = (li * MAX_CHUNK_TOKENS + lj) * 128;
                z_local_host[dst..dst + 128].copy_from_slice(&cond_pair_host[src..src + 128]);
            }
        }
        let s_local: Single<DiffTokens512> = upload(device, s_local_host).await?;
        let z_local: ConditionedPair<DiffTokens512> = upload(device, z_local_host).await?;

        let (win_cond, _z_back, _s_back) = WindowConditioning::<Windows128, D>::new::<DiffTokens512>(
            device,
            D::conditioning_weights(&weights.atoms, own),
            D::atom_transformers(&weights.atoms, own),
            &chunk_atoms,
            &remapped_tokens,
            z_local,
            s_local,
        )
        .await?;
        let skip_rows: Vec<i32> = (0..windows_size * W)
            .map(|row| {
                let atom = ch.start * W + row;
                if row < span * W && atom < a_up { skip_offsets[atom] } else { zero_skip_row }
            })
            .collect();
        chunks.push(TiledAtomChunk {
            plan: ch,
            span,
            global_tokens: distinct,
            windows: win_cond,
            slot: HbmScalar::from_host(chunk_index, &mut device.pdma).await?,
            skip_rows: upload(device, skip_rows).await?,
        });
    }

    let params = Params { step_scale: pass.step_scale, ..Params::default() };
    let (_init_sigma, schedule_rows) = boltz2_schedule(pass.sampling_steps, &params);
    let time_rows = D::step_times(device, &schedule_rows, own).await?;

    let draws = Draws { pass, params, validation, population: &None };
    let (tapes, mut steered) = if pass.physical_guidance {
        let (tapes, taped) = draws.steering_tapes(a_up)?;
        let steering = HostSteering::new(features)?;
        ensure!(
            steering.atoms() == a_up,
            "potentials atom rows ({}) differ from the sampler's ({a_up})",
            steering.atoms()
        );
        let run = FkRun::new(pass.samples, a_up, taped, pass.seed);
        run.check_schedule(&tapes)?;
        (tapes, Some((steering, run)))
    } else {
        (draws.tapes(a_up)?, None)
    };
    // Upstream's default contact guidance of `denoised`, plus the steering's potentials under `--use_potentials`.
    let guide = if steered.is_none() { HostGuide::for_pass(features, pass)? } else { None };

    let key_masks = build_tiled_key_masks(device, n).await?;
    let mut token_scratch = TiledTokenTransformerScratch::<D>::new(device, num_tiles).await?;
    let mut atom_layers = LayerRows::<Windows128, D>::new(device).await?;
    let mut skip: SameBytes<AtomRows<Windows128>, HbmTensor<f32, Chip, m![ChunkWindow, ChunkQuery, ChunkChannels]>> =
        unsafe { SameBytes::zeros(device).await? };
    let mut skip_table: SkipTable = unsafe { SameBytes::new(HbmTensor::alloc(device)?) };
    let mut token_rows: TokenRowTable<D> = HbmTensor::alloc(device)?;
    let mut pooled: SameBytes<AtomTokens<Windows128, DiffTokens256>, Track<DiffTokens256>> =
        unsafe { SameBytes::zeros(device).await? };
    let zero_slot = HbmScalar::from_host(SkipSlots::SIZE - 1, &mut device.pdma).await?;
    launch(glue::store_tiled_rows, (&mut *device, &*skip.second(), &zero_slot, skip_table.first())).await?;
    let mut dec_in_buf: AtomRows<Windows128> = zeros(device).await?;
    let mut upd_buf: AtomUpdate<Windows128, D> = zeros(device).await?;
    let mut bcast_256: TokenToAtomRows<Windows128, DiffTokens256> = zeros(device).await?;
    let mut atom_layer_scalars = Vec::with_capacity(3);
    for l in 0..3 {
        atom_layer_scalars.push(HbmScalar::from_host(l, &mut device.pdma).await?);
    }

    let mut coords: Vec<Vec<[f32; 3]>> = tapes
        .iter()
        .map(|tape| {
            tape.init
                .chunks_exact(3)
                .map(|c| {
                    [
                        c[0] * tape.init_sigma,
                        c[1] * tape.init_sigma,
                        c[2] * tape.init_sigma,
                    ]
                })
                .collect()
        })
        .collect();

    for (step_idx, row) in schedule_rows.iter().enumerate() {
        let mut s_tiles = Vec::with_capacity(num_tiles);
        for ti in 0..num_tiles {
            s_tiles.push(D::single_conditioning(device, &s0_tiles[ti], &time_rows[step_idx], weights, own).await?);
        }

        if let Some((_, run)) = &mut steered {
            run.rotate(&tapes, step_idx);
        }
        let mut chains = Vec::with_capacity(tapes.len());
        for (sample_idx, tape) in tapes.iter().enumerate() {
            let positions = &coords[sample_idx];
            // Augment: center over all atoms, rotate by R_k (`x · R`, upstream's `einsum("bmd,bds->bms")`), add t_k.
            let rot = &tape.rot[step_idx * 9..(step_idx + 1) * 9];
            let trans = &tape.trans[step_idx * 3..(step_idx + 1) * 3];
            let eps = &tape.eps[step_idx * a_up * 3..(step_idx + 1) * a_up * 3];
            let mut mean = [0.0f32; 3];
            for p in positions.iter() {
                mean[0] += p[0];
                mean[1] += p[1];
                mean[2] += p[2];
            }
            let inv_a = 1.0 / a_up as f32;
            mean[0] *= inv_a;
            mean[1] *= inv_a;
            mean[2] *= inv_a;

            let noise_std = row.noise_std as f32;
            let c_in = row.c_in as f32;
            let mut noisy = vec![[0.0f32; 3]; a_up];
            let mut scaled = vec![[0.0f32; 3]; a_up];
            for a in 0..a_up {
                let cx = positions[a][0] - mean[0];
                let cy = positions[a][1] - mean[1];
                let cz = positions[a][2] - mean[2];
                let rx = cx * rot[0] + cy * rot[3] + cz * rot[6] + trans[0];
                let ry = cx * rot[1] + cy * rot[4] + cz * rot[7] + trans[1];
                let rz = cx * rot[2] + cy * rot[5] + cz * rot[8] + trans[2];
                let nx = rx + noise_std * eps[a * 3];
                let ny = ry + noise_std * eps[a * 3 + 1];
                let nz = rz + noise_std * eps[a * 3 + 2];
                noisy[a] = [nx, ny, nz];
                scaled[a] = [c_in * nx, c_in * ny, c_in * nz];
            }

            let (encoder, decoder) = D::atom_transformers(&weights.atoms, own);
            let atom_to_token = D::atom_to_token_weights(&weights.atoms, own);
            for chunk in &chunks {
                let enc_in = build_encoder_rows::<D>(&scaled, chunk.plan.start, chunk.span, windows_size);
                let enc_dev: EncoderRows<Windows128> = upload(device, enc_in).await?;
                atom_layers
                    .encode(
                        device,
                        encoder,
                        D::coordinate_weights(&weights.atoms, own),
                        &chunk.windows,
                        &atom_layer_scalars,
                        &enc_dev,
                        skip.first(),
                    )
                    .await?;
                let chunk_skip = &*skip.first();
                D::atom_to_token_tile(device, chunk_skip, atom_to_token, &chunk.slot, &mut token_rows).await?;
                launch(glue::store_tiled_rows, (&mut *device, &*skip.second(), &chunk.slot, skip_table.first()))
                    .await?;
            }

            let mut a_tiles: Vec<Track<DiffTokens256>> = Vec::with_capacity(num_tiles);
            for ti in 0..num_tiles {
                D::tiles_to_tokens(device, &token_rows, &tile_pool_index[ti], &tile_pool_weights[ti], pooled.first())
                    .await?;
                let a_init = D::add_s_to_a(device, pooled.second(), &s_tiles[ti], weights, own).await?;
                a_tiles.push(a_init);
            }

            for layer_idx in 0..weights.token.layers.len() {
                a_tiles = run_tiled_token_transformer_layer::<D>(
                    device,
                    layer_idx,
                    a_tiles,
                    &s_tiles,
                    &diff_pair.layer_biases,
                    &key_masks,
                    weights,
                    own,
                    &mut token_scratch,
                )
                .await?;
            }

            let mut global_bcast = vec![0.0f32; n * 128];
            for (ti, a_tile) in a_tiles.into_iter().enumerate() {
                let normed =
                    DiffTokens256::normalize_a(device, &a_tile, &weights.token.a_norm).await?;
                let normed_tok =
                    <Windows128 as WindowTokens<DiffTokens256>>::transformer_tokens(normed);
                let a_to_q = D::a_to_q_weights(&weights.atoms, own);
                D::token_to_atom_rows::<Windows128, DiffTokens256>(device, &normed_tok, a_to_q, &mut bcast_256).await?;
                let bcast_host = download_bcast_256(device, &bcast_256).await?;
                let tok_start = ti * TILE;
                let valid = n.saturating_sub(tok_start).min(TILE);
                global_bcast[tok_start * 128..(tok_start + valid) * 128]
                    .copy_from_slice(&bcast_host[..valid * 128]);
            }

            let mut r_update = vec![[0.0f32; 3]; a_up];
            for chunk in &chunks {
                let mut local_bcast = vec![0.0f32; MAX_CHUNK_TOKENS * 128];
                for (local, &global) in chunk.global_tokens.iter().enumerate() {
                    local_bcast[local * 128..(local + 1) * 128]
                        .copy_from_slice(&global_bcast[global * 128..(global + 1) * 128]);
                }
                let local_bcast_dev: TokenToAtomRows<Windows128, DiffTokens512> =
                    upload(device, local_bcast).await?;

                let local_skip =
                    launch(glue::gather_tiled_skip_rows, (&mut *device, &*skip_table.second(), &chunk.skip_rows))
                        .await?;
                let local_skip: AtomRows<Windows128> = unsafe { local_skip.relabel() };
                let base = chunk.plan.start * W;

                <Windows128 as WindowTokens<DiffTokens512>>::tokens_to_atoms(
                    device,
                    &local_bcast_dev,
                    &chunk.windows,
                    &local_skip,
                    &mut dec_in_buf,
                )
                .await?;
                atom_layers
                    .decode(
                        device,
                        decoder,
                        &weights.atoms.position_head.norm,
                        D::position_head(&weights.atoms, own),
                        &chunk.windows,
                        &atom_layer_scalars,
                        &dec_in_buf,
                        &mut upd_buf,
                    )
                    .await?;
                let upd_host = download_atom_update::<D>(device, &upd_buf).await?;
                let a_lo = chunk.plan.interior.start * W;
                let a_hi = (chunk.plan.interior.end * W).min(a_up);
                for atom_idx in a_lo..a_hi {
                    let local = atom_idx - base;
                    r_update[atom_idx] = [upd_host[local * 8], upd_host[local * 8 + 1], upd_host[local * 8 + 2]];
                }
            }

            let c_skip = row.c_skip as f32;
            let c_out = row.c_out as f32;
            let mut denoised = vec![[0.0f32; 3]; a_up];
            for a in 0..a_up {
                denoised[a] = [
                    c_skip * noisy[a][0] + c_out * r_update[a][0],
                    c_skip * noisy[a][1] + c_out * r_update[a][1],
                    c_skip * noisy[a][2] + c_out * r_update[a][2],
                ];
            }
            chains.push((noisy, denoised));
        }

        let lane_rows = |positions: &[[f32; 3]]| -> Vec<f32> {
            positions
                .iter()
                .flat_map(|position| [position[0], position[1], position[2], 0.0, 0.0, 0.0, 0.0, 0.0])
                .collect()
        };
        let steps = pass.sampling_steps;
        if let Some((steering, run)) = &mut steered {
            let time = 1.0 - step_idx as f64 / steps as f64;
            let event = fk_event(step_idx, steps, row.noise_std * row.noise_std);
            let energy: Vec<f32> = if event {
                chains.iter().map(|(_, denoised)| steering.energy(time, denoised)).collect()
            } else {
                vec![]
            };
            let likelihood = if event { run.ll(step_idx, &tapes) } else { vec![] };
            if step_idx + 1 < steps {
                for (chain, (_, denoised)) in chains.iter_mut().enumerate() {
                    let update = steering.update(time, denoised);
                    let before = dump::dir().map(|_| denoised.clone());
                    for (position, atom_update) in denoised.iter_mut().zip(&update) {
                        for axis in 0..3 {
                            position[axis] += atom_update[axis];
                        }
                    }
                    if let Some(before) = before {
                        dump::write("potentials", step_idx, chain, 8, &lane_rows(&before), &lane_rows(denoised))?;
                    }
                    let flat_update: Vec<f32> = update.iter().flatten().copied().collect();
                    run.set_update(chain, &flat_update, row, draws.params.step_scale);
                }
            }
            if event {
                let parents = run.weigh(step_idx, steps, energy, likelihood, &tapes)?;
                chains = parents.iter().map(|&parent| chains[parent].clone()).collect();
            }
        } else if let Some(guide) = &guide {
            for (chain, (_, denoised)) in chains.iter_mut().enumerate() {
                let before = dump::dir().map(|_| denoised.clone());
                if guide.guide(step_idx, denoised)
                    && let Some(before) = before
                {
                    dump::write(guide.tag(), step_idx, chain, 8, &lane_rows(&before), &lane_rows(denoised))?;
                }
            }
        }

        let step_coeff = (row.euler / row.t_hat) as f32;
        coords = chains
            .iter()
            .map(|(noisy, denoised)| {
                let aligned = rigid_align(noisy, denoised, &atoms.mask);
                (0..a_up)
                    .map(|atom| {
                        [
                            aligned[atom][0] + step_coeff * (aligned[atom][0] - denoised[atom][0]),
                            aligned[atom][1] + step_coeff * (aligned[atom][1] - denoised[atom][1]),
                            aligned[atom][2] + step_coeff * (aligned[atom][2] - denoised[atom][2]),
                        ]
                    })
                    .collect()
            })
            .collect();
    }
    if let Some((_, run)) = &steered {
        run.write_report()?;
    }

    Ok(coords)
}

/// A chunk's encoder rows `[windows · 32, 32]`: the scaled coordinates of the `span` windows from `start_window` as
/// precision `D`'s encoder reads them ([`Denoiser::encoder_row`]), zero past them.
fn build_encoder_rows<D: Denoiser<DiffTokens256>>(
    scaled: &[[f32; 3]], start_window: usize, span: usize, windows: usize,
) -> Vec<f32> {
    let base = start_window * W;
    let mut out = vec![0.0f32; windows * W * 32];
    for local in 0..(span * W).min(scaled.len().saturating_sub(base)) {
        D::encoder_row(scaled[base + local], &mut out[local * 32..(local + 1) * 32]);
    }
    out
}

/// Horn's quaternion rigid alignment of `source` onto `target` with weights `mask`.
pub(crate) fn rigid_align(source: &[[f32; 3]], target: &[[f32; 3]], mask: &[f32]) -> Vec<[f32; 3]> {
    let n = source.len();
    let mut w_sum = 0.0f64;
    let mut ms = [0.0f64; 3];
    let mut mt = [0.0f64; 3];
    for i in 0..n {
        let w = mask[i] as f64;
        w_sum += w;
        for c in 0..3 {
            ms[c] += w * source[i][c] as f64;
            mt[c] += w * target[i][c] as f64;
        }
    }
    if w_sum <= 1e-12 {
        return source.to_vec();
    }
    for c in 0..3 {
        ms[c] /= w_sum;
        mt[c] /= w_sum;
    }

    let mut s = [[0.0f64; 3]; 3];
    for i in 0..n {
        let w = mask[i] as f64;
        let ps = [
            source[i][0] as f64 - ms[0],
            source[i][1] as f64 - ms[1],
            source[i][2] as f64 - ms[2],
        ];
        let pt = [
            target[i][0] as f64 - mt[0],
            target[i][1] as f64 - mt[1],
            target[i][2] as f64 - mt[2],
        ];
        for a in 0..3 {
            for b in 0..3 {
                s[a][b] += w * ps[a] * pt[b];
            }
        }
    }

    let mut mat = [[0.0f64; 4]; 4];
    mat[0][0] = s[0][0] + s[1][1] + s[2][2];
    mat[0][1] = s[1][2] - s[2][1];
    mat[0][2] = s[2][0] - s[0][2];
    mat[0][3] = s[0][1] - s[1][0];
    mat[1][0] = mat[0][1];
    mat[1][1] = s[0][0] - s[1][1] - s[2][2];
    mat[1][2] = s[0][1] + s[1][0];
    mat[1][3] = s[2][0] + s[0][2];
    mat[2][0] = mat[0][2];
    mat[2][1] = mat[1][2];
    mat[2][2] = -s[0][0] + s[1][1] - s[2][2];
    mat[2][3] = s[1][2] + s[2][1];
    mat[3][0] = mat[0][3];
    mat[3][1] = mat[1][3];
    mat[3][2] = mat[2][3];
    mat[3][3] = -s[0][0] - s[1][1] + s[2][2];

    let mut v = [[0.0f64; 4]; 4];
    for i in 0..4 {
        v[i][i] = 1.0;
    }
    for _ in 0..32 {
        let mut p = 0;
        let mut q = 1;
        let mut max_off = 0.0f64;
        for i in 0..4 {
            for j in (i + 1)..4 {
                if mat[i][j].abs() > max_off {
                    max_off = mat[i][j].abs();
                    p = i;
                    q = j;
                }
            }
        }
        if max_off < 1e-14 {
            break;
        }
        let theta = 0.5 * (mat[q][q] - mat[p][p]) / mat[p][q];
        let t = if theta >= 0.0 {
            1.0 / (theta + (1.0 + theta * theta).sqrt())
        } else {
            -1.0 / (-theta + (1.0 + theta * theta).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let sn = t * c;
        let app = mat[p][p] - t * mat[p][q];
        let aqq = mat[q][q] + t * mat[p][q];
        mat[p][p] = app;
        mat[q][q] = aqq;
        mat[p][q] = 0.0;
        mat[q][p] = 0.0;
        for r in 0..4 {
            if r != p && r != q {
                let arp = mat[r][p];
                let arq = mat[r][q];
                mat[r][p] = c * arp - sn * arq;
                mat[p][r] = mat[r][p];
                mat[r][q] = sn * arp + c * arq;
                mat[q][r] = mat[r][q];
            }
            let vrp = v[r][p];
            let vrq = v[r][q];
            v[r][p] = c * vrp - sn * vrq;
            v[r][q] = sn * vrp + c * vrq;
        }
    }
    let mut best = 0;
    for i in 1..4 {
        if mat[i][i] > mat[best][best] {
            best = i;
        }
    }
    let q0 = v[0][best];
    let qx = v[1][best];
    let qy = v[2][best];
    let qz = v[3][best];
    let rot = [
        [
            q0 * q0 + qx * qx - qy * qy - qz * qz,
            2.0 * (qx * qy - q0 * qz),
            2.0 * (qx * qz + q0 * qy),
        ],
        [
            2.0 * (qx * qy + q0 * qz),
            q0 * q0 - qx * qx + qy * qy - qz * qz,
            2.0 * (qy * qz - q0 * qx),
        ],
        [
            2.0 * (qx * qz - q0 * qy),
            2.0 * (qy * qz + q0 * qx),
            q0 * q0 - qx * qx - qy * qy + qz * qz,
        ],
    ];

    let mut out = Vec::with_capacity(n);
    for p in source {
        let dx = p[0] as f64 - ms[0];
        let dy = p[1] as f64 - ms[1];
        let dz = p[2] as f64 - ms[2];
        out.push([
            (rot[0][0] * dx + rot[0][1] * dy + rot[0][2] * dz + mt[0]) as f32,
            (rot[1][0] * dx + rot[1][1] * dy + rot[1][2] * dz + mt[1]) as f32,
            (rot[2][0] * dx + rot[2][1] * dy + rot[2][2] * dz + mt[2]) as f32,
        ]);
    }
    out
}

async fn download_single_tile(
    device: &mut Device,
    tile: &crate::host::pairformer::SingleState<crate::host::pairformer::Tokens256>,
) -> Result<Vec<f32>> {
    use crate::pairformer::residual_stream::single256::Values as S256Values;
    Ok(tile
        .to_host::<m![S256Values]>(&mut device.pdma)
        .await?
        .into_vec())
}

async fn download_conditioned_pair_grid(
    device: &mut Device,
    grid: &TiledDiffusionPair,
    n: usize,
) -> Result<Vec<bf16>> {
    let tiles = tile_count(n);
    let mut out = vec![bf16::from_f32(0.0); n * n * 128];
    for ti in 0..tiles {
        let r0 = ti * TILE;
        let valid_r = n.saturating_sub(r0).min(TILE);
        for tj in 0..tiles {
            let c0 = tj * TILE;
            let valid_c = n.saturating_sub(c0).min(TILE);
            let tile_host = grid.conditioned_pair[ti][tj]
                .to_host::<m![DiffTok256, DiffKey256, Ach]>(&mut device.pdma)
                .await?
                .into_vec();
            for li in 0..valid_r {
                let src = li * TILE * 128;
                let dst = ((r0 + li) * n + c0) * 128;
                out[dst..dst + valid_c * 128]
                    .copy_from_slice(&tile_host[src..src + valid_c * 128]);
            }
        }
    }
    Ok(out)
}

async fn download_bcast_256(
    device: &mut Device,
    rows: &TokenToAtomRows<Windows128, DiffTokens256>,
) -> Result<Vec<f32>> {
    use crate::kernel::ops_atom::w128::n256::Tok as OpTok256;
    Ok(rows
        .to_host::<m![OpTok256, AtomCh]>(&mut device.pdma)
        .await?
        .into_vec())
}

async fn download_atom_update<D: Denoiser<DiffTokens256>>(
    device: &mut Device,
    upd: &AtomUpdate<Windows128, D>,
) -> Result<Vec<f32>> {
    use crate::kernel::ops_atom::Update as UpdLanes;
    let values = upd.to_host::<m![Windows128, AtomQuery, UpdLanes]>(&mut device.pdma).await?.into_vec();
    Ok(values.into_iter().map(Into::into).collect())
}
