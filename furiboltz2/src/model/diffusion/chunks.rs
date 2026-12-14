//! The atom path of a target with more than 4096 atoms (at most 16384): the encoder and decoder run on chunks of 4096
//! atoms (`model::atom::stream_plan`) whose interiors are kept; the decoder reads each atom's skip row from the chunk
//! whose interior holds it.
use super::atoms::{AtomPath, LayerRows};
use super::conditioning::WindowConditioning;
use super::precision::{
    AtomDenoiser, ChunkTokenRows, ChunkUpdateRows, ChunkUpdateTable, ChunkUpdates, Denoiser, GatheredUpdate,
};
use super::scratch::{Relabel, SameBytes};
use super::shape::{
    upload, zeros, AtomRows, AtomTokens, AtomUpdate, Chip, ConditionedPair, EncoderRows, Single, TokenAtoms,
    TokenToAtomRows, Track, WindowTokens, Windows128,
};
use super::weights::AtomWeights;
use crate::kernel::ops_atom::{ChunkedAtoms, Chunks as AtomChunks};
use crate::model::atom::{self, AtomFeatures, TokenFeatures};
use eyre::{Result, bail, ensure};
use fb_prim::nn::precision::Precision;
use fb_k_diffusion::sampler::chunks::{
    self as glue, ChunkRows, Channels as ChunkChannels, Chunks as ChunkSlots, Query as ChunkQuery,
    Window as ChunkWindow,
};
use fb_k_diffusion::sampler::{EncoderCoordinates, PositionUpdate, atoms16384::Atoms};
use fb_prim::shape::tokens512::Tokens;
use furiosa_opt_std::prelude::*;

type Query = fb_k_diffusion::kernel::ops_diffusion_attention::window::Query;

pub struct Chunked;

/// One chunk's state at precision `D`: its window conditioning and where its rows sit among the target's atoms.
pub struct Chunk<D: AtomDenoiser> {
    index: HbmScalar<usize>,
    windows: WindowConditioning<Windows128, D>,
    coordinate_rows: HbmTensor<i32, Chip, m![ChunkWindow, ChunkQuery]>,
    skip_rows: HbmTensor<i32, Chip, m![ChunkWindow, ChunkQuery]>,
}

pub struct ChunkedConditioning<D: AtomDenoiser> {
    chunks: Vec<Chunk<D>>,
    pool_index: TokenAtoms<i32, Windows128, Tokens>,
    pool_weights: TokenAtoms<f32, Windows128, Tokens>,
    update_rows: HbmTensor<i32, Chip, m![ChunkedAtoms]>,
}

type EncoderTable = SameBytes<
    HbmTensor<f32, Chip, m![ChunkSlots, ChunkWindow, ChunkQuery, ChunkChannels]>,
    HbmTensor<f32, Chip, m![ChunkRows, ChunkChannels]>,
>;

pub struct ChunkedSample {
    table: EncoderTable,
    tokens: SameBytes<AtomTokens<Windows128, Tokens>, Track<Tokens>>,
}

pub struct ChunkedShared<D: AtomDenoiser> {
    input: EncoderCoordinates<Atoms>,
    layers: LayerRows<Windows128, D>,
    skip: SameBytes<AtomRows<Windows128>, HbmTensor<f32, Chip, m![ChunkWindow, ChunkQuery, ChunkChannels]>>,
    token_rows: ChunkTokenRows<AtomChunks, D>,
    broadcast_rows: TokenToAtomRows<Windows128, Tokens>,
    decoder_input: AtomRows<Windows128>,
    update: SameBytes<AtomUpdate<Windows128, D>, ChunkUpdateRows<D>>,
    chunk_updates: SameBytes<ChunkUpdates<D>, ChunkUpdateTable<D>>,
    gathered: SameBytes<GatheredUpdate<D>, PositionUpdate<Atoms, D>>,
}

impl AtomPath<Tokens> for Chunked {
    type Atoms = Atoms;
    type Conditioning<D: Denoiser<Tokens>> = ChunkedConditioning<D>;
    type Sample = ChunkedSample;
    type Shared<D: Denoiser<Tokens>> = ChunkedShared<D>;

    fn fits(a_up: usize) -> bool {
        a_up <= <Atoms as AxisName>::SIZE
    }

    async fn condition<D: Denoiser<Tokens>>(
        device: &mut Device, w: &AtomWeights, own: &D::Weights, atoms: &AtomFeatures, tokens: &TokenFeatures,
        mut z: ConditionedPair<Tokens>, mut s_trunk: Single<Tokens>,
    ) -> Result<(ChunkedConditioning<D>, ConditionedPair<Tokens>, Single<Tokens>)> {
        let (transformers, conditioning_weights) = (D::atom_transformers(w, own), D::conditioning_weights(w, own));
        let (windows, a_up) = (<Windows128 as AxisName>::SIZE, atoms.a_up);
        let plan = atom::stream_plan(a_up / 32, windows);
        ensure!(
            plan.len() <= <AtomChunks as AxisName>::SIZE,
            "stream plan of {} chunks exceeds {}",
            plan.len(),
            <AtomChunks as AxisName>::SIZE
        );
        let skip_all = atom::stream_rows(&plan, a_up, windows, 128 * 4);
        let mut chunks = Vec::with_capacity(plan.len());
        for (ci, chunk) in plan.iter().enumerate() {
            let (chunk_atoms, chunk_tokens) = (atoms.chunk(chunk.start, windows), tokens.chunk(chunk.start, windows));
            let conditioned = WindowConditioning::new::<Tokens>(
                device, conditioning_weights, transformers, &chunk_atoms, &chunk_tokens, z, s_trunk,
            )
            .await;
            let (conditioning, back_z, back_s) = match conditioned {
                Ok(c) => c,
                Err(e) => bail!("chunk {ci}: {e}"),
            };
            (z, s_trunk) = (back_z, back_s);
            let rows = windows * <Query as AxisName>::SIZE;
            let coordinate_rows: Vec<i32> = (0..rows)
                .map(|a| {
                    let g = chunk.start * 32 + a;
                    (if g < <Atoms as AxisName>::SIZE { g * 128 } else { 0 }) as i32
                })
                .collect();
            let skip_rows: Vec<i32> = (0..rows)
                .map(|a| {
                    let g = chunk.start * 32 + a;
                    if g < a_up { skip_all[g] } else { 0 }
                })
                .collect();
            chunks.push(Chunk {
                index: HbmScalar::from_host(ci, &mut device.pdma).await?,
                windows: conditioning,
                coordinate_rows: upload(device, coordinate_rows).await?,
                skip_rows: upload(device, skip_rows).await?,
            });
        }
        let (index, weights) = atom::pool_tables_streamed(
            tokens,
            <<Windows128 as WindowTokens<Tokens>>::Tok as AxisName>::SIZE,
            &plan,
            windows,
            768 * size_of::<<D as Precision>::Stored>(),
            D::autocast_operand,
        );
        let update_row_bytes = 8 * size_of::<<D as Precision>::Stored>();
        let mut update_rows = atom::stream_rows(&plan, a_up, windows, update_row_bytes);
        update_rows.resize(<Atoms as AxisName>::SIZE, 0);
        let conditioning = ChunkedConditioning {
            chunks,
            pool_index: upload(device, index).await?,
            pool_weights: upload(device, weights).await?,
            update_rows: upload(device, update_rows).await?,
        };
        Ok((conditioning, z, s_trunk))
    }

    async fn sample_buffers(device: &mut Device) -> Result<ChunkedSample> {
        Ok(ChunkedSample {
            table: unsafe { SameBytes::zeros(device).await? },
            tokens: unsafe { SameBytes::zeros(device).await? },
        })
    }

    async fn shared_buffers<D: Denoiser<Tokens>>(device: &mut Device) -> Result<ChunkedShared<D>> {
        Ok(ChunkedShared {
            input: zeros(device).await?,
            layers: LayerRows::new(device).await?,
            skip: unsafe { SameBytes::zeros(device).await? },
            token_rows: zeros(device).await?,
            broadcast_rows: zeros(device).await?,
            decoder_input: zeros(device).await?,
            update: unsafe { SameBytes::zeros(device).await? },
            chunk_updates: unsafe { SameBytes::zeros(device).await? },
            gathered: unsafe { SameBytes::zeros(device).await? },
        })
    }

    fn encoder_input<D: Denoiser<Tokens>>(shared: &mut ChunkedShared<D>) -> &mut EncoderCoordinates<Atoms> {
        &mut shared.input
    }

    /// Per chunk: gather its encoder input, run the encoder, store the skip rows chunk-major; then the token means.
    async fn encode<D: Denoiser<Tokens>>(
        device: &mut Device, w: &AtomWeights, own: &D::Weights, c: &ChunkedConditioning<D>,
        layers: &[HbmScalar<usize>], sample: &mut ChunkedSample, shared: &mut ChunkedShared<D>,
    ) -> Result<()> {
        let (encoder, _) = D::atom_transformers(w, own);
        let (r_to_q, atom_to_token) = (D::coordinate_weights(w, own), D::atom_to_token_weights(w, own));
        for chunk in &c.chunks {
            let rows = launch(glue::gather_coordinates, (&mut *device, &shared.input, &chunk.coordinate_rows)).await?;
            let rows: EncoderRows<Windows128> = unsafe { rows.relabel() };
            shared.layers.encode(device, encoder, r_to_q, &chunk.windows, layers, &rows, shared.skip.first()).await?;
            let skip = &*shared.skip.first();
            D::atom_to_token_chunk(device, skip, atom_to_token, &chunk.index, &mut shared.token_rows).await?;
            launch(glue::store_rows, (&mut *device, &*shared.skip.second(), &chunk.index, sample.table.first()))
                .await?;
        }
        let a = sample.tokens.first();
        D::chunks_to_tokens(device, &shared.token_rows, &c.pool_index, &c.pool_weights, a).await
    }

    fn tokens(sample: &mut ChunkedSample) -> &Track<Tokens> {
        sample.tokens.second()
    }

    /// `a_to_q_trans` of the tokens once, then per chunk the decoder into the chunk-major update; then each atom's
    /// update from the chunk whose interior holds it.
    async fn decode<D: Denoiser<Tokens>>(
        device: &mut Device, w: &AtomWeights, own: &D::Weights, c: &ChunkedConditioning<D>,
        layers: &[HbmScalar<usize>], a: Track<Tokens>, sample: &mut ChunkedSample, shared: &mut ChunkedShared<D>,
    ) -> Result<()> {
        let a = <Windows128 as WindowTokens<Tokens>>::transformer_tokens(a);
        D::token_to_atom_rows::<Windows128, Tokens>(device, &a, D::a_to_q_weights(w, own), &mut shared.broadcast_rows)
            .await?;
        let (_, decoder) = D::atom_transformers(w, own);
        let (head, head_norm) = (D::position_head(w, own), &w.position_head.norm);
        for chunk in &c.chunks {
            let skip =
                launch(glue::gather_skip_rows, (&mut *device, &*sample.table.second(), &chunk.skip_rows)).await?;
            let skip: AtomRows<Windows128> = unsafe { skip.relabel() };
            <Windows128 as WindowTokens<Tokens>>::tokens_to_atoms(
                device,
                &shared.broadcast_rows,
                &chunk.windows,
                &skip,
                &mut shared.decoder_input,
            )
            .await?;
            let update = shared.update.first();
            let decoder_input = &shared.decoder_input;
            let windows = &chunk.windows;
            shared.layers.decode(device, decoder, head_norm, head, windows, layers, decoder_input, update).await?;
            D::store_update(device, &*shared.update.second(), &chunk.index, shared.chunk_updates.first()).await?;
        }
        let updates = &*shared.chunk_updates.second();
        D::gather_update(device, updates, &c.update_rows, shared.gathered.first()).await
    }

    fn update<D: Denoiser<Tokens>>(shared: &mut ChunkedShared<D>) -> &PositionUpdate<Atoms, D> {
        shared.gathered.second()
    }
}
