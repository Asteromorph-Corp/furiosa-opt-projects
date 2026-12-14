//! The predicted frames the scores read: static at 128 tokens; above, each ligand chain's frames are recomputed from
//! every sample's coordinates (three nearest atoms), with ties checked once by [`Diagnostics`].
use super::bucket::{ConfidenceBucket, FrameOverlay, TokenAxis};
use super::ligand_frames::{FrameFeatures, LigandChain};
use crate::host::values::{HbmValues, upload};
use crate::model::pipeline as p;
use fb_k_confidence::frames::{self as nearest, ChainRows, FrameLanes, TokenFrames};
use fb_k_confidence::samples::Coordinates;
use fb_k_confidence::scores::{FrameAtoms, FrameIndices};
use eyre::{Result, ensure};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;
use std::ops::Deref;
use std::sync::{Arc, Mutex};

struct Check {
    counts: nearest::FrameSlots,
    len: usize,
    chain: i64,
    candidate: u64,
}
#[derive(Default)]
struct Checks {
    checkpoint: Option<String>,
    values: Vec<Check>,
}
#[derive(Clone, Default)]
pub struct Diagnostics(Arc<Mutex<Checks>>);
impl Diagnostics {
    pub fn begin(&self, checkpoint: &str) -> Result<()> {
        let mut state = self
            .0
            .lock()
            .map_err(|_| eyre::eyre!("frame diagnostic owner poisoned"))?;
        *state = Checks {
            checkpoint: Some(checkpoint.into()),
            values: Vec::new(),
        };
        Ok(())
    }
    fn push(&self, counts: nearest::FrameSlots, len: usize, chain: i64, candidate: u64) -> Result<()> {
        let mut state = self
            .0
            .lock()
            .map_err(|_| eyre::eyre!("frame diagnostic owner poisoned"))?;
        ensure!(
            state.checkpoint.is_some(),
            "frame diagnostics lack checkpoint owner"
        );
        state.values.push(Check {
            counts,
            len,
            chain,
            candidate,
        });
        Ok(())
    }
    pub async fn validate_on(
        &self,
        d: &mut Device,
        checkpoint: &str,
        measurements: &mut p::telemetry::Measurements,
        pass: &str,
    ) -> Result<()> {
        let values = {
            let mut state = self
                .0
                .lock()
                .map_err(|_| eyre::eyre!("frame diagnostic owner poisoned"))?;
            ensure!(
                state.checkpoint.as_deref() == Some(checkpoint),
                "frame diagnostics checkpoint/pass mismatch"
            );
            std::mem::take(&mut state.values)
        };
        use nearest::{FrameLanes as F, LigandAtoms as I};
        for check in values {
            let counts = check
                .counts
                .to_host::<m![I, F]>(&mut d.pdma)
                .await?
                .into_vec();
            measurements.transfer(
                p::telemetry::Transfer::D2H,
                nearest::FrameSlots::size() as u64,
                p::telemetry::Scope::pass(pass),
                "final ligand-frame ambiguity validation",
            )?;
            if counts
                .chunks_exact(8)
                .take(check.len)
                .any(|row| row[..3].iter().any(|v| *v != 1.))
            {
                return Err(p::NotYetOnDevice::new(p::StageId::Confidence,format!(
                    "ambiguous predicted ligand-frame tie for chain{} candidate{}; native sort-tie parity is not qualified",
                    check.chain,check.candidate)).into());
            }
        }
        Ok(())
    }
}

struct Ligand {
    len: usize,
    chain: i64,
    indices: fb_k_confidence::geometry::AtomOffsets<fb_k_confidence::geometry::n128::Tokens>,
    present: fb_k_confidence::geometry::Present<fb_k_confidence::geometry::n128::Tokens>,
    labels: nearest::NeighbourValues,
    offsets: nearest::AtomOffsets,
    penalty: nearest::NeighbourValues,
    zero: nearest::FrameSlots,
    zero_counts: nearest::FrameSlots,
    slot0: nearest::Slot,
    slot1: nearest::Slot,
    slot2: nearest::Slot,
}
impl Ligand {
    async fn prepare_on(d: &mut Device, chain: &LigandChain) -> Result<Self> {
        use fb_k_confidence::geometry::n128::Tokens as R;
        use nearest::{FrameLanes as F, LigandAtoms as I, Neighbours as J};
        let len = chain.atom_byte_offsets.len();
        ensure!(
            (3..=128).contains(&len),
            "native dynamic ligand frame capacity"
        );
        let mut indices = vec![0; 128];
        indices[..len].copy_from_slice(&chain.atom_byte_offsets);
        let mut present = vec![0.; 128];
        present[..len].fill(1.);
        Ok(Self {
            len,
            chain: chain.asym_id,
            indices: HostTensor::<i32, m![R]>::from_vec(indices)
                .to_hbm(&mut d.pdma)
                .await?,
            present: HostTensor::<f32, m![R]>::from_vec(present)
                .to_hbm(&mut d.pdma)
                .await?,
            labels: HostTensor::<f32, m![J]>::from_vec((0..128).map(|i| i as f32))
                .to_hbm(&mut d.pdma)
                .await?,
            offsets: HostTensor::<f32, m![I]>::from_vec(vec![
                (chain.original_atom_start * 32)
                    as f32;
                128
            ])
            .to_hbm(&mut d.pdma)
            .await?,
            penalty: HostTensor::<f32, m![J]>::from_vec(
                (0..128).map(|i| if i < len { 0. } else { 1e20 }),
            )
            .to_hbm(&mut d.pdma)
            .await?,
            zero: HostTensor::<f32, m![I, F]>::from_vec(vec![0.; 128 * 8])
                .to_hbm(&mut d.pdma)
                .await?,
            zero_counts: HostTensor::<f32, m![I, F]>::from_vec(vec![0.; 128 * 8])
                .to_hbm(&mut d.pdma)
                .await?,
            slot0: HostTensor::<f32, m![F]>::from_vec(vec![1., 0., 0., 0., 0., 0., 0., 0.])
                .to_hbm(&mut d.pdma)
                .await?,
            slot1: HostTensor::<f32, m![F]>::from_vec(vec![0., 1., 0., 0., 0., 0., 0., 0.])
                .to_hbm(&mut d.pdma)
                .await?,
            slot2: HostTensor::<f32, m![F]>::from_vec(vec![0., 0., 1., 0., 0., 0., 0., 0.])
                .to_hbm(&mut d.pdma)
                .await?,
        })
    }
    async fn forward_on(
        &self,
        d: &mut Device,
        original: &Coordinates,
        diagnostics: &Diagnostics,
        candidate: u64,
    ) -> Result<nearest::FrameSlots> {
        // Frame geometry uses the original FP32 coordinates, not the BF16 representative rounding of the distance
        // embedding.
        let xyz = launch(
            fb_k_confidence::geometry::n128::gather_representatives,
            (&mut *d, original, &self.indices, &self.present),
        )
        .await?;
        let distances = launch(fb_k_confidence::geometry::n128::token_distances, (&mut *d, &xyz)).await?;
        let distances = distances.relabel();
        let (indices, counts) = launch(
            nearest::nearest_three,
            (
                &mut *d,
                &distances,
                &self.labels,
                &self.offsets,
                &self.penalty,
                &self.zero,
                &self.zero_counts,
                &self.slot0,
                &self.slot1,
                &self.slot2,
            ),
        )
        .await?;
        diagnostics.push(counts, self.len, self.chain, candidate)?;
        Ok(indices)
    }
}

#[allow(async_fn_in_trait)]
pub trait PredictedFrames<B: ConfidenceBucket>: Sized {
    async fn prepare(device: &mut Device, features: &FrameFeatures) -> Result<Self>;
    async fn forward(
        &self,
        device: &mut Device,
        coordinates: &Coordinates,
        diagnostics: &Diagnostics,
        candidate: u64,
    ) -> Result<Frames<'_, FrameIndices<TokenAxis<B>>>>;
}

pub enum Frames<'a, T> {
    Fixed(&'a T),
    Predicted(T),
}

impl<T> Deref for Frames<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        match self {
            Self::Fixed(frames) => frames,
            Self::Predicted(frames) => frames,
        }
    }
}

pub struct FixedFrames<B: ConfidenceBucket> {
    offsets: FrameIndices<TokenAxis<B>>,
}

impl<B: ConfidenceBucket> PredictedFrames<B> for FixedFrames<B> {
    async fn prepare(device: &mut Device, features: &FrameFeatures) -> Result<Self> {
        if !features.dynamic_chains.is_empty() {
            return Err(p::NotYetOnDevice::new(
                p::StageId::Confidence,
                "dynamic ligand frames require their qualified device adapter",
            )
            .into());
        }
        let mut offsets = vec![0i32; B::TOKENS * FrameAtoms::SIZE];
        for (token, frame) in features.static_frame_offsets.iter().enumerate() {
            offsets[token * 4..token * 4 + 4].copy_from_slice(frame);
        }
        Ok(Self {
            offsets: upload(device, offsets).await?,
        })
    }

    async fn forward(
        &self,
        _: &mut Device,
        _: &Coordinates,
        _: &Diagnostics,
        _: u64,
    ) -> Result<Frames<'_, FrameIndices<TokenAxis<B>>>> {
        Ok(Frames::Fixed(&self.offsets))
    }

}

struct Chain<B: ConfidenceBucket> {
    ligand: Ligand,
    rows: ChainRows<TokenAxis<B>>,
    mask: TokenFrames<TokenAxis<B>>,
}

pub struct LigandFrames<B: FrameOverlay> {
    base: TokenFrames<TokenAxis<B>>,
    chains: Vec<Chain<B>>,
    bucket: PhantomData<B>,
}

impl<B: FrameOverlay> PredictedFrames<B> for LigandFrames<B> {
    async fn prepare(device: &mut Device, features: &FrameFeatures) -> Result<Self> {
        let tokens = B::TOKENS;
        ensure!(
            features.logical_n <= tokens,
            "predicted frame physical bucket mismatch"
        );
        let mut base = vec![0.; tokens * FrameLanes::SIZE];
        for (token, frame) in features.static_frame_offsets.iter().enumerate() {
            for (lane, offset) in frame.iter().enumerate() {
                base[token * 8 + lane] = *offset as f32;
            }
        }
        let base = upload(device, base).await?;
        let mut chains = Vec::new();
        for chain in &features.dynamic_chains {
            let mut rows = vec![0i32; tokens];
            let mut mask = vec![0.; tokens * 8];
            for (local, &token) in chain.token_indices.iter().enumerate() {
                ensure!(token < tokens, "ligand token outside physical frame bucket");
                rows[token] = (local * 32) as i32;
                mask[token * 8..token * 8 + 8].fill(1.);
            }
            chains.push(Chain {
                ligand: Ligand::prepare_on(device, chain).await?,
                rows: upload(device, rows).await?,
                mask: upload(device, mask).await?,
            });
        }
        Ok(Self {
            base,
            chains,
            bucket: PhantomData,
        })
    }

    async fn forward(
        &self,
        device: &mut Device,
        coordinates: &Coordinates,
        diagnostics: &Diagnostics,
        candidate: u64,
    ) -> Result<Frames<'_, FrameIndices<TokenAxis<B>>>> {
        let mut overlaid = None;
        for chain in &self.chains {
            let frames = chain
                .ligand
                .forward_on(device, coordinates, diagnostics, candidate)
                .await?;
            let below = overlaid.as_ref().unwrap_or(&self.base);
            overlaid = Some(B::overlay_frames(device, below, &frames, &chain.rows, &chain.mask).await?);
        }
        let frames = overlaid.as_ref().unwrap_or(&self.base);
        Ok(Frames::Predicted(B::frame_indices(device, frames).await?))
    }

}
