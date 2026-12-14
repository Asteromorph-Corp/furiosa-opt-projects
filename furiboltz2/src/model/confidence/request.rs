//! One input's device features for the confidence module, uploaded once before its samples run, and the buffers the
//! samples fill.
use super::bucket::{ConfidenceBucket, TokenAxis};
use super::conditioning::ConditioningInputs;
use super::feature_contract::ConditioningFeatures;
use super::frames::PredictedFrames;
use super::heads::Chains;
use super::ligand_frames::FrameFeatures;
use super::scores::ScoreFeatures;
use crate::api::FeatureBundle;
use crate::host::pairformer::Masks;
use crate::host::values::upload;
use crate::model::input_embedding as e;
use crate::model::trunk::relative_features;
use eyre::{Result, ensure};
use fb_k_confidence::geometry::{AtomOffsets, Present};
use fb_k_confidence::samples::{self, AtomRamp, SampleIndex, Score, Slots};
use furiosa_opt_std::prelude::*;

const SLOTS: usize = Slots::SIZE;

pub struct Request<B: ConfidenceBucket> {
    pub scores: ScoreFeatures<B>,
    pub frames: B::Frames,
    pub conditioning: ConditioningInputs<B>,
    pub masks: Masks<B>,
    pub representatives: (AtomOffsets<TokenAxis<B>>, Present<TokenAxis<B>>),
    pub chains: Chains<B>,
    pub atom_ramp: AtomRamp,
    pub packed: PackedScores,
    pub samples: Vec<(SampleIndex, samples::Scores)>,
    pub sample_mask: samples::Scores,
}

pub struct PackedScores {
    pub plddt: samples::Scores,
    pub ptm: samples::Scores,
    pub iptm: samples::Scores,
}

impl PackedScores {
    pub async fn insert(
        self,
        device: &mut Device,
        slot: &samples::Scores,
        plddt: &Score,
        ptm: &Score,
        iptm: &Score,
    ) -> Result<Self> {
        Ok(Self {
            plddt: launch(samples::insert_score, (&mut *device, &self.plddt, plddt, slot)).await?,
            ptm: launch(samples::insert_score, (&mut *device, &self.ptm, ptm, slot)).await?,
            iptm: launch(samples::insert_score, (&mut *device, &self.iptm, iptm, slot)).await?,
        })
    }
}

pub fn integers(features: &FeatureBundle, name: &str) -> Result<Vec<i64>> {
    let tensor = features.tensor(name)?;
    ensure!(
        tensor.dtype() == safetensors::Dtype::I64,
        "{name}: require native I64"
    );
    Ok(tensor
        .data()
        .chunks_exact(8)
        .map(|x| i64::from_le_bytes(x.try_into().expect("an I64 is 8 bytes")))
        .collect())
}

impl<B: ConfidenceBucket> Request<B> {
    pub async fn upload(
        device: &mut Device,
        features: &FeatureBundle,
        n: usize,
        atoms: usize,
        count: usize,
    ) -> Result<Self> {
        let pad = e::floats(features, "token_pad_mask")?;
        let asym = integers(features, "asym_id")?;
        let mol_type = integers(features, "mol_type")?;
        let scores = ScoreFeatures::upload(device, &pad, &asym, &mol_type).await?;
        let frame_features = FrameFeatures::from_features(
            &asym,
            &mol_type,
            &pad,
            &e::floats(features, "atom_pad_mask")?,
            &e::floats(features, "atom_to_token")?,
            &integers(features, "frames_idx")?,
        )?;
        let frames = B::Frames::prepare(device, &frame_features).await?;
        let conditioning_features = ConditioningFeatures::from_features(
            n,
            &e::floats(features, "token_bonds")?,
            &integers(features, "type_bonds")?,
            &e::floats(features, "contact_conditioning")?,
            &e::floats(features, "contact_threshold")?,
        )?;
        let relative = relative_features::<B>(features)?;
        let conditioning = ConditioningInputs::upload(device, &conditioning_features, relative).await?;
        let pairs: Vec<f32> = pad.iter().flat_map(|a| pad.iter().map(move |b| a * b)).collect();
        let masks = Masks::upload(device, &pad, &pairs, n).await?;
        let representatives = representatives::<B>(device, &integers(features, "token_to_rep_atom")?, n, atoms).await?;
        let chains = chains::<B>(device, &asym).await?;
        let atom_ramp = upload(device, (0..samples::Atoms::SIZE).map(|i| i as f32).collect()).await?;
        let packed = PackedScores {
            plddt: upload(device, vec![0.; SLOTS]).await?,
            ptm: upload(device, vec![0.; SLOTS]).await?,
            iptm: upload(device, vec![0.; SLOTS]).await?,
        };
        let mut sample_slots = Vec::with_capacity(count);
        for sample in 0..count {
            let mut slot = vec![0.; SLOTS];
            slot[sample] = 1.;
            let index = upload(device, vec![sample as f32; 8]).await?;
            sample_slots.push((index, upload(device, slot).await?));
        }
        let mut sample_mask = vec![0.; SLOTS];
        sample_mask[..count].fill(1.);
        Ok(Self {
            scores,
            frames,
            conditioning,
            masks,
            representatives,
            chains,
            atom_ramp,
            packed,
            samples: sample_slots,
            sample_mask: upload(device, sample_mask).await?,
        })
    }
}

/// Each token's representative atom from the one-hot `selectors` `[n, atoms]`: its byte offset in the atom rows, and
/// `1` where the token has one.
async fn representatives<B: ConfidenceBucket>(
    device: &mut Device,
    selectors: &[i64],
    n: usize,
    atoms: usize,
) -> Result<(AtomOffsets<TokenAxis<B>>, Present<TokenAxis<B>>)> {
    ensure!(selectors.len() == n * atoms, "representative feature extent");
    let mut offsets = vec![0i32; B::TOKENS];
    let mut present = vec![0.; B::TOKENS];
    for token in 0..n {
        let row = &selectors[token * atoms..(token + 1) * atoms];
        let mut selected = None;
        for (atom, &x) in row.iter().enumerate() {
            ensure!(x == 0 || x == 1, "representative selector must be binary");
            if x == 1 {
                ensure!(selected.is_none(), "representative selector must be one-hot");
                selected = Some(atom);
            }
        }
        if let Some(atom) = selected {
            offsets[token] = (atom * 32) as i32;
            present[token] = 1.;
        }
    }
    Ok((upload(device, offsets).await?, upload(device, present).await?))
}

async fn chains<B: ConfidenceBucket>(device: &mut Device, asym: &[i64]) -> Result<Chains<B>> {
    let tokens = B::TOKENS;
    let mut same = vec![0.; tokens * tokens];
    let mut different = same.clone();
    for (i, a) in asym.iter().enumerate() {
        for (j, b) in asym.iter().enumerate() {
            same[i * tokens + j] = f32::from(a == b);
            different[i * tokens + j] = 1. - same[i * tokens + j];
        }
    }
    Ok(Chains {
        same: upload(device, same).await?,
        different: upload(device, different).await?,
    })
}
