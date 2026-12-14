//! The affinity module at 256 tokens on the affinity checkpoint's pass: the candidate with the best ipTM, then both
//! heads and their ensemble (`boltz/model/models/boltz2.py`, `Boltz2.forward` with `affinity_prediction`).
use crate::host::fixtures::Tensor;
use crate::host::pairformer::{PairStack, Tokens256};
use crate::host::values::{Lent, lend};
use fb_k_confidence::samples as select;
use crate::model::{
    affinity::{
        module256::{Affinity256, Inputs256, Output256, PreparedFeatures256},
        preparation256::{FeatureSpec, PairState, Single},
    },
    confidence::{ConfidenceBucket, Confidences},
    diffusion::stage::Samples,
    features::FeatureBundle,
    input_embedding::EmbeddedState,
    pipeline::{self as pipe, PassKind, PassOptions},
    trunk::pipeline::TrunkStorage,
};
use eyre::{Result, ensure};
use furiosa_opt_std::prelude::*;
use std::{cell::RefCell, collections::BTreeMap};
use fb_prim::nn::Chip;

/// The affinity=True single features and the trunk's pair track, lent under the affinity kernels' axis names;
/// dropping it returns both to their owners.
pub struct InputLease256<'a> {
    single: Lent<'a, Single>,
    pair: Lent<'a, PairState>,
}
impl<'a> InputLease256<'a> {
    pub fn checkout<SM: M, ZM: M>(
        s: &'a RefCell<Option<HbmTensor<f32, Chip, SM>>>,
        z: &'a RefCell<Option<HbmTensor<f32, Chip, ZM>>>,
    ) -> Result<Self> {
        Ok(Self {
            single: lend(s, "affinity=True embedding")?,
            pair: lend(z, "affinity trunk pair")?,
        })
    }
}

pub struct AffinityState256 {
    pub output: Output256,
    pub selected_sample: select::SampleIndex,
    pub sample_ids: Vec<u64>,
    pub mw_corrected: bool,
}
fn values_f32(f: &FeatureBundle, name: &str) -> Result<Vec<f32>> {
    let t = f.tensor(name)?;
    ensure!(t.dtype() == safetensors::Dtype::F32, "{name} must be F32");
    Ok(t.data()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect())
}
fn values_i64(f: &FeatureBundle, name: &str) -> Result<Vec<i64>> {
    let t = f.tensor(name)?;
    ensure!(t.dtype() == safetensors::Dtype::I64, "{name} must be I64");
    Ok(t.data()
        .chunks_exact(8)
        .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
        .collect())
}
fn scalar(v: &serde_json::Value) -> Result<f64> {
    if let Some(x) = v.get("value").and_then(serde_json::Value::as_f64) {
        return Ok(x);
    }
    let items = v["items"]
        .as_array()
        .ok_or_else(|| eyre::eyre!("affinity_mw is not a scalar/list"))?;
    ensure!(items.len() == 1, "one ligand molecular weight required");
    scalar(&items[0])
}
pub fn request_features(f: &FeatureBundle) -> Result<(FeatureSpec, f64)> {
    let n = f.lengths.tokens;
    let a = f.lengths.physical_atoms;
    ensure!(
        n > 0 && n <= 256 && a > 0 && a <= 16384,
        "affinity stage requires N<=256/A<=16384"
    );
    let pad = values_f32(f, "token_pad_mask")?;
    let mol = values_i64(f, "mol_type")?;
    let lig = values_f32(f, "affinity_token_mask")?;
    ensure!(
        pad.len() == n && mol.len() == n && lig.len() == n,
        "affinity selector extents"
    );
    let rep = values_i64(f, "token_to_rep_atom")?;
    ensure!(rep.len() == n * a, "representative map extent");
    let mut indices = vec![None; n];
    for i in 0..n {
        for j in 0..a {
            let x = rep[i * a + j];
            ensure!(x == 0 || x == 1, "representative map must be one-hot");
            if x == 1 {
                ensure!(indices[i].is_none(), "multiple representative atoms");
                indices[i] = Some(j);
            }
        }
    }
    let weight = scalar(&f.batch["batch"]["items"]["affinity_mw"])?;
    Ok((
        FeatureSpec {
            representative_atoms: indices,
            receptor: (0..n).map(|i| pad[i] != 0. && mol[i] == 0).collect(),
            ligand: (0..n).map(|i| pad[i] != 0. && lig[i] != 0.).collect(),
            atoms: a,
        },
        weight,
    ))
}
/// The affinity module of the affinity checkpoint, built at the first input.
#[derive(Default)]
pub struct AffinityStage256 {
    stack: Option<PairStack<Tokens256>>,
}

impl AffinityStage256 {
    #[allow(clippy::too_many_arguments)]
    pub async fn forward<B: ConfidenceBucket>(
        &mut self,
        d: &mut Device,
        cache: &crate::model::runtime::ParameterCache,
        features: &FeatureBundle,
        pass: &PassOptions,
        embedded: &EmbeddedState,
        trunk: &TrunkStorage,
        samples: &Samples,
        confidence: &Confidences<B>,
    ) -> Result<AffinityState256> {
        ensure!(
            pass.kind == PassKind::Affinity && pass.recycling_steps == 5 && pass.max_parallel_samples == Some(1),
            "affinity requires its separate checkpoint pass/five recycles/sequential samples"
        );
        let ids = samples.sample_ids().to_vec();
        ensure!(
            !ids.is_empty() && ids.len() <= 16 && ids.len() == pass.samples,
            "affinity candidate extent mismatch"
        );
        ensure!(
            ids.iter().copied().collect::<std::collections::BTreeSet<_>>().len() == ids.len(),
            "duplicate sample identities"
        );
        let correction = pass.affinity_mw_correction;
        let (spec, mw) = request_features(features)?;
        Affinity256::from_cache(cache)?;
        ensure!(ids == confidence.sample_ids(), "fresh confidence/sampling candidate order mismatch");
        let borrowed = match (embedded, trunk) {
            (EmbeddedState::N256(e), TrunkStorage::N256(t)) => {
                ensure!(e.n == t.n, "fresh affinity embedding/trunk logical extent mismatch");
                InputLease256::checkout(&e.affinity_s_inputs, &t.z)?
            }
            _ => {
                return Err(pipe::NotYetOnDevice::new(
                    pipe::StageId::Affinity,
                    "the affinity module requires the 256-token embedding and trunk pair",
                )
                .into());
            }
        };
        let before = cache.stats();
        let model = Affinity256::from_cache(cache)?;
        let prepared = PreparedFeatures256::prepare_request_on(d, &spec, mw, correction).await?;
        use select::{Atoms as A, Candidates as Sample};
        let ramp = HostTensor::<f32, m![Sample]>::from_vec((0..16).map(|i| i as f32)).to_hbm(&mut d.pdma).await?;
        let atoms = HostTensor::<f32, m![A]>::from_vec((0..16384).map(|i| i as f32)).to_hbm(&mut d.pdma).await?;
        let selected_sample = launch(select::best_sample, (&mut *d, &confidence.iptm, &ramp)).await?;
        let coordinates =
            launch(select::sample_coordinates, (&mut *d, &samples.coordinates, &selected_sample, &atoms)).await?;
        if self.stack.is_none() {
            self.stack = Some(model.pair_stack(d).await?);
        }
        let stack = self.stack.as_mut().expect("the pair stack was just built");
        let output = model
            .forward_on(
                d,
                &Inputs256 {
                    single: &borrowed.single,
                    pair: &borrowed.pair,
                    coordinates: &coordinates,
                    checkpoint_sha256: cache.checkpoint_sha256(),
                },
                &prepared,
                stack,
            )
            .await?;
        ensure!(cache.stats() == before, "affinity forward mutated parameter cache");
        drop(borrowed);
        Ok(AffinityState256 { output, selected_sample, sample_ids: ids, mw_corrected: correction })
    }
}
/// Final output boundary only. No value re-enters a neural device operation.
pub struct AffinityReadback {
    pub fields: BTreeMap<String, Tensor>,
    pub raw_logits: [f32; 2],
    pub selected_sample_id: u64,
    pub mw_corrected: bool,
}
pub async fn readback_on(d: &mut Device, state: &AffinityState256) -> Result<AffinityReadback> {
    use fb_k_affinity::head::dense::O;
    let mut fields = BTreeMap::new();
    for (name, tensor) in [
        ("affinity_pred_value1", &state.output.head1.value),
        ("affinity_pred_value2", &state.output.head2.value),
        (
            "affinity_probability_binary1",
            &state.output.ensemble.probability1,
        ),
        (
            "affinity_probability_binary2",
            &state.output.ensemble.probability2,
        ),
        ("affinity_pred_value", &state.output.ensemble.value),
        (
            "affinity_probability_binary",
            &state.output.ensemble.probability,
        ),
    ] {
        let value = tensor.to_host::<m![O]>(&mut d.pdma).await?.into_vec()[0];
        fields.insert(
            name.to_owned(),
            Tensor {
                shape: vec![1, 1],
                values: vec![value],
            },
        );
    }
    let one = state
        .output
        .head1
        .binary_logits
        .to_host::<m![O]>(&mut d.pdma)
        .await?
        .into_vec()[0];
    let two = state
        .output
        .head2
        .binary_logits
        .to_host::<m![O]>(&mut d.pdma)
        .await?
        .into_vec()[0];
    let i = state
        .selected_sample
        .to_host::<m![1 #8]>(&mut d.pdma)
        .await?
        .into_vec()[0];
    ensure!(
        i >= 0. && i.fract() == 0. && (i as usize) < state.sample_ids.len(),
        "invalid selected sample index"
    );
    Ok(AffinityReadback {
        fields,
        raw_logits: [one, two],
        selected_sample_id: state.sample_ids[i as usize],
        mw_corrected: state.mw_corrected,
    })
}
