//! The final readback: the device's outputs of a pass to the host, as upstream's prediction dictionary in a
//! safetensors file and its JSON description, which the upstream writer turns into the output files.
use super::{Bucket, metadata, telemetry};
use crate::{
    api::{FeatureBundle, PredictionBatch},
    model::{
        affinity::stage256::{self, AffinityState256},
        confidence::{Confidences, Diagnostics, PairAxis, TokenAxis},
        diffusion::stage::Samples,
        input_embedding,
        runtime::ParameterCache,
    },
};
use fb_k_confidence::samples as select;
use eyre::{Result, ensure};
use furiosa_opt_std::prelude::*;
use select::{AtomChannels as AtomPacket, Atoms as OriginalAtoms, Candidates};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, sync::Arc};

pub(super) struct PredictionBuilder {
    arrays: Vec<(String, Vec<usize>, Vec<u8>)>,
    items: Vec<Value>,
}
impl PredictionBuilder {
    pub(super) fn new() -> Self {
        Self {
            arrays: Vec::new(),
            items: vec![json!(["exception",{"type":"scalar","value":false}])],
        }
    }
    pub(super) fn tensor(&mut self, path: &str, shape: Vec<usize>, values: Vec<f32>) -> Result<Value> {
        ensure!(
            shape.iter().product::<usize>() == values.len() && values.iter().all(|x| x.is_finite()),
            "invalid final readback tensor {path}"
        );
        ensure!(
            !self.arrays.iter().any(|(n, _, _)| n == path),
            "duplicate output tensor {path}"
        );
        self.arrays.push((
            path.into(),
            shape,
            values.into_iter().flat_map(f32::to_le_bytes).collect(),
        ));
        Ok(json!({"type":"tensor","name":path}))
    }
    pub(super) fn field(&mut self, name: &str, shape: Vec<usize>, values: Vec<f32>) -> Result<()> {
        let node = self.tensor(&format!("prediction/{name}"), shape, values)?;
        self.items.push(json!([name, node]));
        Ok(())
    }
    pub(super) fn node(&mut self, name: &str, node: Value) {
        self.items.push(json!([name, node]));
    }
    pub(super) fn finish(self, f: &FeatureBundle, affinity: Value) -> Result<PredictionBatch> {
        let views = self
            .arrays
            .iter()
            .map(|(n, s, b)| {
                Ok((
                    n.as_str(),
                    safetensors::tensor::TensorView::new(safetensors::Dtype::F32, s.clone(), b)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let bytes = safetensors::tensor::serialize(views, &None)?;
        let metadata = json!({"schema":"furiboltz.prediction.v1","backend":"rngd",
            "device_execution":cfg!(backend="npu"),"exit_evidence":false,
            "prediction":{"type":"dict","items":self.items},"affinity":affinity,
            "arrays_sha256":format!("{:x}",Sha256::digest(&bytes)),
            "features":f.manifest["tensors"].as_object().unwrap().iter()
                .map(|(k,v)|(k.clone(),v["sha256"].clone())).collect::<serde_json::Map<_,_>>()});
        Ok(PredictionBatch {
            backend: "rngd".into(),
            metadata,
            arrays: Arc::new(bytes),
            stage_seconds: Value::Null,
            identities: f.maps.clone(),
            record: f.record.clone(),
        })
    }
}
type Flat<A> = m![A];

/// A confidence score the device writes twice, as one value.
async fn scalar(d: &mut Device, v: &select::Score) -> Result<f32> {
    use select::Copies as T;
    let x = v.to_host::<m![T]>(&mut d.pdma).await?.into_vec();
    ensure!(
        x.len() == 2 && x[0].is_finite() && x[0].to_bits() == x[1].to_bits(),
        "invalid duplicated confidence scalar"
    );
    Ok(x[0])
}

/// The structure pass's prediction; bucket `B` checks the predicted frames' tie counts in `diagnostics` first.
pub async fn structure<B: Bucket>(
    d: &mut Device,
    cache: &ParameterCache,
    f: &FeatureBundle,
    samples: &Samples,
    confidence: &Confidences<B>,
    diagnostics: &Diagnostics,
    measurements: &mut telemetry::Measurements,
) -> Result<PredictionBatch> {
    ensure!(samples.sample_ids() == confidence.sample_ids(), "readback candidate order mismatch");
    let n = f.lengths.tokens;
    let atoms = f.lengths.physical_atoms;
    let count = samples.sample_ids().len();
    if B::CHECKS_FRAMES {
        diagnostics.validate_on(d, cache.checkpoint_sha256(), measurements, "structure").await?;
    }
    let full = samples.coordinates.to_host::<m![Candidates, OriginalAtoms, AtomPacket]>(&mut d.pdma).await?.into_vec();
    let mut coords = Vec::with_capacity(count * atoms * 3);
    for s in 0..count {
        for a in 0..atoms {
            coords.extend_from_slice(&full[(s * 16384 + a) * 8..(s * 16384 + a) * 8 + 3]);
        }
    }
    let mut out = PredictionBuilder::new();
    out.field("coords", vec![count, atoms, 3], coords)?;
    out.field("masks", vec![1, atoms], input_embedding::floats(f, "atom_pad_mask")?)?;
    use select::Slots as I;
    let rank = confidence.ranking.to_host::<m![I]>(&mut d.pdma).await?.into_vec();
    out.field("confidence_score", vec![count], rank[..count].to_vec())?;
    let mut globals: BTreeMap<&str, Vec<f32>> = BTreeMap::new();
    let mut pairs: BTreeMap<i64, BTreeMap<i64, Vec<f32>>> = BTreeMap::new();
    let (mut pae, mut pde, mut plddt) = (Vec::new(), Vec::new(), Vec::new());
    let stride = B::TOKENS;
    for state in &confidence.outputs {
        let pa = state.metrics.pae.to_host::<Flat<PairAxis<B>>>(&mut d.pdma).await?.into_vec();
        let pd = state.metrics.pde.to_host::<Flat<PairAxis<B>>>(&mut d.pdma).await?.into_vec();
        let pl = state.metrics.plddt.to_host::<Flat<TokenAxis<B>>>(&mut d.pdma).await?.into_vec();
        for i in 0..n {
            pae.extend_from_slice(&pa[i * stride..i * stride + n]);
            pde.extend_from_slice(&pd[i * stride..i * stride + n]);
        }
        plddt.extend_from_slice(&pl[..n]);
        let g = &state.globals;
        for (name, tensor) in [
            ("ptm", &g.tm.ptm),
            ("iptm", &g.tm.iptm),
            ("ligand_iptm", &g.tm.ligand_iptm),
            ("protein_iptm", &g.tm.protein_iptm),
            ("complex_plddt", &g.complex_plddt),
            ("complex_iplddt", &g.complex_iplddt),
            ("complex_pde", &g.complex_pde),
            ("complex_ipde", &g.complex_ipde),
        ] {
            globals.entry(name).or_default().push(scalar(d, tensor).await?);
        }
        for (&c, rows) in &g.tm.pair_chains_iptm {
            for (&r, tensor) in rows {
                pairs.entry(c).or_default().entry(r).or_default().push(scalar(d, tensor).await?);
            }
        }
    }
    out.field("plddt", vec![count, n], plddt)?;
    out.field("pae", vec![count, n, n], pae)?;
    out.field("pde", vec![count, n, n], pde)?;
    for (key, values) in globals {
        out.field(key, vec![count], values)?;
    }
    let mut columns = Vec::new();
    for (c, rows) in pairs {
        let mut nested = Vec::new();
        for (r, values) in rows {
            nested.push(json!([r, out.tensor(&format!("prediction/pair_chains_iptm/{c}/{r}"), vec![count], values)?]));
        }
        columns.push(json!([c, {"type": "dict", "items": nested}]));
    }
    out.node("pair_chains_iptm", json!({"type": "dict", "items": columns}));
    let mut batch = out.finish(f, Value::Null)?;
    metadata::structure(&mut batch.metadata, samples.sample_ids());
    let globals_bytes = confidence
        .outputs
        .iter()
        .map(|s| (8 + s.globals.tm.pair_chains_iptm.values().map(|r| r.len()).sum::<usize>()) * 8)
        .sum::<usize>();
    measurements.transfer(
        telemetry::Transfer::D2H,
        (select::SampleCoordinates::size() + 128 * 4 + count * (2 * stride * stride + stride) * 4 + globals_bytes)
            as u64,
        telemetry::Scope::pass("structure"),
        "final structure and confidence readback",
    )?;
    Ok(batch)
}

pub async fn affinity<B: Bucket>(
    d: &mut Device,
    cache: &ParameterCache,
    f: &FeatureBundle,
    state: &AffinityState256,
    diagnostics: &Diagnostics,
    measurements: &mut telemetry::Measurements,
) -> Result<PredictionBatch> {
    if B::CHECKS_FRAMES {
        diagnostics.validate_on(d, cache.checkpoint_sha256(), measurements, "affinity").await?;
    }
    let readback = stage256::readback_on(d, state).await?;
    let mut builder = PredictionBuilder::new();
    let mut items = Vec::new();
    for (name, tensor) in readback.fields {
        let node = builder.tensor(&format!("affinity/{name}"), tensor.shape, tensor.values)?;
        items.push(json!([name, node]));
    }
    let mut out = builder.finish(f, json!({"type": "dict", "items": items}))?;
    out.metadata["selected_sample_id"] = readback.selected_sample_id.into();
    out.metadata["affinity_mw_corrected"] = readback.mw_corrected.into();
    out.metadata["affinity_raw_logits"] = json!(readback.raw_logits);
    measurements.transfer(
        telemetry::Transfer::D2H,
        (6 * 512 * 4 + 2 * 512 * 4 + 32) as u64,
        telemetry::Scope::pass("affinity"),
        "final affinity readback",
    )?;
    Ok(out)
}

pub fn merge_affinity(result: &mut PredictionBatch, appendix: PredictionBatch) -> Result<()> {
    ensure!(!appendix.metadata["affinity"].is_null(), "affinity readback omitted both-head/final result tree");
    let left = result.tensors()?;
    let right = appendix.tensors()?;
    let mut tensors = left.tensors();
    for (name, view) in right.tensors() {
        ensure!(left.tensor(&name).is_err(), "affinity tensor name collision: {name}");
        tensors.push((name, view));
    }
    let bytes = safetensors::tensor::serialize(tensors, &None)?;
    result.arrays = Arc::new(bytes);
    metadata::affinity(&mut result.metadata, &appendix.metadata);
    result.metadata["arrays_sha256"] = format!("{:x}", Sha256::digest(result.arrays.as_slice())).into();
    Ok(())
}
