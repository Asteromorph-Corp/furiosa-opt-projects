//! The fields of `raw/prediction.json` that describe the run rather than the prediction.
use crate::api::{PredictOptions, PrecisionSelection, PredictionBatch};
use crate::model::runtime::Model;
use serde_json::{Value, json};
use std::path::Path;

pub fn structure(metadata: &mut Value, sample_ids: &[u64]) {
    metadata["sample_ids"] = json!(sample_ids);
    metadata["device_components"] = json!({"input_embedding": true, "trunk": true, "pair_conditioning": true,
        "confidence": true, "sampler": true});
}

pub fn affinity(metadata: &mut Value, appendix: &Value) {
    metadata["affinity"] = appendix["affinity"].clone();
    metadata["affinity_readback"] = json!({
        "selected_sample_id": appendix["selected_sample_id"],
        "mw_corrected": appendix["affinity_mw_corrected"],
        "raw_logits": appendix["affinity_raw_logits"],
        "features": appendix["features"]});
}

/// The run's fields of a prediction: the backend, the profile, the draw tapes consumed, the precision and the parameter
/// caches; the resident featurization worker's writer socket tells the output writer where to connect.
pub fn run(
    result: &mut PredictionBatch,
    options: &PredictOptions,
    precision: PrecisionSelection,
    structure: &Model,
    affinity: Option<&Model>,
    socket: Option<&Path>,
) {
    let device = cfg!(backend = "npu");
    result.backend = "rngd".into();
    let metadata = &mut result.metadata;
    metadata["backend"] = "rngd".into();
    metadata["device_execution"] = device.into();
    metadata["exit_evidence"] = false.into();
    metadata["profile"] = options.profile.as_str().into();
    if let Some(tape) = &options.draw_tape {
        metadata["draw_tape"] = tape.receipt();
        metadata["draw_tape"]["consumed"] = true.into();
    }
    if let Some(tape) = &options.affinity_draw_tape {
        metadata["affinity_draw_tape"] = tape.receipt();
        metadata["affinity_draw_tape"]["consumed"] = true.into();
    }
    metadata["precision"] = json!({"requested": options.precision.as_str(), "selected": precision.mode.as_str(),
        "variant": precision.variant, "scope": "structure_module.score_model.forward"});
    metadata["checkpoints"] = json!({"structure": checkpoint(structure), "affinity": affinity.map(checkpoint)});
    if let Some(socket) = socket {
        metadata["_resident_writer_socket"] = json!(socket);
    }
    if affinity.is_some() {
        metadata["device_components"]["affinity"] = device.into();
    }
}

fn checkpoint(model: &Model) -> Value {
    let cache = model.parameters();
    let stats = cache.stats();
    json!({"checkpoint_sha256": cache.checkpoint_sha256(), "entries": cache.len(), "load_uploads": stats.uploads,
        "packed_bytes": stats.packed_bytes, "unchanged_during_forward": true})
}
