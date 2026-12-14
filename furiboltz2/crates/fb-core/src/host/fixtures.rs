//! Verified CPU access to the reference case and its upstream-keyed BF16 weights.
use eyre::{Context, Result, bail, ensure};
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
};
use crate::host::digest::sha256_hex;
use crate::host::json::string;

/// An owned dense tensor. Values are converted from the file dtype to f32 without changing shape.
#[derive(Debug)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub values: Vec<f32>,
}

/// Owns case and checkpoint bytes. Metadata and both file hashes are verified once at open.
pub struct Fixture {
    pub metadata: Value,
    case: Vec<u8>,
    weights: Vec<u8>,
}

pub fn decode(bytes: &[u8], name: &str) -> Result<Tensor> {
    let tensors = SafeTensors::deserialize(bytes).wrap_err("invalid safetensors")?;
    let view = tensors
        .tensor(name)
        .wrap_err_with(|| format!("missing tensor {name}"))?;
    let values = match view.dtype() {
        Dtype::F32 => view
            .data()
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect(),
        // BF16 bits occupy the high half of the equivalent IEEE-754 f32 representation.
        Dtype::BF16 => view
            .data()
            .chunks_exact(2)
            .map(|c| f32::from_bits((u16::from_le_bytes(c.try_into().unwrap()) as u32) << 16))
            .collect(),
        other => bail!("tensor {name}: unsupported dtype {other:?}; expected BF16 or F32"),
    };
    Ok(Tensor {
        shape: view.shape().to_vec(),
        values,
    })
}
impl Fixture {
    /// Metadata is a sibling .json; its weights_file must name a file in the same directory.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let metadata_path = path.with_extension("json");
        let metadata: Value = serde_json::from_slice(
            &fs::read(&metadata_path)
                .wrap_err_with(|| format!("reading {}", metadata_path.display()))?,
        )?;
        ensure!(
            metadata.get("schema").and_then(Value::as_u64) == Some(1),
            "unsupported fixture schema"
        );
        let case = fs::read(path).wrap_err_with(|| format!("reading {}", path.display()))?;
        ensure!(
            sha256_hex(&case) == string(&metadata, "fixture_sha256")?,
            "fixture SHA-256 mismatch"
        );
        let name = Path::new(string(&metadata, "weights_file")?);
        ensure!(
            name.components().count() == 1
                && matches!(
                    name.components().next(),
                    Some(std::path::Component::Normal(_))
                ),
            "invalid weights_file path"
        );
        let weight_path: PathBuf = path.parent().unwrap_or(Path::new(".")).join(name);
        let weights = fs::read(&weight_path)
            .wrap_err_with(|| format!("reading {}", weight_path.display()))?;
        ensure!(
            sha256_hex(&weights) == string(&metadata, "weights_sha256")?,
            "weights SHA-256 mismatch"
        );
        SafeTensors::deserialize(&case)?;
        SafeTensors::deserialize(&weights)?;
        Ok(Self {
            metadata,
            case,
            weights,
        })
    }
    pub fn from_weights(path: impl AsRef<Path>, expected_sha256: &str) -> Result<Self> {
        let weights = fs::read(path.as_ref())?;
        ensure!(
            sha256_hex(&weights) == expected_sha256,
            "layer weight SHA mismatch"
        );
        SafeTensors::deserialize(&weights)?;
        Ok(Self {
            metadata: serde_json::json!({"schema":1,"weights_sha256":expected_sha256}),
            case: Vec::new(),
            weights,
        })
    }
    pub fn tensor(&self, name: &str) -> Result<Tensor> {
        decode(&self.case, name)
    }
    pub fn weight(&self, name: &str) -> Result<Tensor> {
        decode(&self.weights, name)
    }
}
