//! Hash-checked, upstream-keyed logical weight packs. No implicit dtype conversion.
use eyre::{Context, Result, bail, ensure};
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs,
    ops::Range,
    path::{Component, Path, PathBuf},
    sync::{
        OnceLock,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};
use crate::host::json::string;
use crate::host::digest::sha256_hex;

pub const SOURCE_REVISION: &str = "b1ebfc46ecf57f5414e0d1a6f9027bbb122c53bc";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightFormat {
    Native,
    Bf16,
    Bf16Hi,
    Bf16Lo,
}
impl WeightFormat {
    pub fn name(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::Bf16 => "bf16",
            Self::Bf16Hi => "bf16_hi",
            Self::Bf16Lo => "bf16_lo",
        }
    }
}

/// Owns verified shard bytes; tensor views borrow them. Aliases preserve every original key.
pub struct WeightArchive {
    pub manifest: Value,
    pub directory: PathBuf,
    shards: BTreeMap<String, Shard>,
}
struct ViewIndex {
    dtype: Dtype,
    shape: Vec<usize>,
    range: Range<usize>,
}
struct Shard {
    bytes: Vec<u8>,
    index: BTreeMap<String, ViewIndex>,
}
impl Shard {
    fn parse(bytes: Vec<u8>) -> Result<Self> {
        let parsed = SafeTensors::deserialize(&bytes)?;
        let mut index = BTreeMap::new();
        for (name, view) in parsed.tensors() {
            let start = (view.data().as_ptr() as usize)
                .checked_sub(bytes.as_ptr() as usize)
                .ok_or_else(|| eyre::eyre!("invalid tensor offset"))?;
            let end = start
                .checked_add(view.data().len())
                .ok_or_else(|| eyre::eyre!("tensor offset overflow"))?;
            ensure!(end <= bytes.len(), "tensor data exceeds verified shard");
            index.insert(
                name,
                ViewIndex {
                    dtype: view.dtype(),
                    shape: view.shape().to_vec(),
                    range: start..end,
                },
            );
        }
        Ok(Self { bytes, index })
    }
    fn tensor(&self, name: &str) -> Result<TensorView<'_>> {
        let info = self
            .index
            .get(name)
            .ok_or_else(|| eyre::eyre!("missing packed tensor {name}"))?;
        Ok(TensorView::new(
            info.dtype,
            info.shape.clone(),
            &self.bytes[info.range.clone()],
        )?)
    }
}

fn safe_file(directory: &Path, name: &str) -> Result<PathBuf> {
    let relative = Path::new(name);
    ensure!(
        relative.components().count() == 1
            && matches!(relative.components().next(), Some(Component::Normal(_))),
        "invalid weight shard path {name}"
    );
    Ok(directory.join(relative))
}
/// Reads, hash-checks and parses shards on `FURIBOLTZ_WEIGHT_THREADS` threads (default 8, 1 = inline).
/// Results keep manifest order; the error is the first failing shard in that order, as when serial.
fn read_shards(directory: &Path, files: &[(&String, &Value)]) -> Result<Vec<Shard>> {
    let read = |(name, spec): &(&String, &Value)| -> Result<Shard> {
        let bytes = fs::read(safe_file(directory, name)?)?;
        ensure!(
            sha256_hex(&bytes) == string(spec, "sha256")?,
            "weight shard SHA mismatch: {name}"
        );
        ensure!(
            spec["bytes"].as_u64() == Some(bytes.len() as u64),
            "weight shard size mismatch: {name}"
        );
        Shard::parse(bytes).wrap_err_with(|| format!("weight shard {name}"))
    };
    let threads = std::env::var("FURIBOLTZ_WEIGHT_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8usize)
        .clamp(1, files.len().max(1));
    if threads == 1 {
        return files.iter().map(read).collect();
    }
    let (next, failed) = (AtomicUsize::new(0), AtomicBool::new(false));
    let slots: Vec<OnceLock<Result<Shard>>> = files.iter().map(|_| OnceLock::new()).collect();
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                while !failed.load(Ordering::Relaxed) {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(file) = files.get(i) else { break };
                    let shard = read(file);
                    failed.fetch_or(shard.is_err(), Ordering::Relaxed);
                    let _ = slots[i].set(shard);
                }
            });
        }
    });
    // Claims are in order and always finish, so every slot before the first error is filled.
    slots.into_iter().map_while(OnceLock::into_inner).collect()
}

impl WeightArchive {
    pub fn open(
        directory: impl AsRef<Path>,
        checkpoint_kind: &str,
        expected_sha256: &str,
    ) -> Result<Self> {
        let directory = directory.as_ref().canonicalize()?;
        let manifest: Value = serde_json::from_slice(&fs::read(directory.join("weights.json"))?)?;
        ensure!(
            manifest["schema"] == 1 && manifest["kind"] == "furiboltz.weights.v1",
            "unsupported weight schema"
        );
        ensure!(
            manifest["complete"] == true,
            "partial weight archive cannot load a model"
        );
        ensure!(
            string(&manifest, "checkpoint_kind")? == checkpoint_kind,
            "checkpoint kind mismatch"
        );
        ensure!(
            string(&manifest, "checkpoint_sha256")? == expected_sha256,
            "checkpoint SHA mismatch"
        );
        ensure!(
            string(&manifest, "source_revision")? == SOURCE_REVISION,
            "upstream revision mismatch"
        );
        ensure!(
            manifest["architecture"]["trunk_layers"] == 64,
            "expected 64 distinct trunk layers"
        );
        for (key, value) in [
            ("token_s", 384),
            ("token_z", 128),
            ("atom_s", 128),
            ("atom_z", 16),
        ] {
            ensure!(
                manifest["architecture"][key] == value,
                "unsupported architecture {key}"
            );
        }
        let files = manifest["files"]
            .as_object()
            .ok_or_else(|| eyre::eyre!("missing weight files"))?;
        let files: Vec<(&String, &Value)> = files.iter().collect();
        let shards = files
            .iter()
            .map(|(name, _)| (*name).clone())
            .zip(read_shards(&directory, &files)?)
            .collect();
        let archive = Self {
            manifest,
            directory,
            shards,
        };
        let tensors = archive.manifest["tensors"]
            .as_object()
            .ok_or_else(|| eyre::eyre!("missing tensors"))?;
        let aliases = archive.manifest["aliases"]
            .as_object()
            .ok_or_else(|| eyre::eyre!("missing aliases"))?;
        ensure!(
            archive.manifest["architecture"]["source_tensors"].as_u64()
                == Some((tensors.len() + aliases.len()) as u64),
            "source key count mismatch"
        );
        for (name, spec) in tensors {
            let variants = spec["variants"]
                .as_object()
                .ok_or_else(|| eyre::eyre!("missing variants: {name}"))?;
            ensure!(
                variants.contains_key("native"),
                "missing native tensor: {name}"
            );
            for format in variants.keys() {
                let view = archive.tensor_by_format(name, format)?;
                ensure!(
                    view.shape() == archive.shape(name)?.as_slice(),
                    "weight shape mismatch: {name}/{format}"
                );
            }
        }
        for (alias, _) in aliases {
            archive.tensor(alias, WeightFormat::Native)?;
        }
        for layer in 0..64 {
            let prefix = format!("pairformer_module.layers.{layer}.");
            ensure!(
                tensors
                    .keys()
                    .chain(aliases.keys())
                    .any(|name| name.starts_with(&prefix)),
                "missing trunk layer {layer}"
            );
        }
        Ok(archive)
    }
    pub fn checkpoint_sha256(&self) -> &str {
        self.manifest["checkpoint_sha256"].as_str().unwrap()
    }
    pub fn checkpoint_kind(&self) -> &str {
        self.manifest["checkpoint_kind"].as_str().unwrap()
    }
    pub fn shard_bytes(&self) -> usize {
        self.shards.values().map(|shard| shard.bytes.len()).sum()
    }
    pub fn tensor_names(&self) -> Vec<&str> {
        self.manifest["tensors"]
            .as_object()
            .unwrap()
            .keys()
            .chain(self.manifest["aliases"].as_object().unwrap().keys())
            .map(String::as_str)
            .collect()
    }
    fn canonical<'a>(&'a self, name: &'a str) -> Result<&'a str> {
        if self.manifest["tensors"].get(name).is_some() {
            return Ok(name);
        }
        let canonical = self.manifest["aliases"]
            .get(name)
            .and_then(Value::as_str)
            .ok_or_else(|| eyre::eyre!("unknown weight: {name}"))?;
        ensure!(
            self.manifest["tensors"].get(canonical).is_some(),
            "invalid/cyclic weight alias: {name}"
        );
        Ok(canonical)
    }
    pub fn shape(&self, name: &str) -> Result<Vec<usize>> {
        let name = self.canonical(name)?;
        self.manifest["tensors"][name]["shape"]
            .as_array()
            .ok_or_else(|| eyre::eyre!("missing shape"))?
            .iter()
            .map(|v| {
                usize::try_from(v.as_u64().ok_or_else(|| eyre::eyre!("invalid dimension"))?)
                    .map_err(Into::into)
            })
            .collect()
    }
    fn tensor_by_format<'a>(&'a self, name: &str, format: &str) -> Result<TensorView<'a>> {
        let name = self.canonical(name)?;
        let variant = self.manifest["tensors"][name]["variants"]
            .get(format)
            .ok_or_else(|| eyre::eyre!("missing weight format {name}/{format}"))?;
        let file = string(variant, "file")?;
        let bytes = self
            .shards
            .get(file)
            .ok_or_else(|| eyre::eyre!("unregistered shard {file}"))?;
        let view = bytes.tensor(string(variant, "key")?)?;
        let dtype = match string(variant, "dtype")? {
            "torch.float32" => Dtype::F32,
            "torch.bfloat16" => Dtype::BF16,
            "torch.int64" => Dtype::I64,
            "torch.int32" => Dtype::I32,
            "torch.bool" => Dtype::BOOL,
            "torch.uint8" => Dtype::U8,
            other => bail!("unsupported source dtype {other}"),
        };
        ensure!(
            view.dtype() == dtype,
            "weight dtype mismatch: {name}/{format}"
        );
        Ok(view)
    }
    pub fn tensor(&self, name: &str, format: WeightFormat) -> Result<TensorView<'_>> {
        self.tensor_by_format(name, format.name())
    }
    pub fn f32(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let view = self.tensor(name, WeightFormat::Native)?;
        ensure!(
            view.shape() == shape && view.dtype() == Dtype::F32,
            "expected F32 weight {name} with shape {shape:?}"
        );
        let values: Vec<_> = view
            .data()
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect();
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "nonfinite F32 weight {name}"
        );
        Ok(values)
    }
    pub fn bf16_bits(&self, name: &str, format: WeightFormat, shape: &[usize]) -> Result<Vec<u16>> {
        let view = self.tensor(name, format)?;
        ensure!(
            view.shape() == shape && view.dtype() == Dtype::BF16,
            "expected BF16 weight {name}/{format:?} with shape {shape:?}"
        );
        Ok(view
            .data()
            .chunks_exact(2)
            .map(|v| u16::from_le_bytes(v.try_into().unwrap()))
            .collect())
    }
}
