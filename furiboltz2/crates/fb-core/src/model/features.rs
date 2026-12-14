//! Versioned, lossless host feature bundle produced by scripts/reference/features.py.
//! No Torch runtime, dtype conversion, chemistry deserialization or device work occurs here.
use eyre::{Context, Result, bail, ensure};
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs,
    path::{Component, Path, PathBuf},
};
use crate::host::digest::sha256_hex;
use crate::host::json::string;

pub const FEATURE_SCHEMA: &str = "furiboltz.features.v1";
pub const MAX_TOKENS: usize = 2048;
pub const MAX_ATOMS: usize = 16384;
pub const MAX_TILED_ATOMS: usize = 65536;
pub const MAX_MSA_DEPTH: usize = 8192;

/// The atom capacity of `tokens`: the static buckets' [`MAX_ATOMS`] up to 512 tokens, the tiled predictor's
/// [`MAX_TILED_ATOMS`] above.
pub fn atom_capacity(tokens: usize) -> usize {
    if tokens > 512 { MAX_TILED_ATOMS } else { MAX_ATOMS }
}

/// The token capacity a bundle of `tokens` records: the smallest of 128, 256, 384 and 512 that holds it, or above 512
/// whole 256-token tiles.
pub fn token_capacity(tokens: usize) -> usize {
    [128, 256, 384, 512].into_iter().find(|&capacity| tokens <= capacity).unwrap_or(tokens.div_ceil(256) * 256)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FeatureLengths {
    pub tokens: usize,
    pub atoms: usize,
    pub physical_atoms: usize,
    pub msa_depth: usize,
    pub token_capacity: usize,
}

/// Owns the source bytes; views borrow them and preserve upstream integer/boolean types.
#[derive(Debug)]
pub struct FeatureBundle {
    pub directory: PathBuf,
    pub manifest: Value,
    pub record: Value,
    pub structure: Value,
    pub maps: Value,
    pub batch: Value,
    pub lengths: FeatureLengths,
    bytes: Vec<u8>,
}

fn number(value: &Value, key: &str) -> Result<usize> {
    let n = value
        .get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| eyre::eyre!("missing unsigned integer {key}"))?;
    usize::try_from(n).wrap_err_with(|| format!("{key} overflows usize"))
}
fn safe_file(root: &Path, name: &str) -> Result<PathBuf> {
    let path = Path::new(name);
    ensure!(
        !path.as_os_str().is_empty()
            && path.components().all(|c| matches!(c, Component::Normal(_))),
        "unsafe bundle path {name:?}"
    );
    let full = root
        .join(path)
        .canonicalize()
        .wrap_err_with(|| format!("missing bundle file {name}"))?;
    ensure!(
        full.starts_with(root),
        "bundle file escapes directory: {name}"
    );
    Ok(full)
}
fn sidecar(files: &BTreeMap<String, Vec<u8>>, name: &str, schema: &str) -> Result<Value> {
    let value: Value = serde_json::from_slice(
        files
            .get(name)
            .ok_or_else(|| eyre::eyre!("missing sidecar {name}"))?,
    )?;
    ensure!(
        string(&value, "schema")? == schema,
        "unsupported sidecar schema: {name}"
    );
    Ok(value)
}

/// Pinned upstream structure-prediction tensor inventory (78 fields).
fn inventory() -> BTreeMap<&'static str, Dtype> {
    let mut out = BTreeMap::new();
    for (dtype, names) in [
        (
            Dtype::I64,
            "token_index residue_index asym_id entity_id sym_id mol_type res_type type_bonds contact_conditioning method_feature modified ref_atom_name_chars ref_element ref_chirality atom_backbone_feat ref_space_uid atom_to_token token_to_rep_atom r_set_to_rep_atom token_to_center_atom frames_idx msa msa_mask template_restype query_to_template ensemble_ref_idxs rdkit_bounds_index chiral_atom_index stereo_bond_index planar_bond_index planar_ring_5_index planar_ring_6_index connected_chain_index connected_atom_index symmetric_chain_index contact_pair_index contact_union_index",
        ),
        (
            Dtype::BOOL,
            "atom_resolved_mask frame_resolved_mask has_deletion rdkit_bounds_bond_mask rdkit_bounds_angle_mask chiral_reference_mask chiral_atom_orientations stereo_reference_mask stereo_bond_orientations contact_negation_mask",
        ),
        (
            Dtype::F32,
            "disto_center token_bonds token_pad_mask token_resolved_mask token_disto_mask contact_threshold cyclic_period affinity_token_mask ref_pos ref_charge coords atom_pad_mask disto_target disto_coords_ensemble bfactor plddt msa_paired deletion_value deletion_mean profile template_frame_rot template_frame_t template_cb template_ca template_mask_cb template_mask_frame template_mask visibility_ids rdkit_upper_bounds rdkit_lower_bounds contact_thresholds",
        ),
    ] {
        for name in names.split_whitespace() {
            out.insert(name, dtype);
        }
    }
    out
}

fn binary_mask(view: &TensorView<'_>, name: &str) -> Result<usize> {
    ensure!(view.dtype() == Dtype::F32, "{name} must be F32");
    let mut count = 0;
    let mut padded = false;
    for chunk in view.data().chunks_exact(4) {
        let value = f32::from_le_bytes(chunk.try_into().unwrap());
        ensure!(
            value == 0.0 || value == 1.0,
            "{name} must contain finite binary values"
        );
        if value == 0.0 {
            padded = true;
        } else {
            ensure!(
                !padded,
                "{name} must have contiguous valid elements followed by padding"
            );
            count += 1;
        }
    }
    Ok(count)
}

fn check_shapes(tensors: &SafeTensors<'_>, lengths: FeatureLengths) -> Result<()> {
    let (n, a, m) = (lengths.tokens, lengths.physical_atoms, lengths.msa_depth);
    let mol_type = tensors.tensor("mol_type")?;
    let resolved = tensors.tensor("token_resolved_mask")?;
    // Upstream's R set contains only resolved polymer tokens, excluding all
    // ligand atom tokens. Its row axis can therefore be smaller than N.
    let r = mol_type
        .data()
        .chunks_exact(8)
        .zip(resolved.data().chunks_exact(4))
        .filter(|(mol, mask)| {
            i64::from_le_bytes((*mol).try_into().unwrap()) != 3
                && f32::from_le_bytes((*mask).try_into().unwrap()) != 0.0
        })
        .count();
    let template = tensors.tensor("template_restype")?;
    let t = *template
        .shape()
        .get(1)
        .ok_or_else(|| eyre::eyre!("invalid template rank"))?;
    let coords = tensors.tensor("coords")?;
    let e = *coords
        .shape()
        .get(1)
        .ok_or_else(|| eyre::eyre!("invalid ensemble rank"))?;
    ensure!(t >= 1 && e >= 1, "empty template/ensemble axes");
    let mut shapes = BTreeMap::new();
    for (names, shape) in [
        (
            "token_index residue_index asym_id entity_id sym_id mol_type token_pad_mask token_resolved_mask token_disto_mask method_feature modified cyclic_period affinity_token_mask deletion_mean",
            vec![1, n],
        ),
        ("res_type profile", vec![1, n, 33]),
        ("disto_center", vec![1, n, 3]),
        ("token_bonds", vec![1, n, n, 1]),
        ("type_bonds contact_threshold", vec![1, n, n]),
        ("contact_conditioning", vec![1, n, n, 5]),
        ("ref_pos", vec![1, a, 3]),
        (
            "atom_resolved_mask ref_charge ref_chirality ref_space_uid atom_pad_mask bfactor plddt",
            vec![1, a],
        ),
        ("ref_atom_name_chars", vec![1, a, 4, 64]),
        ("ref_element", vec![1, a, 128]),
        ("atom_backbone_feat", vec![1, a, 17]),
        ("coords", vec![1, e, a, 3]),
        ("atom_to_token", vec![1, a, n]),
        ("token_to_rep_atom token_to_center_atom", vec![1, n, a]),
        ("r_set_to_rep_atom", vec![1, r, a]),
        ("disto_target", vec![1, n, n, e, 64]),
        ("disto_coords_ensemble frames_idx", vec![1, e, n, 3]),
        ("frame_resolved_mask", vec![1, e, n]),
        (
            "msa msa_paired deletion_value has_deletion msa_mask",
            vec![1, m, n],
        ),
        ("template_restype", vec![1, t, n, 33]),
        ("template_frame_rot", vec![1, t, n, 3, 3]),
        ("template_frame_t template_cb template_ca", vec![1, t, n, 3]),
        (
            "template_mask_cb template_mask_frame template_mask query_to_template visibility_ids",
            vec![1, t, n],
        ),
        ("ensemble_ref_idxs", vec![1, e]),
    ] {
        for name in names.split_whitespace() {
            shapes.insert(name, shape.clone());
        }
    }
    for (name, shape) in [
        ("profile_affinity", vec![1, n, 33]),
        ("deletion_mean_affinity", vec![1, n]),
    ] {
        if tensors.tensor(name).is_ok() {
            ensure!(
                tensors.tensor(name)?.shape() == shape,
                "logical shape mismatch: {name}"
            );
        }
    }
    for (name, width, siblings) in [
        (
            "rdkit_bounds_index",
            2,
            "rdkit_bounds_bond_mask rdkit_bounds_angle_mask rdkit_upper_bounds rdkit_lower_bounds",
        ),
        (
            "chiral_atom_index",
            4,
            "chiral_reference_mask chiral_atom_orientations",
        ),
        (
            "stereo_bond_index",
            4,
            "stereo_reference_mask stereo_bond_orientations",
        ),
        ("planar_bond_index", 6, ""),
        ("planar_ring_5_index", 5, ""),
        ("planar_ring_6_index", 6, ""),
        ("connected_chain_index", 2, ""),
        ("connected_atom_index", 2, ""),
        ("symmetric_chain_index", 2, ""),
        (
            "contact_pair_index",
            2,
            "contact_union_index contact_negation_mask contact_thresholds",
        ),
    ] {
        let index = tensors.tensor(name)?;
        let k = *index
            .shape()
            .get(2)
            .ok_or_else(|| eyre::eyre!("invalid constraint rank: {name}"))?;
        shapes.insert(name, vec![1, width, k]);
        for sibling in siblings.split_whitespace() {
            shapes.insert(sibling, vec![1, k]);
        }
    }
    ensure!(
        shapes.len() == 78,
        "internal feature shape inventory mismatch"
    );
    for (name, shape) in shapes {
        ensure!(
            tensors.tensor(name)?.shape() == shape,
            "logical shape mismatch: {name}"
        );
    }
    let has_force = tensors.tensor("template_force").is_ok();
    let has_threshold = tensors.tensor("template_force_threshold").is_ok();
    ensure!(
        has_force == has_threshold,
        "template force fields must be paired"
    );
    if has_force {
        for name in ["template_force", "template_force_threshold"] {
            ensure!(
                tensors.tensor(name)?.shape() == [1, t],
                "logical shape mismatch: {name}"
            );
        }
    }
    Ok(())
}

impl FeatureBundle {
    pub fn read(directory: impl AsRef<Path>) -> Result<Self> {
        let directory = directory
            .as_ref()
            .canonicalize()
            .wrap_err("opening feature bundle directory")?;
        let manifest: Value = serde_json::from_slice(&fs::read(directory.join("manifest.json"))?)?;
        ensure!(
            string(&manifest, "schema")? == FEATURE_SCHEMA,
            "unsupported feature schema"
        );
        let target = string(&manifest, "target")?;
        ensure!(
            Path::new(target).components().count() == 1
                && matches!(
                    Path::new(target).components().next(),
                    Some(Component::Normal(_))
                ),
            "unsafe target ID"
        );
        let lens = manifest
            .get("lengths")
            .ok_or_else(|| eyre::eyre!("missing lengths"))?;
        let lengths = FeatureLengths {
            tokens: number(lens, "tokens")?,
            atoms: number(lens, "atoms")?,
            physical_atoms: number(lens, "physical_atoms")?,
            msa_depth: number(lens, "msa_depth")?,
            token_capacity: number(lens, "token_capacity")?,
        };
        ensure!(
            (1..=MAX_TOKENS).contains(&lengths.tokens),
            "token count {} exceeds capacity 1..{MAX_TOKENS}",
            lengths.tokens
        );
        let atom_limit = atom_capacity(lengths.tokens);
        ensure!(
            (1..=atom_limit).contains(&lengths.atoms),
            "atom count {} exceeds capacity 1..{atom_limit}",
            lengths.atoms
        );
        ensure!(
            lengths.physical_atoms == lengths.atoms.div_ceil(32) * 32
                && lengths.physical_atoms <= atom_limit,
            "invalid physical atom count {}; expected 32-aligned logical atoms",
            lengths.physical_atoms
        );
        ensure!(
            (1..=MAX_MSA_DEPTH).contains(&lengths.msa_depth),
            "MSA depth {} exceeds capacity 1..{MAX_MSA_DEPTH}",
            lengths.msa_depth
        );
        let max_msa = number(&manifest, "max_msa_seqs")?;
        ensure!(
            (1..=MAX_MSA_DEPTH).contains(&max_msa) && lengths.msa_depth <= max_msa,
            "invalid requested MSA capacity"
        );
        let capacity = token_capacity(lengths.tokens);
        ensure!(
            lengths.token_capacity == capacity,
            "incorrect token capacity"
        );
        let mut files = BTreeMap::new();
        for (name, expected) in manifest
            .get("files")
            .and_then(Value::as_object)
            .ok_or_else(|| eyre::eyre!("missing file hashes"))?
        {
            ensure!(name != "manifest.json", "manifest cannot hash itself");
            let data = fs::read(safe_file(&directory, name)?)?;
            ensure!(
                Some(sha256_hex(&data).as_str()) == expected.as_str(),
                "file SHA-256 mismatch: {name}"
            );
            files.insert(name.clone(), data);
        }
        for name in [
            format!("processed/structures/{target}.npz"),
            format!("processed/records/{target}.json"),
            "processed/manifest.json".into(),
        ] {
            ensure!(
                files.contains_key(&name),
                "missing upstream writer sidecar {name}"
            );
        }
        let record = sidecar(&files, "record.json", "furiboltz.record.v1")?;
        ensure!(
            record["record"]["id"].as_str() == Some(target),
            "record target mismatch"
        );
        // Upstream record JSON can contain Infinity; the original bytes are kept for Python.
        let structure = sidecar(&files, "structure.json", "furiboltz.structure.v1")?;
        let maps = sidecar(&files, "maps.json", "furiboltz.maps.v1")?;
        let batch = sidecar(&files, "batch.json", "furiboltz.batch.v1")?;
        let bytes = files
            .remove("features.safetensors")
            .ok_or_else(|| eyre::eyre!("missing features.safetensors"))?;
        let tensors = SafeTensors::deserialize(&bytes).wrap_err("invalid feature safetensors")?;
        let specs = manifest
            .get("tensors")
            .and_then(Value::as_object)
            .ok_or_else(|| eyre::eyre!("missing tensor specifications"))?;
        let expected = inventory();
        ensure!(expected.len() == 78, "internal feature inventory mismatch");
        ensure!(
            specs.contains_key("profile_affinity") == specs.contains_key("deletion_mean_affinity"),
            "affinity profile/deletion features must be supplied together"
        );
        if manifest["feature_mode"] == "affinity" {
            ensure!(
                specs.contains_key("profile_affinity"),
                "fresh affinity features require native affinity profiles"
            );
        }
        ensure!(
            specs.len() == tensors.len(),
            "tensor specification count mismatch"
        );
        for name in expected.keys() {
            ensure!(specs.contains_key(*name), "missing required feature {name}");
        }
        for (name, spec) in specs {
            let view = tensors
                .tensor(name)
                .wrap_err_with(|| format!("missing feature {name}"))?;
            let dtype = if let Some(dtype) = expected.get(name.as_str()) {
                *dtype
            } else if name == "template_force" {
                Dtype::BOOL
            } else if name == "template_force_threshold" {
                Dtype::F32
            } else if name == "profile_affinity" || name == "deletion_mean_affinity" {
                Dtype::F32
            } else if name.starts_with("__nested__/") {
                view.dtype()
            } else {
                bail!("unknown feature {name}; schema version needs updating");
            };
            ensure!(
                matches!(dtype, Dtype::F32 | Dtype::I64 | Dtype::BOOL),
                "unsupported dtype {name}"
            );
            ensure!(
                view.dtype() == dtype && string(spec, "dtype")? == format!("{dtype:?}"),
                "feature dtype mismatch: {name}"
            );
            let shape: Vec<usize> = spec
                .get("shape")
                .and_then(Value::as_array)
                .ok_or_else(|| eyre::eyre!("missing shape {name}"))?
                .iter()
                .map(|x| {
                    x.as_u64()
                        .and_then(|n| usize::try_from(n).ok())
                        .ok_or_else(|| eyre::eyre!("invalid shape {name}"))
                })
                .collect::<Result<_>>()?;
            ensure!(view.shape() == shape, "feature shape mismatch: {name}");
            ensure!(
                sha256_hex(view.data()) == string(spec, "sha256")?,
                "tensor SHA-256 mismatch: {name}"
            );
            if !name.starts_with("__nested__/") {
                ensure!(
                    shape.first() == Some(&1),
                    "batch dimension must be one: {name}"
                );
            }
            if dtype == Dtype::BOOL {
                ensure!(
                    view.data().iter().all(|&b| b <= 1),
                    "invalid BOOL bytes: {name}"
                );
            }
            if dtype == Dtype::F32 && name.contains("mask") {
                ensure!(
                    view.data()
                        .chunks_exact(4)
                        .all(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()).is_finite()),
                    "nonfinite feature mask: {name}"
                );
            }
        }
        let n = lengths.tokens;
        check_shapes(&tensors, lengths)?;
        ensure!(
            binary_mask(&tensors.tensor("token_pad_mask")?, "token_pad_mask")? == n,
            "logical token count mismatch"
        );
        ensure!(
            binary_mask(&tensors.tensor("atom_pad_mask")?, "atom_pad_mask")? == lengths.atoms,
            "logical atom count mismatch"
        );
        for key in ["atom_to_structure", "atom_to_token"] {
            ensure!(
                maps[key].as_array().map(Vec::len) == Some(lengths.atoms),
                "atom map length mismatch: {key}"
            );
        }
        for key in ["token_asym_id", "token_residue_index"] {
            ensure!(
                maps[key].as_array().map(Vec::len) == Some(n),
                "token map length mismatch: {key}"
            );
        }
        let atom_count = structure["fields"]["atoms"]["shape"][0]
            .as_u64()
            .ok_or_else(|| eyre::eyre!("missing structure atom count"))?;
        for index in maps["atom_to_structure"].as_array().unwrap() {
            ensure!(
                index.as_u64().is_some_and(|i| i < atom_count),
                "atom structure index out of bounds"
            );
        }
        for index in maps["atom_to_token"].as_array().unwrap() {
            ensure!(
                index.as_u64().is_some_and(|i| i < n as u64),
                "atom token index out of bounds"
            );
        }
        for name in expected.keys() {
            ensure!(
                batch["batch"]["items"][*name]["type"] == "tensor"
                    && batch["batch"]["items"][*name]["name"].as_str() == Some(name),
                "batch tensor identity mismatch: {name}"
            );
        }
        let mut refs = Vec::new();
        check_tree(&batch["batch"], &tensors, &mut refs)?;
        refs.sort();
        refs.dedup();
        ensure!(
            refs.len() == tensors.len(),
            "batch sidecar does not reference every tensor"
        );
        ensure!(
            batch["batch"]["items"]["record"]["items"][0]["value"] == record["record"],
            "batch record mismatch"
        );
        Ok(Self {
            directory,
            manifest,
            record,
            structure,
            maps,
            batch,
            lengths,
            bytes,
        })
    }

    pub fn tensor(&self, name: &str) -> Result<TensorView<'_>> {
        Ok(SafeTensors::deserialize(&self.bytes)?.tensor(name)?)
    }
    pub fn tensor_names(&self) -> Result<Vec<String>> {
        let mut names: Vec<_> = SafeTensors::deserialize(&self.bytes)?
            .names()
            .into_iter()
            .cloned()
            .collect();
        names.sort();
        Ok(names)
    }
    pub fn tensor_bytes(&self) -> &[u8] {
        &self.bytes
    }
}

fn check_tree(tree: &Value, tensors: &SafeTensors<'_>, refs: &mut Vec<String>) -> Result<()> {
    match string(tree, "type")? {
        "tensor" => {
            let name = string(tree, "name")?;
            tensors.tensor(name)?;
            refs.push(name.to_string());
        }
        "dict" => {
            for child in tree
                .get("items")
                .and_then(Value::as_object)
                .ok_or_else(|| eyre::eyre!("invalid batch dict"))?
                .values()
            {
                check_tree(child, tensors, refs)?;
            }
        }
        "list" | "tuple" => {
            for child in tree
                .get("items")
                .and_then(Value::as_array)
                .ok_or_else(|| eyre::eyre!("invalid batch sequence"))?
            {
                check_tree(child, tensors, refs)?;
            }
        }
        "record" | "scalar" => ensure!(tree.get("value").is_some(), "missing batch value"),
        other => bail!("unknown batch node type {other}"),
    }
    Ok(())
}
