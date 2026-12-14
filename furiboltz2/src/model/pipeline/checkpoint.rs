//! The two Boltz-2 checkpoints, loaded once per bucket: the structure checkpoint on the device and, for affinity
//! targets, the affinity checkpoint as its inactive sibling on the same device.
use super::Bucket;
use crate::api::{ModelPaths, RuntimeOptions};
use crate::model::{affinity::module256::Affinity256, runtime::Model};
use eyre::{Result, ensure};
use std::path::{Path, PathBuf};

pub(super) struct Checkpoint {
    pub(super) kind: &'static str,
    pub(super) sha256: &'static str,
}

pub(super) const STRUCTURE: Checkpoint =
    Checkpoint { kind: "conf", sha256: "090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1" };

const AFFINITY: Checkpoint =
    Checkpoint { kind: "aff", sha256: "dcc5cd3722b1c9eaa34267e4ae32f55cbbf1963f4c19319381ccfa30fdd2ca9e" };

pub(super) fn directory(paths: &ModelPaths, given: &Option<PathBuf>, checkpoint: &Checkpoint) -> PathBuf {
    given.clone().unwrap_or_else(|| {
        std::env::var_os("FURIBOLTZ_S2_PACKED")
            .map(PathBuf::from)
            .unwrap_or_else(|| paths.cache.join("s2-packed"))
            .join(checkpoint.sha256)
    })
}

pub(super) fn require_archive(directory: &Path) -> Result<()> {
    ensure!(
        directory.join("weights.json").is_file(),
        "RNGD --checkpoint requires packed weights.json directory: {}",
        directory.display()
    );
    Ok(())
}

pub async fn load<B: Bucket>(
    paths: &ModelPaths,
    runtime: &RuntimeOptions,
    affinity: bool,
) -> Result<(Model, Option<Model>)> {
    ensure!(runtime.device_index == 0, "only RNGD device zero is supported");
    ensure!(cfg!(backend = "npu"), "device factory requires cargo furiosa-opt NPU build");
    let structure_directory = directory(paths, &runtime.checkpoint, &STRUCTURE);
    require_archive(&structure_directory)?;
    let mut structure = Model::load(
        crate::kernel::ops_trunk::init_s::forward.topology(),
        structure_directory,
        STRUCTURE.kind,
        STRUCTURE.sha256,
        &B::initializers_at(runtime.precision),
    )
    .await?;
    let affinity = if affinity { Some(load_affinity::<B>(&mut structure, paths, runtime).await?) } else { None };
    Ok((structure, affinity))
}

pub async fn load_affinity<B: Bucket>(structure: &mut Model, paths: &ModelPaths, runtime: &RuntimeOptions) -> Result<Model> {
    let mut initializers = B::initializers_at(runtime.precision);
    initializers.push(Affinity256::initialize);
    let directory = directory(paths, &runtime.affinity_checkpoint, &AFFINITY);
    structure.load_sibling(directory, AFFINITY.kind, AFFINITY.sha256, &initializers).await
}
