//! Load-phase-only parameter packing and upload, and typed immutable HBM caches.
use super::weights::{WeightArchive, WeightFormat};
use eyre::{Result, ensure};
use furiosa_opt_std::prelude::*;
use std::{
    any::{Any, TypeId},
    collections::BTreeMap,
    future::Future,
    path::Path,
    pin::Pin,
    sync::Arc,
    time::Instant,
};

struct LoadTimer(Option<Instant>);
impl LoadTimer {
    fn start() -> Self {
        Self(std::env::var_os("FURIBOLTZ_LOAD_TIMERS").map(|_| Instant::now()))
    }
    fn lap(&mut self, kind: &str, phase: impl std::fmt::Display) {
        if let Some(start) = self.0.as_mut() {
            eprintln!(
                "furiboltz load-phase {kind} {phase} {:.3} s",
                start.elapsed().as_secs_f64()
            );
            *start = Instant::now();
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightSource {
    pub name: String,
    pub format: WeightFormat,
}
impl WeightSource {
    pub fn new(name: impl Into<String>, format: WeightFormat) -> Self {
        Self {
            name: name.into(),
            format,
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackSpec {
    pub region: String,
    pub packing: String,
    pub sources: Vec<WeightSource>,
}
struct Entry {
    spec: PackSpec,
    rust_type: TypeId,
    value: Box<dyn Any + Send>,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub uploads: usize,
    pub packed_bytes: usize,
}

pub struct ParameterCache {
    checkpoint_sha256: String,
    entries: BTreeMap<String, Entry>,
    stats: CacheStats,
}
impl ParameterCache {
    pub fn get<T: 'static>(&self, slot: &str) -> Result<&T> {
        let entry = self.entries.get(slot).ok_or_else(|| eyre::eyre!("unloaded parameter slot {slot}; register it in Model::load, never upload in forward"))?;
        entry
            .value
            .downcast_ref()
            .ok_or_else(|| eyre::eyre!("typed parameter mapping/dtype mismatch: {slot}"))
    }
    pub fn stats(&self) -> CacheStats {
        self.stats
    }
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    pub fn checkpoint_sha256(&self) -> &str {
        &self.checkpoint_sha256
    }
}

pub struct LoadContext {
    pub device: Device,
    archive: WeightArchive,
    cache: ParameterCache,
}
impl LoadContext {
    pub fn archive(&self) -> &WeightArchive {
        &self.archive
    }
    /// Build a kernel-specific host pack once and upload it once; conflicting mapping or source fails.
    pub async fn stage<D, Mapping>(
        &mut self,
        slot: &str,
        spec: PackSpec,
        build: impl FnOnce(&WeightArchive) -> Result<HostTensor<D, Mapping>>,
    ) -> Result<()>
    where
        D: MaterializableScalar + 'static,
        Mapping: M + Send + 'static,
    {
        let rust_type = TypeId::of::<HbmTensor<D, m![1], Mapping>>();
        if let Some(existing) = self.cache.entries.get(slot) {
            ensure!(
                existing.spec == spec && existing.rust_type == rust_type,
                "conflicting parameter slot registration: {slot}"
            );
            return Ok(());
        }
        ensure!(
            !spec.sources.is_empty() && !spec.packing.is_empty(),
            "parameter pack needs named sources and packing version"
        );
        for source in &spec.sources {
            self.archive.tensor(&source.name, source.format)?;
        }
        let host = build(&self.archive)?;
        let value: HbmTensor<D, m![1], Mapping> = host.to_hbm(&mut self.device.pdma).await?;
        self.cache.stats.uploads += 1;
        self.cache.stats.packed_bytes += HbmTensor::<D, m![1], Mapping>::size();
        self.cache.entries.insert(
            slot.to_string(),
            Entry {
                spec,
                rust_type,
                value: Box::new(value),
            },
        );
        Ok(())
    }
    pub fn stage_asset<T: Send + 'static>(
        &mut self,
        slot: &str,
        spec: PackSpec,
        build: impl FnOnce(&WeightArchive) -> Result<T>,
    ) -> Result<()> {
        let rust_type = TypeId::of::<T>();
        if let Some(old) = self.cache.entries.get(slot) {
            ensure!(
                old.spec == spec && old.rust_type == rust_type,
                "conflicting parameter asset: {slot}"
            );
            return Ok(());
        }
        ensure!(
            !spec.sources.is_empty() && !spec.packing.is_empty(),
            "parameter asset needs sources/version"
        );
        for source in &spec.sources {
            self.archive.tensor(&source.name, source.format)?;
        }
        let value = build(&self.archive)?;
        self.cache.entries.insert(
            slot.into(),
            Entry {
                spec,
                rust_type,
                value: Box::new(value),
            },
        );
        Ok(())
    }
    /// Register a composite kernel pack during loading; cache hits do not invoke the builder.
    pub async fn stage_group<T: Send + 'static>(
        &mut self,
        slot: &str,
        spec: PackSpec,
        build: impl for<'a> FnOnce(
            &'a mut Device,
            &'a WeightArchive,
        )
            -> Pin<Box<dyn Future<Output = Result<(T, CacheStats)>> + 'a>>,
    ) -> Result<()> {
        let rust_type = TypeId::of::<T>();
        if let Some(existing) = self.cache.entries.get(slot) {
            ensure!(
                existing.spec == spec && existing.rust_type == rust_type,
                "conflicting parameter slot registration: {slot}"
            );
            return Ok(());
        }
        ensure!(
            !spec.sources.is_empty() && !spec.packing.is_empty(),
            "parameter pack needs named sources and packing version"
        );
        for source in &spec.sources {
            self.archive.tensor(&source.name, source.format)?;
        }
        let (value, stats) = build(&mut self.device, &self.archive).await?;
        ensure!(
            stats.uploads > 0 && stats.packed_bytes > 0,
            "empty composite parameter pack: {slot}"
        );
        self.cache.stats.uploads += stats.uploads;
        self.cache.stats.packed_bytes += stats.packed_bytes;
        self.cache.entries.insert(
            slot.into(),
            Entry {
                spec,
                rust_type,
                value: Box::new(value),
            },
        );
        Ok(())
    }
    pub async fn stage_f32<Mapping: M + Send + 'static>(
        &mut self,
        slot: &str,
        region: &str,
        name: &str,
        shape: &[usize],
    ) -> Result<()> {
        let spec = PackSpec {
            region: region.into(),
            packing: format!("row-major-f32-v1:{shape:?}"),
            sources: vec![WeightSource::new(name, WeightFormat::Native)],
        };
        self.stage::<f32, Mapping>(slot, spec, |archive| {
            let values = archive.f32(name, shape)?;
            ensure!(
                values.len() == Mapping::SIZE,
                "mapping size mismatch: {name}"
            );
            Ok(HostTensor::from_vec(values))
        })
        .await
    }
    pub async fn stage_bf16<Mapping: M + Send + 'static>(
        &mut self,
        slot: &str,
        region: &str,
        name: &str,
        format: WeightFormat,
        shape: &[usize],
    ) -> Result<()> {
        let spec = PackSpec {
            region: region.into(),
            packing: format!("row-major-bf16-v1:{shape:?}"),
            sources: vec![WeightSource::new(name, format)],
        };
        self.stage::<bf16, Mapping>(slot, spec, |archive| {
            let bits = archive.bf16_bits(name, format, shape)?;
            ensure!(bits.len() == Mapping::SIZE, "mapping size mismatch: {name}");
            Ok(HostTensor::from_vec(bits.into_iter().map(bf16::from_bits)))
        })
        .await
    }
}

pub type Initializer =
    for<'a> fn(&'a mut LoadContext) -> Pin<Box<dyn Future<Output = Result<()>> + 'a>>;

pub struct Model {
    device: Option<Device>,
    device_group: Arc<()>,
    cache: ParameterCache,
    pub weight_manifest: serde_json::Value,
}
impl Model {
    pub async fn load(
        topology: Topology,
        directory: impl AsRef<Path>,
        checkpoint_kind: &str,
        expected_sha256: &str,
        initializers: &[Initializer],
    ) -> Result<Self> {
        ensure!(
            !initializers.is_empty(),
            "Model::load requires a concrete kernel parameter initialization plan"
        );
        let mut timer = LoadTimer::start();
        let archive = WeightArchive::open(directory, checkpoint_kind, expected_sha256)?;
        timer.lap(checkpoint_kind, "archive");
        let mut context = LoadContext {
            device: Device::new(topology)?,
            cache: ParameterCache {
                checkpoint_sha256: archive.checkpoint_sha256().into(),
                entries: BTreeMap::new(),
                stats: CacheStats::default(),
            },
            archive,
        };
        timer.lap(checkpoint_kind, "device");
        for (i, init) in initializers.iter().enumerate() {
            init(&mut context).await?;
            timer.lap(checkpoint_kind, format_args!("init{i}"));
        }
        ensure!(
            !context.cache.is_empty(),
            "kernel initialization plan uploaded no parameters"
        );
        let weight_manifest = context.archive.manifest.clone();
        Ok(Self {
            device: Some(context.device),
            device_group: Arc::new(()),
            cache: context.cache,
            weight_manifest,
        })
    }
    pub fn parts(&mut self) -> (&mut Device, &ParameterCache) {
        self.try_parts().expect(
            "inactive sibling Model: call swap_active_device before borrowing its launch context",
        )
    }
    pub fn try_parts(&mut self) -> Result<(&mut Device, &ParameterCache)> {
        let device = self.device.as_mut().ok_or_else(|| {
            eyre::eyre!(
                "inactive sibling Model; swap_active_device from the active checkpoint first"
            )
        })?;
        Ok((device, &self.cache))
    }
    pub fn has_active_device(&self) -> bool {
        self.device.is_some()
    }
    /// Move the one physical launch context between caches of the same load_sibling group.
    pub fn swap_active_device(&mut self, sibling: &mut Self) -> Result<()> {
        ensure!(
            Arc::ptr_eq(&self.device_group, &sibling.device_group),
            "cannot swap devices between unrelated Model groups"
        );
        ensure!(
            self.device.is_some() != sibling.device.is_some(),
            "a sibling swap requires exactly one active device"
        );
        std::mem::swap(&mut self.device, &mut sibling.device);
        Ok(())
    }
    pub fn activate_sibling<'a>(&'a mut self, sibling: &'a mut Self) -> Result<ActiveSibling<'a>> {
        ensure!(
            self.has_active_device(),
            "scoped activation requires the active owner"
        );
        self.swap_active_device(sibling)?;
        Ok(ActiveSibling {
            home: self,
            active: sibling,
        })
    }
    /// Initialize a distinct checkpoint cache on this Model's physical device; the sibling starts inactive.
    pub async fn load_sibling(
        &mut self,
        directory: impl AsRef<Path>,
        checkpoint_kind: &str,
        expected_sha256: &str,
        initializers: &[Initializer],
    ) -> Result<Self> {
        ensure!(
            self.has_active_device(),
            "load_sibling requires the active Model"
        );
        ensure!(
            !initializers.is_empty(),
            "load_sibling requires concrete initializers"
        );
        let mut timer = LoadTimer::start();
        let archive = WeightArchive::open(directory, checkpoint_kind, expected_sha256)?;
        timer.lap(checkpoint_kind, "archive");
        let device_group = Arc::clone(&self.device_group);
        let device = self.device.take().expect("active device checked above");
        let mut loan = DeviceLoan {
            home: &mut self.device,
            context: Some(LoadContext {
                device,
                cache: ParameterCache {
                    checkpoint_sha256: archive.checkpoint_sha256().into(),
                    entries: BTreeMap::new(),
                    stats: CacheStats::default(),
                },
                archive,
            }),
        };
        for (i, init) in initializers.iter().enumerate() {
            init(loan.context.as_mut().expect("live device loan")).await?;
            timer.lap(checkpoint_kind, format_args!("init{i}"));
        }
        let context = loan.context.as_mut().expect("live device loan");
        ensure!(
            !context.cache.is_empty(),
            "sibling initialization uploaded no parameters"
        );
        let weight_manifest = context.archive.manifest.clone();
        let empty = ParameterCache {
            checkpoint_sha256: context.cache.checkpoint_sha256.clone(),
            entries: BTreeMap::new(),
            stats: CacheStats::default(),
        };
        let cache = std::mem::replace(&mut context.cache, empty);
        drop(loan); // Restore the original device before publishing the sibling.
        Ok(Self {
            device: None,
            device_group,
            cache,
            weight_manifest,
        })
    }
    pub fn parameters(&self) -> &ParameterCache {
        &self.cache
    }
}

pub struct ActiveSibling<'a> {
    home: &'a mut Model,
    active: &'a mut Model,
}
impl ActiveSibling<'_> {
    pub fn model(&mut self) -> &mut Model {
        self.active
    }
}
impl Drop for ActiveSibling<'_> {
    fn drop(&mut self) {
        if self.home.device.is_none() {
            self.home.device = self.active.device.take();
        }
    }
}

struct DeviceLoan<'a> {
    home: &'a mut Option<Device>,
    context: Option<LoadContext>,
}
impl Drop for DeviceLoan<'_> {
    fn drop(&mut self) {
        if let Some(context) = self.context.take() {
            let LoadContext { device, .. } = context;
            *self.home = Some(device);
        }
    }
}
