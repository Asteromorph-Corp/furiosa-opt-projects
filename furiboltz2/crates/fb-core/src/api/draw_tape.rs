//! Immutable validation draws: a safetensors file per seed and a `manifest.json` with each file's hash and shapes.
use eyre::{Result, ensure};
use safetensors::{Dtype, SafeTensors};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};
use crate::host::digest::sha256_hex;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PredictionProfile {
    #[default]
    Production,
    Validation,
}
impl PredictionProfile {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Production => "production",
            Self::Validation => "validation",
        }
    }
}
impl std::str::FromStr for PredictionProfile {
    type Err = eyre::Report;
    fn from_str(value: &str) -> Result<Self> {
        match value {
            "production" => Ok(Self::Production),
            "validation" => Ok(Self::Validation),
            _ => eyre::bail!("profile must be production or validation"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct DrawTape {
    file: PathBuf,
    manifest: PathBuf,
    sha256: String,
    manifest_sha256: String,
    seed: u64,
    atoms: usize,
    steps: usize,
    tensors: Arc<BTreeMap<String, Vec<f32>>>,
    fk: Option<Arc<FkDraws>>,
}
#[derive(Clone, Debug)]
pub struct FkDraws {
    pub samples: usize,
    pub particles: usize,
    pub interval: usize,
    pub events: Vec<ResampleEvent>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Structure,
    Population,
    Fk,
}
fn bounded(path: &Path, maximum: u64) -> Result<Vec<u8>> {
    ensure!(
        fs::metadata(path)?.len() <= maximum,
        "draw tape/manifest exceeds size limit"
    );
    let bytes = fs::read(path)?;
    ensure!(
        bytes.len() as u64 <= maximum,
        "draw tape/manifest exceeds size limit"
    );
    Ok(bytes)
}
impl DrawTape {
    /// A schema-1 structure tape, or a schema-2 FK steering tape (`fk()`; its arrays hold M chains' rows).
    pub fn load(file: impl AsRef<Path>) -> Result<Self> {
        let file = file.as_ref();
        let manifest = file.canonicalize()?.parent().unwrap().join("manifest.json");
        let m: Value = serde_json::from_slice(&bounded(&manifest, 1 << 20)?)?;
        if m["schema"] == 2 {
            let t = FkDrawTape::load(file)?;
            let mut d = t.inner.clone();
            d.fk = Some(Arc::new(FkDraws {
                samples: t.samples,
                particles: t.particles,
                interval: t.interval,
                events: t.events.as_ref().clone(),
            }));
            return Ok(d);
        }
        Ok(Self::load_mode(file, Kind::Structure)?.0)
    }
    pub fn fk(&self) -> Option<&FkDraws> {
        self.fk.as_deref()
    }
    /// Also returns the manifest and, for FK tapes, the I32 resampling tensors (`resample_step`, `resample_index`).
    fn load_mode(
        file: impl AsRef<Path>,
        kind: Kind,
    ) -> Result<(Self, Value, BTreeMap<String, Vec<i32>>)> {
        let population = kind == Kind::Population;
        let candidate = if population {
            json!("population")
        } else {
            json!(0)
        };
        let candidate_label = if population { "population" } else { "0" };
        let file = file.as_ref().canonicalize()?;
        let manifest = file.parent().unwrap().join("manifest.json");
        let mbytes = bounded(&manifest, 1 << 20)?;
        let m: Value = serde_json::from_slice(&mbytes)?;
        let fk = &m["fk"];
        let multiplicity = match kind {
            Kind::Structure => 1,
            Kind::Population => 5,
            Kind::Fk => {
                let extent = |key: &str| {
                    fk[key]
                        .as_u64()
                        .filter(|v| (1..=16).contains(v))
                        .map(|v| v as usize)
                };
                let (samples, particles) =
                    extent("samples").zip(extent("particles")).ok_or_else(|| {
                        eyre::eyre!("FK tape samples/particles missing or out of bounds")
                    })?;
                ensure!(
                    particles >= 2
                        && extent("resampling_interval").is_some()
                        && m["pass_kind"] == "structure",
                    "FK tape particles/interval/stage differs"
                );
                samples * particles
            }
        };
        let schema = if kind == Kind::Fk { 2 } else { 1 };
        ensure!(
            m["schema"] == schema
                && m["candidate"] == candidate
                && m["multiplicity"] == multiplicity,
            "draw tape stage/candidate/multiplicity differs"
        );
        ensure!(
            !population || m["pass_kind"] == "affinity",
            "population tape must be affinity stage"
        );
        let atoms = m["atoms"]
            .as_u64()
            .ok_or_else(|| eyre::eyre!("tape atom extent missing"))? as usize;
        let steps = m["steps"]
            .as_u64()
            .ok_or_else(|| eyre::eyre!("tape step extent missing"))? as usize;
        ensure!(
            (1..=16384).contains(&atoms) && (2..=256).contains(&steps),
            "draw tape extents outside supported bounds"
        );
        let bytes = bounded(&file, 64 << 20)?;
        let (_, metadata) = SafeTensors::read_metadata(&bytes)?;
        let metadata = metadata
            .metadata()
            .as_ref()
            .ok_or_else(|| eyre::eyre!("draw tape seed metadata missing"))?;
        let seed: u64 = metadata
            .get("seed")
            .ok_or_else(|| eyre::eyre!("draw tape seed missing"))?
            .parse()?;
        ensure!(
            metadata.get("candidate").map(String::as_str) == Some(candidate_label),
            "draw tape candidate metadata differs"
        );
        let entry = &m["seeds"][seed.to_string()];
        ensure!(
            entry["file"].as_str() == file.file_name().and_then(|s| s.to_str()),
            "draw tape filename differs from manifest"
        );
        let sha256 = sha256_hex(&bytes);
        ensure!(
            entry["sha256"].as_str() == Some(sha256.as_str()),
            "draw tape SHA-256 mismatch"
        );
        let shapes = [
            ("init_normal", vec![multiplicity, atoms, 3]),
            ("quaternion_normal", vec![steps, multiplicity, 4]),
            ("rotation", vec![steps, multiplicity, 3, 3]),
            ("translation_normal", vec![steps, multiplicity, 1, 3]),
            ("eps_normal", vec![steps, multiplicity, atoms, 3]),
        ];
        let indices = if kind == Kind::Fk {
            ["resample_step", "resample_index"].as_slice()
        } else {
            &[]
        };
        let st = SafeTensors::deserialize(&bytes)?;
        ensure!(
            st.len() == shapes.len() + indices.len()
                && entry["shapes"]
                    .as_object()
                    .is_some_and(|s| s.len() == shapes.len() + indices.len()),
            "draw tape tensor inventory differs"
        );
        let mut index = BTreeMap::new();
        for &name in indices {
            let t = st.tensor(name)?;
            ensure!(
                t.dtype() == Dtype::I32 && entry["shapes"][name] == json!(t.shape()),
                "draw tape dtype/shape differs for {name}"
            );
            index.insert(
                name.to_string(),
                t.data()
                    .chunks_exact(4)
                    .map(|x| i32::from_le_bytes(x.try_into().unwrap()))
                    .collect(),
            );
        }
        let mut tensors = BTreeMap::new();
        for (name, shape) in shapes {
            let t = st.tensor(name)?;
            ensure!(
                t.dtype() == Dtype::F32
                    && t.shape() == shape.as_slice()
                    && entry["shapes"][name] == json!(shape),
                "draw tape dtype/shape differs for {name}"
            );
            let values: Vec<f32> = t
                .data()
                .chunks_exact(4)
                .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
                .collect();
            ensure!(
                values.iter().all(|x| x.is_finite()),
                "nonfinite draw tape value: {name}"
            );
            tensors.insert(name.to_string(), values);
        }
        Ok((
            Self {
                file,
                manifest,
                sha256,
                manifest_sha256: sha256_hex(&mbytes),
                seed,
                atoms,
                steps,
                tensors: Arc::new(tensors),
                fk: None,
            },
            m,
            index,
        ))
    }
    pub fn verify(&self) -> Result<()> {
        ensure!(
            sha256_hex(&bounded(&self.file, 64 << 20)?) == self.sha256,
            "draw tape changed after loading"
        );
        ensure!(
            sha256_hex(&bounded(&self.manifest, 1 << 20)?) == self.manifest_sha256,
            "draw tape manifest changed after loading"
        );
        Ok(())
    }
    pub fn seed(&self) -> u64 {
        self.seed
    }
    pub fn atoms_up(&self) -> usize {
        self.atoms
    }
    pub fn steps(&self) -> usize {
        self.steps
    }
    pub fn initial_noise(&self) -> &[f32] {
        &self.tensors["init_normal"]
    }
    pub fn rotations(&self) -> &[f32] {
        &self.tensors["rotation"]
    }
    pub fn translations(&self) -> &[f32] {
        &self.tensors["translation_normal"]
    }
    pub fn eps(&self) -> &[f32] {
        &self.tensors["eps_normal"]
    }
    pub fn receipt(&self) -> Value {
        if let Some(fk) = &self.fk {
            return json!({"schema":"furiboltz.fk-draw-tape.v1","file":self.file,"sha256":self.sha256,
                "manifest":self.manifest,"manifest_sha256":self.manifest_sha256,"seed":self.seed,"candidate":0,
                "samples":fk.samples,"particles":fk.particles,"resampling_interval":fk.interval,
                "multiplicity":fk.samples*fk.particles,"atoms":self.atoms,"steps":self.steps,
                "resample_steps":fk.events.iter().map(|e| e.step).collect::<Vec<_>>(),"validation_only":true});
        }
        json!({"schema":"furiboltz.draw-tape.v1","file":self.file,"sha256":self.sha256,
            "manifest":self.manifest,"manifest_sha256":self.manifest_sha256,"seed":self.seed,
            "candidate":0,"multiplicity":1,"atoms":self.atoms,"steps":self.steps,"validation_only":true})
    }
}

#[derive(Clone, Debug)]
pub struct AffinityDrawTape {
    inner: DrawTape,
}
#[derive(Clone, Debug)]
pub struct CandidateDraws {
    init: Vec<f32>,
    rot: Vec<f32>,
    trans: Vec<f32>,
    eps: Vec<f32>,
}
impl CandidateDraws {
    pub fn initial_noise(&self) -> &[f32] {
        &self.init
    }
    pub fn rotations(&self) -> &[f32] {
        &self.rot
    }
    pub fn translations(&self) -> &[f32] {
        &self.trans
    }
    pub fn eps(&self) -> &[f32] {
        &self.eps
    }
}
impl AffinityDrawTape {
    pub fn load(file: impl AsRef<Path>) -> Result<Self> {
        Ok(Self {
            inner: DrawTape::load_mode(file, Kind::Population)?.0,
        })
    }
    pub fn verify(&self) -> Result<()> {
        self.inner.verify()
    }
    pub fn seed(&self) -> u64 {
        self.inner.seed()
    }
    pub fn atoms_up(&self) -> usize {
        self.inner.atoms_up()
    }
    pub fn steps(&self) -> usize {
        self.inner.steps()
    }
    pub fn multiplicity(&self) -> usize {
        5
    }
    /// Lossless strided extraction only: no regeneration, sorting or RNG draws.
    pub fn candidate(&self, index: usize) -> Result<CandidateDraws> {
        ensure!(index < 5, "affinity candidate must be in0..5");
        let a = self.atoms_up() * 3;
        let select = |name: &str, width: usize| -> Vec<f32> {
            let data = &self.inner.tensors[name];
            let mut out = Vec::with_capacity(self.steps() * width);
            for step in 0..self.steps() {
                let start = (step * 5 + index) * width;
                out.extend_from_slice(&data[start..start + width]);
            }
            out
        };
        Ok(CandidateDraws {
            init: self.inner.tensors["init_normal"][index * a..(index + 1) * a].to_vec(),
            rot: select("rotation", 9),
            trans: select("translation_normal", 3),
            eps: select("eps_normal", a),
        })
    }
    pub fn receipt(&self) -> Value {
        let t = &self.inner;
        json!({"schema":"furiboltz.affinity-draw-tape.v1","file":t.file,"sha256":t.sha256,
            "manifest":t.manifest,"manifest_sha256":t.manifest_sha256,"seed":t.seed,
            "pass_kind":"affinity","candidate":"population","multiplicity":5,"atoms":t.atoms,"steps":t.steps,"validation_only":true})
    }
}

/// FK steering (`--use_potentials`) structure draws, tape schema 2: M = samples·particles chains in upstream's row
/// order (chain s·P + p). Event e at `step` makes chain j the old chain `parents[j]`; the last event keeps one chain
/// per sample.
#[derive(Clone, Debug)]
pub struct FkDrawTape {
    inner: DrawTape,
    samples: usize,
    particles: usize,
    interval: usize,
    events: Arc<Vec<ResampleEvent>>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResampleEvent {
    pub step: usize,
    pub parents: Vec<usize>,
}
impl FkDrawTape {
    pub fn load(file: impl AsRef<Path>) -> Result<Self> {
        let (inner, m, index) = DrawTape::load_mode(file, Kind::Fk)?;
        let field = |key: &str| m["fk"][key].as_u64().unwrap() as usize;
        let (samples, particles, interval) = (
            field("samples"),
            field("particles"),
            field("resampling_interval"),
        );
        let (steps, local) = (&index["resample_step"], &index["resample_index"]);
        let n = steps.len();
        ensure!(
            (1..=inner.steps).contains(&n) && local.len() == n * samples * particles,
            "FK tape event extents differ"
        );
        let mut events = Vec::with_capacity(n);
        for (e, &step) in steps.iter().enumerate() {
            let last = e + 1 == n;
            let step = usize::try_from(step)
                .ok()
                .filter(|&k| {
                    k < inner.steps
                        && events.last().is_none_or(|p: &ResampleEvent| p.step < k)
                        && if last {
                            k + 1 == inner.steps
                        } else {
                            k % interval == 0 && k + 1 < inner.steps
                        }
                })
                .ok_or_else(|| {
                    eyre::eyre!("FK tape resampling step {step} out of order or off the interval")
                })?;
            let keep = if last { 1 } else { particles };
            let mut parents = Vec::with_capacity(samples * keep);
            for s in 0..samples {
                let row = &local[(e * samples + s) * particles..][..particles];
                ensure!(
                    row[keep..].iter().all(|&i| i == -1),
                    "FK tape event {step}: padding differs"
                );
                for &i in &row[..keep] {
                    ensure!(
                        (0..particles as i32).contains(&i),
                        "FK tape event {step}: index {i} outside 0..{particles}"
                    );
                    parents.push(s * particles + i as usize);
                }
            }
            events.push(ResampleEvent { step, parents });
        }
        Ok(Self {
            inner,
            samples,
            particles,
            interval,
            events: Arc::new(events),
        })
    }
    pub fn verify(&self) -> Result<()> {
        self.inner.verify()
    }
    pub fn seed(&self) -> u64 {
        self.inner.seed()
    }
    pub fn atoms_up(&self) -> usize {
        self.inner.atoms_up()
    }
    pub fn steps(&self) -> usize {
        self.inner.steps()
    }
    pub fn samples(&self) -> usize {
        self.samples
    }
    pub fn particles(&self) -> usize {
        self.particles
    }
    pub fn resampling_interval(&self) -> usize {
        self.interval
    }
    /// `[M, atoms, 3]`.
    pub fn initial_noise(&self) -> &[f32] {
        self.inner.initial_noise()
    }
    /// `[steps, M, 3, 3]`.
    pub fn rotations(&self) -> &[f32] {
        self.inner.rotations()
    }
    /// `[steps, M, 1, 3]`.
    pub fn translations(&self) -> &[f32] {
        self.inner.translations()
    }
    /// `[steps, M, atoms, 3]`.
    pub fn eps(&self) -> &[f32] {
        self.inner.eps()
    }
    pub fn events(&self) -> &[ResampleEvent] {
        &self.events
    }
    pub fn receipt(&self) -> Value {
        let t = &self.inner;
        json!({"schema":"furiboltz.fk-draw-tape.v1","file":t.file,"sha256":t.sha256,
            "manifest":t.manifest,"manifest_sha256":t.manifest_sha256,"seed":t.seed,"candidate":0,
            "samples":self.samples,"particles":self.particles,"resampling_interval":self.interval,
            "multiplicity":self.samples*self.particles,"atoms":t.atoms,"steps":t.steps,
            "resample_steps":self.events.iter().map(|e| e.step).collect::<Vec<_>>(),"validation_only":true})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::PredictOptions;
    use safetensors::tensor::TensorView;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Fixture {
        root: PathBuf,
        file: PathBuf,
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }
    type Tensor = (&'static str, Dtype, Vec<usize>, Vec<u8>);

    fn draws(rows: usize, steps: usize, value: impl Fn(&str, usize) -> f32) -> Vec<Tensor> {
        [
            ("init_normal", vec![rows, 2, 3]),
            ("quaternion_normal", vec![steps, rows, 4]),
            ("rotation", vec![steps, rows, 3, 3]),
            ("translation_normal", vec![steps, rows, 1, 3]),
            ("eps_normal", vec![steps, rows, 2, 3]),
        ]
        .into_iter()
        .map(|(name, shape)| {
            let count = shape.iter().product();
            let bytes = (0..count)
                .flat_map(|i| value(name, i).to_le_bytes())
                .collect();
            (name, Dtype::F32, shape, bytes)
        })
        .collect()
    }
    fn write(candidate: &str, mut manifest: Value, tensors: Vec<Tensor>) -> Fixture {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "draw-tape-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        let views = tensors.iter().map(|(name, dtype, shape, bytes)| {
            (
                *name,
                TensorView::new(*dtype, shape.clone(), bytes).unwrap(),
            )
        });
        let metadata = HashMap::from([
            ("seed".to_string(), "6".to_string()),
            ("candidate".to_string(), candidate.to_string()),
        ]);
        let bytes = safetensors::serialize(views, &Some(metadata)).unwrap();
        let file = root.join("seed6.safetensors");
        fs::write(&file, &bytes).unwrap();
        let shapes: serde_json::Map<String, Value> = tensors
            .iter()
            .map(|(name, _, shape, _)| (name.to_string(), json!(shape)))
            .collect();
        manifest["seeds"] =
            json!({"6": {"file": "seed6.safetensors", "sha256": sha256_hex(&bytes), "shapes": shapes}});
        fs::write(root.join("manifest.json"), manifest.to_string()).unwrap();
        Fixture { root, file }
    }
    fn structure_tape(nonfinite: bool) -> Fixture {
        let value = |name: &str, i: usize| {
            if nonfinite && name == "eps_normal" && i == 0 {
                f32::NAN
            } else {
                0.25
            }
        };
        let manifest =
            json!({"schema": 1, "candidate": 0, "multiplicity": 1, "atoms": 2, "steps": 4});
        write("0", manifest, draws(1, 4, value))
    }
    fn affinity_tape() -> Fixture {
        let manifest = json!({"schema": 1, "pass_kind": "affinity", "candidate": "population",
            "multiplicity": 5, "atoms": 2, "steps": 4});
        write("population", manifest, draws(5, 4, |_, i| i as f32))
    }
    fn fk_tape(steps: &[i32], index: &[i32], schema: u64) -> Fixture {
        let ints = |v: &[i32]| v.iter().flat_map(|x| x.to_le_bytes()).collect();
        let mut tensors = draws(3, 7, |_, i| i as f32);
        tensors.push(("resample_step", Dtype::I32, vec![steps.len()], ints(steps)));
        tensors.push((
            "resample_index",
            Dtype::I32,
            vec![steps.len(), 1, 3],
            ints(index),
        ));
        let manifest = json!({"schema": schema, "pass_kind": "structure", "candidate": 0, "multiplicity": 3,
            "fk": {"samples": 1, "particles": 3, "resampling_interval": 3}, "atoms": 2, "steps": 7});
        write("0", manifest, tensors)
    }
    fn options(tape: DrawTape) -> PredictOptions {
        PredictOptions {
            profile: PredictionProfile::Validation,
            draw_tape: Some(tape),
            sampling_steps: 4,
            seed: Some(6),
            ..Default::default()
        }
    }

    #[test]
    fn affinity_tape_yields_each_candidates_draws_in_step_order() -> Result<()> {
        let f = affinity_tape();
        assert!(DrawTape::load(&f.file).is_err());
        let tape = AffinityDrawTape::load(&f.file)?;
        assert_eq!(tape.multiplicity(), 5);
        for index in 0..5 {
            let c = tape.candidate(index)?;
            let init: Vec<f32> = (index * 6..(index + 1) * 6).map(|i| i as f32).collect();
            assert_eq!(c.initial_noise(), init.as_slice());
            // Arrays are step-major, `[steps, 5, width]`: candidate `index` takes row `index` of every step.
            for (values, width) in [(c.rotations(), 9), (c.translations(), 3), (c.eps(), 6)] {
                let expected: Vec<f32> = (0..4)
                    .flat_map(|step| {
                        ((step * 5 + index) * width..(step * 5 + index + 1) * width)
                            .map(|i| i as f32)
                    })
                    .collect();
                assert_eq!(values, expected.as_slice());
            }
        }
        assert!(tape.candidate(5).is_err());
        tape.verify()
    }
    #[test]
    fn affinity_tape_needs_five_samples_and_a_structure_tape() -> Result<()> {
        let (structure, affinity) = (structure_tape(false), affinity_tape());
        let mut request = options(DrawTape::load(&structure.file)?);
        request.affinity_draw_tape = Some(AffinityDrawTape::load(&affinity.file)?);
        request.sampling_steps_affinity = 4;
        request.validate()?;
        request.diffusion_samples_affinity = 4;
        assert!(request.validate().is_err());
        request.diffusion_samples_affinity = 5;
        request.draw_tape = None;
        assert!(request.validate().is_err());
        Ok(())
    }
    #[test]
    fn validate_pairs_fk_tapes_with_use_potentials() -> Result<()> {
        let fk = fk_tape(&[0, 3, 6], &[2, 0, 1, 1, 1, 0, 2, -1, -1], 2);
        let mut request = options(DrawTape::load(&fk.file)?);
        request.sampling_steps = 7;
        assert!(request.validate().is_err());
        request.use_potentials = true;
        request.validate()?;
        let plain = structure_tape(false);
        let mut request = options(DrawTape::load(&plain.file)?);
        request.validate()?;
        request.use_potentials = true;
        assert!(request.validate().is_err());
        Ok(())
    }
    #[test]
    fn fk_tape_keeps_upstream_parents_and_rejects_off_schedule_events() -> Result<()> {
        let f = fk_tape(&[0, 3, 6], &[2, 0, 1, 1, 1, 0, 2, -1, -1], 2);
        let tape = FkDrawTape::load(&f.file)?;
        assert!(AffinityDrawTape::load(&f.file).is_err());
        let d = DrawTape::load(&f.file)?;
        assert_eq!(
            d.fk().map(|k| k.events.clone()),
            Some(tape.events().to_vec())
        );
        assert_eq!(d.receipt()["resample_steps"], json!([0, 3, 6]));
        assert_eq!(
            tape.events(),
            &[
                ResampleEvent {
                    step: 0,
                    parents: vec![2, 0, 1]
                },
                ResampleEvent {
                    step: 3,
                    parents: vec![1, 1, 0]
                },
                ResampleEvent {
                    step: 6,
                    parents: vec![2]
                }
            ]
        );
        assert_eq!(
            (tape.samples(), tape.particles(), tape.resampling_interval()),
            (1, 3, 3)
        );
        // M = 3 chains of 2 atoms over 7 steps: [3, 2, 3], [7, 3, 3, 3] and [7, 3, 2, 3].
        assert_eq!(
            (
                tape.initial_noise().len(),
                tape.rotations().len(),
                tape.eps().len()
            ),
            (18, 189, 126)
        );
        assert_eq!(tape.receipt()["resample_steps"], json!([0, 3, 6]));
        tape.verify()?;
        for (steps, index, schema) in [
            (vec![0, 4, 6], vec![2, 0, 1, 1, 1, 0, 2, -1, -1], 2),
            (vec![0, 3, 5], vec![2, 0, 1, 1, 1, 0, 2, -1, -1], 2),
            (vec![3, 0, 6], vec![2, 0, 1, 1, 1, 0, 2, -1, -1], 2),
            (vec![0, 3, 6], vec![3, 0, 1, 1, 1, 0, 2, -1, -1], 2),
            (vec![0, 3, 6], vec![2, 0, 1, 1, 1, 0, 2, 0, -1], 2),
            (vec![0, 6], vec![2, 0, 1, 2, -1, -1], 1),
        ] {
            assert!(
                FkDrawTape::load(&fk_tape(&steps, &index, schema).file).is_err(),
                "{steps:?} {index:?} {schema}"
            );
        }
        assert!(FkDrawTape::load(&structure_tape(false).file).is_err());
        Ok(())
    }
    #[test]
    fn production_rejects_tapes_and_validation_keeps_exact_draw_bytes() -> Result<()> {
        let f = structure_tape(false);
        let tape = DrawTape::load(&f.file)?;
        let mut p = options(tape.clone());
        p.profile = PredictionProfile::Production;
        assert!(p.validate().is_err());
        p.profile = PredictionProfile::Validation;
        p.validate()?;
        assert_eq!(tape.initial_noise(), &[0.25; 6]);
        assert_eq!(tape.rotations().len(), 36);
        assert_eq!(tape.translations().len(), 12);
        assert_eq!(tape.eps().len(), 24);
        assert_eq!(p.to_json()["draw_tape"], tape.receipt());
        assert_eq!(
            PredictOptions::default().profile,
            PredictionProfile::Production
        );
        Ok(())
    }
    #[test]
    fn mismatched_seed_steps_or_multiplicity_are_rejected() -> Result<()> {
        let f = structure_tape(false);
        let p = options(DrawTape::load(&f.file)?);
        for i in 0..3 {
            let mut bad = p.clone();
            match i {
                0 => bad.seed = Some(5),
                1 => bad.sampling_steps = 3,
                _ => bad.diffusion_samples = 2,
            }
            assert!(bad.validate().is_err());
        }
        Ok(())
    }
    #[test]
    fn corrupt_hash_changed_manifest_and_nonfinite_draws_are_rejected() -> Result<()> {
        let f = structure_tape(false);
        let tape = DrawTape::load(&f.file)?;
        let original = fs::read(&f.file)?;
        let mut corrupt = original.clone();
        *corrupt.last_mut().unwrap() ^= 1;
        fs::write(&f.file, corrupt)?;
        assert!(DrawTape::load(&f.file).is_err());
        assert!(tape.verify().is_err());
        fs::write(&f.file, original)?;
        fs::write(f.root.join("manifest.json"), b"{}")?;
        assert!(tape.verify().is_err());
        assert!(DrawTape::load(&structure_tape(true).file).is_err());
        Ok(())
    }
}
