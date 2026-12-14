//! The diffusion module as the pipeline runs it: the conditioning of a pass on the atom path its size takes
//! ([`prepare`]), the pass's guidance ([`preflight`]) and its samples ([`sample`]).
use super::atoms::AtomPath;
use super::precision::{Denoiser, PipelineDenoiser};
use super::sampler::{self, DeviceSchedule, Tape};
use super::scratch::Relabel;
use super::shape::{AtomWindows, ConditionedPair, PairBias, TokenBucket, WindowTokens, Windows8, Windows128};
use super::{Chunked, Conditioning, Diffusion, TrunkOutputs, Unguided, Weights};
use crate::api::{AffinityDrawTape, DrawTape, FeatureBundle};
use fb_k_confidence::samples as select;
use crate::model::atom::{AtomFeatures, TokenFeatures};
use crate::model::{
    input_embedding::{self, EmbeddedState},
    pipeline::{self as p, telemetry},
    runtime::ParameterCache,
    guidance::{
        Guide, GuidanceWindows, Steered,
        steering::{self, FkRun, Steering, SteerInputs},
        tables::GuideFeatures,
    },
    trunk::pipeline::{PairPreparation, TrunkStorage},
};
use eyre::{Result, ensure};
use fb_k_diffusion::sampler::Samples as AtomSamples;
use fb_prim::shape::{SingleState, tokens128, tokens256, tokens512};
use furiosa_opt_std::prelude::*;
use std::cell::RefCell;

type Tokens128 = tokens128::Tokens;
type Tokens256 = tokens256::Tokens;
type Tokens512 = tokens512::Tokens;

/// A prediction's conditioning on the atom path its size takes at precision `D`, with the conditioned pair it keeps.
pub enum Prepared<D: PipelineDenoiser> {
    W8N128(Conditioning<Tokens128, Windows8, D>, ConditionedPair<Tokens128>),
    W128N128(Conditioning<Tokens128, Windows128, D>, ConditionedPair<Tokens128>),
    W128N256(Conditioning<Tokens256, Windows128, D>, ConditionedPair<Tokens256>),
    W128N512(Conditioning<Tokens512, Windows128, D>, ConditionedPair<Tokens512>),
    W128N512S(Conditioning<Tokens512, Chunked, D>, ConditionedPair<Tokens512>),
}

impl<D: PipelineDenoiser> Prepared<D> {
    fn atoms(&self) -> usize {
        match self {
            Self::W8N128(c, _) => c.a_up,
            Self::W128N128(c, _) => c.a_up,
            Self::W128N256(c, _) => c.a_up,
            Self::W128N512(c, _) => c.a_up,
            Self::W128N512S(c, _) => c.a_up,
        }
    }
}

/// The conditioning of bucket `B` on atom path `P` at precision `D`. The trunk's and the input embedder's single
async fn condition_on<
    B: TokenBucket,
    P: AtomPath<B>,
    D: Denoiser<B>,
    S: Relabel<SingleState<B>>,
    E: Relabel<SingleState<B>>,
>(
    device: &mut Device, cache: &ParameterCache, atoms: &AtomFeatures, tokens: &TokenFeatures,
    s_trunk: &RefCell<Option<S>>, s_inputs: &RefCell<Option<E>>, pair: ConditionedPair<B>, bias: PairBias<B>,
) -> Result<(Conditioning<B, P, D>, ConditionedPair<B>)>
where
    SingleState<B>: Relabel<S> + Relabel<E>,
{
    let weights = cache.get::<Weights<B>>(B::SLOT)?;
    let own = D::weights(cache)?;
    let trunk_owner = s_trunk.take().ok_or_else(|| eyre::eyre!("trunk s owner checked out"))?;
    let inputs_owner = s_inputs.take().ok_or_else(|| eyre::eyre!("s_inputs owner checked out"))?;
    let trunk =
        TrunkOutputs { s_trunk: unsafe { trunk_owner.relabel() }, s_inputs: unsafe { inputs_owner.relabel() }, pair };
    let (conditioning, trunk) = Diffusion { weights }.condition::<P, D>(device, own, atoms, tokens, trunk, bias).await?;
    s_trunk.replace(Some(unsafe { trunk.s_trunk.relabel() }));
    s_inputs.replace(Some(unsafe { trunk.s_inputs.relabel() }));
    Ok((conditioning, trunk.pair))
}

/// The diffusion module's conditioning of a pass on the atom path its size takes.
pub async fn prepare<D: PipelineDenoiser>(
    d: &mut Device, cache: &ParameterCache, f: &FeatureBundle, embedded: &EmbeddedState, trunk: &TrunkStorage,
    pair: PairPreparation, affinity: bool,
) -> Result<Prepared<D>> {
    let (af, tf) = input_embedding::unpack_features(f, affinity)?;
    let (atoms, tokens) = (af.a_up, tf.n);
    Ok(match (trunk, embedded, pair) {
        (TrunkStorage::N128(ts), EmbeddedState::W8N128(e), PairPreparation::N128(pp))
            if Diffusion::<Tokens128>::fits::<Windows8>(atoms, tokens) =>
        {
            let (c, z) =
                condition_on::<_, Windows8, D, _, _>(d, cache, &af, &tf, &ts.s, &e.s_inputs, pp.pair, pp.token_bias)
                    .await?;
            Prepared::W8N128(c, z)
        }
        (TrunkStorage::N128(ts), EmbeddedState::W128N128(e), PairPreparation::N128(pp)) => {
            let (c, z) =
                condition_on::<_, Windows128, D, _, _>(d, cache, &af, &tf, &ts.s, &e.s_inputs, pp.pair, pp.token_bias)
                    .await?;
            Prepared::W128N128(c, z)
        }
        (TrunkStorage::N256(ts), EmbeddedState::N256(e), PairPreparation::N256(pp)) => {
            let (c, z) =
                condition_on::<_, Windows128, D, _, _>(d, cache, &af, &tf, &ts.s, &e.s_inputs, pp.pair, pp.token_bias)
                    .await?;
            Prepared::W128N256(c, z)
        }
        (TrunkStorage::N512(ts), EmbeddedState::N512(e), PairPreparation::N512(pp))
            if Diffusion::<Tokens512>::fits::<Windows128>(atoms, tokens) =>
        {
            let (c, z) =
                condition_on::<_, Windows128, D, _, _>(d, cache, &af, &tf, &ts.s, &e.s_inputs, pp.pair, pp.token_bias)
                    .await?;
            Prepared::W128N512(c, z)
        }
        (TrunkStorage::N512(ts), EmbeddedState::N512(e), PairPreparation::N512(pp)) => {
            let (c, z) =
                condition_on::<_, Chunked, D, _, _>(d, cache, &af, &tf, &ts.s, &e.s_inputs, pp.pair, pp.token_bias)
                    .await?;
            Prepared::W128N512S(c, z)
        }
        _ => {
            return Err(p::NotYetOnDevice::new(
                p::StageId::Sampler,
                "trunk/input-embedding/pair buckets outside the denoiser adapter (n128 w8/w128, n256 w128, n512 w128/streamed)",
            )
            .into());
        }
    })
}

/// A pass's guidance: upstream's default contact and template guidance, or `--use_potentials` steering (physical
/// guidance and FK resampling, which also carries the contact potential).
enum PassGuidance {
    Contacts(Option<GuideFeatures>),
    Potentials(SteerInputs),
}

fn chunked(atoms: usize) -> bool {
    !Diffusion::<Tokens512>::fits::<Windows128>(atoms.div_ceil(32) * 32, 0)
}

/// A pass's guidance inputs, or the error for a pass this sampler cannot run; called before trunk work and in `run`.
/// Contact guidance acts only through forced contact or pocket pairs and forced templates; without them it is a no-op.
fn pass_guidance(f: &FeatureBundle, pass: &p::PassOptions) -> Result<PassGuidance> {
    ensure!((2..=256).contains(&pass.sampling_steps), "sampling steps must be 2..=256 (steps = 1 is NaN upstream)");
    ensure!((1..=16).contains(&pass.samples), "1..=16 candidates per pass");
    if !pass.physical_guidance {
        return Ok(PassGuidance::Contacts(pass_contacts(f, pass)?));
    }
    let refuse = |why: String| -> eyre::Report { p::NotYetOnDevice::new(p::StageId::Sampler, why).into() };
    ensure!(pass.samples * steering::PARTICLES <= 16, "--use_potentials: at most 5 samples (3 FK particles each)");
    if !matches!(crate::model::guidance::tables::template_ref(f), Ok(None)) {
        return Err(refuse(
            "a forced template with --use_potentials (TemplateReferencePotential inside FK steering)".into(),
        ));
    }
    if chunked(f.lengths.physical_atoms) {
        return Err(refuse("--use_potentials on the streamed > 4096-atom path".into()));
    }
    let inputs = SteerInputs::from_bundle(f).map_err(|e| refuse(format!("--use_potentials inputs: {e}")))?;
    Steering::check(&inputs).map_err(|e| refuse(e.to_string()))?;
    Ok(PassGuidance::Potentials(inputs))
}

fn pass_contacts(f: &FeatureBundle, pass: &p::PassOptions) -> Result<Option<GuideFeatures>> {
    if !pass.contact_guidance {
        return Ok(None);
    }
    // FURIBOLTZ_CONTACT_GUIDANCE=0 runs the sampler unguided, as upstream with `contact_guidance_update = False`.
    match std::env::var("FURIBOLTZ_CONTACT_GUIDANCE").as_deref() {
        Err(_) | Ok("1") => {}
        Ok("0") => {
            eprintln!(
                "furiboltz: contact/template guidance off (FURIBOLTZ_CONTACT_GUIDANCE=0); the sampler runs unguided"
            );
            return Ok(None);
        }
        Ok(v) => eyre::bail!("FURIBOLTZ_CONTACT_GUIDANCE must be 0 or 1 (got {v:?})"),
    }
    let template = crate::model::guidance::tables::template_ref(f)
        .map_err(|e| p::NotYetOnDevice::new(p::StageId::Sampler, format!("forced template guidance: {e}")))?;
    let contacts = crate::model::guidance::tables::contact_features(f)?;
    if contacts.is_none() && template.is_none() {
        return Ok(None);
    }
    if contacts.is_some() && template.is_some() {
        // Joint contact and template guidance is not supported.
        return Err(p::NotYetOnDevice::new(
            p::StageId::Sampler,
            "a forced template together with forced contacts (joint guidance not verified)",
        )
        .into());
    }
    if chunked(f.lengths.physical_atoms) {
        return Err(
            p::NotYetOnDevice::new(p::StageId::Sampler, "contact guidance on the streamed > 4096-atom path").into()
        );
    }
    Ok(Some(GuideFeatures { contacts, template }))
}

pub(crate) struct Draws<'a> {
    pub(crate) pass: &'a p::PassOptions,
    pub(crate) params: sampler::Params,
    pub(crate) validation: &'a Option<crate::api::DrawTape>,
    pub(crate) population: &'a Option<crate::api::AffinityDrawTape>,
}

impl Draws<'_> {
    pub(crate) fn tapes(&self, atoms_up: usize) -> Result<Vec<Tape>> {
        let (pass, count, steps) = (self.pass, self.pass.samples, self.pass.sampling_steps);
        let (init_sigma, schedule) = sampler::boltz2_schedule(steps, &self.params);
        if let Some(tape) = self.validation {
            ensure!(
                count == 1 && tape.seed() == pass.seed && tape.atoms_up() == atoms_up && tape.steps() == steps,
                "validation draw-tape extent/seed mismatch"
            );
            return Ok(vec![Tape {
                samples: 1,
                atoms_up,
                steps,
                init_sigma,
                init: tape.initial_noise().to_vec(),
                rot: tape.rotations().to_vec(),
                trans: tape.translations().to_vec(),
                eps: tape.eps().to_vec(),
                schedule,
            }]);
        }
        if let Some(tape) = self.population {
            ensure!(
                matches!(pass.kind, p::PassKind::Affinity)
                    && count == 5
                    && tape.multiplicity() == 5
                    && tape.seed() == pass.seed
                    && tape.atoms_up() == atoms_up
                    && tape.steps() == steps,
                "AFF population tape stage/seed/extent differs"
            );
            return (0..count)
                .map(|index| {
                    let draws = tape.candidate(index)?;
                    Ok(Tape {
                        samples: 1,
                        atoms_up,
                        steps,
                        init_sigma,
                        init: draws.initial_noise().to_vec(),
                        rot: draws.rotations().to_vec(),
                        trans: draws.translations().to_vec(),
                        eps: draws.eps().to_vec(),
                        schedule: schedule.clone(),
                    })
                })
                .collect();
        }
        Ok((0..count)
            .map(|s| {
                sampler::draw_tape(
                    pass.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ s as u64,
                    atoms_up,
                    steps,
                    &self.params,
                )
            })
            .collect())
    }

    /// FK steering's M = S · P chain tapes: chain `c` takes row `c` of every array of an FK validation tape.
    pub(crate) fn steering_tapes(
        &self,
        atoms_up: usize,
    ) -> Result<(Vec<Tape>, Option<Vec<crate::api::ResampleEvent>>)> {
        let (pass, count, n) = (self.pass, self.pass.samples, self.pass.sampling_steps);
        let chains = count * steering::PARTICLES;
        let Some(tape) = self.validation else {
            let tapes = (0..chains)
                .map(|c| {
                    let seed = pass.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (0xF00D_0000 + c as u64);
                    sampler::draw_tape(seed, atoms_up, n, &self.params)
                })
                .collect();
            return Ok((tapes, None));
        };
        let fk =
            tape.fk().ok_or_else(|| eyre::eyre!("--use_potentials validation needs an FK (schema-2) draw tape"))?;
        ensure!(
            fk.samples == count
                && fk.particles == steering::PARTICLES
                && tape.seed() == pass.seed
                && tape.atoms_up() == atoms_up
                && tape.steps() == n,
            "FK validation draw-tape extent/seed mismatch"
        );
        let (init_sigma, schedule) = sampler::boltz2_schedule(n, &self.params);
        let a3 = atoms_up * 3;
        let rows = |v: &[f32], w: usize, c: usize| -> Vec<f32> {
            (0..n).flat_map(|k| v[(k * chains + c) * w..(k * chains + c + 1) * w].to_vec()).collect()
        };
        let tapes = (0..chains)
            .map(|c| Tape {
                samples: 1,
                atoms_up,
                steps: n,
                init_sigma,
                init: tape.initial_noise()[c * a3..(c + 1) * a3].to_vec(),
                rot: rows(tape.rotations(), 9, c),
                trans: rows(tape.translations(), 3, c),
                eps: rows(tape.eps(), a3, c),
                schedule: schedule.clone(),
            })
            .collect();
        Ok((tapes, Some(fk.events.clone())))
    }
}

/// The samples of a pass at precision `D` on a target that fits one window set: unguided, guided or steered.
async fn sample_in_bucket<B: TokenBucket, W: WindowTokens<B> + GuidanceWindows, D: Denoiser<B>>(
    device: &mut Device, cache: &ParameterCache, conditioning: &Conditioning<B, W, D>, draws: &Draws<'_>,
    guidance: PassGuidance, out: select::SampleCoordinates,
) -> Result<(u64, select::SampleCoordinates)> {
    let weights = cache.get::<Weights<B>>(B::SLOT)?;
    let own = D::weights(cache)?;
    let diffusion = Diffusion { weights };
    let (pass, a_up) = (draws.pass, conditioning.a_up);
    let schedule = DeviceSchedule::<B, D>::new(device, pass.sampling_steps, &draws.params, own).await?;
    let mut samples: AtomSamples<<W as AtomWindows>::Atoms> = unsafe { out.relabel() };
    let slots: Vec<usize> = (0..pass.samples).collect();
    let bytes = match guidance {
        PassGuidance::Potentials(inputs) => {
            ensure!(inputs.a_up == a_up, "potentials atom rows ({}) differ from the sampler's ({a_up})", inputs.a_up);
            let (tapes, taped) = draws.steering_tapes(a_up)?;
            let mut steering = Steering::new(device, inputs).await?;
            let mut run = FkRun::new(pass.samples, a_up, taped, pass.seed);
            let mut hook = Steered::new(&mut steering, &mut run, &tapes, draws.params.step_scale, a_up, slots.len())?;
            let bytes =
                diffusion.sample(device, own, conditioning, &schedule, &tapes, &slots, &mut hook, &mut samples).await?;
            run.write_report()?;
            bytes
        }
        PassGuidance::Contacts(contacts) => {
            let tapes = draws.tapes(a_up)?;
            match contacts {
                Some(features) => {
                    let mut guide = Guide::<W>::new(device, &features, pass.sampling_steps).await?;
                    diffusion.sample(device, own, conditioning, &schedule, &tapes, &slots, &mut guide, &mut samples).await?
                }
                None => {
                    diffusion
                        .sample(device, own, conditioning, &schedule, &tapes, &slots, &mut Unguided, &mut samples)
                        .await?
                }
            }
        }
    };
    Ok((bytes, unsafe { samples.relabel() }))
}

/// The samples of a pass at precision `D` on a target above 4096 atoms, unguided.
async fn sample_chunked<D: Denoiser<Tokens512>>(
    device: &mut Device, cache: &ParameterCache, conditioning: &Conditioning<Tokens512, Chunked, D>,
    draws: &Draws<'_>, guidance: PassGuidance, out: select::SampleCoordinates,
) -> Result<(u64, select::SampleCoordinates)> {
    match guidance {
        PassGuidance::Potentials(_) => {
            return Err(p::NotYetOnDevice::new(
                p::StageId::Sampler,
                "--use_potentials on the streamed > 4096-atom path",
            )
            .into());
        }
        PassGuidance::Contacts(Some(_)) => {
            return Err(p::NotYetOnDevice::new(
                p::StageId::Sampler,
                "contact guidance on the streamed > 4096-atom path",
            )
            .into());
        }
        PassGuidance::Contacts(None) => {}
    }
    let weights = cache.get::<Weights<Tokens512>>(Tokens512::SLOT)?;
    let own = D::weights(cache)?;
    let schedule = DeviceSchedule::<Tokens512, D>::new(device, draws.pass.sampling_steps, &draws.params, own).await?;
    let tapes = draws.tapes(conditioning.a_up)?;
    let slots: Vec<usize> = (0..draws.pass.samples).collect();
    let mut samples: AtomSamples<<Chunked as AtomPath<Tokens512>>::Atoms> = unsafe { out.relabel() };
    let bytes = Diffusion { weights }
        .sample(device, own, conditioning, &schedule, &tapes, &slots, &mut Unguided, &mut samples)
        .await?;
    Ok((bytes, unsafe { samples.relabel() }))
}

/// A pass's samples: the FP32 atom coordinates of every candidate `[16, 16384 atoms, 8]`, in candidate order.
pub struct Samples {
    pub coordinates: select::SampleCoordinates,
    ids: Vec<u64>,
    pub atoms: usize,
}

impl Samples {
    fn new(coordinates: select::SampleCoordinates, ids: Vec<u64>, atoms: usize) -> Result<Self> {
        ensure!(
            !ids.is_empty() && ids.len() <= 16 && (1..=16384).contains(&atoms),
            "at most 16 candidates of at most 16384 atoms; never truncate candidates"
        );
        ensure!(
            ids.iter().copied().collect::<std::collections::BTreeSet<_>>().len() == ids.len(),
            "duplicate candidate identity"
        );
        Ok(Self { coordinates, ids, atoms })
    }

    pub fn sample_ids(&self) -> &[u64] {
        &self.ids
    }
}

/// Rejects a pass the sampler cannot run, before any trunk work; [`sample`] checks again.
pub fn preflight(f: &FeatureBundle, pass: &p::PassOptions) -> Result<()> {
    pass_guidance(f, pass).map(drop)
}

/// The samples of a pass on its conditioning `prepared` at precision `D`.
pub async fn sample<D: PipelineDenoiser>(
    d: &mut Device, cache: &ParameterCache, f: &FeatureBundle, prepared: &Prepared<D>, pass: &p::PassOptions,
    validation: Option<DrawTape>, population: Option<AffinityDrawTape>, measurements: &mut telemetry::Measurements,
) -> Result<Samples> {
    let guidance = pass_guidance(f, pass)?;
    let (count, atoms) = (pass.samples, f.lengths.physical_atoms);
    let draws = Draws {
        pass,
        params: sampler::Params { step_scale: pass.step_scale, ..Default::default() },
        validation: &validation,
        population: &population,
    };
    use select::{AtomChannels as CC, Atoms as CA, Candidates as CS};
    let out: select::SampleCoordinates = HostTensor::<f32, m![CS, CA, CC]>::zero().to_hbm(&mut d.pdma).await?;
    ensure!(prepared.atoms() == atoms, "prepared atom extent differs from the request");
    let (bytes, out) = match prepared {
        Prepared::W8N128(c, _) => sample_in_bucket(d, cache, c, &draws, guidance, out).await?,
        Prepared::W128N128(c, _) => sample_in_bucket(d, cache, c, &draws, guidance, out).await?,
        Prepared::W128N256(c, _) => sample_in_bucket(d, cache, c, &draws, guidance, out).await?,
        Prepared::W128N512(c, _) => sample_in_bucket(d, cache, c, &draws, guidance, out).await?,
        Prepared::W128N512S(c, _) => sample_chunked(d, cache, c, &draws, guidance, out).await?,
    };
    measurements.transfer(
        telemetry::Transfer::H2D,
        bytes,
        telemetry::Scope::pass("structure"),
        "sampler random tapes (initial noise, eps, rotations, translations)",
    )?;
    Samples::new(out, (0..count as u64).collect(), atoms)
}
