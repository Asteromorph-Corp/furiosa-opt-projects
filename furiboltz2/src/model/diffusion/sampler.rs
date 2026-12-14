//! Boltz-2's EDM sampler (`AtomDiffusion.sample` in `diffusionv2.py`, default settings) on coordinates kept in HBM: the
//! host builds the noise schedule and each sample's draws, and every per-atom operation runs on the device. The samples
//! run in lockstep, one step of every sample at a time.
use super::atoms::AtomPath;
use super::conditioning::TokenConditioning;
use super::precision::Denoiser;
use super::shape::{SamplerAtoms, TokenBucket, Track, upload};
use super::weights::Weights;
use super::Conditioning;
use eyre::{Result, ensure};
use fb_k_diffusion::sampler::{Coordinates, NoiseTape, Rotations, Samples, Schedule, Translations, column};
use furiosa_opt_std::prelude::*;

/// Boltz-2's diffusion parameters (`Boltz2DiffusionParams`).
#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub sigma_min: f64,
    pub sigma_max: f64,
    pub sigma_data: f64,
    pub rho: f64,
    pub gamma_0: f64,
    pub gamma_min: f64,
    pub noise_scale: f64,
    pub step_scale: f64,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            sigma_min: 0.0001,
            sigma_max: 160.0,
            sigma_data: 16.0,
            rho: 7.0,
            gamma_0: 0.8,
            gamma_min: 1.0,
            noise_scale: 1.003,
            step_scale: 1.5,
        }
    }
}

/// One step's scalars as upstream forms them (Python floats; the device takes their FP32 roundings).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepScalars {
    pub sigma_tm: f64,
    pub sigma_t: f64,
    pub gamma: f64,
    pub t_hat: f64,
    pub noise_std: f64,
    pub c_in: f64,
    pub c_skip: f64,
    pub c_out: f64,
    pub c_noise: f64,
    pub euler: f64,
}

/// `(c_in, c_skip, c_out, c_noise)` of `preconditioned_network_forward` at noise level `t̂`, in FP32, upstream's order.
/// `σ_d² / x` is `reciprocal(x) · σ_d²` as upstream computes it, the correctly rounded quotient since `σ_d² = 256`.
pub fn preconditioning(t_hat: f64, sigma_data: f64) -> [f64; 4] {
    let (s, sd) = (t_hat as f32, sigma_data as f32);
    [
        (1.0 / (s * s + sd * sd).sqrt()) as f64,
        ((sd * sd) / (s * s + sd * sd)) as f64,
        (s * sd / (sd * sd + s * s).sqrt()) as f64,
        ((s / sd).max(1e-20).ln() * 0.25) as f64,
    ]
}

/// Upstream's schedule: `sample_schedule` in FP32 torch arithmetic; `t̂`, the noise variance and the Euler factor as
/// Python doubles. Upstream divides by `steps − 1`, so `steps = 1` gives NaN sigmas as upstream does.
pub fn boltz2_schedule(steps: usize, p: &Params) -> (f32, Vec<StepScalars>) {
    let inv = 1.0 / p.rho;
    let (a, b) = (p.sigma_max.powf(inv) as f32, (p.sigma_min.powf(inv) - p.sigma_max.powf(inv)) as f32);
    let mut sigma: Vec<f32> = (0..steps)
        .map(|i| {
            let t = i as f32 / (steps as f32 - 1.0);
            (a + t * b).powf(p.rho as f32) * p.sigma_data as f32
        })
        .collect();
    sigma.push(0.0);
    let gamma: Vec<f32> =
        sigma.iter().map(|&s| if (s as f64) > p.gamma_min { p.gamma_0 as f32 } else { 0.0 }).collect();
    let rows = (0..steps)
        .map(|k| {
            let (sigma_tm, sigma_t, gamma) = (sigma[k] as f64, sigma[k + 1] as f64, gamma[k + 1] as f64);
            let t_hat = sigma_tm * (1.0 + gamma);
            let noise_var = p.noise_scale.powi(2) * (t_hat * t_hat - sigma_tm * sigma_tm);
            let [c_in, c_skip, c_out, c_noise] = preconditioning(t_hat, p.sigma_data);
            StepScalars {
                sigma_tm,
                sigma_t,
                gamma,
                t_hat,
                noise_std: noise_var.sqrt(),
                c_in,
                c_skip,
                c_out,
                c_noise,
                euler: p.step_scale * (sigma_t - t_hat),
            }
        })
        .collect();
    (sigma[0], rows)
}

/// The device schedule table `[Steps, Columns, 8]` FP32, each scalar in every lane, columns as [`column`] names them.
pub fn schedule_table(init_sigma: f32, rows: &[StepScalars]) -> Vec<f32> {
    let mut table = vec![0f32; 256 * 8 * 8];
    for (k, r) in rows.iter().enumerate() {
        let mut columns = [0f32; 8];
        columns[column::NOISE_STD] = r.noise_std as f32;
        columns[column::C_IN] = r.c_in as f32;
        columns[column::C_SKIP] = r.c_skip as f32;
        columns[column::C_OUT] = r.c_out as f32;
        columns[column::T_HAT] = r.t_hat as f32;
        columns[column::EULER] = r.euler as f32;
        columns[column::INIT_SIGMA] = init_sigma;
        for (c, v) in columns.iter().enumerate() {
            table[(k * 8 + c) * 8..(k * 8 + c + 1) * 8].fill(*v);
        }
    }
    table
}

/// Coordinates `[A, 3]` as the device's `[atoms, 8]` (lanes `x, y, z, 0, …`; atoms past `A` zero).
pub fn to_lanes(xyz: &[f32], atoms: usize) -> Vec<f32> {
    let mut v = vec![0f32; atoms * 8];
    for (a, p) in xyz.chunks_exact(3).enumerate() {
        v[a * 8..a * 8 + 3].copy_from_slice(p);
    }
    v
}

/// One sample's random draws in upstream's draw order, for atoms `a < atoms_up`.
#[derive(Clone, Debug)]
pub struct Tape {
    pub samples: usize,
    pub atoms_up: usize,
    pub steps: usize,
    pub init_sigma: f32,
    pub init: Vec<f32>,
    pub rot: Vec<f32>,
    pub trans: Vec<f32>,
    pub eps: Vec<f32>,
    pub schedule: Vec<StepScalars>,
}

/// One sample's own draws (upstream's torch stream is reproduced only by recorded tapes): the initial noise, and per
/// step a uniform random rotation (as upstream `random_rotations`), a translation `N(0, 1)³` and the noise `eps`.
pub fn draw_tape(seed: u64, atoms_up: usize, steps: usize, p: &Params) -> Tape {
    use rand::{Rng, SeedableRng};
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut normal = move || -> f32 {
        let (u1, u2): (f64, f64) = (1.0 - rng.random::<f64>(), rng.random::<f64>());
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    };
    let init = (0..atoms_up * 3).map(|_| normal()).collect();
    let (mut rot, mut trans, mut eps) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..steps {
        let mut q: [f32; 4] = std::array::from_fn(|_| normal());
        let n = q.iter().map(|x| x * x).sum::<f32>().sqrt() * if q[0] < 0.0 { -1.0 } else { 1.0 };
        for x in &mut q {
            *x /= n;
        }
        let [r, i, j, k] = q;
        let two = 2.0 / (r * r + i * i + j * j + k * k);
        rot.extend([
            1.0 - two * (j * j + k * k),
            two * (i * j - k * r),
            two * (i * k + j * r),
            two * (i * j + k * r),
            1.0 - two * (i * i + k * k),
            two * (j * k - i * r),
            two * (i * k - j * r),
            two * (j * k + i * r),
            1.0 - two * (i * i + j * j),
        ]);
        trans.extend((0..3).map(|_| normal()));
        eps.extend((0..atoms_up * 3).map(|_| normal()));
    }
    let (init_sigma, schedule) = boltz2_schedule(steps, p);
    Tape { samples: 1, atoms_up, steps, init_sigma, init, rot, trans, eps, schedule }
}

pub struct DeviceSchedule<B: TokenBucket, D: Denoiser<B>> {
    pub table: Schedule,
    pub times: Vec<D::StepTime>,
    pub steps: Vec<HbmScalar<usize>>,
    pub rows: Vec<StepScalars>,
}

impl<B: TokenBucket, D: Denoiser<B>> DeviceSchedule<B, D> {
    pub async fn new(device: &mut Device, steps: usize, params: &Params, own: &D::Weights) -> Result<Self> {
        let (init_sigma, rows) = boltz2_schedule(steps, params);
        let table = upload(device, schedule_table(init_sigma, &rows)).await?;
        let times = D::step_times(device, &rows, own).await?;
        let mut indices = Vec::with_capacity(steps);
        for k in 0..rows.len() {
            indices.push(HbmScalar::from_host(k, &mut device.pdma).await?);
        }
        Ok(Self { table, times, steps: indices, rows })
    }
}

pub struct Denoised<A: SamplerAtoms> {
    pub noisy: Coordinates<A>,
    pub denoised: Coordinates<A>,
}

/// What runs between a step's denoising and its alignment (guidance, FK steering): it receives every sample's rows in
/// order and returns the rows to continue with; returning fewer drops the last samples.
#[allow(async_fn_in_trait)]
pub trait StepHook<A: SamplerAtoms> {
    async fn after_denoise(
        &mut self, device: &mut Device, step: usize, rows: Vec<Denoised<A>>,
    ) -> Result<Vec<Denoised<A>>>;
}

pub struct Unguided;

impl<A: SamplerAtoms> StepHook<A> for Unguided {
    async fn after_denoise(&mut self, _: &mut Device, _: usize, rows: Vec<Denoised<A>>) -> Result<Vec<Denoised<A>>> {
        Ok(rows)
    }
}

struct Chain<A: SamplerAtoms> {
    noise: NoiseTape<A>,
    rotations: Rotations,
    translations: Translations,
    x: Coordinates<A>,
}

impl<A: SamplerAtoms> Chain<A> {
    async fn new(
        device: &mut Device, tape: &Tape, schedule: &Schedule, first: &HbmScalar<usize>,
    ) -> Result<(Self, u64)> {
        let (atoms_up, steps, atoms) = (tape.atoms_up, tape.steps, <A as AxisName>::SIZE);
        let rows = atoms * 8;
        let mut noise = vec![0f32; 256 * rows];
        let (mut rotations, mut translations) = (vec![0f32; 256 * 64], vec![0f32; 256 * 8]);
        for k in 0..steps {
            noise[k * rows..(k + 1) * rows]
                .copy_from_slice(&to_lanes(&tape.eps[k * atoms_up * 3..(k + 1) * atoms_up * 3], atoms));
            for a in 0..3 {
                for b in 0..3 {
                    rotations[k * 64 + a * 8 + b] = tape.rot[k * 9 + a * 3 + b];
                }
                translations[k * 8 + a] = tape.trans[k * 3 + a];
            }
        }
        let bytes = ((noise.len() + rotations.len() + translations.len() + rows) * 4) as u64;
        let noise = upload(device, noise).await?;
        let rotations = upload(device, rotations).await?;
        let translations = upload(device, translations).await?;
        let init: Coordinates<A> = upload(device, to_lanes(&tape.init, atoms)).await?;
        let x = A::initialize(device, &init, schedule, first).await?;
        Ok((Self { noise, rotations, translations, x }, bytes))
    }
}

/// `a_norm(token_transformer(a + s_to_a(s), s))` of every sample at one step: layer-outer, sample-inner, or with five
/// samples one five-sample state through the five-sample layers where the bucket has them.
async fn token_transformer<B: TokenBucket, D: Denoiser<B>>(
    device: &mut Device, weights: &Weights<B>, own: &D::Weights, c: &TokenConditioning<B>, s: &Track<B>,
    tokens: &[&Track<B>],
) -> Result<Vec<Track<B>>> {
    let w = &weights.token;
    let mut a = Vec::with_capacity(tokens.len());
    for t in tokens {
        a.push(D::add_s_to_a(device, t, s, weights, own).await?);
    }
    let a = match D::five_samples(device, &a).await? {
        Some(mut state) => {
            for (layer, index) in w.layers.iter().zip(&c.layer_index) {
                state = B::layer_five(device, &state, s, &c.bias, index, &c.mask, layer).await?;
            }
            B::split_five(device, &state).await?
        }
        None => {
            for layer in 0..c.layer_index.len() {
                for x in a.iter_mut() {
                    *x = D::layer(device, x, s, c, layer, weights, own).await?;
                }
            }
            a
        }
    };
    let mut out = Vec::with_capacity(a.len());
    for x in &a {
        out.push(B::normalize_a(device, x, &w.a_norm).await?);
    }
    Ok(out)
}

/// Every tape's sample in lockstep at precision `D`, each sample's final coordinates into block `slots[i]` of `out`.
pub(super) async fn sample<B: TokenBucket, P: AtomPath<B>, D: Denoiser<B>>(
    device: &mut Device, w: &Weights<B>, own: &D::Weights, c: &Conditioning<B, P, D>, schedule: &DeviceSchedule<B, D>,
    tapes: &[Tape], slots: &[usize], hook: &mut impl StepHook<P::Atoms>, out: &mut Samples<P::Atoms>,
) -> Result<u64> {
    let steps = schedule.rows.len();
    ensure!(!tapes.is_empty() && slots.iter().all(|&s| s < 16), "candidate slots");
    let mut bytes = 0;
    let mut chains = Vec::with_capacity(tapes.len());
    for tape in tapes {
        ensure!(tape.atoms_up == c.a_up && tape.steps == steps && steps <= 256, "tape extent");
        let (chain, uploaded) = Chain::<P::Atoms>::new(device, tape, &schedule.table, &schedule.steps[0]).await?;
        chains.push(chain);
        bytes += uploaded;
    }
    let mut samples = Vec::with_capacity(chains.len());
    for _ in &chains {
        samples.push(P::sample_buffers(device).await?);
    }
    let mut shared = P::shared_buffers::<D>(device).await?;
    let layers = &c.tokens.layer_index;
    let s0 = D::embed_single(device, &c.tokens.s_cat, w, own).await?;
    for (k, step) in schedule.steps.iter().enumerate() {
        let s = D::single_conditioning(device, &s0, &schedule.times[k], w, own).await?;
        let mut noisy = Vec::with_capacity(chains.len());
        for (chain, sample) in chains.iter_mut().zip(&mut samples) {
            chain.x = P::Atoms::augment(device, &chain.x, &c.mean_weights, &chain.rotations, &chain.translations, step)
                .await?;
            let input = P::encoder_input::<D>(&mut shared);
            noisy.push(D::precondition::<P::Atoms>(device, &chain.x, &chain.noise, &schedule.table, step, input).await?);
            P::encode::<D>(device, &w.atoms, own, &c.atoms, layers, sample, &mut shared).await?;
        }
        let tokens: Vec<&Track<B>> = samples.iter_mut().map(P::tokens).collect();
        let a = token_transformer::<B, D>(device, w, own, &c.tokens, &s, &tokens).await?;
        let mut rows = Vec::with_capacity(chains.len());
        for ((a, sample), noisy) in a.into_iter().zip(&mut samples).zip(noisy) {
            P::decode::<D>(device, &w.atoms, own, &c.atoms, layers, a, sample, &mut shared).await?;
            let update = P::update::<D>(&mut shared);
            let denoised = D::denoise::<P::Atoms>(device, &noisy, update, &schedule.table, step).await?;
            rows.push(Denoised { noisy, denoised });
        }
        let rows = hook.after_denoise(device, k, rows).await?;
        chains.truncate(rows.len());
        samples.truncate(rows.len());
        for (chain, row) in chains.iter_mut().zip(rows) {
            let (aligned, denoised) =
                P::Atoms::rigid_align(device, row.noisy, row.denoised, &c.align_weights, &w.atoms.alignment).await?;
            chain.x = P::Atoms::euler_step(device, &aligned, &denoised, &schedule.table, step).await?;
        }
    }
    ensure!(chains.len() == slots.len(), "{} samples remain for {} slots", chains.len(), slots.len());
    let blocks = 16384 / <P::Atoms as AxisName>::SIZE;
    for (chain, &slot) in chains.iter().zip(slots) {
        let block = HbmScalar::from_host(slot * blocks, &mut device.pdma).await?;
        P::Atoms::store_sample(device, &chain.x, out, &block).await?;
    }
    Ok(bytes)
}
