//! The sampler's step hooks: upstream's contact and template guidance of `denoised` ([`Guide`]) and FK steering with
//! the physical potentials ([`Steered`], `--use_potentials`). The kernels are `fb_k_potentials`; [`tables`],
//! [`potentials`] and [`steering`] build and run their tables, and [`host`] is the tiled sampler's guidance on host
//! coordinates.
pub mod host;
pub mod potentials;
pub mod steering;
pub mod tables;

use crate::kernel::potentials::{
    self as kernels, Chip, ContactContributionRows, Lanes as GuideLanes, MovingOffsets, MovingRows, PairEndpoints,
    PairPlaneTable, StepParameters,
};
use crate::kernel::ops_atom::{AlignLanes, CovarianceFlat, Lanes as AtomLanes, QuatCol, QuatOuterFlat, QuatRow};
use crate::model::diffusion::sampler::{Denoised, StepHook, Tape};
use crate::model::diffusion::scratch::Relabel;
use crate::model::diffusion::shape::{AlignTables, AtomWindows, SamplerAtoms, Windows8, Windows128, upload, zeros};
use eyre::{Result, ensure};
use fb_k_diffusion::sampler::{Coordinates, Lanes};
use furiosa_opt_std::prelude::*;
use kernels::guidance::{PairOffsets, PairSigns, PerAtom};
use steering::{FkRun, Steering};

pub type GuideCoordinates<W> = kernels::guidance::Coordinates<<W as AtomWindows>::Atom>;

type GuideRows<Atom> = m![Atom, GuideLanes];

pub struct ContactTables<W: AtomWindows> {
    pub moving: MovingOffsets,
    pub first: PairEndpoints,
    pub second: PairEndpoints,
    pub planes: PairPlaneTable,
    pub offsets: PairOffsets,
    pub signs: PairSigns,
    pub slots: PerAtom<W::Atom>,
    pub mask: GuideCoordinates<W>,
}

pub struct TemplateTables<W: AtomWindows> {
    pub representative: PerAtom<W::Atom>,
    pub template: GuideCoordinates<W>,
    pub weights: GuideCoordinates<W>,
    pub template_mask: GuideCoordinates<W>,
    pub pad: GuideCoordinates<W>,
    pub token_rows: PerAtom<W::Atom>,
    pub atom_mask: GuideCoordinates<W>,
    pub alignment: AlignTables,
}

type StartArguments<'a, W> =
    (&'a mut Device, &'a GuideCoordinates<W>, &'a MovingOffsets, &'a mut MovingRows, &'a mut MovingRows);

type ApplyArguments<'a, W> = (
    &'a mut Device,
    &'a GuideCoordinates<W>,
    &'a PerAtom<<W as AtomWindows>::Atom>,
    &'a GuideCoordinates<W>,
    &'a MovingRows,
    &'a mut GuideCoordinates<W>,
);

type ContributionArguments<'a, W> = (
    &'a mut Device,
    &'a GuideCoordinates<W>,
    &'a PerAtom<<W as AtomWindows>::Atom>,
    &'a GuideCoordinates<W>,
    &'a GuideCoordinates<W>,
    &'a GuideCoordinates<W>,
    &'a GuideCoordinates<W>,
    &'a StepParameters,
    &'a HbmTensor<f32, Chip, m![CovarianceFlat, QuatRow, QuatCol]>,
    &'a HbmTensor<f32, Chip, m![QuatOuterFlat, AlignLanes, AtomLanes]>,
    &'a HbmTensor<f32, Chip, m![QuatRow, QuatCol]>,
    &'a HbmTensor<f32, Chip, m![QuatOuterFlat]>,
    &'a mut GuideCoordinates<W>,
);

type DescendArguments<'a, W> = (
    &'a mut Device,
    &'a GuideCoordinates<W>,
    &'a PerAtom<<W as AtomWindows>::Atom>,
    &'a GuideCoordinates<W>,
    &'a StepParameters,
    &'a GuideCoordinates<W>,
    &'a GuideCoordinates<W>,
    &'a mut GuideCoordinates<W>,
    &'a mut GuideCoordinates<W>,
);

/// A window count's guidance launches: 0.10.0 entries are concrete, so each window count names its entries.
#[allow(async_fn_in_trait)]
pub trait GuidanceWindows: AtomWindows {
    fn start_entry() -> impl for<'a> DeviceFn<StartArguments<'a, Self>>;
    fn apply_entry() -> impl for<'a> DeviceFn<ApplyArguments<'a, Self>>;
    fn template_contributions_entry() -> impl for<'a> DeviceFn<ContributionArguments<'a, Self>>;
    fn template_descend_entry() -> impl for<'a> DeviceFn<DescendArguments<'a, Self>>;

    async fn start(
        device: &mut Device, denoised: &GuideCoordinates<Self>, rows: &MovingOffsets, start: &mut MovingRows,
        update: &mut MovingRows,
    ) -> Result<()> {
        launch(Self::start_entry(), (device, denoised, rows, start, update)).await?;
        Ok(())
    }
    async fn apply(
        device: &mut Device, denoised: &GuideCoordinates<Self>, t: &ContactTables<Self>, update: &MovingRows,
        out: &mut GuideCoordinates<Self>,
    ) -> Result<()> {
        launch(Self::apply_entry(), (device, denoised, &t.slots, &t.mask, update, out)).await?;
        Ok(())
    }
    async fn template_contributions(
        device: &mut Device, x: &GuideCoordinates<Self>, t: &TemplateTables<Self>, parameters: &StepParameters,
        out: &mut GuideCoordinates<Self>,
    ) -> Result<()> {
        let a = &t.alignment;
        launch(
            Self::template_contributions_entry(),
            (
                device, x, &t.representative, &t.template, &t.weights, &t.template_mask, &t.pad, parameters, &a.n_map,
                &a.r_map, &a.half_ident, &a.ident, out,
            ),
        )
        .await?;
        Ok(())
    }
    async fn template_descend(
        device: &mut Device, contributions: &GuideCoordinates<Self>, t: &TemplateTables<Self>,
        parameters: &StepParameters, update: &GuideCoordinates<Self>, denoised: &GuideCoordinates<Self>,
        out_update: &mut GuideCoordinates<Self>, out_positions: &mut GuideCoordinates<Self>,
    ) -> Result<()> {
        launch(
            Self::template_descend_entry(),
            (
                device, contributions, &t.token_rows, &t.atom_mask, parameters, update, denoised, out_update,
                out_positions,
            ),
        )
        .await?;
        Ok(())
    }
}

impl GuidanceWindows for Windows8 {
    fn start_entry() -> impl for<'a> DeviceFn<StartArguments<'a, Self>> {
        kernels::guidance::w8::start
    }
    fn apply_entry() -> impl for<'a> DeviceFn<ApplyArguments<'a, Self>> {
        kernels::guidance::w8::apply
    }
    fn template_contributions_entry() -> impl for<'a> DeviceFn<ContributionArguments<'a, Self>> {
        kernels::guidance::w8::template_contributions
    }
    fn template_descend_entry() -> impl for<'a> DeviceFn<DescendArguments<'a, Self>> {
        kernels::guidance::w8::template_descend
    }
}

impl GuidanceWindows for Windows128 {
    fn start_entry() -> impl for<'a> DeviceFn<StartArguments<'a, Self>> {
        kernels::pot_init_full
    }
    fn apply_entry() -> impl for<'a> DeviceFn<ApplyArguments<'a, Self>> {
        kernels::guidance::w128::apply
    }
    fn template_contributions_entry() -> impl for<'a> DeviceFn<ContributionArguments<'a, Self>> {
        kernels::guidance::w128::template_contributions
    }
    fn template_descend_entry() -> impl for<'a> DeviceFn<DescendArguments<'a, Self>> {
        kernels::guidance::w128::template_descend
    }
}

/// The contact potential's evaluations in one guided step: its gradient enters at descent steps 0, 4, 8, 12 and 16.
const CONTACT_EVALUATIONS: usize = 5;

/// The last of the template potential's descent steps 0, 2, …, 18.
const LAST_TEMPLATE_STEP: usize = 18;

struct ContactScratch {
    start: MovingRows,
    positions: MovingRows,
    update: MovingRows,
    next_update: MovingRows,
    contributions: ContactContributionRows,
}

struct TemplateScratch<W: AtomWindows> {
    update: [GuideCoordinates<W>; 2],
    positions: [GuideCoordinates<W>; 2],
    zero: GuideCoordinates<W>,
    contributions: GuideCoordinates<W>,
}

/// The copy written at the previous step and the copy this step writes, of a ping-pong pair.
fn ping_pong<T>(pair: &mut [T; 2], step: usize) -> (&T, &mut T) {
    let (a, b) = pair.split_at_mut(1);
    if step % 2 == 0 { (&b[0], &mut a[0]) } else { (&a[0], &mut b[0]) }
}

struct Contacts<W: AtomWindows> {
    tables: ContactTables<W>,
    parameters: Vec<Option<StepParameters>>,
    scratch: ContactScratch,
}

impl<W: GuidanceWindows> Contacts<W> {
    /// `out = denoised + gu` after the contact potential's evaluations at step `k`, or `false` where the schedule does
    /// not guide `k`. A gather never reads a table written in the same launch (it does not repeat on the NPU).
    async fn step(
        &mut self, device: &mut Device, k: usize, denoised: &GuideCoordinates<W>, out: &mut GuideCoordinates<W>,
    ) -> Result<bool> {
        let Self { tables: t, parameters, scratch: s } = self;
        let Some(parameters) = &parameters[k] else { return Ok(false) };
        W::start(device, denoised, &t.moving, &mut s.start, &mut s.update).await?;
        for evaluation in 0..CONTACT_EVALUATIONS {
            let x = if evaluation == 0 { &s.start } else { &s.positions };
            launch(kernels::pot_contact_rows, (&mut *device, x, &t.first, &t.second, &t.planes, parameters, &mut s.contributions))
                .await?;
            launch(
                kernels::guidance::contact_descend,
                (
                    &mut *device, &s.contributions, &t.offsets, &t.signs, parameters, &s.update, &s.start,
                    &mut s.next_update, &mut s.positions,
                ),
            )
            .await?;
            std::mem::swap(&mut s.update, &mut s.next_update);
        }
        W::apply(device, denoised, t, &s.update, out).await?;
        Ok(true)
    }
}

struct Template<W: AtomWindows> {
    tables: TemplateTables<W>,
    parameters: Vec<Option<StepParameters>>,
    scratch: TemplateScratch<W>,
}

impl<W: GuidanceWindows> Template<W> {
    /// `out = denoised + gu` after the template potential's descent steps 0, 2, …, 18 at step `k`, or `false`.
    async fn step(
        &mut self, device: &mut Device, k: usize, denoised: &GuideCoordinates<W>, out: &mut GuideCoordinates<W>,
    ) -> Result<bool> {
        let Self { tables: t, parameters, scratch: s } = self;
        let Some(parameters) = &parameters[k] else { return Ok(false) };
        for (i, step) in (0..=LAST_TEMPLATE_STEP).step_by(2).enumerate() {
            {
                let x = if i == 0 { denoised } else { &s.positions[(i + 1) % 2] };
                W::template_contributions(device, x, t, parameters, &mut s.contributions).await?;
            }
            let (previous, update) = ping_pong(&mut s.update, i);
            let update_in = if i == 0 { &s.zero } else { previous };
            let positions = if step == LAST_TEMPLATE_STEP { &mut *out } else { &mut s.positions[i % 2] };
            W::template_descend(device, &s.contributions, t, parameters, update_in, denoised, update, positions).await?;
        }
        Ok(true)
    }
}

/// Upstream's `contact_guidance_update` for one prediction: the contact potential of forced contacts and pockets, or
/// the template-reference potential of a forced template, added to `denoised` at the steps the schedule guides.
pub struct Guide<W: GuidanceWindows> {
    contacts: Option<Contacts<W>>,
    template: Option<Template<W>>,
    out: GuideCoordinates<W>,
    calls: (usize, usize),
}

impl<W: GuidanceWindows> Guide<W> {
    pub async fn new(device: &mut Device, g: &tables::GuideFeatures, steps: usize) -> Result<Self> {
        ensure!(
            g.contacts.is_none() || g.template.is_none(),
            "a forced template together with forced contacts (joint guidance not verified)"
        );
        let atoms = <W::Atom as AxisName>::SIZE;
        let mut contacts = None;
        if let Some(c) = &g.contacts {
            let t = c.tables(atoms).map_err(|e| eyre::eyre!(e))?;
            let mut parameters = Vec::with_capacity(steps);
            for k in 0..steps {
                parameters.push(match tables::contact_guidance_schedule(k, steps) {
                    Some((w, lambda)) => Some(upload(device, tables::guidance_params(w, lambda)).await?),
                    None => None,
                });
            }
            let tables = ContactTables {
                moving: upload(device, t.s_rows).await?,
                first: upload(device, t.ei).await?,
                second: upload(device, t.ej).await?,
                planes: upload(device, t.pair).await?,
                offsets: upload(device, t.inc).await?,
                signs: upload(device, t.sign).await?,
                slots: upload(device, t.slot).await?,
                mask: upload(device, t.mask).await?,
            };
            let scratch = ContactScratch {
                start: zeros(device).await?,
                positions: zeros(device).await?,
                update: zeros(device).await?,
                next_update: zeros(device).await?,
                contributions: zeros(device).await?,
            };
            contacts = Some(Contacts { tables, parameters, scratch });
        }
        let mut template = None;
        if let Some(reference) = &g.template {
            let t = reference.tables(atoms).map_err(|e| eyre::eyre!(e))?;
            let mut parameters = Vec::with_capacity(steps);
            for k in 0..steps {
                parameters.push(match tables::template_guidance_schedule(k, steps) {
                    Some(wt) => Some(upload(device, tables::tref_params(0.0, wt, reference.threshold)).await?),
                    None => None,
                });
            }
            let tables = TemplateTables {
                representative: upload(device, t.rep_rows).await?,
                template: upload(device, t.tmpl).await?,
                weights: upload(device, t.wn).await?,
                template_mask: upload(device, t.tmask).await?,
                pad: upload(device, t.pad).await?,
                token_rows: upload(device, t.tok_rows).await?,
                atom_mask: upload(device, t.amask).await?,
                alignment: crate::model::diffusion::tables::rigid_align_tables(device).await?,
            };
            let scratch = TemplateScratch {
                update: [zeros(device).await?, zeros(device).await?],
                positions: [zeros(device).await?, zeros(device).await?],
                zero: zeros(device).await?,
                contributions: zeros(device).await?,
            };
            template = Some(Template { tables, parameters, scratch });
        }
        ensure!(contacts.is_some() || template.is_some(), "guidance without contacts or a forced template");
        Ok(Self { contacts, template, out: zeros(device).await?, calls: (usize::MAX, 0) })
    }

    async fn guide(&mut self, device: &mut Device, k: usize, denoised: &mut GuideCoordinates<W>) -> Result<()> {
        let before = match dump::dir() {
            Some(_) => Some(denoised.to_host::<GuideRows<W::Atom>>(&mut device.pdma).await?.into_vec()),
            None => None,
        };
        let call = if self.calls.0 == k {
            self.calls.1 += 1;
            self.calls.1
        } else {
            self.calls = (k, 0);
            0
        };
        let guided = match (&mut self.contacts, &mut self.template) {
            (Some(c), _) => c.step(device, k, denoised, &mut self.out).await?,
            (None, Some(t)) => t.step(device, k, denoised, &mut self.out).await?,
            (None, None) => false,
        };
        if !guided {
            return Ok(());
        }
        std::mem::swap(denoised, &mut self.out);
        if let Some(before) = before {
            let after = denoised.to_host::<GuideRows<W::Atom>>(&mut device.pdma).await?.into_vec();
            let tag = if self.template.is_some() { "template" } else { "contact" };
            dump::write(tag, k, call, 8, &before, &after)?;
        }
        Ok(())
    }
}

impl<W: GuidanceWindows> StepHook<<W as AtomWindows>::Atoms> for Guide<W> {
    async fn after_denoise(
        &mut self, device: &mut Device, step: usize, rows: Vec<Denoised<<W as AtomWindows>::Atoms>>,
    ) -> Result<Vec<Denoised<<W as AtomWindows>::Atoms>>> {
        let mut guided = Vec::with_capacity(rows.len());
        for row in rows {
            // SAFETY: the sampler's coordinates and the guidance kernels' are the same `[atoms, 8]` FP32 rows.
            let mut denoised: GuideCoordinates<W> = unsafe { row.denoised.relabel() };
            self.guide(device, step, &mut denoised).await?;
            // SAFETY: as above.
            guided.push(Denoised { noisy: row.noisy, denoised: unsafe { denoised.relabel() } });
        }
        Ok(guided)
    }
}

/// `--use_potentials` (upstream `fk_steering` with `physical_guidance_update`): M = S · P chains, resampled at each
/// event from the parents (validation tape or seeded draw); S chains remain after the last event.
pub struct Steered<'a> {
    pub steering: &'a mut Steering,
    pub run: &'a mut FkRun,
    pub tapes: &'a [Tape],
    pub step_scale: f64,
    pub atoms_up: usize,
}

impl<'a> Steered<'a> {
    pub fn new(
        steering: &'a mut Steering, run: &'a mut FkRun, tapes: &'a [Tape], step_scale: f64, atoms_up: usize,
        slots: usize,
    ) -> Result<Self> {
        ensure!(tapes.len() == run.chains() && slots == run.samples, "FK: one tape per chain and one slot per sample");
        run.check_schedule(tapes)?;
        Ok(Self { steering, run, tapes, step_scale, atoms_up })
    }
}

impl<A: SamplerAtoms> StepHook<A> for Steered<'_> {
    async fn after_denoise(
        &mut self, device: &mut Device, k: usize, rows: Vec<Denoised<A>>,
    ) -> Result<Vec<Denoised<A>>> {
        let n = self.tapes[0].steps;
        let t = 1.0 - k as f64 / n as f64; // upstream's steering_t
        let schedule = &self.tapes[0].schedule[k];
        let event = steering::fk_event(k, n, schedule.noise_std * schedule.noise_std);
        self.run.rotate(self.tapes, k);
        let atoms_up = self.atoms_up;
        let xyz = |v: &[f32]| -> Vec<f32> { (0..atoms_up).flat_map(|a| v[a * 8..a * 8 + 3].to_vec()).collect() };
        let (mut noisy, mut denoised) = (Vec::with_capacity(rows.len()), Vec::with_capacity(rows.len()));
        for row in &rows {
            noisy.push(row.noisy.to_host::<m![A, Lanes]>(&mut device.pdma).await?.into_vec());
            denoised.push(row.denoised.to_host::<m![A, Lanes]>(&mut device.pdma).await?.into_vec());
        }
        drop(rows);
        let mut energy = Vec::new();
        if event {
            for den in &denoised {
                energy.push(self.steering.energy(&mut *device, t, &xyz(den)).await?);
            }
        }
        let ll = if event { self.run.ll(k, self.tapes) } else { Vec::new() };
        if k + 1 < n {
            for (c, den) in denoised.iter_mut().enumerate() {
                let update = self.steering.update(&mut *device, t, &xyz(den)).await?;
                let before = dump::dir().map(|_| den.clone());
                for a in 0..atoms_up {
                    for l in 0..3 {
                        den[a * 8 + l] += update[a * 3 + l];
                    }
                }
                if let Some(before) = before {
                    dump::write("potentials", k, c, 8, &before, den)?;
                }
                self.run.set_update(c, &update, schedule, self.step_scale);
            }
        }
        if event {
            let parents = self.run.weigh(k, n, energy, ll, self.tapes)?;
            noisy = parents.iter().map(|&c| noisy[c].clone()).collect();
            denoised = parents.iter().map(|&c| denoised[c].clone()).collect();
        }
        let mut rows = Vec::with_capacity(noisy.len());
        for (noisy, denoised) in noisy.into_iter().zip(denoised) {
            let noisy: Coordinates<A> = upload(device, noisy).await?;
            let denoised: Coordinates<A> = upload(device, denoised).await?;
            rows.push(Denoised { noisy, denoised });
        }
        Ok(rows)
    }
}

/// `FURIBOLTZ_GUIDE_DUMP=<dir>` (off by default) writes `denoised` before and after every guided step as
/// `<tag>-step<k>-call<n>.safetensors` (`before`, `after`: `[rows, lanes]` FP32).
pub mod dump {
    use std::{path::PathBuf, sync::OnceLock};

    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();

    pub fn dir() -> Option<&'static PathBuf> {
        DIR.get_or_init(|| std::env::var_os("FURIBOLTZ_GUIDE_DUMP").map(PathBuf::from)).as_ref()
    }

    pub fn write(tag: &str, k: usize, call: usize, lanes: usize, before: &[f32], after: &[f32]) -> eyre::Result<()> {
        let Some(dir) = dir() else { return Ok(()) };
        std::fs::create_dir_all(dir)?;
        use safetensors::{Dtype, tensor::TensorView};
        let bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let (b, a) = (bytes(before), bytes(after));
        let shape = vec![before.len() / lanes, lanes];
        let views = [
            ("before", TensorView::new(Dtype::F32, shape.clone(), &b)?),
            ("after", TensorView::new(Dtype::F32, shape, &a)?),
        ];
        let meta = std::collections::HashMap::from([
            ("step".to_string(), k.to_string()),
            ("call".to_string(), call.to_string()),
            ("tag".to_string(), tag.to_string()),
        ]);
        safetensors::serialize_to_file(
            views,
            &Some(meta),
            &dir.join(format!("{tag}-step{k:03}-call{call:02}.safetensors")),
        )?;
        Ok(())
    }
}
