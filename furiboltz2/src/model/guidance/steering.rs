//! Upstream's `--use_potentials` steering on the device (Boltz-2 `diffusionv2.py` `sample()` with `fk_steering` and
//! `physical_guidance_update`): the physical guidance loop and the FK resampling energies. The contact rows run in
//! their own launch: computed after the launch's other HBM writes they did not repeat on the NPU.
use crate::kernel::potentials::*;
use crate::model::diffusion::shape::{Element, upload, zeros};
use crate::model::features::FeatureBundle;
use super::potentials as pt;
use eyre::{Result, ensure, eyre};
use furiosa_opt_std::prelude::*;

/// Upstream `BoltzSteeringParams`: particles per sample, resampling interval, λ, GD iterations per guided step.
pub const PARTICLES: usize = 3;
pub const FK_INTERVAL: usize = 3;
pub const FK_LAMBDA: f32 = 4.0;
pub const GD_STEPS: usize = 20;
const SPARSE: [(&str, usize, bool); 5] = [
    ("ConnectionsPotential", 2, false),
    ("PoseBustersPotential", 2, false),
    ("ChiralAtomPotential", 4, false),
    ("StereoBondPotential", 4, true),
    ("PlanarBondPotential", 4, true),
];
pub(super) const SPARSE_RW: [f32; 5] = [1.0, 0.1, 1.0, 1.0, 1.0];

fn values(features: &FeatureBundle, name: &str) -> Result<Vec<f64>> {
    use safetensors::Dtype;
    let tensor = features.tensor(name)?;
    Ok(match tensor.dtype() {
        Dtype::F32 => tensor
            .data()
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()) as f64)
            .collect(),
        Dtype::I64 => tensor
            .data()
            .chunks_exact(8)
            .map(|chunk| i64::from_le_bytes(chunk.try_into().unwrap()) as f64)
            .collect(),
        Dtype::BOOL => tensor.data().iter().map(|&byte| byte as f64).collect(),
        dtype => eyre::bail!("{name}: unsupported feature dtype {dtype:?}"),
    })
}
fn ints(features: &FeatureBundle, name: &str) -> Result<Vec<i64>> {
    Ok(values(features, name)?.into_iter().map(|val| val as i64).collect())
}
fn floats(features: &FeatureBundle, name: &str) -> Result<Vec<f32>> {
    Ok(values(features, name)?.into_iter().map(|val| val as f32).collect())
}
fn bools(features: &FeatureBundle, name: &str) -> Result<Vec<bool>> {
    Ok(values(features, name)?.into_iter().map(|val| val != 0.0).collect())
}
fn pairs(values: &[i64]) -> Vec<[usize; 2]> {
    let count = values.len() / 2;
    (0..count)
        .map(|idx| [values[idx] as usize, values[count + idx] as usize])
        .collect()
}

fn exp_interp(start: f64, end: f64, alpha: f64, time: f64) -> f64 {
    start + (end - start) * ((alpha * time).exp() - 1.0) / (alpha.exp() - 1.0)
}
/// ContactPotentital: guidance weight `PiecewiseStepFunction([0.25, 0.75], [0, 0.5, 1])` and union λ at t.
pub(super) fn contact_weight(time: f64) -> f64 {
    if time > 0.75 {
        1.0
    } else if time > 0.25 {
        0.5
    } else {
        0.0
    }
}
pub(super) fn union_lambda(time: f64) -> f64 {
    exp_interp(8.0, 0.0, -2.0, time)
}

/// Host inputs of every potential, from upstream's features (`compute_args` bit for bit). `a_up` is the padded atom
/// count of the sampler rows.
pub struct SteerInputs {
    pub a_up: usize,
    pub(super) pad: Vec<f32>,
    pub(super) chain: Vec<usize>,
    pub(super) sets: Vec<pt::TermSet>,
    contacts: Vec<[usize; 2]>,
    union: Vec<usize>,
    negation: Vec<bool>,
    thresholds: Vec<f32>,
    pub(super) connected: Vec<[usize; 2]>,
    pub(super) symmetric: Vec<[usize; 2]>,
    pub(super) radii: Vec<f32>,
}
impl SteerInputs {
    pub fn from_bundle(features: &FeatureBundle) -> Result<Self> {
        let pad = floats(features, "atom_pad_mask")?;
        let chain = pt::atom_chains(&floats(features, "atom_to_token")?, &floats(features, "asym_id")?);
        let radii = pt::atom_radii(&floats(features, "ref_element")?);
        let sets = vec![
            pt::connections(&ints(features, "connected_atom_index")?),
            pt::posebusters(
                &ints(features, "rdkit_bounds_index")?,
                &floats(features, "rdkit_lower_bounds")?,
                &floats(features, "rdkit_upper_bounds")?,
                &bools(features, "rdkit_bounds_bond_mask")?,
                &bools(features, "rdkit_bounds_angle_mask")?,
                &radii,
            ),
            pt::chiral(
                &ints(features, "chiral_atom_index")?,
                &bools(features, "chiral_atom_orientations")?,
            ),
            pt::stereo(
                &ints(features, "stereo_bond_index")?,
                &bools(features, "stereo_bond_orientations")?,
            ),
            pt::planar(&ints(features, "planar_bond_index")?),
        ];
        let ci = ints(features, "contact_pair_index").unwrap_or_default();
        Ok(Self {
            a_up: pad.len(),
            pad,
            chain,
            sets,
            contacts: pairs(&ci),
            union: ints(features, "contact_union_index")
                .unwrap_or_default()
                .into_iter()
                .map(|idx| idx as usize)
                .collect(),
            negation: bools(features, "contact_negation_mask").unwrap_or_default(),
            thresholds: floats(features, "contact_thresholds").unwrap_or_default(),
            connected: pairs(&ints(features, "connected_chain_index")?),
            symmetric: pairs(&ints(features, "symmetric_chain_index")?),
            radii,
        })
    }
    fn contact_set(&self) -> pt::TermSet {
        let count = self.contacts.len();
        let idx: Vec<i64> = (0..2)
            .flat_map(|role| self.contacts.iter().map(move |pair| pair[role] as i64))
            .collect();
        debug_assert_eq!(idx.len(), 2 * count);
        pt::TermSet::new(2, &idx, None, None, false)
    }
}

struct EnergySet {
    roles: usize,
    terms: usize,
    atoms: Vec<usize>,
    e: [TermEndpoints; 4],
    planes: TermPlaneTable,
    rw: f32,
}
struct ContactEnergy {
    atoms: Vec<usize>,
    pair_planes: Vec<f32>,
    ei: PairEndpoints,
    ej: PairEndpoints,
    pair: PairPlaneTable,
}

pub struct Steering {
    inputs: SteerInputs,
    has_vdw: bool,
    vt: pt::VdwTables,
    de: [TermEndpoints; 4],
    he: [TermEndpoints; 4],
    dp: TermPlaneTable,
    hp: TermPlaneTable,
    inc_d: DistanceOffsets,
    sgn_d: DistanceSigns,
    inc_h: DihedralOffsets,
    sgn_h: DihedralSigns,
    cei: PairEndpoints,
    cej: PairEndpoints,
    cpair: PairPlaneTable,
    inc_c: ContactOffsets,
    sgn_c: ContactSigns,
    s_rows: MovingOffsets,
    slot: MovingSlots,
    mask: MovingMask,
    s_chain: MovingOffsets,
    x_chain: MovingSlots,
    vitems: Vec<(TermEndpoints, TermEndpoints, TermPlaneTable)>,
    ks: Vec<HbmScalar<usize>>,
    vinc_i: OverlapOffsets,
    vinc_j: OverlapOffsets,
    vsg_i: HbmTensor<f32, Chip, m![Atoms, OverlapContributions]>,
    vsg_j: HbmTensor<f32, Chip, m![Atoms, OverlapContributions]>,
    cidx: ChainAtomOffsets,
    cd: DistanceContributionRows,
    ch: DihedralContributionRows,
    ccr: ContactContributionRows,
    pi: OverlapFirstSums,
    pj: OverlapSecondSums,
    gvdw: AtomPositions,
    gcom: MovingRows,
    comr: ChainCenters,
    ccom: DistanceContributionRows,
    energy_sets: Vec<EnergySet>,
    contact_energy: Option<ContactEnergy>,
}

async fn table<T: Element, Table: M>(device: &mut Device, values: &[T]) -> Result<HbmTensor<T, Chip, Table>> {
    upload(device, values.to_vec()).await
}

async fn zero_table<Table: M>(device: &mut Device) -> Result<HbmTensor<f32, Chip, Table>> {
    zeros(device).await
}
async fn term_dev(device: &mut Device, tb: &pt::TermTablesHost) -> Result<([TermEndpoints; 4], TermPlaneTable)> {
    let mut endpoints = Vec::new();
    for role in 0..4 {
        endpoints.push(table::<i32, m![Groups, Slots]>(device, &tb.e[role]).await?);
    }
    let endpoints: [TermEndpoints; 4] = endpoints.try_into().map_err(|_| eyre!("term tables"))?;
    Ok((endpoints, table::<f32, m![TermPlanes, Groups, Slots]>(device, &tb.planes).await?))
}

impl Steering {
    pub fn check(inputs: &SteerInputs) -> Result<()> {
        ensure!(
            inputs.a_up <= pt::VDW_AX,
            "--use_potentials: {} atoms exceed the potentials' {} rows",
            inputs.a_up,
            pt::VDW_AX
        );
        let cset = inputs.contact_set();
        let mut all: Vec<&pt::TermSet> = inputs.sets.iter().collect();
        all.push(&cset);
        let atoms = pt::moving_set(&all).map_err(|err| eyre!("--use_potentials: {err}"))?;
        pt::stack_tables(
            &[&inputs.sets[0], &inputs.sets[1]],
            &atoms,
            false,
            pt::PT_DG,
        )
        .map_err(|err| eyre!("--use_potentials: {err}"))?;
        pt::stack_tables(
            &[&inputs.sets[2], &inputs.sets[3], &inputs.sets[4]],
            &atoms,
            true,
            pt::PT_DH,
        )
        .map_err(|err| eyre!("--use_potentials: {err}"))?;
        pt::contact_tables(
            &inputs.contacts,
            &inputs.union,
            &inputs.negation,
            &inputs.thresholds,
            &atoms,
        )
        .map_err(|err| eyre!("--use_potentials: {err}"))?;
        pt::vdw_tables(&inputs.chain, &inputs.pad, &inputs.connected, &inputs.radii)
            .map_err(|err| eyre!("--use_potentials: {err}"))?;
        pt::com_tables(&inputs.chain, &inputs.pad, &inputs.symmetric, 1.0)
            .map_err(|err| eyre!("--use_potentials: {err}"))?;
        Ok(())
    }

    pub async fn new(device: &mut Device, inputs: SteerInputs) -> Result<Self> {
        Self::check(&inputs)?;
        let cset = inputs.contact_set();
        let mut all: Vec<&pt::TermSet> = inputs.sets.iter().collect();
        all.push(&cset);
        let atoms = pt::moving_set(&all).map_err(|err| eyre!(err))?;
        let sets = &inputs.sets;
        let dt =
            pt::stack_tables(&[&sets[0], &sets[1]], &atoms, false, pt::PT_DG).map_err(|err| eyre!(err))?;
        let ht = pt::stack_tables(&[&sets[2], &sets[3], &sets[4]], &atoms, true, pt::PT_DH)
            .map_err(|err| eyre!(err))?;
        let ct = pt::contact_tables(
            &inputs.contacts,
            &inputs.union,
            &inputs.negation,
            &inputs.thresholds,
            &atoms,
        )
        .map_err(|err| eyre!(err))?;
        let fh = pt::full_tables(&atoms, &inputs.chain);
        let vt = pt::vdw_tables(&inputs.chain, &inputs.pad, &inputs.connected, &inputs.radii)
            .map_err(|err| eyre!(err))?;
        let mut de = Vec::new();
        let mut he = Vec::new();
        for role in 0..4 {
            de.push(table::<i32, m![Groups, Slots]>(device, &dt.e[role]).await?);
            he.push(table::<i32, m![Groups, Slots]>(device, &ht.e[role]).await?);
        }
        let (de, he): ([TermEndpoints; 4], [TermEndpoints; 4]) = (
            de.try_into().map_err(|_| eyre!("tables"))?,
            he.try_into().map_err(|_| eyre!("tables"))?,
        );
        let mut vitems = Vec::new();
        for it in &vt.items {
            vitems.push((
                table::<i32, m![Groups, Slots]>(device, &it.ei).await?,
                table::<i32, m![Groups, Slots]>(device, &it.ej).await?,
                table::<f32, m![TermPlanes, Groups, Slots]>(device, &it.planes).await?,
            ));
        }
        let mut ks = Vec::new();
        for item_idx in 0..vt.items.len() {
            ks.push(HbmScalar::from_host(item_idx, &mut device.pdma).await?);
        }
        let mut energy_sets = Vec::new();
        for (set_idx, set) in sets.iter().enumerate() {
            if set.len() == 0 {
                continue;
            }
            let atoms_e = pt::moving_set(&[set]).map_err(|err| eyre!(err))?;
            let (endpoints, planes) =
                term_dev(device, &pt::term_tables(set, &atoms_e).map_err(|err| eyre!(err))?).await?;
            energy_sets.push(EnergySet {
                roles: SPARSE[set_idx].1,
                terms: set.len(),
                atoms: atoms_e,
                e: endpoints,
                planes,
                rw: SPARSE_RW[set_idx],
            });
        }
        let contact_energy = if inputs.contacts.is_empty() {
            None
        } else {
            let catoms = pt::moving_set(&[&cset]).map_err(|err| eyre!(err))?;
            let contact = pt::contact_tables(
                &inputs.contacts,
                &inputs.union,
                &inputs.negation,
                &inputs.thresholds,
                &catoms,
            )
            .map_err(|err| eyre!(err))?;
            Some(ContactEnergy {
                atoms: catoms,
                pair_planes: contact.pair.clone(),
                ei: table::<i32, m![Groups, PairSlots]>(device, &contact.ei).await?,
                ej: table::<i32, m![Groups, PairSlots]>(device, &contact.ej).await?,
                pair: table::<f32, m![ParameterRows, Groups, PairSlots]>(device, &contact.pair).await?,
            })
        };
        Ok(Self {
            has_vdw: vt.pairs > 0,
            de,
            he,
            dp: table::<f32, m![TermPlanes, Groups, Slots]>(device, &dt.planes).await?,
            hp: table::<f32, m![TermPlanes, Groups, Slots]>(device, &ht.planes).await?,
            inc_d: table::<i32, m![Moving, DistanceKinds, Contributions]>(device, &dt.inc).await?,
            sgn_d: table::<f32, m![Moving, DistanceKinds, Contributions]>(device, &dt.sign).await?,
            inc_h: table::<i32, m![Moving, DihedralKinds, DihedralContributions]>(device, &ht.inc).await?,
            sgn_h: table::<f32, m![Moving, DihedralKinds, DihedralContributions]>(device, &ht.sign).await?,
            cei: table::<i32, m![Groups, PairSlots]>(device, &ct.ei).await?,
            cej: table::<i32, m![Groups, PairSlots]>(device, &ct.ej).await?,
            cpair: table::<f32, m![ParameterRows, Groups, PairSlots]>(device, &ct.pair).await?,
            inc_c: table::<i32, m![Moving, ContactKinds, ContactContributions]>(device, &ct.inc).await?,
            sgn_c: table::<f32, m![Moving, ContactKinds, ContactContributions]>(device, &ct.sign).await?,
            s_rows: table::<i32, m![Moving]>(device, &fh.s_rows).await?,
            slot: table::<i32, m![Atoms]>(device, &fh.slot).await?,
            mask: table::<f32, m![Atoms, Lanes]>(device, &fh.mask).await?,
            s_chain: table::<i32, m![Moving]>(device, &fh.s_chain).await?,
            x_chain: table::<i32, m![Atoms]>(device, &fh.x_chain).await?,
            vitems,
            ks,
            vinc_i: table::<i32, m![Atoms, OverlapContributions]>(device, &vt.inc_i).await?,
            vinc_j: table::<i32, m![Atoms, OverlapContributions]>(device, &vt.inc_j).await?,
            vsg_i: table::<f32, m![Atoms, OverlapContributions]>(device, &vt.sign_i).await?,
            vsg_j: table::<f32, m![Atoms, OverlapContributions]>(device, &vt.sign_j).await?,
            cidx: table::<i32, m![Chains, ChainAtoms]>(device, &pt::com_index(&inputs.chain, &inputs.pad, pt::VDW_AX - 1).map_err(|err| eyre!(err))?).await?,
            cd: zero_table::<m![Groups, Slots, Lanes]>(device).await?,
            ch: zero_table::<m![Roles, Groups, Slots, Lanes]>(device).await?,
            ccr: zero_table::<m![Groups, PairSlots, Lanes]>(device).await?,
            pi: zero_table::<m![OverlapItems, Groups, Lanes]>(device).await?,
            pj: zero_table::<m![OverlapItems, Slots, Lanes]>(device).await?,
            gvdw: zero_table::<m![Atoms, Lanes]>(device).await?,
            gcom: zero_table::<m![Moving, Lanes]>(device).await?,
            comr: zero_table::<m![Chains, Lanes]>(device).await?,
            ccom: zero_table::<m![Groups, Slots, Lanes]>(device).await?,
            energy_sets,
            contact_energy,
            vt,
            inputs,
        })
    }

    fn full_rows(&self, den: &[f32]) -> Vec<f32> {
        let mut rows = vec![0f32; pt::VDW_AX * 8];
        for atom in 0..self.inputs.a_up {
            rows[atom * 8..atom * 8 + 3].copy_from_slice(&den[atom * 3..atom * 3 + 3]);
        }
        rows
    }

    /// Upstream's `guidance_update` at steering time t for denoised coordinates `den` (`[a_up, 3]`): the GD loop.
    pub async fn update(&mut self, device: &mut Device, time: f64, den: &[f32]) -> Result<Vec<f32>> {
        let a_up = self.inputs.a_up;
        ensure!(den.len() == a_up * 3, "denoised rows");
        let cw = if self.inputs.contacts.is_empty() {
            0.0
        } else {
            contact_weight(time)
        };
        let cparams = table::<f32, m![ParameterRows, Lanes]>(device, &pt::contact_params(cw, union_lambda(time))).await?;
        let chs = pt::com_tables(
            &self.inputs.chain,
            &self.inputs.pad,
            &self.inputs.symmetric,
            time,
        )
        .map_err(|err| eyre!(err))?;
        let has_com = chs.pairs.len() > 0;
        let tb = pt::com_term_tables(&chs.pairs).map_err(|err| eyre!(err))?;
        let (ce, cpl) = term_dev(device, &tb).await?;
        let (cinc, csgn) = (
            table::<i32, m![Moving, Contributions]>(device, &tb.inc).await?,
            table::<f32, m![Moving, Contributions]>(device, &tb.sign).await?,
        );
        let ccnt = table::<f32, m![Chains, Lanes]>(device, &chs.cnt).await?;
        let denf = table::<f32, m![Atoms, Lanes]>(device, &self.full_rows(den)).await?;
        let (mut ds, mut gu, mut gu2, mut coords) = (
            zero_table::<m![Moving, Lanes]>(device).await?,
            zero_table::<m![Moving, Lanes]>(device).await?,
            zero_table::<m![Moving, Lanes]>(device).await?,
            zero_table::<m![Moving, Lanes]>(device).await?,
        );
        let (mut guf, mut guf2, mut xf) = (
            zero_table::<m![Atoms, Lanes]>(device).await?,
            zero_table::<m![Atoms, Lanes]>(device).await?,
            zero_table::<m![Atoms, Lanes]>(device).await?,
        );
        launch(
            pot_init_full,
            (&mut *device, &denf, &self.s_rows, &mut ds, &mut coords),
        )
        .await?;
        launch(
            pot_init_full,
            (&mut *device, &denf, &self.s_rows, &mut coords, &mut gu),
        )
        .await?;
        for step in 0..GD_STEPS {
            let wv = pt::full_weights(step, time, has_com, self.has_vdw, cw);
            let (w_com, w_vdw, w_ct) = (wv[0] > 0.0, wv[8] > 0.0, wv[16] > 0.0);
            launch(
                pot_loop_c,
                (
                    &mut *device,
                    &coords,
                    &self.de[0],
                    &self.de[1],
                    &self.dp,
                    &self.he[0],
                    &self.he[1],
                    &self.he[2],
                    &self.he[3],
                    &self.hp,
                    &mut self.cd,
                    &mut self.ch,
                ),
            )
            .await?;
            if w_ct {
                launch(
                    pot_contact_rows,
                    (
                        &mut *device,
                        &coords,
                        &self.cei,
                        &self.cej,
                        &self.cpair,
                        &cparams,
                        &mut self.ccr,
                    ),
                )
                .await?;
            }
            if w_com || w_vdw {
                launch(
                    pot_merge,
                    (&mut *device, &denf, &guf, &coords, &self.slot, &self.mask, &mut xf),
                )
                .await?;
                if w_vdw {
                    for (item_idx, (ei, ej, pl)) in self.vitems.iter().enumerate() {
                        launch(
                            pot_vdw_item,
                            (
                                &mut *device,
                                &xf,
                                ei,
                                ej,
                                pl,
                                &self.ks[item_idx],
                                &mut self.pi,
                                &mut self.pj,
                            ),
                        )
                        .await?;
                    }
                    launch(
                        pot_vdw_grad,
                        (
                            &mut *device,
                            &self.pi,
                            &self.pj,
                            &self.vinc_i,
                            &self.vinc_j,
                            &self.vsg_i,
                            &self.vsg_j,
                            &mut self.gvdw,
                        ),
                    )
                    .await?;
                }
                if w_com {
                    launch(
                        pot_com_seq,
                        (&mut *device, &xf, &self.cidx, &ccnt, &mut self.comr),
                    )
                    .await?;
                    launch(
                        pot_com_c,
                        (&mut *device, &self.comr, &ce[0], &ce[1], &cpl, &mut self.ccom),
                    )
                    .await?;
                    launch(
                        pot_grad_dist,
                        (&mut *device, &self.ccom, &cinc, &csgn, &mut self.gcom),
                    )
                    .await?;
                }
                let wt = table::<f32, m![ParameterRows, Lanes]>(device, &wv).await?;
                launch(
                    pot_loop_full_g,
                    (
                        &mut *device,
                        &self.cd,
                        &self.ch,
                        &self.ccr,
                        &self.inc_d,
                        &self.sgn_d,
                        &self.inc_h,
                        &self.sgn_h,
                        &self.inc_c,
                        &self.sgn_c,
                        &self.gcom,
                        &self.s_chain,
                        &self.x_chain,
                        &self.gvdw,
                        &self.s_rows,
                        &wt,
                        &gu,
                        &ds,
                        &guf,
                        &mut gu2,
                        &mut coords,
                        &mut guf2,
                    ),
                )
                .await?;
                std::mem::swap(&mut guf, &mut guf2);
            } else if w_ct {
                launch(
                    pot_loop_ctg,
                    (
                        &mut *device,
                        &self.cd,
                        &self.ch,
                        &self.ccr,
                        &self.inc_d,
                        &self.sgn_d,
                        &self.inc_h,
                        &self.sgn_h,
                        &self.inc_c,
                        &self.sgn_c,
                        &cparams,
                        &gu,
                        &ds,
                        &mut gu2,
                        &mut coords,
                    ),
                )
                .await?;
            } else {
                launch(
                    pot_loop_g,
                    (
                        &mut *device,
                        &self.cd,
                        &self.ch,
                        &self.inc_d,
                        &self.sgn_d,
                        &self.inc_h,
                        &self.sgn_h,
                        &gu,
                        &ds,
                        &mut gu2,
                        &mut coords,
                    ),
                )
                .await?;
            }
            std::mem::swap(&mut gu, &mut gu2);
        }
        let mut out = zero_table::<m![Atoms, Lanes]>(device).await?;
        launch(
            pot_apply_full,
            (&mut *device, &guf, &gu, &self.slot, &self.mask, &mut out),
        )
        .await?;
        let ov = out.to_host::<m![Atoms, Lanes]>(&mut device.pdma).await?.into_vec();
        Ok((0..a_up)
            .flat_map(|atom| ov[atom * 8..atom * 8 + 3].to_vec())
            .collect())
    }

    /// FK energy of `den` at steering time t: Σ resampling_weight · E_potential in upstream's potential order (FP32
    /// accumulation; each potential's term sum on the host in FP64).
    pub async fn energy(&mut self, device: &mut Device, time: f64, den: &[f32]) -> Result<f32> {
        let mut total_energy = 0f32;
        let chs = pt::com_tables(
            &self.inputs.chain,
            &self.inputs.pad,
            &self.inputs.symmetric,
            time,
        )
        .map_err(|err| eyre!(err))?;
        let coords = table::<f32, m![Atoms, Lanes]>(device, &self.full_rows(den)).await?;
        if chs.pairs.len() > 0 {
            let tb = pt::com_term_tables(&chs.pairs).map_err(|err| eyre!(err))?;
            let (ce, cpl) = term_dev(device, &tb).await?;
            let cnt = table::<f32, m![Chains, Lanes]>(device, &chs.cnt).await?;
            launch(pot_com_seq, (&mut *device, &coords, &self.cidx, &cnt, &mut self.comr)).await?;
            let mut out = zero_table::<m![Groups, Slots / 8, Slots % 8]>(device).await?;
            launch(
                pot_energy_com,
                (&mut *device, &self.comr, &ce[0], &ce[1], &cpl, &mut out),
            )
            .await?;
            let ev = out
                .to_host::<m![Groups, Slots / 8, Slots % 8]>(&mut device.pdma)
                .await?
                .into_vec();
            total_energy += 0.5
                * (0..chs.pairs.len())
                    .map(|term_idx| ev[pt::term_at(term_idx)] as f64)
                    .sum::<f64>() as f32;
        }
        // VDWOverlapPotential (resampling weight `PiecewiseStepFunction([0.6], [0.01, 0])`).
        if self.has_vdw && !(time > 0.6) {
            let mut out = zero_table::<m![OverlapItems, Groups, Slots / 8, Slots % 8]>(device).await?;
            for (item_idx, (ei, ej, pl)) in self.vitems.iter().enumerate() {
                launch(
                    pot_energy_vdw,
                    (&mut *device, &coords, ei, ej, pl, &self.ks[item_idx], &mut out),
                )
                .await?;
            }
            let ev = out
                .to_host::<m![OverlapItems, Groups, Slots / 8, Slots % 8]>(&mut device.pdma)
                .await?
                .into_vec();
            let mut sum = 0f64;
            for (item_idx, it) in self.vt.items.iter().enumerate() {
                for at in 0..pt::PT_TERMS {
                    if it.planes[3 * pt::PT_TERMS + at] == 0.0 {
                        sum += ev[item_idx * pt::PT_TERMS + at] as f64;
                    }
                }
            }
            total_energy += 0.01 * sum as f32;
        }
        for set in &self.energy_sets {
            let xs = table::<f32, m![Moving, Lanes]>(device, &pt::s_rows(den, &set.atoms)).await?;
            let mut out = zero_table::<m![Groups, Slots / 8, Slots % 8]>(device).await?;
            if set.roles == 2 {
                launch(
                    pot_energy_dist,
                    (&mut *device, &xs, &set.e[0], &set.e[1], &set.planes, &mut out),
                )
                .await?;
            } else {
                launch(
                    pot_energy_dihe,
                    (
                        &mut *device,
                        &xs,
                        &set.e[0],
                        &set.e[1],
                        &set.e[2],
                        &set.e[3],
                        &set.planes,
                        &mut out,
                    ),
                )
                .await?;
            }
            let ev = out
                .to_host::<m![Groups, Slots / 8, Slots % 8]>(&mut device.pdma)
                .await?
                .into_vec();
            total_energy += set.rw
                * (0..set.terms)
                    .map(|term_idx| ev[pt::term_at(term_idx)] as f64)
                    .sum::<f64>() as f32;
        }
        if let Some(contact) = &self.contact_energy {
            let xs = table::<f32, m![Moving, Lanes]>(device, &pt::s_rows(den, &contact.atoms)).await?;
            let params = table::<f32, m![ParameterRows, Lanes]>(device, &pt::contact_params(1.0, union_lambda(time))).await?;
            let mut out = zero_table::<m![Groups, PairSlots / 8, PairSlots % 8]>(device).await?;
            launch(
                pot_energy_contact,
                (&mut *device, &xs, &contact.ei, &contact.ej, &contact.pair, &params, &mut out),
            )
            .await?;
            let ev = out
                .to_host::<m![Groups, PairSlots / 8, PairSlots % 8]>(&mut device.pdma)
                .await?
                .into_vec();
            let pair_slots = pt::CT_GP * pt::CT_PP;
            total_energy += (0..pair_slots)
                .filter(|&at| contact.pair_planes[2 * pair_slots + at] != 0.0)
                .map(|at| ev[at] as f64)
                .sum::<f64>() as f32;
        }
        Ok(total_energy)
    }
}

/// Whether step k of n is an FK resampling event (`step % interval == 0 and noise_var > 0`, or the last step).
pub fn fk_event(step: usize, total_steps: usize, noise_var: f64) -> bool {
    (step.is_multiple_of(FK_INTERVAL) && noise_var > 0.0) || step + 1 == total_steps
}

#[derive(Clone, Debug)]
pub struct FkEvent {
    pub step: usize,
    pub energy: Vec<f32>,
    pub weights: Vec<f32>,
    pub parents: Vec<usize>,
}

/// Host state of FK steering over M = samples · particles chains (chain s·P + p): each chain's scaled guidance update,
/// the energy at the previous event, and the parents source (a validation tape's `torch.multinomial` draws or a seeded
/// CDF).
pub struct FkRun {
    pub samples: usize,
    pub particles: usize,
    a_up: usize,
    taped: Option<Vec<crate::api::ResampleEvent>>,
    rng: u64,
    prev: Option<Vec<f32>>,
    sgu: Vec<Vec<f32>>,
    pub events: Vec<FkEvent>,
}
impl FkRun {
    /// `FURIBOLTZ_FK_REPORT=<file>`: the run's resampling events (step, energy, weights, parents) as JSON.
    pub fn write_report(&self) -> eyre::Result<()> {
        let Some(path) = std::env::var_os("FURIBOLTZ_FK_REPORT") else { return Ok(()) };
        let events: Vec<serde_json::Value> = self
            .events
            .iter()
            .map(|event| serde_json::json!({"step": event.step, "energy": event.energy, "weights": event.weights, "parents": event.parents}))
            .collect();
        std::fs::write(path, serde_json::to_vec_pretty(&events)?)?;
        Ok(())
    }
    pub fn new(
        samples: usize,
        a_up: usize,
        taped: Option<Vec<crate::api::ResampleEvent>>,
        seed: u64,
    ) -> Self {
        let num_chains = samples * PARTICLES;
        Self {
            samples,
            particles: PARTICLES,
            a_up,
            taped,
            rng: seed ^ 0x6A09_E667_F3BC_C909,
            prev: None,
            sgu: vec![vec![0f32; a_up * 3]; num_chains],
            events: Vec::new(),
        }
    }
    pub fn chains(&self) -> usize {
        self.samples * self.particles
    }
    /// Step start: `scaled_guidance_update = einsum("bmd,bds->bms", sgu, R)` with each chain's augmentation R (row-major).
    pub fn rotate(&mut self, tapes: &[crate::model::diffusion::sampler::Tape], step: usize) {
        for (chain_sgu, tape) in self.sgu.iter_mut().zip(tapes) {
            let rot = &tape.rot[step * 9..step * 9 + 9];
            for atom in chain_sgu.chunks_exact_mut(3) {
                let orig = [atom[0], atom[1], atom[2]];
                for axis in 0..3 {
                    atom[axis] = orig[0] * rot[axis] + orig[1] * rot[3 + axis] + orig[2] * rot[6 + axis];
                }
            }
        }
    }
    /// After the guidance update of chain c at step k: `scaled = gu · −1 · step_scale · (σ_t − t̂) / t̂` (FP32, upstream order).
    pub fn set_update(
        &mut self,
        chain: usize,
        gu: &[f32],
        sc: &crate::model::diffusion::sampler::StepScalars,
        step_scale: f64,
    ) {
        let (scale, num, den) = (
            step_scale as f32,
            (sc.sigma_t - sc.t_hat) as f32,
            sc.t_hat as f32,
        );
        self.sgu[chain] = gu.iter().map(|&grad| -grad * scale * num / den).collect();
    }
    fn uniform(&mut self) -> f32 {
        self.rng = self.rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut state = self.rng;
        state = (state ^ (state >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        state = (state ^ (state >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((state ^ (state >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }
    /// Event at step k of n: weights from this step's energies and draws, then each new chain's parent.
    /// The ll term at event k from this step's noise and the PREVIOUS step's scaled guidance update: call it before
    /// this step's `set_update`, as upstream does.
    pub fn ll(&self, step: usize, tapes: &[crate::model::diffusion::sampler::Tape]) -> Vec<f32> {
        let num_chains = self.chains();
        let sc = &tapes[0].schedule[step];
        let nv = sc.noise_std * sc.noise_std;
        if nv > 0.0 {
            let mut eps = Vec::with_capacity(num_chains * self.a_up * 3);
            let mut sgu = Vec::with_capacity(num_chains * self.a_up * 3);
            for (chain, tape) in tapes.iter().enumerate() {
                let noise = &tape.eps[step * self.a_up * 3..(step + 1) * self.a_up * 3];
                eps.extend(noise.iter().map(|&val| (sc.noise_std as f32) * val));
                sgu.extend_from_slice(&self.sgu[chain]);
            }
            pt::fk_ll(&eps, &sgu, nv, num_chains)
                .into_iter()
                .map(|val| val as f32)
                .collect()
        } else {
            vec![0f32; num_chains]
        }
    }
    pub fn weigh(
        &mut self,
        step: usize,
        total_steps: usize,
        energy: Vec<f32>,
        ll: Vec<f32>,
        tapes: &[crate::model::diffusion::sampler::Tape],
    ) -> eyre::Result<Vec<usize>> {
        let (num_chains, num_particles) = (self.chains(), self.particles);
        ensure!(
            energy.len() == num_chains && ll.len() == num_chains && tapes.len() == num_chains,
            "FK chains"
        );
        let weights = pt::fk_weights(
            &energy,
            if step == 0 { None } else { self.prev.as_deref() },
            &ll,
            FK_LAMBDA,
            num_particles,
        );
        let last = step + 1 == total_steps;
        let taped: Option<Vec<usize>> = match &self.taped {
            Some(ev) => Some(
                ev.iter()
                    .find(|event| event.step == step)
                    .ok_or_else(|| eyre!("FK tape has no resampling draws for step {step}"))?
                    .parents
                    .clone(),
            ),
            None => None,
        };
        let parents: Vec<usize> = match taped {
            Some(taped_parents) => {
                ensure!(
                    taped_parents.len() == if last { self.samples } else { num_chains },
                    "FK tape event {step}: parent count"
                );
                taped_parents
            }
            None => {
                let keep = if last { 1 } else { num_particles };
                let mut out = Vec::with_capacity(self.samples * keep);
                for sample in 0..self.samples {
                    let sample_weights = &weights[sample * num_particles..(sample + 1) * num_particles];
                    for _ in 0..keep {
                        let threshold = self.uniform() * sample_weights.iter().sum::<f32>();
                        let mut acc = 0f32;
                        let particle = (0..num_particles)
                            .find(|&idx| {
                                acc += sample_weights[idx];
                                acc > threshold
                            })
                            .unwrap_or(num_particles - 1);
                        out.push(sample * num_particles + particle);
                    }
                }
                out
            }
        };
        self.prev = Some(parents.iter().map(|&parent| energy[parent]).collect());
        self.sgu = parents.iter().map(|&parent| self.sgu[parent].clone()).collect();
        self.events.push(FkEvent {
            step,
            energy,
            weights,
            parents: parents.clone(),
        });
        Ok(parents)
    }
    pub fn check_schedule(&self, tapes: &[crate::model::diffusion::sampler::Tape]) -> eyre::Result<()> {
        let Some(ev) = &self.taped else { return Ok(()) };
        let total_steps = tapes[0].steps;
        let ours: Vec<usize> = (0..total_steps)
            .filter(|&step| {
                let scalars = &tapes[0].schedule[step];
                fk_event(step, total_steps, scalars.noise_std * scalars.noise_std)
            })
            .collect();
        let theirs: Vec<usize> = ev.iter().map(|event| event.step).collect();
        ensure!(
            ours == theirs,
            "FK tape resampling steps {theirs:?} differ from the schedule's {ours:?}"
        );
        Ok(())
    }
}
