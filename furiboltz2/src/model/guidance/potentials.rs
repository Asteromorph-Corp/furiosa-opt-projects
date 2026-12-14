//! The host tables of the physical potentials (`fb_k_potentials`). Terms sit on `[Groups, Slots]`: term `q` on slice
//! `q % 256` at slot `q / 256`, so the energy sums run as a tree close to torch's cascade sum.

pub const PT_GP: usize = 256;
pub const PT_PD: usize = 32;
pub const PT_TERMS: usize = PT_GP * PT_PD;
pub const PT_SA: usize = 256;
pub const PT_DG: usize = 64;
pub const PT_PLANES: usize = 8;
pub fn term_at(term_idx: usize) -> usize {
    (term_idx % PT_GP) * PT_PD + term_idx / PT_GP
}

/// One potential's terms (upstream `compute_args`): 2 (distance) or 4 (dihedral) global atom ids per term, FP32 bounds
/// (±inf where upstream passes None or inf), and the |φ| flag (`AbsDihedralPotential`).
#[derive(Debug, Clone)]
pub struct TermSet {
    pub roles: usize,
    pub index: Vec<[usize; 4]>,
    pub lb: Vec<f32>,
    pub ub: Vec<f32>,
    pub abs: bool,
}

impl TermSet {
    pub fn new(
        roles: usize,
        index: &[i64],
        lb: Option<&[f32]>,
        ub: Option<&[f32]>,
        abs: bool,
    ) -> Self {
        let terms = index.len() / roles;
        let idx = (0..terms)
            .map(|term_idx| {
                let mut endpoints = [0usize; 4];
                for role in 0..roles {
                    endpoints[role] = index[role * terms + term_idx] as usize;
                }
                endpoints
            })
            .collect();
        TermSet {
            roles,
            index: idx,
            lb: lb.map(|vals| vals.to_vec()).unwrap_or(vec![f32::NEG_INFINITY; terms]),
            ub: ub.map(|vals| vals.to_vec()).unwrap_or(vec![f32::INFINITY; terms]),
            abs,
        }
    }
    pub fn len(&self) -> usize {
        self.index.len()
    }
}

pub fn moving_set(sets: &[&TermSet]) -> Result<Vec<usize>, String> {
    let mut atoms: Vec<usize> = sets
        .iter()
        .flat_map(|set| {
            set.index
                .iter()
                .flat_map(move |endpoints| endpoints[..set.roles].iter().copied())
        })
        .collect();
    atoms.sort_unstable();
    atoms.dedup();
    if atoms.len() > PT_SA {
        return Err(format!("{} moving atoms > {PT_SA}", atoms.len()));
    }
    Ok(atoms)
}

pub struct TermTablesHost {
    pub e: [Vec<i32>; 4],
    /// Term attribute planes `[Planes, Groups * Slots]`: 0 = lower bound, 1 = upper bound, 2 = |φ| flag,
    /// 3 = pad (1 on padding terms).
    pub planes: Vec<f32>,
    pub inc: Vec<i32>,
    pub sign: Vec<f32>,
}

/// Terms in input order; each moving atom lists its contributions in upstream's `scatter_reduce` order. Padding terms
/// and incidences point at spread rows (a gather whose padding all hits one row is a DRAM hot spot). Errors past the
/// caps.
pub fn term_tables(set: &TermSet, atoms: &[usize]) -> Result<TermTablesHost, String> {
    let num_terms = set.len();
    if num_terms > PT_TERMS {
        return Err(format!("{num_terms} terms > {PT_TERMS}"));
    }
    let sidx = |atom: usize| {
        atoms
            .binary_search(&atom)
            .map_err(|_| format!("atom {atom} not in S"))
    };
    let mut endpoints: [Vec<i32>; 4] = std::array::from_fn(|_| vec![0i32; PT_TERMS]);
    let mut planes = vec![0f32; PT_PLANES * PT_TERMS];
    for term_idx in 0..PT_TERMS {
        let at = term_at(term_idx);
        if term_idx < num_terms {
            for role in 0..4 {
                endpoints[role][at] = (sidx(set.index[term_idx][role % set.roles])? * 32) as i32;
            }
            planes[at] = set.lb[term_idx];
            planes[PT_TERMS + at] = set.ub[term_idx];
            planes[2 * PT_TERMS + at] = if set.abs { 1.0 } else { 0.0 };
        } else {
            for role in 0..4 {
                endpoints[role][at] = (((at + role) % PT_SA) * 32) as i32;
            }
            planes[at] = f32::NEG_INFINITY;
            planes[PT_TERMS + at] = f32::INFINITY;
            planes[3 * PT_TERMS + at] = 1.0;
        }
    }
    let dihedral = set.roles == 4;
    let rows = if dihedral { 4 * PT_TERMS } else { PT_TERMS };
    let (mut inc, mut sign) = (vec![0i32; PT_SA * PT_DG], vec![0f32; PT_SA * PT_DG]);
    let mut deg = vec![0usize; PT_SA];
    for role in 0..set.roles {
        for term_idx in 0..num_terms {
            let slot = sidx(set.index[term_idx][role])?;
            if deg[slot] >= PT_DG {
                return Err(format!("atom {} has > {PT_DG} incidences", atoms[slot]));
            }
            let (row, sg) = if dihedral {
                (role * PT_TERMS + term_at(term_idx), 1.0)
            } else {
                (term_at(term_idx), if role == 0 { 1.0 } else { -1.0 })
            };
            inc[slot * PT_DG + deg[slot]] = (row * 32) as i32;
            sign[slot * PT_DG + deg[slot]] = sg;
            deg[slot] += 1;
        }
    }
    for slot in 0..PT_SA {
        for inc_idx in deg[slot]..PT_DG {
            inc[slot * PT_DG + inc_idx] = (((slot * PT_DG + inc_idx) % rows) * 32) as i32;
        }
    }
    Ok(TermTablesHost {
        e: endpoints,
        planes,
        inc,
        sign,
    })
}

/// Moving-atom coordinate rows `[Moving, Lanes]` from `[Atoms, 3]` (unused slots repeat spread atoms).
pub fn s_rows(coords: &[f32], atoms: &[usize]) -> Vec<f32> {
    let a_up = coords.len() / 3;
    let mut rows = vec![0f32; PT_SA * 8];
    for slot in 0..PT_SA {
        let atom = if slot < atoms.len() { atoms[slot] } else { slot % a_up };
        rows[slot * 8..slot * 8 + 3].copy_from_slice(&coords[atom * 3..atom * 3 + 3]);
    }
    rows
}

/// Upstream `const.vdw_radii` (elements 1…118; the rest are 0).
pub const VDW_RADII: [f32; 118] = [
    1.2, 1.4, 2.2, 1.9, 1.8, 1.7, 1.6, 1.55, 1.5, 1.54, 2.4, 2.2, 2.1, 2.1, 1.95, 1.8, 1.8, 1.88,
    2.8, 2.4, 2.3, 2.15, 2.05, 2.05, 2.05, 2.05, 2.0, 2.0, 2.0, 2.1, 2.1, 2.1, 2.05, 1.9, 1.9,
    2.02, 2.9, 2.55, 2.4, 2.3, 2.15, 2.1, 2.05, 2.05, 2.0, 2.05, 2.1, 2.2, 2.2, 2.25, 2.2, 2.1,
    2.1, 2.16, 3.0, 2.7, 2.5, 2.48, 2.47, 2.45, 2.43, 2.42, 2.4, 2.38, 2.37, 2.35, 2.33, 2.32, 2.3,
    2.28, 2.27, 2.25, 2.2, 2.1, 2.05, 2.0, 2.0, 2.05, 2.1, 2.05, 2.2, 2.3, 2.3, 2.0, 2.0, 2.0, 2.0,
    2.0, 2.0, 2.4, 2.0, 2.3, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0,
    2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0,
];
/// Per-atom vdW radius from the one-hot `ref_element [A, 128]` (`ref_element.float() @ vdw_radii`: one nonzero term).
pub fn atom_radii(ref_element: &[f32]) -> Vec<f32> {
    ref_element
        .chunks_exact(128)
        .map(|elem_row| {
            elem_row
                .iter()
                .enumerate()
                .filter(|&(_, &weight)| weight != 0.0)
                .map(|(atomic_num, &weight)| {
                    weight
                        * if (1..119).contains(&atomic_num) {
                            VDW_RADII[atomic_num - 1]
                        } else {
                            0.0
                        }
                })
                .sum()
        })
        .collect()
}
pub fn connections(index: &[i64]) -> TermSet {
    let num_terms = index.len() / 2;
    TermSet::new(2, index, None, Some(&vec![2.0; num_terms]), false)
}
/// `PoseBustersPotential` (bond / angle buffers 0.125, clash 0.10): RDKit bounds scaled per class, clash ub = inf,
/// then lb = max(lb, 0.35 + mean vdW radius) off bonds and ub = min(ub, …) on bonds. FP32 as torch (`x *= 0.875` etc.).
pub fn posebusters(
    index: &[i64],
    lower: &[f32],
    upper: &[f32],
    bond: &[bool],
    angle: &[bool],
    radii: &[f32],
) -> TermSet {
    let num_terms = lower.len();
    let (mut lb, mut ub) = (lower.to_vec(), upper.to_vec());
    let (bb, ab, cb) = (0.125f64, 0.125f64, 0.10f64);
    for term_idx in 0..num_terms {
        let (lo, hi) = match (bond[term_idx], angle[term_idx]) {
            (true, false) => (1.0 - bb, Some(1.0 + bb)),
            (false, true) => (1.0 - ab, Some(1.0 + ab)),
            (true, true) => (1.0 - bb.min(ab), Some(1.0 + bb.min(ab))),
            (false, false) => (1.0 - cb, None),
        };
        lb[term_idx] *= lo as f32;
        ub[term_idx] = match hi {
            Some(hi_scale) => ub[term_idx] * hi_scale as f32,
            None => f32::INFINITY,
        };
        let cut = 0.35f32
            + (radii[index[term_idx] as usize] + radii[index[num_terms + term_idx] as usize]) / 2.0;
        if bond[term_idx] {
            ub[term_idx] = ub[term_idx].min(cut);
        } else {
            lb[term_idx] = lb[term_idx].max(cut);
        }
    }
    TermSet::new(2, index, Some(&lb), Some(&ub), false)
}
/// `buffer` of upstream's chiral and stereo-bond potentials (`potentials.py`): its literal, not π/6.
#[allow(clippy::approx_constant)]
const UPSTREAM_ANGLE_BUFFER: f64 = 0.52360;
/// `ChiralAtomPotential` (buffer 0.52360): R → lb = 0.5236; S → ub = −0.5236 (signed φ).
pub fn chiral(index: &[i64], is_r: &[bool]) -> TermSet {
    let buf = UPSTREAM_ANGLE_BUFFER;
    let lb: Vec<f32> = is_r
        .iter()
        .map(|&flag| if flag { buf as f32 } else { f32::NEG_INFINITY })
        .collect();
    let ub: Vec<f32> = is_r
        .iter()
        .map(|&flag| if flag { f32::INFINITY } else { (-buf) as f32 })
        .collect();
    TermSet::new(4, index, Some(&lb), Some(&ub), false)
}
/// `StereoBondPotential` (buffer 0.52360, |φ|): E → lb = π − 0.5236; Z → ub = 0.5236.
pub fn stereo(index: &[i64], is_e: &[bool]) -> TermSet {
    let buf = UPSTREAM_ANGLE_BUFFER;
    let lb: Vec<f32> = is_e
        .iter()
        .map(|&flag| {
            if flag {
                (std::f64::consts::PI - buf) as f32
            } else {
                f32::NEG_INFINITY
            }
        })
        .collect();
    let ub: Vec<f32> = is_e
        .iter()
        .map(|&flag| if flag { f32::INFINITY } else { buf as f32 })
        .collect();
    TermSet::new(4, index, Some(&lb), Some(&ub), true)
}
/// `PlanarBondPotential` (buffer 0.26180, |φ|): `planar_bond_index [6, n]` → impropers (1, 2, 3, 0) and (4, 5, 0, 3) per
/// bond, term order bond-major (`[:, improper].swapaxes(0, 1).flatten(1)`); ub = 0.2618.
pub fn planar(index6: &[i64]) -> TermSet {
    let num_bonds = index6.len() / 6;
    const IMP: [[usize; 4]; 2] = [[1, 2, 3, 0], [4, 5, 0, 3]];
    let mut idx = vec![0i64; 4 * 2 * num_bonds];
    for bond in 0..num_bonds {
        for imp_idx in 0..2 {
            for role in 0..4 {
                idx[role * 2 * num_bonds + 2 * bond + imp_idx] =
                    index6[IMP[imp_idx][role] * num_bonds + bond];
            }
        }
    }
    TermSet::new(4, &idx, None, Some(&vec![0.26180f64 as f32; 2 * num_bonds]), true)
}

pub const VDW_AX: usize = 4096;
pub const VDW_VI: usize = 64;
pub const VDW_DV: usize = 16;
pub struct VdwItem {
    pub ei: Vec<i32>,
    pub ej: Vec<i32>,
    pub planes: Vec<f32>,
}
pub struct VdwTables {
    pub items: Vec<VdwItem>,
    pub inc_i: Vec<i32>,
    pub sign_i: Vec<f32>,
    pub inc_j: Vec<i32>,
    pub sign_j: Vec<f32>,
    pub pairs: usize,
}
pub fn atom_chains(atom_to_token: &[f32], asym: &[f32]) -> Vec<usize> {
    let num_tokens = asym.len();
    atom_to_token
        .chunks_exact(num_tokens)
        .map(|row| {
            row.iter()
                .zip(asym)
                .map(|(&weight, &asym_id)| weight * asym_id)
                .sum::<f32>() as usize
        })
        .collect()
}
/// Upstream's pair set: i < j, both unpadded, both in multi-atom chains, chains distinct and not connected; lb =
/// (r_i + r_j)·(1 − 0.225) in FP32. Items: per later chain, 32-partner blocks × every earlier valid atom in 256-blocks.
pub fn vdw_tables(
    chain: &[usize],
    pad: &[f32],
    connected: &[[usize; 2]],
    radii: &[f32],
) -> Result<VdwTables, String> {
    let num_atoms = chain.len();
    if num_atoms > VDW_AX {
        return Err(format!("{num_atoms} atoms > {VDW_AX}"));
    }
    let nc = chain.iter().copied().max().unwrap_or(0) + 1;
    let mut size = vec![0usize; nc];
    for atom in 0..num_atoms {
        if pad[atom] != 0.0 {
            size[chain[atom]] += 1;
        }
    }
    let ok_atom = |atom: usize| pad[atom] != 0.0 && size[chain[atom]] > 1;
    let real: Vec<usize> = (0..num_atoms)
        .filter(|&atom| pad[atom] != 0.0)
        .map(|atom| chain[atom])
        .collect();
    let mut seen = vec![false; nc];
    for idx in 0..real.len() {
        if idx > 0 && real[idx] != real[idx - 1] && seen[real[idx]] {
            return Err("chains are not contiguous in atom order".into());
        }
        seen[real[idx]] = true;
    }
    let linked = |chain_a: usize, chain_b: usize| {
        chain_a == chain_b
            || connected.iter().any(|edge| {
                (edge[0] == chain_a && edge[1] == chain_b)
                    || (edge[0] == chain_b && edge[1] == chain_a)
            })
    };
    let buf = (1.0f64 - 0.225) as f32;
    let mut items = Vec::new();
    let (mut inc_i, mut inc_j) = (vec![Vec::new(); num_atoms], vec![Vec::new(); num_atoms]);
    let mut pairs = 0usize;
    for cb in 0..nc {
        let jat: Vec<usize> = (0..num_atoms)
            .filter(|&atom_j| chain[atom_j] == cb && ok_atom(atom_j))
            .collect();
        for jb in jat.chunks(PT_PD) {
            let iat: Vec<usize> = (0..num_atoms)
                .filter(|&atom_i| ok_atom(atom_i) && !linked(chain[atom_i], cb) && atom_i < jb[0])
                .collect();
            if iat
                .iter()
                .any(|&atom_i| jb.iter().any(|&atom_j| atom_i >= atom_j))
            {
                return Err("chains are not contiguous in atom order".into());
            }
            for ib in iat.chunks(PT_GP) {
                let item_idx = items.len();
                if item_idx >= VDW_VI {
                    return Err(format!("> {VDW_VI} VDW work items"));
                }
                let (mut ei, mut ej) = (vec![0i32; PT_TERMS], vec![0i32; PT_TERMS]);
                let mut planes = vec![0f32; PT_PLANES * PT_TERMS];
                for group in 0..PT_GP {
                    for slot in 0..PT_PD {
                        let term_idx = group * PT_PD + slot;
                        let real = group < ib.len() && slot < jb.len();
                        ei[term_idx] =
                            ((if group < ib.len() { ib[group] } else { group % num_atoms }) * 32)
                                as i32;
                        ej[term_idx] = ((if slot < jb.len() {
                            jb[slot]
                        } else {
                            (group + slot + 1) % num_atoms
                        }) * 32) as i32;
                        planes[term_idx] = if real {
                            (radii[ib[group]] + radii[jb[slot]]) * buf
                        } else {
                            f32::NEG_INFINITY
                        };
                        planes[PT_TERMS + term_idx] = f32::INFINITY;
                        planes[3 * PT_TERMS + term_idx] = if real { 0.0 } else { 1.0 };
                        pairs += real as usize;
                    }
                }
                for (group, &atom_i) in ib.iter().enumerate() {
                    inc_i[atom_i].push(((item_idx * PT_GP + group) * 32) as i32);
                }
                for (slot, &atom_j) in jb.iter().enumerate() {
                    inc_j[atom_j].push(((item_idx * PT_PD + slot) * 32) as i32);
                }
                items.push(VdwItem { ei, ej, planes });
            }
        }
    }
    let flat = |inc: &[Vec<i32>], rows: usize| -> Result<(Vec<i32>, Vec<f32>), String> {
        let (mut offsets, mut signs) =
            (vec![0i32; VDW_AX * VDW_DV], vec![0f32; VDW_AX * VDW_DV]);
        for atom in 0..VDW_AX {
            let list = if atom < inc.len() {
                &inc[atom][..]
            } else {
                &[][..]
            };
            if list.len() > VDW_DV {
                return Err(format!("atom {atom} in > {VDW_DV} VDW items"));
            }
            for slot in 0..VDW_DV {
                if slot < list.len() {
                    offsets[atom * VDW_DV + slot] = list[slot];
                    signs[atom * VDW_DV + slot] = 1.0;
                } else {
                    offsets[atom * VDW_DV + slot] = (((atom * VDW_DV + slot) % rows) * 32) as i32;
                }
            }
        }
        Ok((offsets, signs))
    };
    let (inc_i, sign_i) = flat(&inc_i, VDW_VI * PT_GP)?;
    let (inc_j, sign_j) = flat(&inc_j, VDW_VI * PT_PD)?;
    Ok(VdwTables {
        items,
        inc_i,
        sign_i,
        inc_j,
        sign_j,
        pairs,
    })
}

/// FK resampling weights from per-particle energies (FP32, upstream order): log G = −E at the first resampling, else
/// E_prev − E; w = softmax(ll + λ·log G) over each sample's `p` particles (λ = `fk_lambda` = 4).
pub fn fk_weights(
    energy: &[f32],
    prev: Option<&[f32]>,
    ll: &[f32],
    lambda: f32,
    particles: usize,
) -> Vec<f32> {
    let log_g: Vec<f32> = match prev {
        None => energy.iter().map(|&val| -val).collect(),
        Some(prev_energy) => prev_energy
            .iter()
            .zip(energy)
            .map(|(prev_val, cur_val)| prev_val - cur_val)
            .collect(),
    };
    let logits: Vec<f32> = ll
        .iter()
        .zip(&log_g)
        .map(|(ll_val, log_g_val)| ll_val + lambda * log_g_val)
        .collect();
    logits
        .chunks_exact(particles)
        .flat_map(|chunk| {
            let max_val = chunk.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = chunk.iter().map(|val| (val - max_val).exp()).collect();
            let sum: f32 = exps.iter().sum();
            exps.into_iter().map(move |val| val / sum)
        })
        .collect()
}
pub fn fk_ll(eps: &[f32], sgu: &[f32], noise_var: f64, particles: usize) -> Vec<f64> {
    let stride = eps.len() / particles;
    (0..particles)
        .map(|particle| {
            (particle * stride..(particle + 1) * stride)
                .map(|idx| {
                    let (eps_val, sgu_val) = (eps[idx] as f64, sgu[idx] as f64);
                    eps_val * eps_val - (eps_val + sgu_val) * (eps_val + sgu_val)
                })
                .sum::<f64>()
                / (2.0 * noise_var)
        })
        .collect()
}

pub const PT_DH: usize = 16;
/// Several potentials of one kind in one term table, with one incidence segment per potential `[Moving, Potentials,
/// max_degree]`.
pub struct StackHost {
    pub e: [Vec<i32>; 4],
    pub planes: Vec<f32>,
    pub inc: Vec<i32>,
    pub sign: Vec<f32>,
}
pub fn stack_tables(
    sets: &[&TermSet],
    atoms: &[usize],
    dihedral: bool,
    dmax: usize,
) -> Result<StackHost, String> {
    let total_terms: usize = sets.iter().map(|set| set.len()).sum();
    if total_terms > PT_TERMS {
        return Err(format!("{total_terms} terms > {PT_TERMS}"));
    }
    let sidx = |atom: usize| {
        atoms
            .binary_search(&atom)
            .map_err(|_| format!("atom {atom} not in S"))
    };
    let np = sets.len();
    let mut endpoints: [Vec<i32>; 4] = std::array::from_fn(|role| {
        (0..PT_TERMS)
            .map(|term_idx| (((term_idx + role) % PT_SA) * 32) as i32)
            .collect()
    });
    let mut planes = vec![0f32; PT_PLANES * PT_TERMS];
    for term_idx in 0..PT_TERMS {
        planes[term_idx] = f32::NEG_INFINITY;
        planes[PT_TERMS + term_idx] = f32::INFINITY;
        planes[3 * PT_TERMS + term_idx] = 1.0;
    }
    let rows = if dihedral { 4 * PT_TERMS } else { PT_TERMS };
    let mut inc: Vec<i32> = (0..PT_SA * np * dmax)
        .map(|idx| ((idx % rows) * 32) as i32)
        .collect();
    let mut sign = vec![0f32; PT_SA * np * dmax];
    let mut q0 = 0;
    for (pot_idx, set) in sets.iter().enumerate() {
        for term_idx in 0..set.len() {
            let at = term_at(q0 + term_idx);
            for role in 0..4 {
                endpoints[role][at] = (sidx(set.index[term_idx][role % set.roles])? * 32) as i32;
            }
            planes[at] = set.lb[term_idx];
            planes[PT_TERMS + at] = set.ub[term_idx];
            planes[2 * PT_TERMS + at] = if set.abs { 1.0 } else { 0.0 };
            planes[3 * PT_TERMS + at] = 0.0;
        }
        let mut deg = vec![0usize; PT_SA];
        for role in 0..set.roles {
            for term_idx in 0..set.len() {
                let slot = sidx(set.index[term_idx][role])?;
                if deg[slot] >= dmax {
                    return Err(format!(
                        "atom {} has > {dmax} incidences in potential {pot_idx}",
                        atoms[slot]
                    ));
                }
                let (row, sg) = if dihedral {
                    (role * PT_TERMS + term_at(q0 + term_idx), 1.0)
                } else {
                    (term_at(q0 + term_idx), if role == 0 { 1.0 } else { -1.0 })
                };
                inc[(slot * np + pot_idx) * dmax + deg[slot]] = (row * 32) as i32;
                sign[(slot * np + pot_idx) * dmax + deg[slot]] = sg;
                deg[slot] += 1;
            }
        }
        q0 += set.len();
    }
    Ok(StackHost {
        e: endpoints,
        planes,
        inc,
        sign,
    })
}

pub const COM_CM: usize = 8;
/// COM tables: masks `[Chains, Atoms, Lanes]`, counts `n + 1` `[Chains, Lanes]`, and the chain-pair term set over
/// COM rows (row = chain id), with `lower_bound = buffer(t) = ExponentialInterpolation(1 → 5, α = −2)(t)` in FP32
/// and `upper_bound = inf`.
pub struct ComHost {
    pub mask: Vec<f32>,
    pub cnt: Vec<f32>,
    pub pairs: TermSet,
    pub chains: usize,
}
pub fn com_buffer(time: f64) -> f32 {
    (1.0 + (5.0 - 1.0) * ((-2.0 * time).exp() - 1.0) / ((-2.0f64).exp() - 1.0)) as f32
}
pub fn com_tables(
    chain: &[usize],
    pad: &[f32],
    symmetric: &[[usize; 2]],
    time: f64,
) -> Result<ComHost, String> {
    let num_atoms = chain.len();
    let nc = (0..num_atoms)
        .filter(|&atom| pad[atom] != 0.0)
        .map(|atom| chain[atom])
        .max()
        .map_or(0, |max_chain| max_chain + 1);
    if nc > COM_CM {
        return Err(format!("{nc} chains > {COM_CM}"));
    }
    if num_atoms > VDW_AX {
        return Err(format!("{num_atoms} atoms > {VDW_AX}"));
    }
    let mut size = vec![0usize; nc.max(1)];
    let mut mask = vec![0f32; COM_CM * VDW_AX * 8];
    for atom in 0..num_atoms {
        if pad[atom] != 0.0 {
            size[chain[atom]] += 1;
            for lane in 0..8 {
                mask[(chain[atom] * VDW_AX + atom) * 8 + lane] = 1.0;
            }
        }
    }
    let cnt: Vec<f32> = (0..COM_CM)
        .flat_map(|chain_idx| [(if chain_idx < nc { size[chain_idx] } else { 0 } + 1) as f32; 8])
        .collect();
    let keep: Vec<[usize; 2]> = symmetric
        .iter()
        .copied()
        .filter(|pair| {
            size.get(pair[0]).copied().unwrap_or(0) > 1
                && size.get(pair[1]).copied().unwrap_or(0) > 1
        })
        .collect();
    let num_pairs = keep.len();
    let idx: Vec<i64> = (0..2)
        .flat_map(|role| keep.iter().map(move |pair| pair[role] as i64))
        .collect();
    let pairs = TermSet::new(2, &idx, Some(&vec![com_buffer(time); num_pairs]), None, false);
    Ok(ComHost {
        mask,
        cnt,
        pairs,
        chains: nc,
    })
}

pub const CT_GP: usize = 256;
pub const CT_PP: usize = 256;
pub const CT_DC: usize = 32;
/// `super::tables::guidance_tables` over a given moving set shared with the physical terms.
pub struct ContactHost {
    pub ei: Vec<i32>,
    pub ej: Vec<i32>,
    pub pair: Vec<f32>,
    pub inc: Vec<i32>,
    pub sign: Vec<f32>,
}
pub fn contact_tables(
    pairs: &[[usize; 2]],
    union: &[usize],
    negation: &[bool],
    thr: &[f32],
    atoms: &[usize],
) -> Result<ContactHost, String> {
    let total_slots = CT_GP * CT_PP;
    let sidx = |atom: usize| {
        atoms
            .binary_search(&atom)
            .map_err(|_| format!("atom {atom} not in S"))
    };
    let mut groups: Vec<usize> = union.to_vec();
    groups.sort_unstable();
    groups.dedup();
    if groups.len() > CT_GP {
        return Err(format!("{} union groups > {CT_GP}", groups.len()));
    }
    let (mut ei, mut ej) = (vec![0i32; total_slots], vec![0i32; total_slots]);
    let mut pair = vec![0f32; 4 * total_slots];
    for pad in &mut pair[3 * total_slots..] {
        *pad = 1.0;
    }
    let mut fill = vec![0usize; CT_GP];
    let mut place = vec![0usize; pairs.len()];
    for pair_idx in 0..pairs.len() {
        let group = groups.binary_search(&union[pair_idx]).unwrap();
        if fill[group] >= CT_PP {
            return Err(format!("union group with > {CT_PP} pairs"));
        }
        let at = group * CT_PP + fill[group];
        fill[group] += 1;
        place[pair_idx] = at;
        ei[at] = (sidx(pairs[pair_idx][0])? * 32) as i32;
        ej[at] = (sidx(pairs[pair_idx][1])? * 32) as i32;
        pair[at] = thr[pair_idx];
        pair[total_slots + at] = if negation[pair_idx] { 1.0 } else { -1.0 };
        pair[2 * total_slots + at] = 1.0;
        pair[3 * total_slots + at] = 0.0;
    }
    for at in 0..total_slots {
        if pair[2 * total_slots + at] == 0.0 {
            ei[at] = ((at % PT_SA) * 32) as i32;
            ej[at] = (((at + 1) % PT_SA) * 32) as i32;
        }
    }
    let mut inc: Vec<i32> = (0..PT_SA * CT_DC)
        .map(|idx| ((idx % total_slots) * 32) as i32)
        .collect();
    let mut sign = vec![0f32; PT_SA * CT_DC];
    let mut deg = vec![0usize; PT_SA];
    for (side, sg) in [(0usize, 1f32), (1, -1f32)] {
        for pair_idx in 0..pairs.len() {
            let slot = sidx(pairs[pair_idx][side])?;
            if deg[slot] >= CT_DC {
                return Err(format!("atom {} touches > {CT_DC} contact pairs", atoms[slot]));
            }
            inc[slot * CT_DC + deg[slot]] = (place[pair_idx] * 32) as i32;
            sign[slot * CT_DC + deg[slot]] = sg;
            deg[slot] += 1;
        }
    }
    Ok(ContactHost {
        ei,
        ej,
        pair,
        inc,
        sign,
    })
}
pub fn contact_params(weight: f64, lambda: f64) -> Vec<f32> {
    [weight as f32, -(weight as f32), lambda as f32, -(lambda as f32)]
        .iter()
        .flat_map(|&val| [val; 8])
        .collect()
}
pub const COM_TC: usize = 2048;
pub fn com_index(chain: &[usize], pad: &[f32], zero_row: usize) -> Result<Vec<i32>, String> {
    let mut idx = vec![(zero_row * 32) as i32; COM_CM * COM_TC];
    let mut fill = [0usize; COM_CM];
    for atom in 0..chain.len() {
        if pad[atom] == 0.0 {
            continue;
        }
        let chain_idx = chain[atom];
        if chain_idx >= COM_CM || fill[chain_idx] >= COM_TC {
            return Err(format!("chain {chain_idx} beyond {COM_CM} chains / {COM_TC} atoms"));
        }
        idx[chain_idx * COM_TC + fill[chain_idx]] = (atom * 32) as i32;
        fill[chain_idx] += 1;
    }
    Ok(idx)
}
pub fn com_term_tables(pairs: &TermSet) -> Result<TermTablesHost, String> {
    let atoms: Vec<usize> = (0..COM_CM).collect();
    let mut tb = term_tables(pairs, &atoms)?;
    for role in 0..4 {
        for offset in tb.e[role].iter_mut() {
            *offset %= (COM_CM * 32) as i32;
        }
    }
    Ok(tb)
}

/// Index tables tying the moving-atom rows to the full-atom rows: `s_rows`, `slot`, `mask` and the chain row offsets
/// `s_chain` / `x_chain` (padded atoms → chain 0, as upstream's `com_index`).
pub struct FullHost {
    pub s_rows: Vec<i32>,
    pub slot: Vec<i32>,
    pub mask: Vec<f32>,
    pub s_chain: Vec<i32>,
    pub x_chain: Vec<i32>,
}
pub fn full_tables(atoms: &[usize], chain: &[usize]) -> FullHost {
    let a_up = chain.len();
    let mut s_rows: Vec<i32> = (0..PT_SA)
        .map(|slot| (((slot * 7) % a_up) * 32) as i32)
        .collect();
    let mut s_chain = vec![0i32; PT_SA];
    for (slot, &atom) in atoms.iter().enumerate() {
        s_rows[slot] = (atom * 32) as i32;
        s_chain[slot] = (chain[atom].min(COM_CM - 1) * 32) as i32;
    }
    let mut slot: Vec<i32> = (0..VDW_AX)
        .map(|atom| ((atom % PT_SA) * 32) as i32)
        .collect();
    let mut mask = vec![0f32; VDW_AX * 8];
    for (moving_slot, &atom) in atoms.iter().enumerate() {
        slot[atom] = (moving_slot * 32) as i32;
        for lane in 0..8 {
            mask[atom * 8 + lane] = 1.0;
        }
    }
    let x_chain: Vec<i32> = (0..VDW_AX)
        .map(|atom| {
            ((if atom < a_up {
                chain[atom].min(COM_CM - 1)
            } else {
                0
            }) * 32) as i32
        })
        .collect();
    FullHost {
        s_rows,
        slot,
        mask,
        s_chain,
        x_chain,
    }
}
/// Dense-iteration weights rows `[w_com, w_vdw, w_contact, 0]` × 8 lanes at GD iteration g (0 where inactive).
pub fn full_weights(step: usize, time: f64, com: bool, vdw: bool, contact_w: f64) -> Vec<f32> {
    let w_com = if com && step.is_multiple_of(4) {
        0.5f32
    } else {
        0.0
    };
    let w_vdw = if vdw && step.is_multiple_of(5) && !(time > 0.4) {
        0.125f32
    } else {
        0.0
    };
    let w_ct = if contact_w > 0.0 && step.is_multiple_of(4) {
        contact_w as f32
    } else {
        0.0
    };
    [w_com, w_vdw, w_ct, 0.0]
        .iter()
        .flat_map(|&val| [val; 8])
        .collect()
}
