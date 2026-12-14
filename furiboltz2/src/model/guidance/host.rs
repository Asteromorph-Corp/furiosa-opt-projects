//! Boltz-2's potentials (`boltz/model/potentials/potentials.py`) on host coordinates in FP32, for the tiled sampler
//! (`N > 512`): the host counterpart of `fb_k_potentials`, computed in the same operation order, which is torch's.
//! - [`HostGuide`]: the sampler's default guidance (`contact_guidance_update`).
//! - [`HostSteering`]: `--use_potentials`, the descent steps of `physical_guidance_update` and the FK energies.
use super::potentials::{self, TermSet};
use super::steering::{GD_STEPS, SPARSE_RW, SteerInputs, contact_weight, union_lambda};
use super::tables::{self, ContactFeatures, TemplateRef};
use crate::model::diffusion::tiled_sampler::rigid_align;
use crate::model::features::FeatureBundle;
use crate::model::pipeline::PassOptions;
use eyre::Result;
use std::collections::HashMap;

/// The guidance weights of the sparse potentials, upstream's `get_potentials` as `fb_k_potentials::sparse_gradient`.
const SPARSE_GUIDANCE: [f32; 5] = [0.15, 0.01, 0.1, 0.05, 0.05];

fn difference(lhs: [f32; 3], rhs: [f32; 3]) -> [f32; 3] {
    [lhs[0] - rhs[0], lhs[1] - rhs[1], lhs[2] - rhs[2]]
}

/// `torch.cross(a, b)` bit for bit: component `c` is `fma(a_{c+1}, b_{c+2}, −(a_{c+2}·b_{c+1}))`, as torch's CPU
/// kernel.
fn cross(lhs: [f32; 3], rhs: [f32; 3]) -> [f32; 3] {
    [0, 1, 2].map(|axis| {
        let (next, after) = ((axis + 1) % 3, (axis + 2) % 3);
        lhs[next].mul_add(rhs[after], -(lhs[after] * rhs[next]))
    })
}

/// `torch.linalg.norm(x, dim=-1)` bit for bit: `sqrt(fma(x2, x2, fma(x1, x1, x0²)))`.
fn norm(vector: [f32; 3]) -> f32 {
    vector[2]
        .mul_add(
            vector[2],
            vector[1].mul_add(vector[1], vector[0] * vector[0]),
        )
        .sqrt()
}

/// The dot product of a 1×3 by 3×1 matmul: `(a0·b0 + a1·b1) + a2·b2`, plain FP32.
fn dot(lhs: [f32; 3], rhs: [f32; 3]) -> f32 {
    (lhs[0] * rhs[0] + lhs[1] * rhs[1]) + lhs[2] * rhs[2]
}

fn scaled(vector: [f32; 3], factor: f32) -> [f32; 3] {
    vector.map(|component| component * factor)
}

fn divided(vector: [f32; 3], divisor: f32) -> [f32; 3] {
    vector.map(|component| component / divisor)
}

fn distance(positions: &[[f32; 3]], first: usize, second: usize) -> ([f32; 3], f32) {
    let separation = difference(positions[first], positions[second]);
    (separation, norm(separation))
}

/// The pieces of `DihedralPotential.compute_variable` for atoms `(i, j, k, l)`.
struct Dihedral {
    separation_ij: [f32; 3],
    separation_kj: [f32; 3],
    separation_kl: [f32; 3],
    normal_ijk: [f32; 3],
    normal_jkl: [f32; 3],
    length_kj: f32,
    length_ijk: f32,
    length_jkl: f32,
    angle: f32,
}

/// `φ = sign(r_kj·(n_ijk × n_jkl))·arccos(cos φ)`, with `cos φ = clamp(n_ijk·n_jkl / (|n_ijk|·|n_jkl|), −1, 1)`.
fn dihedral(positions: &[[f32; 3]], atoms: [usize; 4]) -> Dihedral {
    let [atom_i, atom_j, atom_k, atom_l] = atoms.map(|atom| positions[atom]);
    let separation_ij = difference(atom_i, atom_j);
    let separation_kj = difference(atom_k, atom_j);
    let separation_kl = difference(atom_k, atom_l);
    let normal_ijk = cross(separation_ij, separation_kj);
    let normal_jkl = cross(separation_kj, separation_kl);
    let (length_kj, length_ijk, length_jkl) =
        (norm(separation_kj), norm(normal_ijk), norm(normal_jkl));
    // sign(r_kj·(n_ijk × n_jkl)) = sign(|r_kj|²·(r_ij·n_jkl)), a vector identity, and |r_kj|² > 0.
    let orientation = dot(separation_ij, normal_jkl);
    let sign = if orientation > 0.0 {
        1.0
    } else if orientation < 0.0 {
        -1.0
    } else {
        0.0
    };
    // In FP32, −1 + 1e-8 = −1 and 1 − 1e-8 = 1, so upstream's clamp to ±(1 − 1e-8) is a clamp to ±1.
    let cosine = (dot(normal_ijk, normal_jkl) / (length_ijk * length_jkl)).clamp(-1.0, 1.0);
    let angle = cosine.acos() * sign;
    Dihedral {
        separation_ij,
        separation_kj,
        separation_kl,
        normal_ijk,
        normal_jkl,
        length_kj,
        length_ijk,
        length_jkl,
        angle,
    }
}

/// The gradients of φ for the roles i, j, k and l in upstream's closed form.
fn dihedral_gradients(angle: &Dihedral) -> [[f32; 3]; 4] {
    let length_kj_squared = angle.length_kj * angle.length_kj;
    let projection_ij = dot(angle.separation_ij, angle.separation_kj) / length_kj_squared;
    let projection_kl = dot(angle.separation_kl, angle.separation_kj) / length_kj_squared;
    let gradient_i = scaled(
        angle.normal_ijk,
        angle.length_kj / (angle.length_ijk * angle.length_ijk),
    );
    let gradient_l = scaled(
        scaled(
            angle.normal_jkl,
            angle.length_kj / (angle.length_jkl * angle.length_jkl),
        ),
        -1.0,
    );
    let gradient_j = difference(
        scaled(gradient_i, projection_ij - 1.0),
        scaled(gradient_l, projection_kl),
    );
    let gradient_k = difference(
        scaled(gradient_l, projection_kl - 1.0),
        scaled(gradient_i, projection_ij),
    );
    [gradient_i, gradient_j, gradient_k, gradient_l]
}

fn flat_bottom_energy(value: f32, lower: f32, upper: f32) -> f32 {
    (lower - value).max(0.0) + (value - upper).max(0.0)
}

fn flat_bottom_gradient(value: f32, lower: f32, upper: f32) -> f32 {
    f32::from(value > upper) - f32::from(value < lower)
}

/// Each atom's sum of `contributions` (atom, vector), in the order given: upstream's scatter order.
fn scatter(gradient: &mut [[f32; 3]], contributions: impl IntoIterator<Item = (usize, [f32; 3])>) {
    for (atom, contribution) in contributions {
        for axis in 0..3 {
            gradient[atom][axis] += contribution[axis];
        }
    }
}

/// A term set's variable, its value and each role's `dE·∇v` contribution (`|φ|` with the sign flipped where φ < 0).
fn term_value(set: &TermSet, positions: &[[f32; 3]], term: usize) -> (f32, [[f32; 3]; 4]) {
    let atoms = set.index[term];
    if set.roles == 2 {
        let (separation, length) = distance(positions, atoms[0], atoms[1]);
        let direction = divided(separation, length);
        (
            length,
            [direction, scaled(direction, -1.0), [0.0; 3], [0.0; 3]],
        )
    } else {
        let angle = dihedral(positions, atoms);
        let flip = if set.abs && angle.angle < 0.0 {
            -1.0
        } else {
            1.0
        };
        (
            angle.angle * flip,
            dihedral_gradients(&angle).map(|gradient| scaled(gradient, flip)),
        )
    }
}

fn term_set_energy(set: &TermSet, positions: &[[f32; 3]]) -> f32 {
    (0..set.len())
        .map(|term| {
            flat_bottom_energy(
                term_value(set, positions, term).0,
                set.lb[term],
                set.ub[term],
            ) as f64
        })
        .sum::<f64>() as f32
}

fn term_set_gradient(set: &TermSet, positions: &[[f32; 3]]) -> Vec<[f32; 3]> {
    let terms: Vec<(f32, [[f32; 3]; 4])> = (0..set.len())
        .map(|term| {
            let (value, gradients) = term_value(set, positions, term);
            (
                flat_bottom_gradient(value, set.lb[term], set.ub[term]),
                gradients,
            )
        })
        .collect();
    let mut gradient = vec![[0.0f32; 3]; positions.len()];
    for role in 0..set.roles {
        scatter(
            &mut gradient,
            terms.iter().enumerate().map(|(term, (slope, gradients))| {
                (set.index[term][role], scaled(gradients[role], *slope))
            }),
        );
    }
    gradient
}

/// ContactPotentital's pair energies, slopes and unit separations.
fn contact_terms(contacts: &ContactFeatures, positions: &[[f32; 3]]) -> Vec<(f32, f32, [f32; 3])> {
    contacts
        .pairs
        .iter()
        .zip(contacts.thresholds.iter().zip(&contacts.negation))
        .map(|(&[first, second], (&threshold, &negation))| {
            let (separation, length) = distance(positions, first, second);
            let (lower, upper) = if negation {
                (f32::NEG_INFINITY, threshold)
            } else {
                (threshold, f32::INFINITY)
            };
            (
                flat_bottom_energy(length, lower, upper),
                flat_bottom_gradient(length, lower, upper),
                divided(separation, length),
            )
        })
        .collect()
}

fn union_softmax(
    contacts: &ContactFeatures,
    energies: &[f32],
    lambda: f32,
) -> (Vec<f32>, HashMap<usize, f32>) {
    let boltzmann: Vec<f32> = energies
        .iter()
        .map(|energy| (-lambda * energy).exp())
        .collect();
    let mut partition: HashMap<usize, f32> = HashMap::new();
    for (&union, &weight) in contacts.union.iter().zip(&boltzmann) {
        *partition.entry(union).or_default() += weight;
    }
    let softmax: Vec<f32> = contacts
        .union
        .iter()
        .zip(&boltzmann)
        .map(|(union, &weight)| {
            if partition[union] == 0.0 {
                0.0
            } else {
                weight / partition[union]
            }
        })
        .collect();
    let mut expected: HashMap<usize, f32> = HashMap::new();
    for ((&union, &energy), &share) in contacts.union.iter().zip(energies).zip(&softmax) {
        *expected.entry(union).or_default() += energy * share;
    }
    (softmax, expected)
}

fn contact_energy(contacts: &ContactFeatures, lambda: f32, positions: &[[f32; 3]]) -> f32 {
    let energies: Vec<f32> = contact_terms(contacts, positions)
        .iter()
        .map(|term| term.0)
        .collect();
    let (softmax, _) = union_softmax(contacts, &energies, lambda);
    energies
        .iter()
        .zip(&softmax)
        .map(|(&energy, &share)| (energy * share) as f64)
        .sum::<f64>() as f32
}

/// ContactPotentital's gradient: `dE·softmax·(1 + λ·(E − E_union))·r̂`, to each pair's first atoms, then negated to its
/// second.
fn contact_gradient(
    contacts: &ContactFeatures,
    lambda: f32,
    positions: &[[f32; 3]],
) -> Vec<[f32; 3]> {
    let terms = contact_terms(contacts, positions);
    let energies: Vec<f32> = terms.iter().map(|term| term.0).collect();
    let (softmax, expected) = union_softmax(contacts, &energies, lambda);
    let contributions: Vec<[f32; 3]> = terms
        .iter()
        .zip(&softmax)
        .zip(&contacts.union)
        .map(|(((energy, slope, direction), &share), union)| {
            scaled(
                *direction,
                slope * share * (1.0 + lambda * (energy - expected[union])),
            )
        })
        .collect();
    let mut gradient = vec![[0.0f32; 3]; positions.len()];
    scatter(
        &mut gradient,
        contacts
            .pairs
            .iter()
            .zip(&contributions)
            .map(|(pair, &vector)| (pair[0], vector)),
    );
    scatter(
        &mut gradient,
        contacts
            .pairs
            .iter()
            .zip(&contributions)
            .map(|(pair, &vector)| (pair[1], scaled(vector, -1.0))),
    );
    gradient
}

/// TemplateReferencePotential: the template's CB coordinates aligned onto the representative atoms, with each resolved
/// token's distance, unit offset and slope.
fn template_terms(template: &TemplateRef, positions: &[[f32; 3]]) -> Vec<(f32, f32, [f32; 3])> {
    let representative: Vec<[f32; 3]> = template
        .rep_atom
        .iter()
        .map(|&atom| positions[atom])
        .collect();
    let aligned = rigid_align(&template.cb, &representative, &template.mask);
    (0..template.mask.len())
        .map(|token| {
            let offset = difference(representative[token], aligned[token]);
            let length = norm(offset);
            let upper = if template.mask[token] != 0.0 {
                template.threshold
            } else {
                f32::INFINITY
            };
            let slope = flat_bottom_gradient(length, f32::NEG_INFINITY, upper);
            (
                flat_bottom_energy(length, f32::NEG_INFINITY, upper),
                slope,
                scaled(divided(offset, length), template.mask[token]),
            )
        })
        .collect()
}

fn template_energy(template: &TemplateRef, positions: &[[f32; 3]]) -> f32 {
    template_terms(template, positions)
        .iter()
        .map(|term| term.0 as f64)
        .sum::<f64>() as f32
}

fn template_gradient(template: &TemplateRef, positions: &[[f32; 3]]) -> Vec<[f32; 3]> {
    let tokens: Vec<[f32; 3]> = template_terms(template, positions)
        .iter()
        .map(|(_, slope, direction)| scaled(*direction, *slope))
        .collect();
    let mut gradient = vec![[0.0f32; 3]; positions.len()];
    for (atom, &token) in template.atom_token.iter().enumerate().take(positions.len()) {
        gradient[atom] = tokens[token];
    }
    gradient
}

/// VDWOverlapPotential's pairs: atoms `i < j`, unpadded, from different unbonded chains of more than one atom, with
/// lower bound `(r_i + r_j)·(1 − 0.225)`; a grid of cells as wide as the largest bound finds the pairs closer than it.
struct Overlap {
    atoms: Vec<usize>,
    chain: Vec<usize>,
    radius: Vec<f32>,
    linked: Vec<Vec<bool>>,
    cell_size: f32,
}

impl Overlap {
    fn new(inputs: &SteerInputs) -> Self {
        let chains = inputs.chain.iter().copied().max().unwrap_or(0) + 1;
        let mut size = vec![0usize; chains];
        for (atom, &chain) in inputs.chain.iter().enumerate() {
            if inputs.pad[atom] != 0.0 {
                size[chain] += 1;
            }
        }
        let atoms: Vec<usize> = (0..inputs.chain.len())
            .filter(|&atom| inputs.pad[atom] != 0.0 && size[inputs.chain[atom]] > 1)
            .collect();
        let mut linked = vec![vec![false; chains]; chains];
        for (chain, row) in linked.iter_mut().enumerate() {
            row[chain] = true;
        }
        for &[first, second] in &inputs.connected {
            linked[first][second] = true;
            linked[second][first] = true;
        }
        let largest = atoms
            .iter()
            .map(|&atom| inputs.radii[atom])
            .fold(0.0f32, f32::max);
        Self {
            atoms,
            chain: inputs.chain.clone(),
            radius: inputs.radii.clone(),
            linked,
            cell_size: (2.0 * largest * Self::scale()).max(1e-3),
        }
    }

    /// `1 − buffer` in FP32, as torch multiplies by the Python float.
    fn scale() -> f32 {
        (1.0f64 - 0.225) as f32
    }

    fn close_pairs(&self, positions: &[[f32; 3]]) -> Vec<(usize, usize, f32)> {
        let cell_of = |position: [f32; 3]| {
            position.map(|coordinate| (coordinate / self.cell_size).floor() as i64)
        };
        let mut cells: HashMap<[i64; 3], Vec<usize>> = HashMap::new();
        for &atom in &self.atoms {
            cells
                .entry(cell_of(positions[atom]))
                .or_default()
                .push(atom);
        }
        let mut pairs = Vec::new();
        for &first in &self.atoms {
            let home = cell_of(positions[first]);
            for neighbor in (0..27).map(|cell| {
                [
                    home[0] + cell / 9 - 1,
                    home[1] + cell / 3 % 3 - 1,
                    home[2] + cell % 3 - 1,
                ]
            }) {
                for &second in cells.get(&neighbor).into_iter().flatten() {
                    if second <= first || self.linked[self.chain[first]][self.chain[second]] {
                        continue;
                    }
                    let lower = (self.radius[first] + self.radius[second]) * Self::scale();
                    if distance(positions, first, second).1 < lower {
                        pairs.push((first, second, lower));
                    }
                }
            }
        }
        pairs.sort_unstable_by_key(|&(first, second, _)| (first, second));
        pairs
    }

    fn energy(&self, positions: &[[f32; 3]]) -> f32 {
        self.close_pairs(positions)
            .iter()
            .map(|&(first, second, lower)| {
                flat_bottom_energy(distance(positions, first, second).1, lower, f32::INFINITY)
                    as f64
            })
            .sum::<f64>() as f32
    }

    fn gradient(&self, positions: &[[f32; 3]]) -> Vec<[f32; 3]> {
        let pairs = self.close_pairs(positions);
        let contributions: Vec<[f32; 3]> = pairs
            .iter()
            .map(|&(first, second, lower)| {
                let (separation, length) = distance(positions, first, second);
                scaled(
                    divided(separation, length),
                    flat_bottom_gradient(length, lower, f32::INFINITY),
                )
            })
            .collect();
        let mut gradient = vec![[0.0f32; 3]; positions.len()];
        scatter(
            &mut gradient,
            pairs
                .iter()
                .zip(&contributions)
                .map(|(pair, &vector)| (pair.0, vector)),
        );
        scatter(
            &mut gradient,
            pairs
                .iter()
                .zip(&contributions)
                .map(|(pair, &vector)| (pair.1, scaled(vector, -1.0))),
        );
        gradient
    }
}

/// SymmetricChainCOMPotential: each chain's center `Σ x / (n + 1)` over its unpadded atoms (torch's `scatter_reduce`
/// mean includes the zero it starts from), and the symmetric chain pairs bounded below by `potentials::com_buffer(t)`.
struct Centers {
    chain: Vec<usize>,
    pad: Vec<f32>,
    count: Vec<f32>,
    pairs: Vec<[usize; 2]>,
}

impl Centers {
    fn new(inputs: &SteerInputs) -> Self {
        let chains = (0..inputs.chain.len())
            .filter(|&atom| inputs.pad[atom] != 0.0)
            .map(|atom| inputs.chain[atom] + 1)
            .max()
            .unwrap_or(0);
        let mut size = vec![0usize; chains];
        for (atom, &chain) in inputs.chain.iter().enumerate() {
            if inputs.pad[atom] != 0.0 {
                size[chain] += 1;
            }
        }
        let several = |chain: usize| size.get(chain).is_some_and(|&atoms| atoms > 1);
        Self {
            chain: inputs.chain.clone(),
            pad: inputs.pad.clone(),
            count: size.iter().map(|&atoms| (atoms + 1) as f32).collect(),
            pairs: inputs
                .symmetric
                .iter()
                .copied()
                .filter(|&[first, second]| several(first) && several(second))
                .collect(),
        }
    }

    fn centers(&self, positions: &[[f32; 3]]) -> Vec<[f32; 3]> {
        let mut sums = vec![[0.0f32; 3]; self.count.len()];
        scatter(
            &mut sums,
            positions
                .iter()
                .enumerate()
                .filter(|&(atom, _)| self.pad[atom] != 0.0)
                .map(|(atom, &position)| (self.chain[atom], position)),
        );
        sums.iter()
            .zip(&self.count)
            .map(|(&sum, &count)| divided(sum, count))
            .collect()
    }

    fn energy(&self, time: f64, positions: &[[f32; 3]]) -> f32 {
        let centers = self.centers(positions);
        let lower = potentials::com_buffer(time);
        self.pairs
            .iter()
            .map(|&[first, second]| {
                flat_bottom_energy(distance(&centers, first, second).1, lower, f32::INFINITY) as f64
            })
            .sum::<f64>() as f32
    }

    fn gradient(&self, time: f64, positions: &[[f32; 3]]) -> Vec<[f32; 3]> {
        let centers = self.centers(positions);
        let lower = potentials::com_buffer(time);
        let contributions: Vec<[f32; 3]> = self
            .pairs
            .iter()
            .map(|&[first, second]| {
                let (separation, length) = distance(&centers, first, second);
                scaled(
                    divided(separation, length),
                    flat_bottom_gradient(length, lower, f32::INFINITY),
                )
            })
            .collect();
        let mut chain_gradient = vec![[0.0f32; 3]; centers.len()];
        scatter(
            &mut chain_gradient,
            self.pairs
                .iter()
                .zip(&contributions)
                .map(|(pair, &vector)| (pair[0], vector)),
        );
        scatter(
            &mut chain_gradient,
            self.pairs
                .iter()
                .zip(&contributions)
                .map(|(pair, &vector)| (pair[1], scaled(vector, -1.0))),
        );
        self.chain
            .iter()
            .take(positions.len())
            .map(|&chain| chain_gradient.get(chain).copied().unwrap_or([0.0; 3]))
            .collect()
    }
}

struct Descent<'a> {
    centers: Option<(&'a Centers, f64)>,
    overlap: Option<&'a Overlap>,
    sparse: &'a [TermSet],
    contacts: Option<(&'a ContactFeatures, f32)>,
    template: Option<&'a TemplateRef>,
}

struct StepWeights {
    centers: f32,
    overlap: f32,
    contacts: f32,
    template: f32,
}

impl Descent<'_> {
    /// Upstream's guidance loop from `start` (`guidance_update`): `e = Σ_p w_p·g_p` in upstream's potential order,
    /// `update ← update − e`, `positions = start + update`. Returns the update.
    fn run(&self, start: &[[f32; 3]], weights: impl Fn(usize) -> StepWeights) -> Vec<[f32; 3]> {
        let mut update = vec![[0.0f32; 3]; start.len()];
        let mut positions = start.to_vec();
        for step in 0..GD_STEPS {
            let step_weights = weights(step);
            let mut gradient = vec![[0.0f32; 3]; start.len()];
            let mut add = |weight: f32, potential: Vec<[f32; 3]>| {
                scatter(
                    &mut gradient,
                    potential
                        .into_iter()
                        .enumerate()
                        .map(|(atom, vector)| (atom, scaled(vector, weight))),
                );
            };
            if let Some((centers, time)) = self.centers
                && step_weights.centers > 0.0
            {
                add(step_weights.centers, centers.gradient(time, &positions));
            }
            if let Some(overlap) = self.overlap
                && step_weights.overlap > 0.0
            {
                add(step_weights.overlap, overlap.gradient(&positions));
            }
            for (set, &weight) in self.sparse.iter().zip(&SPARSE_GUIDANCE) {
                add(weight, term_set_gradient(set, &positions));
            }
            if let Some((contacts, lambda)) = self.contacts
                && step_weights.contacts > 0.0
            {
                add(
                    step_weights.contacts,
                    contact_gradient(contacts, lambda, &positions),
                );
            }
            if let Some(template) = self.template
                && step_weights.template > 0.0
            {
                add(
                    step_weights.template,
                    template_gradient(template, &positions),
                );
            }
            for atom in 0..start.len() {
                for axis in 0..3 {
                    update[atom][axis] -= gradient[atom][axis];
                    positions[atom][axis] = start[atom][axis] + update[atom][axis];
                }
            }
        }
        update
    }
}

/// TemplateReferencePotential's guidance weight at a descent step: 0.1 every second step (`guidance_interval` 2).
fn template_step_weight(step: usize, weight: f64) -> f32 {
    if step.is_multiple_of(2) {
        weight as f32
    } else {
        0.0
    }
}

pub struct HostGuide {
    contacts: Option<ContactFeatures>,
    template: Option<TemplateRef>,
    steps: usize,
}

impl HostGuide {
    /// The pass's guidance, or `None` when it guides nothing.
    pub fn for_pass(features: &FeatureBundle, pass: &PassOptions) -> Result<Option<Self>> {
        if !pass.contact_guidance {
            return Ok(None);
        }
        match std::env::var("FURIBOLTZ_CONTACT_GUIDANCE").as_deref() {
            Err(_) | Ok("1") => {}
            Ok("0") => {
                eprintln!(
                    "furiboltz: contact/template guidance off (FURIBOLTZ_CONTACT_GUIDANCE=0); the sampler runs unguided"
                );
                return Ok(None);
            }
            Ok(value) => eyre::bail!("FURIBOLTZ_CONTACT_GUIDANCE must be 0 or 1 (got {value:?})"),
        }
        let contacts = tables::contact_features(features)?;
        let template = tables::template_ref(features)?;
        if contacts.is_none() && template.is_none() {
            return Ok(None);
        }
        Ok(Some(Self {
            contacts,
            template,
            steps: pass.sampling_steps,
        }))
    }

    pub fn tag(&self) -> &'static str {
        match (&self.contacts, &self.template) {
            (Some(_), Some(_)) => "joint",
            (None, Some(_)) => "template",
            _ => "contact",
        }
    }

    pub fn guide(&self, step: usize, denoised: &mut [[f32; 3]]) -> bool {
        let contact_schedule =
            tables::contact_guidance_schedule(step, self.steps).filter(|_| self.contacts.is_some());
        let template_schedule = tables::template_guidance_schedule(step, self.steps)
            .filter(|_| self.template.is_some());
        if contact_schedule.is_none() && template_schedule.is_none() {
            return false;
        }
        let (contact_weight, lambda) = contact_schedule.unwrap_or((0.0, 0.0));
        let descent = Descent {
            centers: None,
            overlap: None,
            sparse: &[],
            contacts: self
                .contacts
                .as_ref()
                .map(|contacts| (contacts, lambda as f32)),
            template: self.template.as_ref(),
        };
        let update = descent.run(denoised, |descent_step| StepWeights {
            centers: 0.0,
            overlap: 0.0,
            contacts: if descent_step.is_multiple_of(4) {
                contact_weight as f32
            } else {
                0.0
            },
            template: template_step_weight(descent_step, template_schedule.unwrap_or(0.0)),
        });
        for (position, atom_update) in denoised.iter_mut().zip(&update) {
            for axis in 0..3 {
                position[axis] += atom_update[axis];
            }
        }
        true
    }
}

/// `--use_potentials` on host coordinates: upstream's `get_potentials(boltz2=True)` with FK steering and both guidance
/// updates.
pub struct HostSteering {
    inputs: SteerInputs,
    overlap: Overlap,
    centers: Centers,
    contacts: Option<ContactFeatures>,
    template: Option<TemplateRef>,
}

impl HostSteering {
    pub fn new(features: &FeatureBundle) -> Result<Self> {
        let inputs = SteerInputs::from_bundle(features)?;
        Ok(Self {
            overlap: Overlap::new(&inputs),
            centers: Centers::new(&inputs),
            contacts: tables::contact_features(features)?,
            template: tables::template_ref(features)?,
            inputs,
        })
    }

    pub fn atoms(&self) -> usize {
        self.inputs.a_up
    }

    /// The guidance update of `denoised` at steering time `time`, with the static steering's step weights.
    pub fn update(&self, time: f64, denoised: &[[f32; 3]]) -> Vec<[f32; 3]> {
        let contacts = self
            .contacts
            .as_ref()
            .map(|contacts| (contacts, union_lambda(time) as f32));
        let contact_guidance = if contacts.is_some() {
            contact_weight(time)
        } else {
            0.0
        };
        let descent = Descent {
            centers: Some((&self.centers, time)),
            overlap: Some(&self.overlap),
            sparse: &self.inputs.sets,
            contacts,
            template: self.template.as_ref(),
        };
        let (has_centers, has_overlap) = (
            !self.centers.pairs.is_empty(),
            !self.overlap.atoms.is_empty(),
        );
        descent.run(denoised, |step| {
            let weights =
                potentials::full_weights(step, time, has_centers, has_overlap, contact_guidance);
            StepWeights {
                centers: weights[0],
                overlap: weights[8],
                contacts: weights[16],
                template: template_step_weight(step, 0.1),
            }
        })
    }

    /// The FK energy of `denoised` at steering time `time`, in upstream's potential order.
    pub fn energy(&self, time: f64, denoised: &[[f32; 3]]) -> f32 {
        let mut total_energy = 0.5 * self.centers.energy(time, denoised);
        // `PiecewiseStepFunction([0.6], [0.01, 0])`.
        if time <= 0.6 {
            total_energy += 0.01 * self.overlap.energy(denoised);
        }
        for (set, &weight) in self.inputs.sets.iter().zip(&SPARSE_RW) {
            total_energy += weight * term_set_energy(set, denoised);
        }
        if let Some(contacts) = &self.contacts {
            total_energy += contact_energy(contacts, union_lambda(time) as f32, denoised);
        }
        if let Some(template) = &self.template {
            total_energy += template_energy(template, denoised);
        }
        total_energy
    }
}
