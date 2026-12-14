//! Host-side tables, schedules, and step parameters for contact and template guidance (`ContactPotentital` and
//! `TemplateReferencePotential`).
use crate::model::atom::GEO;

pub const GUIDE_GP: usize = 256;
pub const GUIDE_PP: usize = 256;
pub const GUIDE_SA: usize = 256;
pub const GUIDE_DG: usize = 32;
/// Static tables of the device contact guidance for one target; `atoms` = the moving set S (global atom ids).
pub struct GuideTablesHost {
    pub atoms: Vec<usize>,
    pub s_rows: Vec<i32>,
    pub ei: Vec<i32>,
    pub ej: Vec<i32>,
    pub pair: Vec<f32>,
    pub inc: Vec<i32>,
    pub sign: Vec<f32>,
    pub slot: Vec<i32>,
    pub mask: Vec<f32>,
}
/// Upstream's contact-guidance features (pairs, `contact_union_index`, `contact_negation_mask`, `contact_thresholds`):
/// the input of `guidance_tables`. Only forced contact/pocket constraints produce pairs; P = 0 means no-op.
#[derive(Debug, Clone, PartialEq)]
pub struct ContactFeatures {
    pub pairs: Vec<[usize; 2]>,
    pub union: Vec<usize>,
    pub negation: Vec<bool>,
    pub thresholds: Vec<f32>,
}
impl ContactFeatures {
    /// From the flat feature values (`index` = row 0 then row 1 of `[2, P]`); `None` when P = 0. Every index must be a
    /// whole number and every pair atom one of the `atoms` physical atoms.
    pub fn from_upstream(
        index: &[f64],
        union: &[f64],
        negation: &[f64],
        thresholds: &[f64],
        atoms: usize,
    ) -> Result<Option<Self>, String> {
        let p = thresholds.len();
        if index.len() != 2 * p || union.len() != p || negation.len() != p {
            return Err(format!(
                "contact feature extents differ: index {}, union {}, negation {}, thresholds {p}",
                index.len(),
                union.len(),
                negation.len()
            ));
        }
        if p == 0 {
            return Ok(None);
        }
        let whole = |v: f64, bound: usize, what: &str| -> Result<usize, String> {
            if v >= 0.0 && v.fract() == 0.0 && v < bound as f64 {
                Ok(v as usize)
            } else {
                Err(format!("{what} {v} outside 0..{bound}"))
            }
        };
        let pairs = (0..p)
            .map(|q| {
                Ok([
                    whole(index[q], atoms, "contact atom")?,
                    whole(index[p + q], atoms, "contact atom")?,
                ])
            })
            .collect::<Result<Vec<_>, String>>()?;
        let union = union
            .iter()
            .map(|&u| whole(u, 1 << 24, "union index"))
            .collect::<Result<Vec<_>, String>>()?;
        if thresholds.iter().any(|t| !t.is_finite()) {
            return Err("non-finite contact threshold".into());
        }
        Ok(Some(ContactFeatures {
            pairs,
            union,
            negation: negation.iter().map(|&b| b != 0.0).collect(),
            thresholds: thresholds.iter().map(|&t| t as f32).collect(),
        }))
    }
    pub fn tables(&self, bucket_atoms: usize) -> Result<GuideTablesHost, String> {
        guidance_tables(
            &self.pairs,
            &self.union,
            &self.negation,
            &self.thresholds,
            bucket_atoms,
        )
    }
}
fn feature_values(f: &crate::model::features::FeatureBundle, name: &str) -> eyre::Result<Vec<f64>> {
    use safetensors::Dtype;
    let t = f.tensor(name)?;
    Ok(match t.dtype() {
        Dtype::F32 => t
            .data()
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64)
            .collect(),
        Dtype::I64 => t
            .data()
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()) as f64)
            .collect(),
        Dtype::BOOL => t.data().iter().map(|&b| b as f64).collect(),
        d => eyre::bail!("{name}: unsupported feature dtype {d:?}"),
    })
}
/// The contact-guidance inputs of a structure pass under upstream's default `contact_guidance_update`: `f`'s forced
/// contact/pocket pairs, or `None` without any (upstream's ContactPotentital is then a no-op).
pub fn contact_features(
    f: &crate::model::features::FeatureBundle,
) -> eyre::Result<Option<ContactFeatures>> {
    let p = match f.tensor("contact_pair_index") {
        Ok(t) => t.shape().last().copied().unwrap_or(0),
        Err(_) => 0,
    };
    if p == 0 {
        return Ok(None);
    }
    let v = |name: &str| feature_values(f, name);
    ContactFeatures::from_upstream(
        &v("contact_pair_index")?,
        &v("contact_union_index")?,
        &v("contact_negation_mask")?,
        &v("contact_thresholds")?,
        f.lengths.physical_atoms,
    )
    .map_err(|e| eyre::eyre!(e))
}
pub fn templates_forced(f: &crate::model::features::FeatureBundle) -> eyre::Result<bool> {
    if f.tensor("template_force").is_err() {
        return Ok(false);
    }
    Ok(feature_values(f, "template_force")?
        .iter()
        .any(|&x| x != 0.0))
}
/// Pairs go to their union group's slice; each S atom lists its contributions in upstream's scatter order (all pairs
/// where it is i, then all where it is j). Padding entries point at spread rows (a gather whose padding all hits one
/// row is a DRAM hot spot). Errors past the caps.
pub fn guidance_tables(
    pair_index: &[[usize; 2]],
    union: &[usize],
    negation: &[bool],
    thresholds: &[f32],
    bucket_atoms: usize,
) -> Result<GuideTablesHost, String> {
    let p = pair_index.len();
    if union.len() != p || negation.len() != p || thresholds.len() != p {
        return Err("contact feature extents differ".into());
    }
    let mut atoms: Vec<usize> = pair_index.iter().flat_map(|e| e.iter().copied()).collect();
    atoms.sort_unstable();
    atoms.dedup();
    if atoms.len() > GUIDE_SA {
        return Err(format!("{} guided atoms > {GUIDE_SA}", atoms.len()));
    }
    if atoms.last().is_some_and(|&a| a >= bucket_atoms) {
        return Err(format!(
            "contact atom outside the {bucket_atoms}-atom bucket"
        ));
    }
    let sidx = |a: usize| atoms.binary_search(&a).unwrap();
    let mut groups: Vec<usize> = union.to_vec();
    groups.sort_unstable();
    groups.dedup();
    if groups.len() > GUIDE_GP {
        return Err(format!("{} union groups > {GUIDE_GP}", groups.len()));
    }
    let gidx = |u: usize| groups.binary_search(&u).unwrap();
    let (mut ei, mut ej) = (
        vec![0i32; GUIDE_GP * GUIDE_PP],
        vec![0i32; GUIDE_GP * GUIDE_PP],
    );
    let mut pair = vec![0f32; 4 * GUIDE_GP * GUIDE_PP];
    for v in &mut pair[3 * GUIDE_GP * GUIDE_PP..] {
        *v = 1.0;
    } // padding: +1 on d keeps r/d finite
    let mut fill = vec![0usize; GUIDE_GP];
    let mut place = vec![0usize; p];
    for q in 0..p {
        let g = gidx(union[q]);
        let k = fill[g];
        if k >= GUIDE_PP {
            return Err(format!("union group with > {GUIDE_PP} pairs"));
        }
        fill[g] += 1;
        let at = g * GUIDE_PP + k;
        place[q] = at;
        ei[at] = (sidx(pair_index[q][0]) * 32) as i32;
        ej[at] = (sidx(pair_index[q][1]) * 32) as i32;
        let n = GUIDE_GP * GUIDE_PP;
        pair[at] = thresholds[q];
        pair[n + at] = if negation[q] { 1.0 } else { -1.0 };
        pair[2 * n + at] = 1.0;
        pair[3 * n + at] = 0.0;
    }
    for at in 0..GUIDE_GP * GUIDE_PP {
        if pair[2 * GUIDE_GP * GUIDE_PP + at] == 0.0 {
            ei[at] = ((at % GUIDE_SA) * 32) as i32;
            ej[at] = (((at + 1) % GUIDE_SA) * 32) as i32;
        }
    }
    let (mut inc, mut sign) = (
        vec![0i32; GUIDE_SA * GUIDE_DG],
        vec![0f32; GUIDE_SA * GUIDE_DG],
    );
    let mut deg = vec![0usize; atoms.len()];
    for (side, sgn) in [(0usize, 1f32), (1, -1f32)] {
        for q in 0..p {
            let s = sidx(pair_index[q][side]);
            if deg[s] >= GUIDE_DG {
                return Err(format!("atom {} touches > {GUIDE_DG} pairs", atoms[s]));
            }
            inc[s * GUIDE_DG + deg[s]] = (place[q] * 32) as i32;
            sign[s * GUIDE_DG + deg[s]] = sgn;
            deg[s] += 1;
        }
    }
    for s in 0..GUIDE_SA {
        let d0 = if s < atoms.len() { deg[s] } else { 0 };
        for k in d0..GUIDE_DG {
            inc[s * GUIDE_DG + k] = (((s * GUIDE_DG + k) % (GUIDE_GP * GUIDE_PP)) * 32) as i32;
        }
    }
    let mut s_rows: Vec<i32> = (0..GUIDE_SA)
        .map(|s| ((s % bucket_atoms) * 32) as i32)
        .collect();
    for (s, &a) in atoms.iter().enumerate() {
        s_rows[s] = (a * 32) as i32;
    }
    let mut slot: Vec<i32> = (0..bucket_atoms)
        .map(|a| ((a % GUIDE_SA) * 32) as i32)
        .collect();
    let mut mask = vec![0f32; bucket_atoms * GEO];
    for (s, &a) in atoms.iter().enumerate() {
        slot[a] = (s * 32) as i32;
        for l in 0..GEO {
            mask[a * GEO + l] = 1.0;
        }
    }
    Ok(GuideTablesHost {
        atoms,
        s_rows,
        ei,
        ej,
        pair,
        inc,
        sign,
        slot,
        mask,
    })
}
/// Upstream's contact-guidance schedule at sampler step `k` of `n` (Python floats): steering t = 1 − k/n; weight
/// `PiecewiseStepFunction([0.25, 0.75] → 0, 0.5, 1)` (strict `t >`); union λ = `ExponentialInterpolation(8 → 0, α =
/// −2)`. `None` when the step is not guided (the last step, or w = 0).
pub fn contact_guidance_schedule(k: usize, n: usize) -> Option<(f64, f64)> {
    if k + 1 >= n {
        return None;
    }
    let t = 1.0 - k as f64 / n as f64;
    let w = if t > 0.75 {
        1.0
    } else if t > 0.25 {
        0.5
    } else {
        0.0
    };
    if w == 0.0 {
        return None;
    }
    Some((
        w,
        8.0 + (0.0 - 8.0) * ((-2.0 * t).exp() - 1.0) / ((-2.0f64).exp() - 1.0),
    ))
}
pub fn guidance_params(w: f64, lambda: f64) -> Vec<f32> {
    [w as f32, -(w as f32), lambda as f32, -(lambda as f32)]
        .iter()
        .flat_map(|&v| [v; 8])
        .collect()
}

/// A structure pass's guidance inputs: forced contact/pocket pairs and the forced template (at least one present).
#[derive(Debug, Clone, PartialEq)]
pub struct GuideFeatures {
    pub contacts: Option<ContactFeatures>,
    pub template: Option<TemplateRef>,
}
/// Upstream TemplateReferencePotential's inputs for one forced template: its CB coordinates and mask per token, its
/// `template_force_threshold`, each token's representative atom and each atom's token (padded atoms map to 0).
#[derive(Debug, Clone, PartialEq)]
pub struct TemplateRef {
    pub cb: Vec<[f32; 3]>,
    pub mask: Vec<f32>,
    pub threshold: f32,
    pub rep_atom: Vec<usize>,
    pub atom_token: Vec<usize>,
}
pub struct TrefTablesHost {
    pub rep_rows: Vec<i32>,
    pub tmpl: Vec<f32>,
    pub wn: Vec<f32>,
    pub tmask: Vec<f32>,
    pub pad: Vec<f32>,
    pub tok_rows: Vec<i32>,
    pub amask: Vec<f32>,
}
pub fn template_guidance_schedule(k: usize, n: usize) -> Option<f64> {
    (k + 1 < n).then_some(0.1)
}
pub fn tref_params(w_c: f64, w_t: f64, thr: f32) -> Vec<f32> {
    [w_c as f32, w_t as f32, thr, 0.0]
        .iter()
        .flat_map(|&v| [v; 8])
        .collect()
}
impl TemplateRef {
    pub fn from_upstream(
        cb: &[f64],
        mask: &[f64],
        threshold: f64,
        t2r: &[f64],
        a2t: &[f64],
        token_index: &[f64],
        atoms: usize,
    ) -> Result<Self, String> {
        let n = mask.len();
        if cb.len() != 3 * n
            || t2r.len() != n * atoms
            || a2t.len() != atoms * n
            || token_index.len() != n
        {
            return Err(format!(
                "template feature extents differ: cb {}, mask {n}, rep {}, atom→token {}",
                cb.len(),
                t2r.len(),
                a2t.len()
            ));
        }
        if !threshold.is_finite() {
            return Err("non-finite template threshold".into());
        }
        if mask.iter().all(|&m| m == 0.0) {
            return Err("forced template without any CB-resolved token".into());
        }
        if mask.iter().any(|&m| m != 0.0 && m != 1.0) {
            return Err("template CB mask is not 0/1".into());
        }
        let whole = |v: f64, bound: usize, what: &str| -> Result<usize, String> {
            if v >= 0.0 && v.fract() == 0.0 && v < bound as f64 {
                Ok(v as usize)
            } else {
                Err(format!("{what} {v} outside 0..{bound}"))
            }
        };
        // Upstream's bmm sums (FP32 there; exact here for one-hot rows of whole numbers).
        let rep_atom = (0..n)
            .map(|j| {
                whole(
                    (0..atoms).map(|a| t2r[j * atoms + a] * a as f64).sum(),
                    atoms,
                    "representative atom",
                )
            })
            .collect::<Result<Vec<_>, String>>()?;
        let atom_token = (0..atoms)
            .map(|a| {
                whole(
                    (0..n).map(|j| a2t[a * n + j] * token_index[j]).sum(),
                    n,
                    "atom token",
                )
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(TemplateRef {
            cb: cb
                .chunks_exact(3)
                .map(|c| [c[0] as f32, c[1] as f32, c[2] as f32])
                .collect(),
            mask: mask.iter().map(|&m| m as f32).collect(),
            threshold: threshold as f32,
            rep_atom,
            atom_token,
        })
    }
    /// The tables for a bucket of `bucket_atoms` atoms; padding rows read spread atoms.
    pub fn tables(&self, bucket_atoms: usize) -> Result<TrefTablesHost, String> {
        let (n, atoms) = (self.mask.len(), self.atom_token.len());
        if n > bucket_atoms || atoms > bucket_atoms {
            return Err(format!(
                "{n} tokens / {atoms} atoms outside the {bucket_atoms}-atom bucket"
            ));
        }
        let sm: f32 = self.mask.iter().sum();
        let mut t = TrefTablesHost {
            rep_rows: (0..bucket_atoms)
                .map(|j| ((j % bucket_atoms) * 32) as i32)
                .collect(),
            tmpl: vec![0.0; bucket_atoms * GEO],
            wn: vec![0.0; bucket_atoms * GEO],
            tmask: vec![0.0; bucket_atoms * GEO],
            pad: vec![0.0; bucket_atoms * GEO],
            tok_rows: (0..bucket_atoms)
                .map(|a| {
                    let row = if bucket_atoms > n {
                        n + a % (bucket_atoms - n)
                    } else {
                        a
                    };
                    (row * 32) as i32
                })
                .collect(),
            amask: vec![0.0; bucket_atoms * GEO],
        };
        for j in 0..bucket_atoms {
            let m = if j < n { self.mask[j] } else { 0.0 };
            if j < n {
                t.rep_rows[j] = (self.rep_atom[j] * 32) as i32;
                t.tmpl[j * GEO..j * GEO + 3].copy_from_slice(&self.cb[j]);
            }
            for l in 0..GEO {
                t.wn[j * GEO + l] = m / sm;
                t.tmask[j * GEO + l] = m;
            }
            t.pad[j * GEO] = 1.0 - m;
        }
        for (a, &tok) in self.atom_token.iter().enumerate() {
            t.tok_rows[a] = (tok * 32) as i32;
            for l in 0..GEO {
                t.amask[a * GEO + l] = 1.0;
            }
        }
        Ok(t)
    }
}
pub fn tref_s_tok(s_rows: &[i32], tok_rows: &[i32]) -> Vec<i32> {
    s_rows.iter().map(|&r| tok_rows[r as usize / 32]).collect()
}
/// The forced templates' TemplateReferencePotential inputs: `Ok(None)` without a forced template, `Err` for several
/// forced templates (not on device).
pub fn template_ref(
    f: &crate::model::features::FeatureBundle,
) -> eyre::Result<Option<TemplateRef>> {
    if !templates_forced(f)? {
        return Ok(None);
    }
    let force = feature_values(f, "template_force")?;
    let forced: Vec<usize> = force
        .iter()
        .enumerate()
        .filter(|&(_, &x)| x != 0.0)
        .map(|(t, _)| t)
        .collect();
    eyre::ensure!(
        forced.len() == 1,
        "{} forced templates (the device runs one)",
        forced.len()
    );
    let (t, n, atoms) = (forced[0], f.lengths.tokens, f.lengths.physical_atoms);
    let (cb, mask) = (
        feature_values(f, "template_cb")?,
        feature_values(f, "template_mask_cb")?,
    );
    eyre::ensure!(
        force.len() * n * 3 == cb.len() && force.len() * n == mask.len(),
        "template feature extents differ"
    );
    let thr = feature_values(f, "template_force_threshold")?;
    eyre::ensure!(
        thr.len() == force.len(),
        "template threshold extent differs"
    );
    TemplateRef::from_upstream(
        &cb[t * n * 3..(t + 1) * n * 3],
        &mask[t * n..(t + 1) * n],
        thr[t],
        &feature_values(f, "token_to_rep_atom")?,
        &feature_values(f, "atom_to_token")?,
        &feature_values(f, "token_index")?,
        atoms,
    )
    .map(Some)
    .map_err(|e| eyre::eyre!(e))
}
