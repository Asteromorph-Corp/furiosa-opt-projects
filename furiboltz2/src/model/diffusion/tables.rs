//! Host-built tables of the diffusion module: weight reorders for its kernels, the reverse rigid alignment's
//! constants, and the per-prediction index tables the atom kernels gather by.
use super::shape::{AlignTables, upload};
use super::weights::Module;
use crate::model::atom::{H, PC, TokenFeatures, W, key_atom, pack16, pack16_values};
use eyre::Result;
use furiosa_opt_std::prelude::*;

/// One row-major `[o, k]` Linear in the weight-streaming order `[o % 16, k / 16 % 2, o / 16, k / 32, k % 16]`, BF16.
pub fn weight_streaming(w: &[f32], o: usize, k: usize) -> Vec<bf16> {
    assert!(w.len() == o * k && o.is_multiple_of(16) && k.is_multiple_of(32));
    let mut out = Vec::with_capacity(o * k);
    for o16 in 0..16 {
        for k2 in 0..2 {
            for oh in 0..o / 16 {
                for kh in 0..k / 32 {
                    for kl in 0..16 {
                        out.push(bf16::from_f32(w[(oh * 16 + o16) * k + kh * 32 + k2 * 16 + kl]));
                    }
                }
            }
        }
    }
    out
}

/// The reverse rigid alignment's constant tables in HBM: Horn's map from `S` to `N(S)`, the map from `q qᵀ` to the
/// rotation `[QuatOuterFlat = 8i + j, AlignLanes = a, Lanes = b]` (entry: row `b`, column `a`), `I / 2` on the live
/// 4 × 4 diagonal, and the trace mask.
pub async fn rigid_align_tables(device: &mut Device) -> Result<AlignTables> {
    let (n_map, r_map, half_ident, ident) = rigid_align_values();
    Ok(AlignTables {
        n_map: upload(device, n_map).await?,
        r_map: upload(device, r_map).await?,
        half_ident: upload(device, half_ident).await?,
        ident: upload(device, ident).await?,
    })
}

pub fn rigid_align_values() -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let s = |a: usize, b: usize| a * 8 + b; // S index; x=0, y=1, z=2
    let mut n = vec![0f32; 64 * 64];
    let mut put_n = |k: usize, i: usize, j: usize, c: f32| n[(k * 8 + i) * 8 + j] += c;
    let (x, y, z) = (0, 1, 2);
    for (k, c) in [(s(x, x), 1.0), (s(y, y), 1.0), (s(z, z), 1.0)] {
        put_n(k, 0, 0, c);
    }
    for (k, c) in [(s(y, z), 1.0), (s(z, y), -1.0)] {
        put_n(k, 0, 1, c);
        put_n(k, 1, 0, c);
    }
    for (k, c) in [(s(z, x), 1.0), (s(x, z), -1.0)] {
        put_n(k, 0, 2, c);
        put_n(k, 2, 0, c);
    }
    for (k, c) in [(s(x, y), 1.0), (s(y, x), -1.0)] {
        put_n(k, 0, 3, c);
        put_n(k, 3, 0, c);
    }
    for (k, c) in [(s(x, x), 1.0), (s(y, y), -1.0), (s(z, z), -1.0)] {
        put_n(k, 1, 1, c);
    }
    for (k, c) in [(s(x, x), -1.0), (s(y, y), 1.0), (s(z, z), -1.0)] {
        put_n(k, 2, 2, c);
    }
    for (k, c) in [(s(x, x), -1.0), (s(y, y), -1.0), (s(z, z), 1.0)] {
        put_n(k, 3, 3, c);
    }
    for (k, c) in [(s(x, y), 1.0), (s(y, x), 1.0)] {
        put_n(k, 1, 2, c);
        put_n(k, 2, 1, c);
    }
    for (k, c) in [(s(z, x), 1.0), (s(x, z), 1.0)] {
        put_n(k, 1, 3, c);
        put_n(k, 3, 1, c);
    }
    for (k, c) in [(s(y, z), 1.0), (s(z, y), 1.0)] {
        put_n(k, 2, 3, c);
        put_n(k, 3, 2, c);
    }
    // R(q), q = (q0, qx, qy, qz) = indices 0..3 of P = qqᵀ; out[a, b] = Rot[b][a].
    let mut r = vec![0f32; 64 * 64];
    let mut put_r = |i: usize, j: usize, row: usize, col: usize, c: f32| r[((i * 8 + j) * 8 + col) * 8 + row] += c;
    let sq = |put: &mut dyn FnMut(usize, usize, usize, usize, f32),
              row: usize,
              col: usize,
              terms: &[(usize, usize, f32)]| {
        for &(i, j, c) in terms {
            put(i, j, row, col, c);
        }
    };
    sq(&mut put_r, 0, 0, &[(0, 0, 1.0), (1, 1, 1.0), (2, 2, -1.0), (3, 3, -1.0)]);
    sq(&mut put_r, 0, 1, &[(1, 2, 2.0), (0, 3, -2.0)]);
    sq(&mut put_r, 0, 2, &[(1, 3, 2.0), (0, 2, 2.0)]);
    sq(&mut put_r, 1, 0, &[(2, 1, 2.0), (0, 3, 2.0)]);
    sq(&mut put_r, 1, 1, &[(0, 0, 1.0), (1, 1, -1.0), (2, 2, 1.0), (3, 3, -1.0)]);
    sq(&mut put_r, 1, 2, &[(2, 3, 2.0), (0, 1, -2.0)]);
    sq(&mut put_r, 2, 0, &[(3, 1, 2.0), (0, 2, -2.0)]);
    sq(&mut put_r, 2, 1, &[(3, 2, 2.0), (0, 1, 2.0)]);
    sq(&mut put_r, 2, 2, &[(0, 0, 1.0), (1, 1, -1.0), (2, 2, -1.0), (3, 3, 1.0)]);
    let mut half = vec![0f32; 64];
    let mut ident = vec![0f32; 64];
    for i in 0..4 {
        half[i * 8 + i] = 0.5;
        ident[i * 8 + i] = 1.0;
    }
    (n, r, half, ident)
}

/// The structure-mode `AtomEncoder`'s pair weights and the six pair-bias heads (`atom_{enc,dec}_proj_z.{l}`), packed.
/// The Linears a precision reads as its weights stay FP32 in their packing, for it to round or split.
pub struct PairWeights {
    pub c_to_p: Vec<f32>,
    /// Rows: `embed_atompair_mask` and `embed_atompair_ref_dist` as the precision's kernels read them, the six heads'
    /// LayerNorm `γ`, then `β`; padded to 16 rows.
    pub vectors: Vec<f32>,
    /// Lanes 0–3 sum the distance, lanes 12–13 compare the uids.
    pub geometry_select: Vec<f32>,
    pub p_mlp: Vec<f32>,
    /// Each head layer `l`'s Linear at rows `4l…4l+3` of a 16 × 16 block, as `[W | 0]` packets.
    pub proj_z: Vec<bf16>,
    pub s_to_c_norm: Vec<f32>,
    pub s_to_c: Vec<f32>,
    pub z_to_p_norm: Vec<f32>,
    pub z_to_p: Vec<f32>,
}

impl PairWeights {
    /// The weights under `diffusion_conditioning` (`w`); the Linears read through `autocast_operand`.
    pub fn pack(w: &Module<'_>, autocast_operand: fn(f32) -> f32) -> Result<Self> {
        let g = |name: &str| w.get(&format!("atom_encoder.{name}"));
        let mut c_to_p = g("c_to_p_trans_q.1.weight")?;
        c_to_p.extend(g("c_to_p_trans_k.1.weight")?);
        let mut p_mlp = Vec::new();
        for name in ["p_mlp.1.weight", "p_mlp.3.weight", "p_mlp.5.weight"] {
            p_mlp.extend(pack16_values(&g(name)?));
        }
        p_mlp.extend(pack16_values(&[0f32; PC * PC]));
        let operands = |values: Vec<f32>| -> Vec<f32> { values.into_iter().map(autocast_operand).collect() };
        let mut vectors = operands(g("embed_atompair_mask.weight")?);
        vectors.extend(operands(g("embed_atompair_ref_dist.weight")?));
        let (mut gamma, mut beta, mut proj_z) = (Vec::new(), Vec::new(), Vec::new());
        for name in ["atom_enc_proj_z", "atom_dec_proj_z"] {
            for l in 0..3 {
                let mut block = vec![0f32; PC * PC];
                gamma.extend(w.get(&format!("{name}.{l}.0.weight"))?);
                beta.extend(w.get(&format!("{name}.{l}.0.bias"))?);
                block[4 * l * PC..(4 * l + 4) * PC].copy_from_slice(&w.get(&format!("{name}.{l}.1.weight"))?);
                proj_z.extend(pack16(&block));
            }
        }
        vectors.extend(gamma);
        vectors.extend(beta);
        vectors.resize(16 * PC, 0.0);
        let mut s_to_c_norm = g("s_to_c_trans.0.weight")?;
        s_to_c_norm.extend(g("s_to_c_trans.0.bias")?);
        let mut z_to_p_norm = g("z_to_p_trans.0.weight")?;
        z_to_p_norm.extend(g("z_to_p_trans.0.bias")?);
        Ok(Self {
            c_to_p,
            vectors,
            geometry_select: vec![1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0],
            p_mlp,
            proj_z,
            s_to_c_norm,
            s_to_c: g("s_to_c_trans.1.weight")?,
            z_to_p_norm,
            z_to_p: g("z_to_p_trans.1.weight")?,
        })
    }
}

/// The token pairs the atom windows touch (a band around the diagonal), for the pair table: slot `r = (w · 32 + q) ·
/// slots + ch` holds pair `r`; `pairs[r]` is its byte offset of `z` row `tq · tokens + tk` (256-byte BF16 rows), and
/// `index[w, q, key] = r · table_row_bytes`, 0 where either atom has no token. `None` if the pairs exceed the table.
pub fn token_pairs(
    t: &TokenFeatures, a_up: usize, windows: usize, tokens: usize, slots: usize, table_row_bytes: usize,
) -> Option<(Vec<i32>, Vec<i32>)> {
    let cap = windows * W * slots;
    let mut id = std::collections::HashMap::new();
    let (mut pairs, mut index) = (vec![0i32; cap], vec![0i32; windows * W * H]);
    let tok = |a: usize| t.atom_token.get(a).copied().flatten();
    for wi in 0..windows {
        for q in 0..W {
            let Some(tq) = tok(wi * W + q) else { continue };
            for k in 0..H {
                let Some(tk) = key_atom(wi, k, a_up).and_then(tok) else {
                    continue;
                };
                let n = id.len();
                let r = *id.entry((tq, tk)).or_insert(n);
                if r >= cap {
                    return None;
                }
                if r == n {
                    pairs[r] = ((tq * tokens + tk) * 256) as i32;
                }
                index[(wi * W + q) * H + k] = (r * table_row_bytes) as i32;
            }
        }
    }
    Some((pairs, index))
}

pub fn atom_tokens(t: &TokenFeatures, windows: usize, row_bytes: usize) -> (Vec<i32>, Vec<f32>) {
    let (mut index, mut mask) = (vec![0i32; windows * W], vec![0f32; windows * W]);
    for (a, tok) in t.atom_token.iter().enumerate() {
        if let Some(tk) = tok {
            index[a] = (tk * row_bytes) as i32;
            mask[a] = 1.0;
        }
    }
    (index, mask)
}

/// The sampler's per-atom weights at `atoms` atoms, 8 lanes each: the augmentation's mean `1 / a_up` over the live
/// rows, and the alignment's `mask / Σ mask`.
pub fn atom_weights(mask: &[f32], a_up: usize, atoms: usize) -> (Vec<f32>, Vec<f32>) {
    let (mut mean, mut align) = (vec![0f32; atoms * 8], vec![0f32; atoms * 8]);
    let total: f32 = mask.iter().sum();
    for a in 0..a_up {
        for l in 0..8 {
            mean[a * 8 + l] = 1.0 / a_up as f32;
            align[a * 8 + l] = mask[a] / total;
        }
    }
    (mean, align)
}
