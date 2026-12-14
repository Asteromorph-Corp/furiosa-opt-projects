//! The host side of the atom path: feature/weight packing and window streaming for `kernel::ops_atom`.
use furiosa_opt_std::prelude::bf16;
use crate::host::values::bf16_values;

pub const W: usize = 32;
pub const H: usize = 128;
pub const FEAT: usize = 388;
pub const FEAT_PAD: usize = 416;
pub const POS_PAD: usize = 32;
pub const GEO: usize = 8;
pub const PC: usize = 16;
/// Codes of masked atoms; their squared difference to any real code is ≥ 1 and stays exact in FP32.
pub const KEY_MASKED: f32 = -20000.0;
pub const QUERY_MASKED: f32 = -40000.0;

pub fn round(val: f32) -> f32 {
    f32::from(bf16::from_f32(val))
}

/// Per-atom features of one target in upstream order, logical atoms `a < a_up`; the pad atoms are real upstream
/// positions with mask 0.
#[derive(Clone, Debug)]
pub struct AtomFeatures {
    pub a_up: usize,
    pub ref_pos: Vec<[f32; 3]>,
    pub ref_charge: Vec<f32>,
    pub ref_element: Vec<Vec<f32>>,
    pub ref_atom_name_chars: Vec<Vec<f32>>,
    pub mask: Vec<f32>,
    pub uid: Vec<i64>,
}

impl AtomFeatures {
    pub fn row(&self, atom: usize) -> Vec<f32> {
        let mut row = Vec::with_capacity(FEAT);
        row.extend_from_slice(&self.ref_pos[atom]);
        row.push(self.ref_charge[atom]);
        row.extend_from_slice(&self.ref_element[atom]);
        row.extend_from_slice(&self.ref_atom_name_chars[atom]);
        assert_eq!(row.len(), FEAT);
        row
    }
}

/// AtomEncoder (input embedder) weights, upstream names and FP32 values.
#[derive(Clone, Debug)]
pub struct EncoderWeights {
    pub embed: Vec<f32>,
    pub embed_bias: Vec<f32>,
    pub pos: Vec<f32>,
    pub dist: Vec<f32>,
    pub mask: Vec<f32>,
    pub cq: Vec<f32>,
    pub ck: Vec<f32>,
    pub mlp: [Vec<f32>; 3],
}

/// Device inputs for one atom bucket of `windows` windows (bucket atoms = 32·windows ≥ a_up).
pub struct Packed {
    pub windows: usize,
    pub feat: Vec<f32>,
    pub pos: Vec<f32>,
    pub query_geo: Vec<f32>,
    pub key_geo: Vec<f32>,
    pub key_in_range: Vec<f32>,
    pub index_geo: Vec<i32>,
    pub index_c: Vec<i32>,
    pub index_w: Vec<i32>,
}
pub struct PackedWeights {
    pub wc: Vec<bf16>,
    pub bc: Vec<f32>,
    pub wq: Vec<bf16>,
    pub wk: Vec<bf16>,
    pub wpos: Vec<bf16>,
    pub wmask: Vec<f32>,
    pub wdist: Vec<f32>,
    pub sel_dn: Vec<f32>,
    pub sel_v: Vec<f32>,
    pub mlp: [Vec<bf16>; 3],
}

/// Atom of key slot `k` in window `w`, if it is an upstream atom (`< a_up`).
pub fn key_atom(window: usize, key: usize, a_up: usize) -> Option<usize> {
    let atom = (W * window + key) as i64 - 48;
    (atom >= 0 && (atom as usize) < a_up).then_some(atom as usize)
}

fn key_geo_row(features: &AtomFeatures, atom: Option<usize>) -> [f32; GEO] {
    match atom {
        Some(atom) => {
            let pos = features.ref_pos[atom];
            // Exact like upstream, which disables autocast for the encoder on CUDA; BF16 would merge residue codes
            // above 256.
            let code = if features.mask[atom] != 0.0 {
                features.uid[atom] as f32
            } else {
                KEY_MASKED
            };
            [pos[0], pos[1], pos[2], 1.0, code, 1.0, 0.0, 0.0]
        }
        None => [0.0, 0.0, 0.0, 1.0, KEY_MASKED, 1.0, 0.0, 0.0],
    }
}
fn query_geo_row(features: &AtomFeatures, atom: usize) -> [f32; GEO] {
    if atom >= features.a_up {
        return [0.0, 0.0, 0.0, 0.0, QUERY_MASKED, 0.0, 0.0, 0.0];
    }
    let pos = features.ref_pos[atom];
    let code = if features.mask[atom] != 0.0 {
        features.uid[atom] as f32
    } else {
        QUERY_MASKED
    };
    [pos[0], pos[1], pos[2], 0.0, code, 0.0, 0.0, 0.0]
}

/// The atom rows of `features` over `windows` windows. `term_bytes` is the element size of the pair-term tables that
/// `index_c` points into: 2 for BF16 terms, 4 for FP32 ones.
pub fn pack(features: &AtomFeatures, windows: usize, term_bytes: usize) -> Packed {
    let atoms = W * windows;
    assert!(
        features.a_up.is_multiple_of(W)
            && features.a_up <= atoms
            && features.ref_pos.len() >= features.a_up
    );
    let mut feat = vec![0f32; atoms * FEAT_PAD];
    let mut pos = vec![0f32; atoms * POS_PAD];
    let mut query_geo = vec![0f32; atoms * GEO];
    for atom in 0..atoms {
        if atom < features.a_up {
            feat[atom * FEAT_PAD..atom * FEAT_PAD + FEAT].copy_from_slice(&features.row(atom));
            pos[atom * POS_PAD..atom * POS_PAD + 3].copy_from_slice(&features.ref_pos[atom]);
        }
        query_geo[atom * GEO..(atom + 1) * GEO].copy_from_slice(&query_geo_row(features, atom));
    }
    let mut key_geo = vec![0f32; (atoms + 1) * GEO];
    for atom in 0..=atoms {
        key_geo[atom * GEO..(atom + 1) * GEO]
            .copy_from_slice(&key_geo_row(features, (atom < features.a_up).then_some(atom)));
    }
    let (mut key_in_range, mut index_geo, mut index_c, mut index_w) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for window in 0..windows {
        for key in 0..H {
            key_in_range.push(key_atom(window, key, features.a_up).map_or(0.0, |_| 1.0));
        }
    }
    for window in 0..windows {
        for _block in 0..4 {
            for key in 0..H {
                let atom = key_atom(window, key, features.a_up);
                index_geo.push((atom.unwrap_or(atoms) * GEO * 4) as i32);
                index_c.push((atom.unwrap_or(0) * PC * term_bytes) as i32);
                index_w.push((atom.unwrap_or(0) * PC * 4) as i32);
            }
        }
    }
    Packed {
        windows,
        feat,
        pos,
        query_geo,
        key_geo,
        key_in_range,
        index_geo,
        index_c,
        index_w,
    }
}

/// `embed_atom_features.weight` `[128, 388]` with its inputs padded to 416, FP32.
pub fn padded_feature_weights(embed: &[f32]) -> Vec<f32> {
    let mut padded = vec![0f32; 128 * FEAT_PAD];
    for output in 0..128 {
        padded[output * FEAT_PAD..output * FEAT_PAD + FEAT].copy_from_slice(&embed[output * FEAT..(output + 1) * FEAT]);
    }
    padded
}

/// `embed_atompair_ref_pos.weight` `[16, 3]` with its inputs padded to 32, FP32.
pub fn padded_position_weights(position: &[f32]) -> Vec<f32> {
    let mut padded = vec![0f32; PC * POS_PAD];
    for output in 0..PC {
        padded[output * POS_PAD..output * POS_PAD + 3].copy_from_slice(&position[output * 3..output * 3 + 3]);
    }
    padded
}

pub fn pack_weights(weights: &EncoderWeights) -> PackedWeights {
    PackedWeights {
        wc: bf16_values(padded_feature_weights(&weights.embed)),
        bc: weights.embed_bias.iter().map(|&val| round(val)).collect(),
        wq: bf16_values(&weights.cq),
        wk: bf16_values(&weights.ck),
        wpos: bf16_values(padded_position_weights(&weights.pos)),
        wmask: weights.mask.iter().map(|&val| round(val)).collect(),
        wdist: weights.dist.iter().map(|&val| round(val)).collect(),
        sel_dn: vec![1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        sel_v: vec![0.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0],
        mlp: [
            pack16(&weights.mlp[0]),
            pack16(&weights.mlp[1]),
            pack16(&weights.mlp[2]),
        ],
    }
}

/// `[16,16]` → `[16, 2, 16]` = `[W | 0]` for the two-flit packet (`ops_atom::pair_ce`).
pub fn pack16(weights: &[f32]) -> Vec<bf16> {
    bf16_values(pack16_values(weights))
}

pub fn pack16_values(weights: &[f32]) -> Vec<f32> {
    assert_eq!(weights.len(), PC * PC);
    let mut out = vec![0f32; PC * 2 * PC];
    for row in 0..PC {
        out[row * 2 * PC..row * 2 * PC + PC]
            .copy_from_slice(&weights[row * PC..(row + 1) * PC]);
    }
    out
}

pub const TS: usize = 384;
pub const G_MAX: usize = 32;
pub const KT: usize = 64;
pub const EMB_ROWS: usize = 21;

/// Token-level features of the input embedder (upstream names), logical tokens `n`.
#[derive(Clone, Debug)]
pub struct TokenFeatures {
    pub n: usize,
    pub atom_token: Vec<Option<usize>>,
    pub res_type: Vec<Vec<f32>>,
    pub profile: Vec<Vec<f32>>,
    pub deletion_mean: Vec<f32>,
    pub method: Vec<usize>,
    pub modified: Vec<usize>,
    pub cyclic_period: Vec<f32>,
    pub mol_type: Vec<usize>,
}

/// Rows of the upstream weight dictionary needed by the input embedder (names relative to `input_embedder.`).
pub trait Weights {
    fn get(&self, name: &str) -> Vec<f32>;
}

pub struct LaunchA {
    pub key_tab: Vec<f32>,
    pub wqk: Vec<bf16>,
    pub pcvec: Vec<f32>,
    pub sel: Vec<f32>,
    pub mlp: Vec<bf16>,
    pub wproj: Vec<bf16>,
    pub w128: Vec<bf16>,
    pub vec: Vec<f32>,
}
/// Half-block key gather offsets for BF16 rows, `[windows, 4 heads, 8]`: block m of window w holds atoms
/// `16(2w − 3 + m) …+16` (4 KiB). Out-of-range blocks are masked by `key_tab` and keep their clamped natural block,
/// so padding windows read spread addresses (all-to-block-0 made the gather a DRAM hot spot).
pub fn index_hb_b16(windows: usize, _a_up: usize) -> Vec<i32> {
    let mut offsets = Vec::with_capacity(windows * 4 * 8);
    for window in 0..windows {
        for _head in 0..4 {
            for block in 0..8 {
                let hb = (2 * window as i64 - 3 + block as i64).clamp(0, 2 * windows as i64 - 1);
                offsets.push((hb as usize * 16 * 128 * 2) as i32);
            }
        }
    }
    offsets
}
pub struct LaunchB1 {
    pub index_kin: Vec<i32>,
    pub qkvg: [Vec<bf16>; 3],
    pub qb: [Vec<f32>; 3],
    pub wo: [Vec<bf16>; 3],
    pub swish: Vec<bf16>,
    pub a_to_b: Vec<bf16>,
    pub b_to_a: Vec<bf16>,
}
pub struct LaunchB2 {
    pub w_q2a: Vec<bf16>,
    pub pool_index: Vec<i32>,
    pub pool_w: Vec<f32>,
    pub tok_feat: Vec<bf16>,
    pub w_tok: Vec<bf16>,
    pub emb_table: Vec<f32>,
    pub emb_index: Vec<i32>,
}

const LAYER: &str = "atom_attention_encoder.atom_encoder.diffusion_transformer.layers.";

pub fn pack_launch_a(features: &AtomFeatures, weights: &dyn Weights, windows: usize) -> LaunchA {
    let mut key_tab = vec![0f32; 2 * windows * H];
    for wi in 0..windows {
        for key in 0..H {
            if let Some(atom) = key_atom(wi, key, features.a_up) {
                key_tab[wi * H + key] = 1.0;
                key_tab[(windows + wi) * H + key] = features.mask[atom];
            }
        }
    }
    let get = |name: &str| weights.get(&format!("atom_encoder.{name}"));
    let mut wqk = get("c_to_p_trans_q.1.weight");
    wqk.extend(get("c_to_p_trans_k.1.weight"));
    let rnd = |vals: Vec<f32>| -> Vec<f32> { vals.into_iter().map(round).collect() };
    let mut pcvec = rnd(get("embed_atompair_mask.weight"));
    pcvec.extend(rnd(get("embed_atompair_ref_dist.weight")));
    pcvec.extend(weights.get("atom_enc_proj_z.0.weight"));
    pcvec.extend(weights.get("atom_enc_proj_z.0.bias"));
    let mut mlp = Vec::new();
    for name in ["p_mlp.1.weight", "p_mlp.3.weight", "p_mlp.5.weight"] {
        mlp.extend(pack16(&get(name)));
    }
    mlp.extend(pack16(&vec![0f32; PC * PC]));
    let proj = weights.get("atom_enc_proj_z.1.weight");
    let mut p16 = vec![0f32; PC * PC];
    p16[..proj.len()].copy_from_slice(&proj);
    let (mut w128, mut vec) = (Vec::new(), Vec::new());
    for layer in 0..3 {
        let prefix = format!("{LAYER}{layer}.");
        for (ad, gate) in [
            ("adaln.", "output_projection_linear."),
            ("transition.adaln.", "transition.output_projection.0."),
        ] {
            w128.extend(bf16_values(&weights.get(&format!("{prefix}{ad}s_scale.weight"))));
            w128.extend(bf16_values(&weights.get(&format!("{prefix}{ad}s_bias.weight"))));
            w128.extend(bf16_values(&weights.get(&format!("{prefix}{gate}weight"))));
            vec.extend(weights.get(&format!("{prefix}{ad}s_norm.weight")));
            vec.extend(rnd(weights.get(&format!("{prefix}{ad}s_scale.bias"))));
            vec.extend(rnd(weights.get(&format!("{prefix}{gate}bias"))));
        }
    }
    LaunchA {
        key_tab,
        wqk: bf16_values(&wqk),
        pcvec,
        sel: vec![
            1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0,
        ],
        mlp,
        wproj: pack16(&p16),
        w128,
        vec,
    }
}

pub fn pack_launch_b1(features: &AtomFeatures, weights: &dyn Weights, windows: usize) -> LaunchB1 {
    let mut index_kin = Vec::new();
    for wi in 0..windows {
        for _head in 0..4 {
            for key in 0..H {
                index_kin.push((key_atom(wi, key, features.a_up).unwrap_or(0) * 128 * 4) as i32);
            }
        }
    }
    let mut qkvg: [Vec<bf16>; 3] = Default::default();
    let mut qb: [Vec<f32>; 3] = Default::default();
    let mut wo: [Vec<bf16>; 3] = Default::default();
    let (mut swish, mut a_to_b, mut b_to_a) = (Vec::new(), Vec::new(), Vec::new());
    for layer in 0..3 {
        let attn_prefix = format!("{LAYER}{layer}.pair_bias_attn.");
        // head-major packing: [Sect(q,k,v,g), Head, Dim, Channels] is the row-major [o = h·32 + d, c] stack.
        let mut qkvg_buf = Vec::new();
        for proj in ["proj_q", "proj_k", "proj_v", "proj_g"] {
            qkvg_buf.extend(weights.get(&format!("{attn_prefix}{proj}.weight")));
        }
        qkvg[layer] = bf16_values(&qkvg_buf);
        qb[layer] = weights
            .get(&format!("{attn_prefix}proj_q.bias"))
            .into_iter()
            .map(round)
            .collect();
        wo[layer] = bf16_values(&weights.get(&format!("{attn_prefix}proj_o.weight")));
        let trans_prefix = format!("{LAYER}{layer}.transition.");
        swish.extend(bf16_values(
            &weights.get(&format!("{trans_prefix}swish_gate.0.weight")),
        ));
        a_to_b.extend(bf16_values(&weights.get(&format!("{trans_prefix}a_to_b.weight"))));
        b_to_a.extend(bf16_values(&weights.get(&format!("{trans_prefix}b_to_a.weight"))));
    }
    LaunchB1 {
        index_kin,
        qkvg,
        qb,
        wo,
        swish,
        a_to_b,
        b_to_a,
    }
}

pub fn pack_launch_b2(features: &TokenFeatures, weights: &dyn Weights, tokens: usize) -> LaunchB2 {
    assert!(features.n <= tokens);
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); tokens];
    for (atom, tok) in features.atom_token.iter().enumerate() {
        if let Some(tk) = tok {
            members[*tk].push(atom);
        }
    }
    let (mut pool_index, mut pool_w) = (vec![0i32; tokens * G_MAX], vec![0f32; tokens * G_MAX]);
    for (tk, group) in members.iter().enumerate() {
        assert!(group.len() <= G_MAX, "token {tk} has {} atoms", group.len());
        let wt = round(1.0 / (group.len() as f32 + 1e-6));
        for (slot, &atom) in group.iter().enumerate() {
            pool_index[tk * G_MAX + slot] = (atom * TS * 2) as i32;
            pool_w[tk * G_MAX + slot] = wt;
        }
    }
    let mut tok_feat = vec![0f32; 2 * tokens * KT];
    for tk in 0..features.n {
        tok_feat[tk * KT..tk * KT + 33].copy_from_slice(&features.res_type[tk]);
        let offset = (tokens + tk) * KT;
        tok_feat[offset..offset + 33].copy_from_slice(&features.profile[tk]);
        tok_feat[offset + 33] = features.deletion_mean[tk];
    }
    let pad = |vals: Vec<f32>, cols: usize| -> Vec<f32> {
        let mut out = vec![0f32; TS * KT];
        for row in 0..TS {
            out[row * KT..row * KT + cols].copy_from_slice(&vals[row * cols..(row + 1) * cols]);
        }
        out
    };
    let mut w_tok = pad(weights.get("res_type_encoding.weight"), 33);
    w_tok.extend(pad(weights.get("msa_profile_encoding.weight"), 34));
    let mut emb_table = vec![0f32; TS];
    emb_table.extend(weights.get("method_conditioning_init.weight"));
    emb_table.extend(weights.get("modified_conditioning_init.weight"));
    emb_table.extend(vec![0f32; TS]);
    emb_table.extend(
        weights
            .get("cyclic_conditioning_init.weight")
            .into_iter()
            .map(round),
    );
    emb_table.extend(weights.get("mol_type_conditioning_init.weight"));
    assert_eq!(emb_table.len(), EMB_ROWS * TS);
    let mut emb_index = vec![0i32; tokens * 5];
    for tk in 0..features.n {
        let cyc = if features.cyclic_period[tk].min(1.0) > 0.0 {
            1
        } else {
            0
        };
        for (field_idx, row) in [
            0,
            1 + features.method[tk],
            13 + features.modified[tk],
            15 + cyc,
            17 + features.mol_type[tk],
        ]
        .into_iter()
        .enumerate()
        {
            emb_index[tk * 5 + field_idx] = (row * TS * 4) as i32;
        }
    }
    LaunchB2 {
        w_q2a: bf16_values(&weights.get("atom_attention_encoder.atom_to_token_trans.0.weight")),
        pool_index,
        pool_w,
        tok_feat: bf16_values(&tok_feat),
        w_tok: bf16_values(&w_tok),
        emb_table,
        emb_index,
    }
}

/// `[2, Window, Key]`: in-range key mask, then upstream key validity (`to_keys(atom_pad_mask)`).
pub fn key_tab(features: &AtomFeatures, windows: usize) -> Vec<f32> {
    let mut table = vec![0f32; 2 * windows * H];
    for wi in 0..windows {
        for key in 0..H {
            if let Some(atom) = key_atom(wi, key, features.a_up) {
                table[wi * H + key] = 1.0;
                table[(windows + wi) * H + key] = features.mask[atom];
            }
        }
    }
    table
}
/// Token pooling index/weights for a row table of `row_bytes` bytes per atom; each weight `1 / (count + 1e-6)` as
/// `rounding` gives it (BF16 as CPU autocast's mean reads it, or FP32 as upstream's on CUDA).
pub fn pool_tables(
    features: &TokenFeatures,
    tokens: usize,
    row_bytes: usize,
    rounding: fn(f32) -> f32,
) -> (Vec<i32>, Vec<f32>) {
    pool_tables_by(features, tokens, |atom| (atom * row_bytes) as i32, rounding)
}
/// Pool tables reading chunk-major streamed rows (`stream_rows`): each atom from the chunk whose interior holds it.
pub fn pool_tables_streamed(
    features: &TokenFeatures,
    tokens: usize,
    plan: &[StreamChunk],
    bucket: usize,
    row_bytes: usize,
    rounding: fn(f32) -> f32,
) -> (Vec<i32>, Vec<f32>) {
    let rows = stream_rows(plan, features.atom_token.len(), bucket, row_bytes);
    pool_tables_by(features, tokens, |atom| rows[atom], rounding)
}
fn pool_tables_by(
    features: &TokenFeatures,
    tokens: usize,
    offset: impl Fn(usize) -> i32,
    rounding: fn(f32) -> f32,
) -> (Vec<i32>, Vec<f32>) {
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); tokens];
    for (atom, tok) in features.atom_token.iter().enumerate() {
        if let Some(tk) = tok {
            members[*tk].push(atom);
        }
    }
    let (mut idx, mut wt) = (vec![0i32; tokens * G_MAX], vec![0f32; tokens * G_MAX]);
    for (tk, group) in members.iter().enumerate() {
        assert!(group.len() <= G_MAX);
        let weight = rounding(1.0 / (group.len() as f32 + 1e-6));
        for (slot, &atom) in group.iter().enumerate() {
            idx[tk * G_MAX + slot] = offset(atom);
            wt[tk * G_MAX + slot] = weight;
        }
    }
    (idx, wt)
}

/// Halo of a streamed chunk: each of the three atom-transformer layers reaches ±2 windows (keys −48…+80 atoms), so
/// windows ≥ 6 from a chunk's inner edges are exact; the AtomEncoder pair terms reach only the keys of their window.
pub const STREAM_HALO: usize = 6;

/// One chunk of a streamed atom pass: `bucket` windows from `start`, of which `interior` (global window indices) are
/// kept. Interiors tile `0..windows` in order; every kept window is ≥ `STREAM_HALO` from an inner chunk edge.
#[derive(Clone, Debug, PartialEq)]
pub struct StreamChunk {
    pub start: usize,
    pub interior: std::ops::Range<usize>,
}

pub fn stream_plan(windows: usize, bucket: usize) -> Vec<StreamChunk> {
    if windows <= bucket {
        return vec![StreamChunk {
            start: 0,
            interior: 0..windows,
        }];
    }
    let stride = bucket - 2 * STREAM_HALO;
    let mut out = Vec::new();
    let mut lo = 0;
    while lo < windows {
        let hi = (lo
            + if lo == 0 {
                bucket - STREAM_HALO
            } else {
                stride
            })
        .min(windows);
        let start = lo.saturating_sub(STREAM_HALO).min(windows - bucket);
        out.push(StreamChunk {
            start,
            interior: lo..hi,
        });
        lo = hi;
    }
    for chunk in &out {
        assert!(chunk.interior.start == 0 || chunk.interior.start >= chunk.start + STREAM_HALO);
        assert!(
            chunk.interior.end == windows || chunk.interior.end + STREAM_HALO <= chunk.start + bucket
        );
    }
    out
}

impl AtomFeatures {
    /// The atoms of `bucket` windows from window `start` as a standalone target; only the chunk's interior is exact.
    pub fn chunk(&self, start: usize, bucket: usize) -> AtomFeatures {
        let (start_atom, count) = (start * W, (bucket * W).min(self.a_up - start * W));
        AtomFeatures {
            a_up: count,
            ref_pos: self.ref_pos[start_atom..start_atom + count].to_vec(),
            ref_charge: self.ref_charge[start_atom..start_atom + count].to_vec(),
            ref_element: self.ref_element[start_atom..start_atom + count].to_vec(),
            ref_atom_name_chars: self.ref_atom_name_chars[start_atom..start_atom + count].to_vec(),
            mask: self.mask[start_atom..start_atom + count].to_vec(),
            uid: self.uid[start_atom..start_atom + count].to_vec(),
        }
    }
}

impl TokenFeatures {
    pub fn chunk(&self, start: usize, bucket: usize) -> TokenFeatures {
        let start_atom = start * W;
        let count = (bucket * W).min(self.atom_token.len().saturating_sub(start_atom));
        TokenFeatures {
            atom_token: self.atom_token[start_atom..start_atom + count].to_vec(),
            ..self.clone()
        }
    }
}

/// Global-row byte offsets of the atoms of `0..a_up` into chunk-major storage `[chunks, bucket·32, row]`, each read
/// from the chunk whose interior holds it.
pub fn stream_rows(plan: &[StreamChunk], a_up: usize, bucket: usize, row_bytes: usize) -> Vec<i32> {
    let mut idx = vec![0i32; a_up];
    for (chunk_idx, ch) in plan.iter().enumerate() {
        for atom in ch.interior.start * W..(ch.interior.end * W).min(a_up) {
            idx[atom] = ((chunk_idx * bucket * W + atom - ch.start * W) * row_bytes) as i32;
        }
    }
    idx
}
