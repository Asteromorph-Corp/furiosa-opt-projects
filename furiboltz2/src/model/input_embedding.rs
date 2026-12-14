//! Boltz-2's `InputEmbedder` (`boltz/model/modules/trunkv2.py`) on the device: the atom encoder with its three
//! atom-transformer layers, the pooling of atoms into tokens and the token features, giving `s_inputs [tokens, 384]`.
//! Targets with more than 4096 atoms run the atom launches per chunk of 128 windows. Each atom-transformer layer and
//! the pooling are launches of their own: a gather of a table written in the same launch does not repeat.
use super::{
    atom::{self, AtomFeatures, EncoderWeights, TokenFeatures},
    features::FeatureBundle,
    runtime::{CacheStats, LoadContext, PackSpec, ParameterCache, WeightSource},
    weights::{WeightArchive, WeightFormat},
};
use crate::host::values::bf16_values;
use crate::kernel::{input_embedder_io as io, ops_atom};
use eyre::{Result, ensure};
use furiosa_opt_std::prelude::*;
use ops_atom::w128::{Channels, Dim, Head, Key, Output, Query, Sect, Window as Window128};
use ops_atom::{EmbedderTokens, EmbedderWindows, ChunkedAtoms, Flits, Embeddings, EmbeddingRows, Features, TokenAtoms, Hidden, Two, Lanes, Position, TokenLanes, Layers, Four, Terms, TwoBlocks, FourBlocks, SixBlocks, EightBlocks, Block, PairChannels, PairOutputs, SingleChannels};
use std::{cell::RefCell, collections::BTreeMap, future::Future, pin::Pin};

use fb_prim::nn::Chip;

struct Checkpoint(BTreeMap<String, Vec<f32>>);

impl atom::Weights for Checkpoint {
    fn get(&self, name: &str) -> Vec<f32> {
        self.0.get(name).expect("a checked input embedder tensor").clone()
    }
}

impl Checkpoint {
    fn read(archive: &WeightArchive) -> Result<Self> {
        let mut tensors = BTreeMap::new();
        for name in archive.tensor_names().into_iter().filter(|n| n.starts_with("input_embedder.")) {
            tensors.insert(name.trim_start_matches("input_embedder.").to_string(), archive.f32(name, &archive.shape(name)?)?);
        }
        ensure!(tensors.len() == 89, "unsupported InputEmbedder architecture: {} tensors", tensors.len());
        ensure!(
            archive.shape("input_embedder.atom_encoder.embed_atom_features.weight")? == [128, 388],
            "unsupported InputEmbedder atom feature width"
        );
        Ok(Self(tensors))
    }

    fn encoder(&self) -> EncoderWeights {
        use atom::Weights;
        let get = |name: &str| self.get(&format!("atom_encoder.{name}"));
        EncoderWeights {
            embed: get("embed_atom_features.weight"),
            embed_bias: get("embed_atom_features.bias"),
            pos: get("embed_atompair_ref_pos.weight"),
            dist: get("embed_atompair_ref_dist.weight"),
            mask: get("embed_atompair_mask.weight"),
            cq: get("c_to_p_trans_q.1.weight"),
            ck: get("c_to_p_trans_k.1.weight"),
            mlp: [get("p_mlp.1.weight"), get("p_mlp.3.weight"), get("p_mlp.5.weight")],
        }
    }
}

pub(crate) use fb_core::model::input_embedding::floats;

pub fn unpack_features(f: &FeatureBundle, affinity: bool) -> Result<(AtomFeatures, TokenFeatures)> {
    let a = f.lengths.physical_atoms;
    let n = f.lengths.tokens;
    let rows = |x: Vec<f32>, w: usize| x.chunks_exact(w).map(|c| c.to_vec()).collect();
    let uid = f.tensor("ref_space_uid")?.data().chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect();
    let atoms = AtomFeatures {
        a_up: a,
        ref_pos: floats(f, "ref_pos")?.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect(),
        ref_charge: floats(f, "ref_charge")?,
        ref_element: rows(floats(f, "ref_element")?, 128),
        ref_atom_name_chars: rows(floats(f, "ref_atom_name_chars")?, 256),
        mask: floats(f, "atom_pad_mask")?,
        uid,
    };
    let atom_to_token = floats(f, "atom_to_token")?;
    ensure!(atom_to_token.len() == a * n, "atom_to_token has the wrong shape");
    let atom_token = (0..a).map(|i| (0..n).find(|j| atom_to_token[i * n + j] != 0.)).collect();
    let indices = |k: &str| -> Result<Vec<usize>> {
        floats(f, k)?
            .into_iter()
            .map(|x| {
                ensure!(x >= 0. && x.fract() == 0., "invalid {k}");
                Ok(x as usize)
            })
            .collect()
    };
    let tokens = TokenFeatures {
        n,
        atom_token,
        res_type: rows(floats(f, "res_type")?, 33),
        profile: rows(floats(f, if affinity { "profile_affinity" } else { "profile" })?, 33),
        deletion_mean: floats(f, if affinity { "deletion_mean_affinity" } else { "deletion_mean" })?,
        method: indices("method_feature")?,
        modified: indices("modified")?,
        cyclic_period: floats(f, "cyclic_period")?,
        mol_type: indices("mol_type")?,
    };
    ensure!(
        tokens.method.iter().all(|x| *x < 12) && tokens.modified.iter().all(|x| *x < 2) && tokens.mol_type.iter().all(|x| *x < 4),
        "unsupported embedding index"
    );
    Ok((atoms, tokens))
}

fn no_features() -> (AtomFeatures, TokenFeatures) {
    let atoms = AtomFeatures {
        a_up: 0,
        ref_pos: vec![],
        ref_charge: vec![],
        ref_element: vec![],
        ref_atom_name_chars: vec![],
        mask: vec![],
        uid: vec![],
    };
    let tokens = TokenFeatures {
        n: 0,
        atom_token: vec![],
        res_type: vec![],
        profile: vec![],
        deletion_mean: vec![],
        method: vec![],
        modified: vec![],
        cyclic_period: vec![],
        mol_type: vec![],
    };
    (atoms, tokens)
}

fn token_tables(t: &TokenFeatures, tokens: usize) -> (Vec<bf16>, Vec<i32>) {
    let mut features = vec![0.; 2 * tokens * 64];
    let mut offsets = vec![0; tokens * 5];
    for i in 0..t.n {
        features[i * 64..i * 64 + 33].copy_from_slice(&t.res_type[i]);
        let k = (tokens + i) * 64;
        features[k..k + 33].copy_from_slice(&t.profile[i]);
        features[k + 33] = t.deletion_mean[i];
        let cyclic = usize::from(t.cyclic_period[i].min(1.) > 0.);
        for (j, row) in [0, 1 + t.method[i], 13 + t.modified[i], 15 + cyclic, 17 + t.mol_type[i]].into_iter().enumerate() {
            offsets[i * 5 + j] = (row * 384 * 4) as i32;
        }
    }
    (features.into_iter().map(bf16::from_f32).collect(), offsets)
}

async fn upload<D: MaterializableScalar, Mapping: M>(device: &mut Device, values: Vec<D>) -> Result<HbmTensor<D, Chip, Mapping>> {
    Ok(HostTensor::<D, Mapping>::from_vec(values).to_hbm(&mut device.pdma).await?)
}

async fn zeros<D: MaterializableScalar, Mapping: M>(device: &mut Device) -> Result<HbmTensor<D, Chip, Mapping>> {
    Ok(HostTensor::<D, Mapping>::zero().to_hbm(&mut device.pdma).await?)
}

struct Uploads<'d> {
    device: &'d mut Device,
    stats: CacheStats,
}

impl Uploads<'_> {
    async fn tensor<D: MaterializableScalar, Mapping: M>(&mut self, values: Vec<D>) -> Result<HbmTensor<D, Chip, Mapping>> {
        let tensor = upload(&mut *self.device, values).await?;
        self.stats.uploads += 1;
        self.stats.packed_bytes += HbmTensor::<D, Chip, Mapping>::size();
        Ok(tensor)
    }
}

pub(crate) struct Parameters {
    atom_features: HbmTensor<bf16, Chip, m![Channels, Features]>,
    atom_features_bias: HbmTensor<f32, Chip, m![Channels]>,
    query_key: HbmTensor<bf16, Chip, m![Two, PairChannels, Channels]>,
    positions: HbmTensor<bf16, Chip, m![PairChannels, Position]>,
    pair_vectors: HbmTensor<f32, Chip, m![Four, PairChannels]>,
    selectors: HbmTensor<f32, Chip, m![Two, Lanes]>,
    pair_mlp: HbmTensor<bf16, Chip, m![Four, PairOutputs, Flits, PairChannels]>,
    pair_projection: HbmTensor<bf16, Chip, m![PairOutputs, Flits, PairChannels]>,
    conditioning: HbmTensor<bf16, Chip, m![Terms, TwoBlocks, Block, Channels]>,
    conditioning_vectors: HbmTensor<f32, Chip, m![Terms, Channels]>,
    attention: [HbmTensor<bf16, Chip, m![Sect, Head, Dim, Channels]>; 3],
    attention_bias: [HbmTensor<f32, Chip, m![Head, Dim]>; 3],
    attention_output: [HbmTensor<bf16, Chip, m![Output, Head, Dim]>; 3],
    swish: HbmTensor<bf16, Chip, m![Layers, EightBlocks, Block, Channels]>,
    a_to_b: HbmTensor<bf16, Chip, m![Layers, FourBlocks, Block, Channels]>,
    b_to_a: HbmTensor<bf16, Chip, m![Layers, TwoBlocks, Block, Hidden]>,
    atoms_to_tokens: HbmTensor<bf16, Chip, m![SixBlocks, Block, Channels]>,
    token_features: HbmTensor<bf16, Chip, m![Two, SixBlocks, Block, TokenLanes]>,
    embedding_table: HbmTensor<f32, Chip, m![EmbeddingRows, SingleChannels]>,
}

impl Parameters {
    async fn pack(device: &mut Device, archive: &WeightArchive, windows: usize, tokens: usize) -> Result<(Self, CacheStats)> {
        let weights = Checkpoint::read(archive)?;
        let (f, t) = no_features();
        let encoder = atom::pack_weights(&weights.encoder());
        let pairs = atom::pack_launch_a(&f, &weights, windows);
        let layers = atom::pack_launch_b1(&f, &weights, windows);
        let pooling = atom::pack_launch_b2(&t, &weights, tokens);
        let [q0, q1, q2] = layers.qkvg;
        let [b0, b1, b2] = layers.qb;
        let [o0, o1, o2] = layers.wo;
        let mut up = Uploads { device, stats: CacheStats { uploads: 0, packed_bytes: 0 } };
        let parameters = Self {
            atom_features: up.tensor(encoder.wc).await?,
            atom_features_bias: up.tensor(encoder.bc).await?,
            query_key: up.tensor(pairs.wqk).await?,
            positions: up.tensor(encoder.wpos).await?,
            pair_vectors: up.tensor(pairs.pcvec).await?,
            selectors: up.tensor(pairs.sel).await?,
            pair_mlp: up.tensor(pairs.mlp).await?,
            pair_projection: up.tensor(pairs.wproj).await?,
            conditioning: up.tensor(pairs.w128).await?,
            conditioning_vectors: up.tensor(pairs.vec).await?,
            attention: [up.tensor(q0).await?, up.tensor(q1).await?, up.tensor(q2).await?],
            attention_bias: [up.tensor(b0).await?, up.tensor(b1).await?, up.tensor(b2).await?],
            attention_output: [up.tensor(o0).await?, up.tensor(o1).await?, up.tensor(o2).await?],
            swish: up.tensor(layers.swish).await?,
            a_to_b: up.tensor(layers.a_to_b).await?,
            b_to_a: up.tensor(layers.b_to_a).await?,
            atoms_to_tokens: up.tensor(pooling.w_q2a).await?,
            token_features: up.tensor(pooling.w_tok).await?,
            embedding_table: up.tensor(pooling.emb_table).await?,
        };
        Ok((parameters, up.stats))
    }
}

pub(crate) struct AtomInputs<Window: AxisName, KeyRows: AxisName> {
    features: HbmTensor<bf16, Chip, m![Window, Query, Features]>,
    positions: HbmTensor<f32, Chip, m![Window, Query, Position]>,
    query_geometry: HbmTensor<f32, Chip, m![Window, Query, Lanes]>,
    key_geometry: HbmTensor<f32, Chip, m![KeyRows, Lanes]>,
    key_table: HbmTensor<f32, Chip, m![Two, Window, Key]>,
    geometry_offsets: HbmTensor<i32, Chip, m![Window, Query / 8, Key]>,
    conditioning_offsets: HbmTensor<i32, Chip, m![Window, Query / 8, Key]>,
    window_offsets: HbmTensor<i32, Chip, m![Window, Query / 8, Key]>,
    key_blocks: HbmTensor<i32, Chip, m![Window, Head, Key / 16]>,
    layer_index: [HbmScalar<usize>; 2],
    conditioning: HbmTensor<bf16, Chip, m![Window, Query, Channels]>,
    key_conditioning: HbmTensor<bf16, Chip, m![Window, Query, PairChannels]>,
    key_position: HbmTensor<f32, Chip, m![Window, Query, PairChannels]>,
    query_conditioning: HbmTensor<bf16, Chip, m![Window, Query, PairChannels]>,
    query_position: HbmTensor<f32, Chip, m![Window, Query, PairChannels]>,
    bias: HbmTensor<f32, Chip, m![Window, Query, PairChannels, Key]>,
    conditioning_terms: HbmTensor<bf16, Chip, m![Terms, Window, Query, Channels]>,
    atoms: AtomRows<Window>,
    layer_rows: [AtomRows<Window>; 2],
    attention_inputs: [AtomRows<Window>; 3],
}

pub(crate) struct TokenInputs<Tok: AxisName> {
    pool_offsets: HbmTensor<i32, Chip, m![Tok, TokenAtoms]>,
    pool_weights: HbmTensor<f32, Chip, m![Tok, TokenAtoms]>,
    token_features: TokenFeatureRows<Tok>,
    embedding_offsets: HbmTensor<i32, Chip, m![Tok, Embeddings]>,
    affinity_features: Option<TokenFeatureRows<Tok>>,
}

pub type SingleInputs<Tok> = HbmTensor<f32, Chip, m![Tok, SingleChannels]>;

pub type AtomRows<Window> = HbmTensor<bf16, Chip, m![Window, Query, Channels]>;

pub type TokenFeatureRows<Tok> = HbmTensor<bf16, Chip, m![Two, Tok, TokenLanes]>;

async fn encode<Windows: EmbedderWindows>(
    device: &mut Device,
    p: &Parameters,
    x: &mut AtomInputs<Windows, Windows::KeyRows>,
) -> Result<()> {
    launch(
        Windows::encoder(),
        (
            &mut *device,
            &x.features,
            &x.positions,
            &p.atom_features,
            &p.atom_features_bias,
            &p.query_key,
            &p.positions,
            &p.pair_vectors,
            &p.conditioning,
            &p.conditioning_vectors,
            &mut x.conditioning,
            &mut x.key_conditioning,
            &mut x.key_position,
            &mut x.query_conditioning,
            &mut x.query_position,
            &mut x.conditioning_terms,
        ),
    )
    .await?;
    launch(
        Windows::pairs(),
        (
            &mut *device,
            &x.query_geometry,
            &x.key_geometry,
            &x.key_table,
            &x.geometry_offsets,
            &x.conditioning_offsets,
            &x.window_offsets,
            &x.key_conditioning,
            &x.key_position,
            &x.query_conditioning,
            &x.query_position,
            &p.pair_vectors,
            &p.selectors,
            &p.pair_mlp,
            &p.pair_projection,
            &mut x.bias,
        ),
    )
    .await?;
    let [q0, q1, q2] = &p.attention;
    let [b0, b1, b2] = &p.attention_bias;
    let [o0, o1, o2] = &p.attention_output;
    let ([rows0, rows1], [input0, input1, input2]) = (&mut x.layer_rows, &mut x.attention_inputs);
    launch(Windows::attention_input(), (&mut *device, &x.conditioning, &x.conditioning_terms, input0)).await?;
    launch(
        Windows::layer(),
        (
            &mut *device,
            &x.conditioning,
            &*input0,
            &x.conditioning_terms,
            &x.bias,
            &x.key_table,
            &x.key_blocks,
            q0,
            b0,
            o0,
            &p.swish,
            &p.a_to_b,
            &p.b_to_a,
            &x.layer_index[0],
            rows0,
            input1,
        ),
    )
    .await?;
    launch(
        Windows::layer(),
        (
            &mut *device,
            &*rows0,
            &*input1,
            &x.conditioning_terms,
            &x.bias,
            &x.key_table,
            &x.key_blocks,
            q1,
            b1,
            o1,
            &p.swish,
            &p.a_to_b,
            &p.b_to_a,
            &x.layer_index[1],
            rows1,
            input2,
        ),
    )
    .await?;
    launch(
        Windows::last_layer(),
        (
            &mut *device,
            &*rows1,
            &*input2,
            &x.conditioning_terms,
            &x.bias,
            &x.key_table,
            &x.key_blocks,
            q2,
            b2,
            o2,
            &p.swish,
            &p.a_to_b,
            &p.b_to_a,
            &mut x.atoms,
        ),
    )
    .await?;
    Ok(())
}

/// The atom-to-token projection `bf16(ReLU(W·q))` of the atom rows `atoms` into `rows`, the table the token launch
/// pools from.
async fn atom_rows<Windows: EmbedderWindows>(
    device: &mut Device,
    p: &Parameters,
    atoms: &AtomRows<Windows>,
    rows: &mut ProjectedRows<Windows>,
) -> Result<()> {
    launch(Windows::atom_rows(), (&mut *device, atoms, &p.atoms_to_tokens, rows)).await?;
    Ok(())
}

pub(crate) trait Bucket: EmbedderTokens {
    const SLOT: &'static str;
}

impl Bucket for ops_atom::w8::n128::Tok {
    const SLOT: &'static str = "input-embedding/w8-n128";
}

impl Bucket for ops_atom::w128::n128::Tok {
    const SLOT: &'static str = "input-embedding/w128-n128";
}

impl Bucket for ops_atom::w128::n256::Tok {
    const SLOT: &'static str = "input-embedding/w128-n256";
}

impl Bucket for ops_atom::w128::n512::Tok {
    const SLOT: &'static str = "input-embedding/w128-n512";
}

async fn embed_tokens<B: Bucket>(
    device: &mut Device,
    p: &Parameters,
    rows: &ProjectedRows<B::Windows>,
    t: &TokenInputs<B>,
    features: &TokenFeatureRows<B>,
    out: &mut SingleInputs<B>,
) -> Result<()> {
    launch(
        B::tokens(),
        (
            &mut *device,
            rows,
            &t.pool_offsets,
            &t.pool_weights,
            features,
            &p.token_features,
            &p.embedding_table,
            &t.embedding_offsets,
            out,
        ),
    )
    .await?;
    Ok(())
}

/// 256 atoms (8 windows) and 128 tokens.
pub type Atoms256Tokens128 = ops_atom::w8::n128::Tok;
/// 4096 atoms and 128 tokens.
pub type Atoms4096Tokens128 = ops_atom::w128::n128::Tok;
/// 4096 atoms and 256 tokens.
pub type Atoms4096Tokens256 = ops_atom::w128::n256::Tok;
/// 4096 atoms, or up to 16384 in chunks, and 512 tokens.
pub type Atoms4096Tokens512 = ops_atom::w128::n512::Tok;

pub(crate) fn initialize<B: Bucket>(ctx: &mut LoadContext) -> Pin<Box<dyn Future<Output = Result<()>> + '_>> {
    Box::pin(async move {
        let sources = ctx
            .archive()
            .tensor_names()
            .into_iter()
            .filter(|n| n.starts_with("input_embedder."))
            .map(|n| WeightSource::new(n, WeightFormat::Native))
            .collect();
        let spec = PackSpec {
            region: "input_embedder".into(),
            packing: format!("{}/bf16-linear,f32-geometry", B::SLOT),
            sources,
        };
        ctx.stage_group(B::SLOT, spec, |d, a| Box::pin(Parameters::pack(d, a, <B::Windows as AxisName>::SIZE, B::SIZE))).await
    })
}

pub struct Embedded<Tok: AxisName> {
    pub n: usize,
    pub s_inputs: RefCell<Option<SingleInputs<Tok>>>,
    pub affinity_s_inputs: RefCell<Option<SingleInputs<Tok>>>,
}

/// The embedded state of whichever bucket ran. 257 to 384 tokens run in the 512-token bucket, as the 384-token
/// variant: a 192-token cluster split does not lower.
pub enum EmbeddedState {
    W8N128(Embedded<Atoms256Tokens128>),
    W128N128(Embedded<Atoms4096Tokens128>),
    N256(Embedded<Atoms4096Tokens256>),
    N384(Embedded<Atoms4096Tokens512>),
    N512(Embedded<Atoms4096Tokens512>),
}

struct Prepared<B: Bucket> {
    atoms: AtomInputs<B::Windows, <B::Windows as EmbedderWindows>::KeyRows>,
    tokens: TokenInputs<B>,
    single: SingleInputs<B>,
    affinity: Option<SingleInputs<B>>,
}

async fn prepare<B: Bucket>(
    device: &mut Device,
    f: &AtomFeatures,
    t: &TokenFeatures,
    affinity: Option<&TokenFeatures>,
) -> Result<Prepared<B>> {
    let windows = <B::Windows as AxisName>::SIZE;
    check_capacity(f, t, windows, B::SIZE)?;
    let packed = atom::pack(f, windows, 2);
    let (pool_offsets, pool_weights) = atom::pool_tables(t, B::SIZE, 384 * 2, atom::round);
    let (token_features, embedding_offsets) = token_tables(t, B::SIZE);
    let features = upload(device, bf16_values(&packed.feat)).await?;
    let positions = upload(device, packed.pos).await?;
    let query_geometry = upload(device, packed.query_geo).await?;
    let key_geometry = upload(device, packed.key_geo).await?;
    let key_table = upload(device, atom::key_tab(f, windows)).await?;
    let geometry_offsets = upload(device, packed.index_geo).await?;
    let conditioning_offsets = upload(device, packed.index_c).await?;
    let window_offsets = upload(device, packed.index_w).await?;
    let key_blocks = upload(device, atom::index_hb_b16(windows, f.a_up)).await?;
    let layer_index = [HbmScalar::from_host(0, &mut device.pdma).await?, HbmScalar::from_host(1, &mut device.pdma).await?];
    let pool_offsets = upload(device, pool_offsets).await?;
    let pool_weights = upload(device, pool_weights).await?;
    let token_features = upload(device, token_features).await?;
    let embedding_offsets = upload(device, embedding_offsets).await?;
    let atoms = AtomInputs {
        features,
        positions,
        query_geometry,
        key_geometry,
        key_table,
        geometry_offsets,
        conditioning_offsets,
        window_offsets,
        key_blocks,
        layer_index,
        conditioning: zeros(device).await?,
        key_conditioning: zeros(device).await?,
        key_position: zeros(device).await?,
        query_conditioning: zeros(device).await?,
        query_position: zeros(device).await?,
        bias: zeros(device).await?,
        conditioning_terms: zeros(device).await?,
        atoms: zeros(device).await?,
        layer_rows: [zeros(device).await?, zeros(device).await?],
        attention_inputs: [zeros(device).await?, zeros(device).await?, zeros(device).await?],
    };
    let single = zeros(device).await?;
    let (affinity_features, affinity) = match affinity {
        Some(t) => (Some(upload(device, token_tables(t, B::SIZE).0).await?), Some(zeros(device).await?)),
        None => (None, None),
    };
    let tokens = TokenInputs { pool_offsets, pool_weights, token_features, embedding_offsets, affinity_features };
    Ok(Prepared { atoms, tokens, single, affinity })
}

fn check_capacity(f: &AtomFeatures, t: &TokenFeatures, windows: usize, tokens: usize) -> Result<()> {
    ensure!(
        f.a_up <= windows * 32 && t.n <= tokens,
        "input embedding bucket capacity: atoms {} <= {}, tokens {} <= {}",
        f.a_up,
        windows * 32,
        t.n,
        tokens
    );
    ensure!(t.atom_token.iter().flatten().all(|i| *i < t.n), "invalid atom/token index");
    let mut counts = vec![0; tokens];
    for i in t.atom_token.iter().flatten() {
        counts[*i] += 1;
    }
    ensure!(counts.iter().all(|x| *x <= 32), "more than 32 atoms per token");
    Ok(())
}

async fn embed<B: Bucket>(device: &mut Device, cache: &ParameterCache, features: &FeatureBundle, affinity: bool) -> Result<Embedded<B>> {
    let (f, t) = unpack_features(features, false)?;
    let affinity_tokens = if affinity { Some(unpack_features(features, true)?.1) } else { None };
    let mut x = prepare::<B>(device, &f, &t, affinity_tokens.as_ref()).await?;
    let mut rows: ProjectedRows<B::Windows> = zeros(device).await?;
    let p = cache.get::<Parameters>(B::SLOT)?;
    encode::<B::Windows>(device, p, &mut x.atoms).await?;
    atom_rows::<B::Windows>(device, p, &x.atoms.atoms, &mut rows).await?;
    embed_tokens::<B>(device, p, &rows, &x.tokens, &x.tokens.token_features, &mut x.single).await?;
    if let (Some(features), Some(out)) = (&x.tokens.affinity_features, &mut x.affinity) {
        embed_tokens::<B>(device, p, &rows, &x.tokens, features, out).await?;
    }
    Ok(Embedded { n: t.n, s_inputs: RefCell::new(Some(x.single)), affinity_s_inputs: RefCell::new(x.affinity) })
}

/// `s_inputs` in the 512-token bucket of a target with more than 4096 atoms: each chunk of 128 windows
/// (`atom::stream_plan`) runs the atom launches on its own and one gather assembles every atom's row before the
/// pooling.
async fn embed_in_chunks(device: &mut Device, cache: &ParameterCache, features: &FeatureBundle, affinity: bool) -> Result<Embedded<Atoms4096Tokens512>> {
    type Window = Window128;
    let (f, t) = unpack_features(features, false)?;
    let affinity_tokens = if affinity { Some(unpack_features(features, true)?.1) } else { None };
    ensure!(f.a_up % 32 == 0, "the atoms are not whole windows");
    let plan = atom::stream_plan(f.a_up / 32, Window::SIZE);
    ensure!(plan.len() < io::StreamSlots::SIZE, "more atoms than five chunks hold");
    let p = cache.get::<Parameters>(<Atoms4096Tokens512 as Bucket>::SLOT)?;
    let mut table = zeros::<bf16, io::ChunkTableMap>(device).await?;
    let mut rows: ProjectedRows<Window> = zeros(device).await?;
    let mut first = None;
    for (slot, chunk) in plan.iter().enumerate() {
        let local = f.chunk(chunk.start, Window::SIZE);
        let affinity = if slot == 0 { affinity_tokens.as_ref() } else { None };
        let mut x = prepare::<Atoms4096Tokens512>(device, &local, &t, affinity).await?;
        encode::<Window>(device, p, &mut x.atoms).await?;
        atom_rows::<Window>(device, p, &x.atoms.atoms, &mut rows).await?;
        let slot_index = HbmScalar::from_host(slot, &mut device.pdma).await?;
        launch(io::store_chunk, (&mut *device, as_chunk(&rows), &slot_index, &mut table)).await?;
        if slot == 0 {
            first = Some(x);
        }
    }
    let row_bytes = SingleChannels::SIZE * 2;
    let zero_row = ((io::StreamSlots::SIZE - 1) * Window::SIZE * Query::SIZE * row_bytes) as i32;
    let mut offsets = vec![zero_row; io::StreamAtoms::SIZE];
    let live = atom::stream_rows(&plan, f.a_up, Window::SIZE, row_bytes);
    offsets[..live.len()].copy_from_slice(&live);
    let offsets = upload::<i32, io::AtomOffsetMap>(device, offsets).await?;
    let mut global = zeros::<bf16, io::AtomTableMap>(device).await?;
    launch(io::compact_rows, (&mut *device, &table, &offsets, &mut global)).await?;
    let global = as_atom_rows(global);
    let mut x = first.expect("a nonempty chunk plan");
    pool_global(device, p, &global, &x.tokens, &x.tokens.token_features, &mut x.single).await?;
    if let (Some(features), Some(out)) = (&x.tokens.affinity_features, &mut x.affinity) {
        pool_global(device, p, &global, &x.tokens, features, out).await?;
    }
    Ok(Embedded { n: t.n, s_inputs: RefCell::new(Some(x.single)), affinity_s_inputs: RefCell::new(x.affinity) })
}

async fn pool_global(
    device: &mut Device,
    p: &Parameters,
    rows: &HbmTensor<bf16, Chip, m![ChunkedAtoms, SingleChannels]>,
    t: &TokenInputs<Atoms4096Tokens512>,
    features: &TokenFeatureRows<Atoms4096Tokens512>,
    out: &mut SingleInputs<Atoms4096Tokens512>,
) -> Result<()> {
    launch(
        ops_atom::w128::n512::input_embedder_tokens_global,
        (
            &mut *device,
            rows,
            &t.pool_offsets,
            &t.pool_weights,
            features,
            &p.token_features,
            &p.embedding_table,
            &t.embedding_offsets,
            out,
        ),
    )
    .await?;
    Ok(())
}

pub type ProjectedRows<Window> = HbmTensor<bf16, Chip, m![Window, Query, SingleChannels]>;

fn as_chunk(rows: &ProjectedRows<Window128>) -> HbmTensorView<'_, bf16, io::Chip, io::ChunkMap> {
    // SAFETY: both mappings are the same contiguous [128, 32, 384] BF16 rows; only the axis names differ.
    unsafe { rows.view().reshape::<io::Chip, io::ChunkMap>() }
}

fn as_atom_rows(rows: io::AtomTable) -> HbmTensor<bf16, Chip, m![ChunkedAtoms, SingleChannels]> {
    // SAFETY: both mappings are the same contiguous [16384, 384] BF16 rows; only the axis names differ.
    unsafe { rows.reshape() }
}

#[derive(Clone, Copy)]
pub enum Placement {
    Fitting,
    Tokens256,
    Tokens512,
}

pub async fn forward(device: &mut Device, cache: &ParameterCache, features: &FeatureBundle, affinity: bool, placement: Placement) -> Result<EmbeddedState> {
    let n = features.lengths.tokens;
    let atoms = features.lengths.physical_atoms;
    ensure!(atoms <= 16384, "InputEmbedder atom capacity exceeded: {atoms} > 16384");
    Ok(match placement {
        Placement::Tokens256 => {
            ensure!(n <= 256 && atoms <= 4096, "the 256-token bucket holds 256 tokens and 4096 atoms");
            EmbeddedState::N256(embed(device, cache, features, affinity).await?)
        }
        Placement::Tokens512 | Placement::Fitting if atoms > 4096 => {
            ensure!(n <= 512, "the 512-token bucket holds 512 tokens");
            EmbeddedState::N512(embed_in_chunks(device, cache, features, affinity).await?)
        }
        Placement::Tokens512 => {
            ensure!(n <= 512, "the 512-token bucket holds 512 tokens");
            EmbeddedState::N512(embed(device, cache, features, affinity).await?)
        }
        Placement::Fitting if n <= 128 && atoms <= 256 => EmbeddedState::W8N128(embed(device, cache, features, affinity).await?),
        Placement::Fitting if n <= 128 => EmbeddedState::W128N128(embed(device, cache, features, affinity).await?),
        Placement::Fitting if n <= 256 => EmbeddedState::N256(embed(device, cache, features, affinity).await?),
        Placement::Fitting if n <= 384 => EmbeddedState::N384(embed(device, cache, features, affinity).await?),
        Placement::Fitting => EmbeddedState::N512(embed(device, cache, features, affinity).await?),
    })
}

async fn prepare_atoms_chunk(
    device: &mut Device,
    f: &AtomFeatures,
) -> Result<AtomInputs<Window128, <Window128 as EmbedderWindows>::KeyRows>> {
    let windows = <Window128 as AxisName>::SIZE;
    ensure!(
        f.a_up <= windows * 32,
        "input embedding chunk atom capacity: {} <= {}",
        f.a_up,
        windows * 32
    );
    let packed = atom::pack(f, windows, 2);
    Ok(AtomInputs {
        features: upload(device, bf16_values(&packed.feat)).await?,
        positions: upload(device, packed.pos).await?,
        query_geometry: upload(device, packed.query_geo).await?,
        key_geometry: upload(device, packed.key_geo).await?,
        key_table: upload(device, atom::key_tab(f, windows)).await?,
        geometry_offsets: upload(device, packed.index_geo).await?,
        conditioning_offsets: upload(device, packed.index_c).await?,
        window_offsets: upload(device, packed.index_w).await?,
        key_blocks: upload(device, atom::index_hb_b16(windows, f.a_up)).await?,
        layer_index: [
            HbmScalar::from_host(0, &mut device.pdma).await?,
            HbmScalar::from_host(1, &mut device.pdma).await?,
        ],
        conditioning: zeros(device).await?,
        key_conditioning: zeros(device).await?,
        key_position: zeros(device).await?,
        query_conditioning: zeros(device).await?,
        query_position: zeros(device).await?,
        bias: zeros(device).await?,
        conditioning_terms: zeros(device).await?,
        atoms: zeros(device).await?,
        layer_rows: [zeros(device).await?, zeros(device).await?],
        attention_inputs: [zeros(device).await?, zeros(device).await?, zeros(device).await?],
    })
}

/// 256-token tiled `InputEmbedder` (`N > 512`): the 128-window atom encoder per streamed chunk, then the `w128-n256`
/// token-embedding kernel per 256-token tile, producing a [`crate::host::tiled::TiledSingle`].
pub async fn forward_tiled(
    device: &mut Device,
    cache: &ParameterCache,
    features: &FeatureBundle,
    affinity: bool,
) -> Result<crate::host::tiled::TiledSingle> {
    use crate::host::tiled::{TILE, TiledSingle, tile_count};
    use crate::host::values::HbmValues;

    let (f, t) = unpack_features(features, affinity)?;
    ensure!(f.a_up.is_multiple_of(32), "the atoms are not whole windows");
    ensure!(
        t.atom_token.iter().flatten().all(|i| *i < t.n),
        "invalid atom/token index"
    );
    let plan = atom::stream_plan(f.a_up / 32, Window128::SIZE);
    let p = cache.get::<Parameters>(<Atoms4096Tokens256 as Bucket>::SLOT)?;

    let mut rows: ProjectedRows<Window128> = zeros(device).await?;
    let mut atom_rows_host = vec![bf16::from_f32(0.0); f.a_up * SingleChannels::SIZE];
    for chunk in &plan {
        let local = f.chunk(chunk.start, Window128::SIZE);
        let mut atom_inputs = prepare_atoms_chunk(device, &local).await?;
        encode::<Window128>(device, p, &mut atom_inputs).await?;
        atom_rows::<Window128>(device, p, &atom_inputs.atoms, &mut rows).await?;
        let chunk_host = rows
            .to_host::<m![Window128, Query, SingleChannels]>(&mut device.pdma)
            .await?
            .into_vec();
        let a_lo = chunk.interior.start * 32;
        let a_hi = (chunk.interior.end * 32).min(f.a_up);
        let base_atom = chunk.start * 32;
        for atom in a_lo..a_hi {
            let src = (atom - base_atom) * SingleChannels::SIZE;
            let dst = atom * SingleChannels::SIZE;
            atom_rows_host[dst..dst + SingleChannels::SIZE]
                .copy_from_slice(&chunk_host[src..src + SingleChannels::SIZE]);
        }
    }

    let mut members: Vec<Vec<usize>> = vec![Vec::new(); t.n];
    for (atom_idx, tok) in t.atom_token.iter().enumerate() {
        if let Some(tok_idx) = tok {
            members[*tok_idx].push(atom_idx);
        }
    }
    ensure!(
        members.iter().all(|g| g.len() <= 32),
        "more than 32 atoms per token"
    );

    let num_tiles = tile_count(t.n);
    let mut tiles = Vec::with_capacity(num_tiles);
    let max_tile_atoms = Window128::SIZE * 32;
    for ti in 0..num_tiles {
        let tok_start = ti * TILE;
        let valid = t.n.saturating_sub(tok_start).min(TILE);
        let tile = TileTokens { atom_rows: &atom_rows_host, members: &members, tokens: &t, start: tok_start, valid };
        // One pooling launch reads at most 4096 atom rows. A tile with more pools its tokens in consecutive groups
        // that fit, each launch's rows kept for its own tokens: a token's `s_inputs` reads only its own atoms.
        let mut groups = Vec::new();
        let (mut group_start, mut group_atoms) = (0, 0);
        for local in 0..valid {
            let atoms = members[tok_start + local].len();
            if group_atoms + atoms > max_tile_atoms {
                groups.push(group_start..local);
                (group_start, group_atoms) = (local, 0);
            }
            group_atoms += atoms;
        }
        groups.push(group_start..valid);
        if let [group] = groups.as_slice() {
            tiles.push(HbmValues::relabeled(pool_tile_tokens(device, p, &tile, group.clone()).await?));
            continue;
        }
        let mut rows = vec![0.0f32; TILE * SingleChannels::SIZE];
        for group in groups {
            let pooled = pool_tile_tokens(device, p, &tile, group.clone())
                .await?
                .to_host::<m![Atoms4096Tokens256, SingleChannels]>(&mut device.pdma)
                .await?
                .into_vec();
            let span = group.start * SingleChannels::SIZE..group.end * SingleChannels::SIZE;
            rows[span.clone()].copy_from_slice(&pooled[span]);
        }
        let assembled: SingleInputs<Atoms4096Tokens256> = upload(device, rows).await?;
        tiles.push(HbmValues::relabeled(assembled));
    }

    Ok(TiledSingle {
        logical_tokens: t.n,
        tiles,
    })
}

struct TileTokens<'a> {
    atom_rows: &'a [bf16],
    members: &'a [Vec<usize>],
    tokens: &'a TokenFeatures,
    start: usize,
    valid: usize,
}

/// `s_inputs` of a tile through `embed_tokens::<Atoms4096Tokens256>`: the `pooled` tokens (local indices) read their
/// atoms' rows, every other token none; at most 4096 atoms.
async fn pool_tile_tokens(
    device: &mut Device,
    p: &Parameters,
    tile: &TileTokens<'_>,
    pooled: std::ops::Range<usize>,
) -> Result<SingleInputs<Atoms4096Tokens256>> {
    use crate::host::tiled::TILE;

    let max_tile_atoms = Window128::SIZE * 32;
    let row_bytes = SingleChannels::SIZE * 2;
    let mut local_rows_host = vec![bf16::from_f32(0.0); max_tile_atoms * SingleChannels::SIZE];
    let mut local_atom_count = 0usize;
    let mut pool_offsets = vec![0i32; TILE * 32];
    let mut pool_weights = vec![0.0f32; TILE * 32];
    for local_tok in pooled {
        let group = &tile.members[tile.start + local_tok];
        ensure!(
            local_atom_count + group.len() <= max_tile_atoms,
            "tiled input embedding: a pooling launch exceeds {max_tile_atoms} atoms"
        );
        let weight = atom::round(1.0 / (group.len() as f32 + 1e-6));
        for (slot, &global_atom) in group.iter().enumerate() {
            let src = global_atom * SingleChannels::SIZE;
            let dst = local_atom_count * SingleChannels::SIZE;
            local_rows_host[dst..dst + SingleChannels::SIZE]
                .copy_from_slice(&tile.atom_rows[src..src + SingleChannels::SIZE]);
            pool_offsets[local_tok * 32 + slot] = (local_atom_count * row_bytes) as i32;
            pool_weights[local_tok * 32 + slot] = weight;
            local_atom_count += 1;
        }
    }
    let (t, tok_start, valid) = (tile.tokens, tile.start, tile.valid);
    let local_tokens_feat = TokenFeatures {
        n: valid,
        atom_token: vec![],
        res_type: t.res_type[tok_start..tok_start + valid].to_vec(),
        profile: t.profile[tok_start..tok_start + valid].to_vec(),
        deletion_mean: t.deletion_mean[tok_start..tok_start + valid].to_vec(),
        method: t.method[tok_start..tok_start + valid].to_vec(),
        modified: t.modified[tok_start..tok_start + valid].to_vec(),
        cyclic_period: t.cyclic_period[tok_start..tok_start + valid].to_vec(),
        mol_type: t.mol_type[tok_start..tok_start + valid].to_vec(),
    };
    let (token_features_host, embedding_offsets_host) = token_tables(&local_tokens_feat, TILE);

    let local_rows: ProjectedRows<Window128> = upload(device, local_rows_host).await?;
    let token_inputs = TokenInputs::<Atoms4096Tokens256> {
        pool_offsets: upload(device, pool_offsets).await?,
        pool_weights: upload(device, pool_weights).await?,
        token_features: upload(device, token_features_host).await?,
        embedding_offsets: upload(device, embedding_offsets_host).await?,
        affinity_features: None,
    };
    let mut single_tile: SingleInputs<Atoms4096Tokens256> = zeros(device).await?;
    embed_tokens::<Atoms4096Tokens256>(
        device,
        p,
        &local_rows,
        &token_inputs,
        &token_inputs.token_features,
        &mut single_tile,
    )
    .await?;
    Ok(single_tile)
}
