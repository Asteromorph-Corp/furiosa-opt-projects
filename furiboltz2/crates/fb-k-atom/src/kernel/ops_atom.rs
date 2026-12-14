//! The atom side of Boltz-2 on a window count of atoms, as one-line kernel entries per size around generic bodies:
//! the input embedder's atom encoder and transformer, the diffusion conditioning's atom encoder and transformers, and
//! the atom-token bridges. Every upstream Linear is a BF16-operand, FP32-accumulate contraction rounded to BF16.
use super::ops_diffusion_attention::window::{
    Channels, Chip, Dim, Head, Key, Output, Query, Sect, WindowPlacement,
};
use furiosa_opt_std::runtime::DeviceFn;
use super::precision::{AtomPrecision, ConditioningPrecision, CoordinateWeights, PositionWeights};
use crate::rigid_align::AlignPlacement;
use fb_prim::nn::precision::{Faithful, Fast, Halves, Precision};
use furiosa_opt_std::prelude::*;

axes![
    Features = 416,
    Position = 32,
    PairOutputs = 16,
    Flits = 2,
    Block = 64,
    HalfBlock = 32,
    TwoBlocks = 2,
    FourBlocks = 4,
    SixBlocks = 6,
    EightBlocks = 8,
    Hidden = 256,
    SwishOutputs = 512,
    HiddenOutputs = 256,
    TokenLanes = 64,
    Layers = 3,
    Terms = 18,
    Vectors = 16,
    BiasHeads = 6,
    // The 256 slices as 8 rings of 32 for the Switch: ring, the slice's output residue, its input half.
    Rings = 8,
    RingOutputs = 16,
    RingInputs = 2,
    Lanes = 8,
    PairChannels = 16,
    // A stack of two tensors (γ/β, query/key, in-range/valid, interleaved stream), or four vectors/pair projections.
    Two = 2,
    Four = 4,
    SingleChannels = 384,
    TokenAtoms = 32,
    EmbeddingRows = 21,
    Embeddings = 5,
    BridgeChannels = 768,
    Update = 8,
    ChunkedAtoms = 16384,
    Chunks = 5,
    AlignLanes = 8,
    QuatRow = 8,
    QuatCol = 8,
    QuatInner = 8,
    CovarianceFlat = 64,
    QuatOuterFlat = 64,
    BroadcastSlices = 256,
];

/// Reverse-alignment squarings: `KABSCH_GROUPS` groups of `KABSCH_GROUP`, each group then trace-normalized.
pub const KABSCH_GROUP: usize = 5;
pub const KABSCH_GROUPS: usize = 4;
// `crate::rigid_align` writes this schedule out (no device `for` loop carrying `pm`).
const _: () = assert!(KABSCH_GROUPS == 4 && KABSCH_GROUP == 5);

/// Where one window count's atoms live, on top of where its window attention runs.
pub trait AtomWindows: WindowPlacement {
    /// The slices of the atom rows, one window's block of eight queries in each, such as `m![Window % 64, Query / 8]`.
    type RowSlice: M;
    /// The cluster a broadcast load goes through before it is relabelled as the row placement (furiosa-opt
    /// 0.10.0 refuses a broadcast `to_dm` straight into sub-axes of `Window` and `Query`), else the row cluster itself.
    type LoadCluster: M;
    type LoadSlice: M;
    type Atoms: M;
    type GeometryRows: M;
    type PairChunks: M + Count;
    type PairRows: M;
}

/// Where one token count's tokens live, one token in each slice. Implemented by the token count's `Tok` axis.
pub trait TokenPlacement: AxisName {
    type Cluster: M;
    type Slice: M;
    type LoadCluster: M;
    type LoadSlice: M;
    type Partners: M;
}

pub(crate) type RowCluster<Window> = <Window as WindowPlacement>::Cluster;
pub(crate) type RowSlice<Window> = <Window as AtomWindows>::RowSlice;
pub(crate) type LoadCluster<Window> = <Window as AtomWindows>::LoadCluster;
pub(crate) type LoadSlice<Window> = <Window as AtomWindows>::LoadSlice;
pub(crate) type AtomRows<Window, T, X> = DmTensor<T, Chip, RowCluster<Window>, RowSlice<Window>, m![Query % 8, { X }]>;
pub(crate) type TokenRows<Tok, T, X> =
    DmTensor<T, Chip, <Tok as TokenPlacement>::Cluster, <Tok as TokenPlacement>::Slice, X>;

/// The atom encoder's `atom_to_token_trans` weights, 128 → 768, in the streamed layout (`model::atom::pack_sw`).
pub type AtomToTokenWeights =
    HbmTensor<bf16, Chip, m![BridgeChannels % 16, Channels / 16 % 2, BridgeChannels / 16, Channels / 32, Channels % 16]>;

/// The three atom layers' transition weights in the streamed layout (`model::atom::pack_trans_sw`), stacked over the
/// layers: `swish_gate`, 128 → 512.
pub type StreamedSwish = HbmTensor<bf16, Chip, m![Layers, SwishOutputs % 16, Channels / 16 % 2, SwishOutputs / 16, Channels / 32, Channels % 16]>;
/// `a_to_b`, 128 → 256, as [`StreamedSwish`].
pub type StreamedAToB = HbmTensor<bf16, Chip, m![Layers, HiddenOutputs % 16, Channels / 16 % 2, HiddenOutputs / 16, Channels / 32, Channels % 16]>;
/// `b_to_a`, 256 → 128, as [`StreamedSwish`].
pub type StreamedBToA = HbmTensor<bf16, Chip, m![Layers, Channels % 16, Hidden / 16 % 2, Channels / 16, Hidden / 32, Hidden % 16]>;

/// A window count's key-geometry table `[GeometryRows, Lanes]`: one row per atom and a zero row for absent keys.
pub type GeometryTable<Rows> = HbmTensor<f32, Chip, m![Rows, Lanes]>;
pub type ProjectedRows<Window> = HbmTensor<bf16, Chip, m![Window, Query, SingleChannels]>;

pub type EncoderArguments<'a, Window> = (
    &'a mut Device,
    &'a HbmTensor<bf16, Chip, m![Window, Query, Features]>,
    &'a HbmTensor<f32, Chip, m![Window, Query, Position]>,
    &'a HbmTensor<bf16, Chip, m![Channels, Features]>,
    &'a HbmTensor<f32, Chip, m![Channels]>,
    &'a HbmTensor<bf16, Chip, m![Two, PairChannels, Channels]>,
    &'a HbmTensor<bf16, Chip, m![PairChannels, Position]>,
    &'a HbmTensor<f32, Chip, m![Four, PairChannels]>,
    &'a HbmTensor<bf16, Chip, m![Terms, TwoBlocks, Block, Channels]>,
    &'a HbmTensor<f32, Chip, m![Terms, Channels]>,
    &'a mut HbmTensor<bf16, Chip, m![Window, Query, Channels]>,
    &'a mut HbmTensor<bf16, Chip, m![Window, Query, PairChannels]>,
    &'a mut HbmTensor<f32, Chip, m![Window, Query, PairChannels]>,
    &'a mut HbmTensor<bf16, Chip, m![Window, Query, PairChannels]>,
    &'a mut HbmTensor<f32, Chip, m![Window, Query, PairChannels]>,
    &'a mut HbmTensor<bf16, Chip, m![Terms, Window, Query, Channels]>,
);

pub type PairsArguments<'a, Window, KeyRows> = (
    &'a mut Device,
    &'a HbmTensor<f32, Chip, m![Window, Query, Lanes]>,
    &'a GeometryTable<KeyRows>,
    &'a HbmTensor<f32, Chip, m![Two, Window, Key]>,
    &'a HbmTensor<i32, Chip, m![Window, Query / 8, Key]>,
    &'a HbmTensor<i32, Chip, m![Window, Query / 8, Key]>,
    &'a HbmTensor<i32, Chip, m![Window, Query / 8, Key]>,
    &'a HbmTensor<bf16, Chip, m![Window, Query, PairChannels]>,
    &'a HbmTensor<f32, Chip, m![Window, Query, PairChannels]>,
    &'a HbmTensor<bf16, Chip, m![Window, Query, PairChannels]>,
    &'a HbmTensor<f32, Chip, m![Window, Query, PairChannels]>,
    &'a HbmTensor<f32, Chip, m![Four, PairChannels]>,
    &'a HbmTensor<f32, Chip, m![Two, Lanes]>,
    &'a HbmTensor<bf16, Chip, m![Four, PairOutputs, Flits, PairChannels]>,
    &'a HbmTensor<bf16, Chip, m![PairOutputs, Flits, PairChannels]>,
    &'a mut HbmTensor<f32, Chip, m![Window, Query, PairChannels, Key]>,
);

pub type AttentionInputArguments<'a, Window> = (
    &'a mut Device,
    &'a HbmTensor<bf16, Chip, m![Window, Query, Channels]>,
    &'a HbmTensor<bf16, Chip, m![Terms, Window, Query, Channels]>,
    &'a mut HbmTensor<bf16, Chip, m![Window, Query, Channels]>,
);

pub type LayerArguments<'a, Window> = (
    &'a mut Device,
    &'a HbmTensor<bf16, Chip, m![Window, Query, Channels]>,
    &'a HbmTensor<bf16, Chip, m![Window, Query, Channels]>,
    &'a HbmTensor<bf16, Chip, m![Terms, Window, Query, Channels]>,
    &'a HbmTensor<f32, Chip, m![Window, Query, PairChannels, Key]>,
    &'a HbmTensor<f32, Chip, m![Two, Window, Key]>,
    &'a HbmTensor<i32, Chip, m![Window, Head, Key / 16]>,
    &'a HbmTensor<bf16, Chip, m![Sect, Head, Dim, Channels]>,
    &'a HbmTensor<f32, Chip, m![Head, Dim]>,
    &'a HbmTensor<bf16, Chip, m![Output, Head, Dim]>,
    &'a HbmTensor<bf16, Chip, m![Layers, EightBlocks, Block, Channels]>,
    &'a HbmTensor<bf16, Chip, m![Layers, FourBlocks, Block, Channels]>,
    &'a HbmTensor<bf16, Chip, m![Layers, TwoBlocks, Block, Hidden]>,
    &'a HbmScalar<usize>,
    &'a mut HbmTensor<bf16, Chip, m![Window, Query, Channels]>,
    &'a mut HbmTensor<bf16, Chip, m![Window, Query, Channels]>,
);

pub type LastLayerArguments<'a, Window> = (
    &'a mut Device,
    &'a HbmTensor<bf16, Chip, m![Window, Query, Channels]>,
    &'a HbmTensor<bf16, Chip, m![Window, Query, Channels]>,
    &'a HbmTensor<bf16, Chip, m![Terms, Window, Query, Channels]>,
    &'a HbmTensor<f32, Chip, m![Window, Query, PairChannels, Key]>,
    &'a HbmTensor<f32, Chip, m![Two, Window, Key]>,
    &'a HbmTensor<i32, Chip, m![Window, Head, Key / 16]>,
    &'a HbmTensor<bf16, Chip, m![Sect, Head, Dim, Channels]>,
    &'a HbmTensor<f32, Chip, m![Head, Dim]>,
    &'a HbmTensor<bf16, Chip, m![Output, Head, Dim]>,
    &'a HbmTensor<bf16, Chip, m![Layers, EightBlocks, Block, Channels]>,
    &'a HbmTensor<bf16, Chip, m![Layers, FourBlocks, Block, Channels]>,
    &'a HbmTensor<bf16, Chip, m![Layers, TwoBlocks, Block, Hidden]>,
    &'a mut HbmTensor<bf16, Chip, m![Window, Query, Channels]>,
);

pub type AtomRowsArguments<'a, Window> = (
    &'a mut Device,
    &'a HbmTensor<bf16, Chip, m![Window, Query, Channels]>,
    &'a HbmTensor<bf16, Chip, m![SixBlocks, Block, Channels]>,
    &'a mut ProjectedRows<Window>,
);

pub type TokenArguments<'a, Tok, Window> = (
    &'a mut Device,
    &'a ProjectedRows<Window>,
    &'a HbmTensor<i32, Chip, m![Tok, TokenAtoms]>,
    &'a HbmTensor<f32, Chip, m![Tok, TokenAtoms]>,
    &'a HbmTensor<bf16, Chip, m![Two, Tok, TokenLanes]>,
    &'a HbmTensor<bf16, Chip, m![Two, SixBlocks, Block, TokenLanes]>,
    &'a HbmTensor<f32, Chip, m![EmbeddingRows, SingleChannels]>,
    &'a HbmTensor<i32, Chip, m![Tok, Embeddings]>,
    &'a mut HbmTensor<f32, Chip, m![Tok, SingleChannels]>,
);

/// The input embedder's atom launches of one window count: 0.10.0 entries are concrete, so each size module declares
/// its own ([`window_entries`]) and implements this trait; every launch writes into tensors the caller passes.
pub trait EmbedderWindows: AtomWindows {
    type KeyRows: AxisName;
    /// The first launch, `input_embedder_atoms`: `c`, each atom's pair terms and the atom layers' AdaLN terms.
    fn encoder() -> impl for<'a> DeviceFn<EncoderArguments<'a, Self>>;
    /// The second launch, `input_embedder_pairs`: the pair bias of the three atom layers.
    fn pairs() -> impl for<'a> DeviceFn<PairsArguments<'a, Self, Self::KeyRows>>;
    /// The third launch, `input_embedder_attention_input`: layer 0's attention input.
    fn attention_input() -> impl for<'a> DeviceFn<AttentionInputArguments<'a, Self>>;
    /// The launch of atom layer 0 or 1, `input_embedder_layer`, which reads the layer index from device memory and
    /// writes the next layer's attention input.
    fn layer() -> impl for<'a> DeviceFn<LayerArguments<'a, Self>>;
    /// The launch of the last atom layer, `input_embedder_last_layer`: the atom rows `q` the token stage pools.
    fn last_layer() -> impl for<'a> DeviceFn<LastLayerArguments<'a, Self>>;
    fn atom_rows() -> impl for<'a> DeviceFn<AtomRowsArguments<'a, Self>>;

}

/// The input embedder's token launch of one token count, as [`EmbedderWindows`] names the atom launches.
pub trait EmbedderTokens: TokenPlacement {
    type Windows: EmbedderWindows;
    /// The launch `input_embedder_tokens`: `s_inputs` from the atom rows and the token features.
    fn tokens() -> impl for<'a> DeviceFn<TokenArguments<'a, Self, Self::Windows>>;

}

/// Declares the rigid alignment of an atom count's `Atom` axis.
macro_rules! rigid_align_entry {
    () => {
        /// `weighted_rigid_align` of `noisy` onto `denoised`, the sampler's reverse alignment
        /// ([`crate::rigid_align::align`]).
        #[device(chip = 1)]
        pub fn rigid_align(
            device: &mut Device,
            noisy: &Coordinates,
            denoised: &Coordinates,
            weights: &Coordinates,
            n_map: &HbmTensor<f32, Chip, m![CovarianceFlat, QuatRow, QuatCol]>,
            r_map: &HbmTensor<f32, Chip, m![QuatOuterFlat, AlignLanes, Lanes]>,
            half_ident: &HbmTensor<f32, Chip, m![QuatRow, QuatCol]>,
            ident: &HbmTensor<f32, Chip, m![QuatOuterFlat]>,
        ) -> Coordinates {
            crate::rigid_align::align_with_tables::<Atom>(
                device, noisy, denoised, weights, n_map, r_map, half_ident, ident,
            )
        }
    };
}

/// Declares a pair-conditioning kernel entry: the input embedder's, or with `precision:` the diffusion conditioning's.
macro_rules! pairs_entry {
    (
        $(#[$meta:meta])*
        pub fn $name:ident => $($body:ident)::+,
        vectors: $vec_param:ident : $vec_ty:ty,
        tail: [$( $param:ident : $ty:ty ),* $(,)?]
    ) => {
        pairs_entry! {
            @entry
            $(#[$meta])*
            $name => [$($body)::+], generics: [Window], element: bf16,
            mlp: &HbmTensor<bf16, Chip, m![Four, PairOutputs, Flits, PairChannels]>,
            vectors: $vec_param: $vec_ty,
            tail: [$($param: $ty),*]
        }
    };
    (
        $(#[$meta:meta])*
        pub fn $name:ident => $($body:ident)::+,
        precision: $precision:ty, element: $element:ty, mlp: $mlp:ty,
        vectors: $vec_param:ident : $vec_ty:ty,
        tail: [$( $param:ident : $ty:ty ),* $(,)?]
    ) => {
        pairs_entry! {
            @entry
            $(#[$meta])*
            $name => [$($body)::+], generics: [Window, $precision], element: $element, mlp: $mlp,
            vectors: $vec_param: $vec_ty,
            tail: [$($param: $ty),*]
        }
    };
    (
        @entry
        $(#[$meta:meta])*
        $name:ident => [$($body:tt)+], generics: [$($generic:ty),+], element: $element:ty, mlp: $mlp:ty,
        vectors: $vec_param:ident : $vec_ty:ty,
        tail: [$( $param:ident : $ty:ty ),*]
    ) => {
        $(#[$meta])*
        #[device(chip = 1)]
        pub fn $name(
            device: &mut Device,
            query_geometry: &HbmTensor<f32, Chip, m![Window, Query, Lanes]>,
            key_geometry: &HbmTensor<f32, Chip, m![GeometryRows, Lanes]>,
            key_masks: &HbmTensor<f32, Chip, m![Two, Window, Key]>,
            geometry_index: &HbmTensor<i32, Chip, m![Window, Query / 8, Key]>,
            conditioning_index: &HbmTensor<i32, Chip, m![Window, Query / 8, Key]>,
            position_index: &HbmTensor<i32, Chip, m![Window, Query / 8, Key]>,
            key_conditioning: &HbmTensor<$element, Chip, m![Window, Query, PairChannels]>,
            key_position: &HbmTensor<f32, Chip, m![Window, Query, PairChannels]>,
            query_conditioning: &HbmTensor<$element, Chip, m![Window, Query, PairChannels]>,
            query_position: &HbmTensor<f32, Chip, m![Window, Query, PairChannels]>,
            $vec_param: $vec_ty,
            select: &HbmTensor<f32, Chip, m![Two, Lanes]>,
            mlp: $mlp,
            $($param: $ty,)*
        ) {
            $($body)+::<$($generic),+>(
                device, query_geometry, key_geometry, key_masks, geometry_index, conditioning_index, position_index,
                key_conditioning, key_position, query_conditioning, query_position, $vec_param, select, mlp,
                $($param,)*
            )
        }
    };
}

/// Declares `conditioning_pair_terms` at precision `$precision`, its terms in `$element`.
macro_rules! pair_terms_entry {
    (
        $(#[$meta:meta])*
        pub fn $name:ident,
        precision: $precision:ty, element: $element:ty, projections: $projections:ty, positions: $positions:ty $(,)?
    ) => {
        $(#[$meta])*
        #[device(chip = 1)]
        pub fn $name(
            device: &mut Device,
            c: &HbmTensor<$element, Chip, m![Window, Query, Channels]>,
            position: &HbmTensor<f32, Chip, m![Window, Query, Position]>,
            w_query_key: &$projections,
            w_position: &$positions,
            vectors: &HbmTensor<f32, Chip, m![Vectors, PairChannels]>,
            out_key_conditioning: &mut HbmTensor<$element, Chip, m![Window, Query, PairChannels]>,
            out_key_position: &mut HbmTensor<f32, Chip, m![Window, Query, PairChannels]>,
            out_query_conditioning: &mut HbmTensor<$element, Chip, m![Window, Query, PairChannels]>,
            out_query_position: &mut HbmTensor<f32, Chip, m![Window, Query, PairChannels]>,
        ) {
            crate::kernel::atom_conditioning::conditioning_pair_terms::<Window, $precision>(
                device, c, position, w_query_key, w_position, vectors, out_key_conditioning, out_key_position,
                out_query_conditioning, out_query_position,
            )
        }
    };
}

/// Declares the diffusion conditioning's token-side entries at precision `$precision`, their tables in `$element`.
macro_rules! conditioning_token_entries {
    (
        precision: $precision:ty, element: $element:ty,
        pair_table: $pair_table:ident($pair_weights:ty),
        single_table: $single_table:ident($single_weights:ty),
        atoms: $atoms:ident($features:ty, $feature_weights:ty) $(,)?
    ) => {
        #[doc = concat!(
            "The z table of the diffusion conditioning at precision `", stringify!($precision), "`: `W_z · LN(z)` for ",
            "each token pair the atom pairs read ([`crate::kernel::atom_conditioning::pair_table`])."
        )]
        #[device(chip = 1)]
        pub fn $pair_table(
            device: &mut Device,
            z: &HbmTensor<bf16, Chip, m![Tok, Partners, Channels]>,
            pairs: &HbmTensor<i32, Chip, m![Window, Query, PairChunks]>,
            norm: &HbmTensor<f32, Chip, m![Two, Channels]>,
            w: &$pair_weights,
            out: &mut HbmTensor<$element, Chip, m![Window, Query, PairChunks, PairChannels]>,
        ) {
            crate::kernel::atom_conditioning::pair_table::<Window, Tok, $precision>(device, z, pairs, norm, w, out)
        }

        #[doc = concat!(
            "The `s_to_c` table of the diffusion conditioning at precision `", stringify!($precision), "`: ",
            "`W_s · LN(s_trunk)` of each token ([`crate::kernel::atom_conditioning::single_table`])."
        )]
        #[device(chip = 1)]
        pub fn $single_table(
            device: &mut Device,
            s_trunk: &HbmTensor<f32, Chip, m![Tok, SingleChannels]>,
            norm: &HbmTensor<f32, Chip, m![Two, SingleChannels]>,
            w_single: &$single_weights,
            out: &mut HbmTensor<$element, Chip, m![Tok, Channels]>,
        ) {
            crate::kernel::atom_conditioning::single_table::<Tok, $precision>(device, s_trunk, norm, w_single, out)
        }

        #[doc = concat!(
            "The diffusion conditioning's atom rows `q` and `c'` at precision `", stringify!($precision), "`, the ",
            "latter from the `s_to_c` table ([`crate::kernel::atom_conditioning::atom_conditioning`])."
        )]
        #[device(chip = 1)]
        pub fn $atoms(
            device: &mut Device,
            features: &$features,
            w_features: &$feature_weights,
            b_features: &HbmTensor<f32, Chip, m![Channels]>,
            single_table: &HbmTensor<$element, Chip, m![Tok, Channels]>,
            atom_token: &HbmTensor<i32, Chip, m![Window, Query]>,
            atom_mask: &HbmTensor<f32, Chip, m![Window, Query]>,
            out_q: &mut HbmTensor<$element, Chip, m![Window, Query, Channels]>,
            out_c: &mut HbmTensor<$element, Chip, m![Window, Query, Channels]>,
        ) {
            crate::kernel::atom_conditioning::atom_conditioning::<Window, Tok, $precision>(
                device, features, w_features, b_features, single_table, atom_token, atom_mask, out_q, out_c,
            )
        }

        impl ConditioningTokens<$precision> for Tok {
            type Windows = Window;
            fn pair_table() -> impl for<'a> DeviceFn<PairTableArguments<'a, Window, Self, $precision>, Output = ()> {
                $pair_table
            }
            fn single_table() -> impl for<'a> DeviceFn<SingleTableArguments<'a, Self, $precision>, Output = ()> {
                $single_table
            }
            fn atom_conditioning(
            ) -> impl for<'a> DeviceFn<AtomConditioningArguments<'a, Window, Self, $precision>, Output = ()> {
                $atoms
            }
        }
    };
}

pub type TermsAt<Window, P> = HbmTensor<<P as Precision>::Stored, Chip, m![Terms, Window, Query, Channels]>;
pub type AttentionTableAt<Window, P> = <P as AtomPrecision>::AttentionTable<Window>;
pub type WeightAt<W, P> = <P as AtomPrecision>::Weight<W>;
pub type AttentionWeights = HbmTensor<bf16, Chip, m![Sect, Head, Dim, Channels]>;
pub type OutputWeights = HbmTensor<bf16, Chip, m![Output, Head, Dim]>;
pub type TermWeights = HbmTensor<bf16, Chip, m![Terms, TwoBlocks, Block, Channels]>;
pub type FeatureWeights = HbmTensor<bf16, Chip, m![Channels, Features]>;
pub type FeatureRows<Window> = HbmTensor<bf16, Chip, m![Window, Query, Features]>;
/// `s_to_c_trans.1`, `[TwoBlocks, Block, SingleChannels]`.
pub type SingleWeights = HbmTensor<bf16, Chip, m![TwoBlocks, Block, SingleChannels]>;
/// `z_to_p_trans.1`, `[PairChannels, Channels]`.
pub type PairTableWeights = HbmTensor<bf16, Chip, m![PairChannels, Channels]>;
/// `c_to_p_trans_q.1` and `c_to_p_trans_k.1`, `[Two, PairChannels, Channels]`.
pub type PairProjectionWeights = HbmTensor<bf16, Chip, m![Two, PairChannels, Channels]>;
/// `embed_atompair_ref_pos`, its 3 inputs padded to 32, `[PairChannels, Position]`.
pub type PositionProjectionWeights = HbmTensor<bf16, Chip, m![PairChannels, Position]>;
/// `p_mlp.{1,3,5}` and a zero layer as `[W | 0]` two-flit packets.
pub type PairMlpWeights = HbmTensor<bf16, Chip, m![Four, PairOutputs, Flits, PairChannels]>;
pub type PairLayerLayout = m![PairOutputs, Flits, PairChannels];
pub type PairProjectionLayout = m![PairChannels, Channels];
pub type PositionProjectionLayout = m![PairChannels, Position];
pub type StoredRows<Window, X, P> = HbmTensor<<P as Precision>::Stored, Chip, m![Window, Query, { X }]>;

pub type TermsArguments<'a, Window, P> = (
    &'a mut Device,
    &'a StoredRows<Window, m![Channels], P>,
    &'a WeightAt<TermWeights, P>,
    &'a HbmTensor<f32, Chip, m![Terms, Channels]>,
    &'a mut TermsAt<Window, P>,
);

pub type PairTermsArguments<'a, Window, P> = (
    &'a mut Device,
    &'a StoredRows<Window, m![Channels], P>,
    &'a HbmTensor<f32, Chip, m![Window, Query, Position]>,
    &'a WeightAt<PairProjectionWeights, P>,
    &'a WeightAt<PositionProjectionWeights, P>,
    &'a HbmTensor<f32, Chip, m![Vectors, PairChannels]>,
    &'a mut StoredRows<Window, m![PairChannels], P>,
    &'a mut HbmTensor<f32, Chip, m![Window, Query, PairChannels]>,
    &'a mut StoredRows<Window, m![PairChannels], P>,
    &'a mut HbmTensor<f32, Chip, m![Window, Query, PairChannels]>,
);

pub type PairConditioningArguments<'a, Window, P> = (
    &'a mut Device,
    &'a HbmTensor<f32, Chip, m![Window, Query, Lanes]>,
    &'a HbmTensor<f32, Chip, m![{ <Window as AtomWindows>::GeometryRows }, Lanes]>,
    &'a HbmTensor<f32, Chip, m![Two, Window, Key]>,
    &'a HbmTensor<i32, Chip, m![Window, Query / 8, Key]>,
    &'a HbmTensor<i32, Chip, m![Window, Query / 8, Key]>,
    &'a HbmTensor<i32, Chip, m![Window, Query / 8, Key]>,
    &'a StoredRows<Window, m![PairChannels], P>,
    &'a HbmTensor<f32, Chip, m![Window, Query, PairChannels]>,
    &'a StoredRows<Window, m![PairChannels], P>,
    &'a HbmTensor<f32, Chip, m![Window, Query, PairChannels]>,
    &'a HbmTensor<f32, Chip, m![Vectors, PairChannels]>,
    &'a HbmTensor<f32, Chip, m![Two, Lanes]>,
    &'a WeightAt<PairMlpWeights, P>,
    &'a HbmTensor<bf16, Chip, m![BiasHeads, PairOutputs, Flits, PairChannels]>,
    &'a HbmTensor<<P as Precision>::Stored, Chip, m![{ <Window as AtomWindows>::PairRows }, PairChannels]>,
    &'a HbmTensor<i32, Chip, m![Window, Query, Key]>,
    &'a HbmTensor<f32, Chip, m![Window, Query]>,
    &'a mut HbmTensor<f32, Chip, m![Window, Query, PairChannels, Key]>,
    &'a mut HbmTensor<f32, Chip, m![Window, Query, PairChannels, Key]>,
    &'a mut HbmTensor<f32, Chip, m![Window, Query, PairChannels, Key]>,
);

pub type EncoderInputArguments<'a, Window, P> = (
    &'a mut Device,
    &'a HbmTensor<f32, Chip, m![Window, Query, Channels]>,
    &'a TermsAt<Window, P>,
    &'a HbmTensor<f32, Chip, m![Window, Query, Position]>,
    &'a CoordinateWeights,
    &'a mut HbmTensor<f32, Chip, m![Window, Query, Channels]>,
    &'a mut AttentionTableAt<Window, P>,
);

pub type DecoderInputArguments<'a, Window, P> = (
    &'a mut Device,
    &'a HbmTensor<f32, Chip, m![Window, Query, Channels]>,
    &'a TermsAt<Window, P>,
    &'a mut AttentionTableAt<Window, P>,
);

macro_rules! diffusion_layer_arguments {
    ($window:ty, $precision:ty, $($tail:ty),* $(,)?) => {
        (
            &'a mut Device,
            &'a HbmTensor<f32, Chip, m![$window, Query, Channels]>,
            &'a AttentionTableAt<$window, $precision>,
            &'a TermsAt<$window, $precision>,
            &'a HbmTensor<f32, Chip, m![$window, Query, PairChannels, Key]>,
            &'a HbmTensor<f32, Chip, m![Two, $window, Key]>,
            &'a HbmTensor<i32, Chip, m![$window, Head, Key / 16]>,
            &'a WeightAt<AttentionWeights, $precision>,
            &'a HbmTensor<f32, Chip, m![Head, Dim]>,
            &'a WeightAt<OutputWeights, $precision>,
            &'a WeightAt<StreamedSwish, $precision>,
            &'a WeightAt<StreamedAToB, $precision>,
            &'a WeightAt<StreamedBToA, $precision>,
            $($tail,)*
        )
    };
}

pub type AtomLayerArguments<'a, Window, P> = diffusion_layer_arguments!(
    Window,
    P,
    &'a HbmScalar<usize>,
    &'a mut HbmTensor<f32, Chip, m![Window, Query, Channels]>,
    &'a mut AttentionTableAt<Window, P>,
);

pub type EncoderOutputArguments<'a, Window, P> =
    diffusion_layer_arguments!(Window, P, &'a mut HbmTensor<f32, Chip, m![Window, Query, Channels]>);

pub type DecoderOutputArguments<'a, Window, P> = diffusion_layer_arguments!(
    Window,
    P,
    &'a HbmTensor<f32, Chip, m![Two, Channels]>,
    &'a <P as AtomPrecision>::PositionHead,
    &'a mut HbmTensor<<P as Precision>::Stored, Chip, m![Window, Query, Update]>,
);

pub type TokenRowsArguments<'a, Window, P> = (
    &'a mut Device,
    &'a HbmTensor<f32, Chip, m![Window, Query, Channels]>,
    &'a WeightAt<AtomToTokenWeights, P>,
    &'a mut HbmTensor<<P as Precision>::Stored, Chip, m![Window, Query, BridgeChannels]>,
);

/// The diffusion atom transformer's launches whose arithmetic precision `P` decides, named for generic host code.
pub trait DiffusionWindows<P: ConditioningPrecision>: AtomWindows {
    fn pair_terms() -> impl for<'a> DeviceFn<PairTermsArguments<'a, Self, P>, Output = ()>;
    fn pair_conditioning() -> impl for<'a> DeviceFn<PairConditioningArguments<'a, Self, P>, Output = ()>;
    fn layer_terms() -> impl for<'a> DeviceFn<TermsArguments<'a, Self, P>, Output = ()>;
    fn encoder_input() -> impl for<'a> DeviceFn<EncoderInputArguments<'a, Self, P>, Output = ()>;
    fn decoder_input() -> impl for<'a> DeviceFn<DecoderInputArguments<'a, Self, P>, Output = ()>;
    fn layer() -> impl for<'a> DeviceFn<AtomLayerArguments<'a, Self, P>, Output = ()>;
    fn encoder_output() -> impl for<'a> DeviceFn<EncoderOutputArguments<'a, Self, P>, Output = ()>;
    fn decoder_output() -> impl for<'a> DeviceFn<DecoderOutputArguments<'a, Self, P>, Output = ()>;
    fn atom_to_token_rows() -> impl for<'a> DeviceFn<TokenRowsArguments<'a, Self, P>, Output = ()>;
}

pub type TokenToAtomWeights = HbmTensor<bf16, Chip, m![FourBlocks, HalfBlock, BridgeChannels]>;

pub type PoolArguments<'a, Window, Tok, P> = (
    &'a mut Device,
    &'a HbmTensor<<P as Precision>::Stored, Chip, m![Window, Query, BridgeChannels]>,
    &'a HbmTensor<i32, Chip, m![Tok, TokenAtoms]>,
    &'a HbmTensor<f32, Chip, m![Tok, TokenAtoms]>,
    &'a mut HbmTensor<f32, Chip, m![Tok, BridgeChannels]>,
);

pub type TokenToAtomArguments<'a, Tok, P> = (
    &'a mut Device,
    &'a HbmTensor<f32, Chip, m![Tok, BridgeChannels]>,
    &'a WeightAt<TokenToAtomWeights, P>,
    &'a mut HbmTensor<f32, Chip, m![Tok, Channels]>,
);

/// The bridge launches of a token count on a window count whose arithmetic precision `P` decides.
pub trait BridgeTokens<P: AtomPrecision>: TokenPlacement {
    type Windows: AxisName;
    fn atoms_to_tokens() -> impl for<'a> DeviceFn<PoolArguments<'a, Self::Windows, Self, P>, Output = ()>;
    fn token_to_atom_rows() -> impl for<'a> DeviceFn<TokenToAtomArguments<'a, Self, P>, Output = ()>;
}

pub type PairTableArguments<'a, Window, Tok, P> = (
    &'a mut Device,
    &'a HbmTensor<bf16, Chip, m![Tok, { <Tok as TokenPlacement>::Partners }, Channels]>,
    &'a HbmTensor<i32, Chip, m![Window, Query, { <Window as AtomWindows>::PairChunks }]>,
    &'a HbmTensor<f32, Chip, m![Two, Channels]>,
    &'a WeightAt<PairTableWeights, P>,
    &'a mut HbmTensor<
        <P as Precision>::Stored,
        Chip,
        m![Window, Query, { <Window as AtomWindows>::PairChunks }, PairChannels],
    >,
);

pub type SingleTableArguments<'a, Tok, P> = (
    &'a mut Device,
    &'a HbmTensor<f32, Chip, m![Tok, SingleChannels]>,
    &'a HbmTensor<f32, Chip, m![Two, SingleChannels]>,
    &'a WeightAt<SingleWeights, P>,
    &'a mut HbmTensor<<P as Precision>::Stored, Chip, m![Tok, Channels]>,
);

pub type AtomConditioningArguments<'a, Window, Tok, P> = (
    &'a mut Device,
    &'a WeightAt<FeatureRows<Window>, P>,
    &'a WeightAt<FeatureWeights, P>,
    &'a HbmTensor<f32, Chip, m![Channels]>,
    &'a HbmTensor<<P as Precision>::Stored, Chip, m![Tok, Channels]>,
    &'a HbmTensor<i32, Chip, m![Window, Query]>,
    &'a HbmTensor<f32, Chip, m![Window, Query]>,
    &'a mut StoredRows<Window, m![Channels], P>,
    &'a mut StoredRows<Window, m![Channels], P>,
);

/// The diffusion conditioning's token-side launches of a token count at precision `P`.
pub trait ConditioningTokens<P: ConditioningPrecision>: TokenPlacement {
    type Windows: AtomWindows;
    fn pair_table() -> impl for<'a> DeviceFn<PairTableArguments<'a, Self::Windows, Self, P>, Output = ()>;
    fn single_table() -> impl for<'a> DeviceFn<SingleTableArguments<'a, Self, P>, Output = ()>;
    fn atom_conditioning() -> impl for<'a> DeviceFn<AtomConditioningArguments<'a, Self::Windows, Self, P>, Output = ()>;
}

/// Declares an atom-transformer layer kernel entry sharing the common attention/transition parameters.
macro_rules! layer_entry {
    (
        $(#[$meta:meta])*
        embed pub fn $name:ident => $($body:ident)::+,
        tail: [$( $param:ident : $ty:ty ),* $(,)?]
    ) => {
        $(#[$meta])*
        #[device(chip = 1)]
        pub fn $name(
            device: &mut Device,
            a_in: &HbmTensor<bf16, Chip, m![Window, Query, Channels]>,
            b_in: &HbmTensor<bf16, Chip, m![Window, Query, Channels]>,
            terms: &HbmTensor<bf16, Chip, m![Terms, Window, Query, Channels]>,
            bias: &HbmTensor<f32, Chip, m![Window, Query, PairChannels, Key]>,
            key_masks: &HbmTensor<f32, Chip, m![Two, Window, Key]>,
            key_blocks: &HbmTensor<i32, Chip, m![Window, Head, Key / 16]>,
            attention: &HbmTensor<bf16, Chip, m![Sect, Head, Dim, Channels]>,
            query_bias: &HbmTensor<f32, Chip, m![Head, Dim]>,
            output: &HbmTensor<bf16, Chip, m![Output, Head, Dim]>,
            swish: &HbmTensor<bf16, Chip, m![Layers, EightBlocks, Block, Channels]>,
            a_to_b: &HbmTensor<bf16, Chip, m![Layers, FourBlocks, Block, Channels]>,
            b_to_a: &HbmTensor<bf16, Chip, m![Layers, TwoBlocks, Block, Hidden]>,
            $($param: $ty,)*
        ) {
            $($body)::+::<Window>(
                device, a_in, b_in, terms, bias, key_masks, key_blocks, swish, a_to_b, b_to_a, attention, query_bias,
                output, $($param,)*
            )
        }
    };
    (
        $(#[$meta:meta])*
        diffusion pub fn $name:ident => $($body:ident)::+,
        precision: $precision:ty,
        tail: [$( $param:ident : $ty:ty ),* $(,)?]
    ) => {
        $(#[$meta])*
        #[device(chip = 1)]
        pub fn $name(
            device: &mut Device,
            a_in: &HbmTensor<f32, Chip, m![Window, Query, Channels]>,
            b_in: &AttentionTableAt<Window, $precision>,
            terms: &TermsAt<Window, $precision>,
            bias: &HbmTensor<f32, Chip, m![Window, Query, PairChannels, Key]>,
            key_masks: &HbmTensor<f32, Chip, m![Two, Window, Key]>,
            key_blocks: &HbmTensor<i32, Chip, m![Window, Head, Key / 16]>,
            attention: &WeightAt<AttentionWeights, $precision>,
            query_bias: &HbmTensor<f32, Chip, m![Head, Dim]>,
            output: &WeightAt<OutputWeights, $precision>,
            swish: &WeightAt<StreamedSwish, $precision>,
            a_to_b: &WeightAt<StreamedAToB, $precision>,
            b_to_a: &WeightAt<StreamedBToA, $precision>,
            $($param: $ty,)*
        ) {
            $($body)::+::<Window, $precision>(
                device, a_in, b_in, terms, bias, key_masks, key_blocks, attention, query_bias, output, swish, a_to_b,
                b_to_a, $($param,)*
            )
        }
    };
}

/// Declares the kernels of a window count, one-line entries around the generic bodies.
macro_rules! window_entries {
    () => {
        impl EmbedderWindows for Window {
            type KeyRows = GeometryRows;
            fn encoder() -> impl for<'a> DeviceFn<EncoderArguments<'a, Self>> {
                input_embedder_atoms
            }
            fn pairs() -> impl for<'a> DeviceFn<PairsArguments<'a, Self, Self::KeyRows>> {
                input_embedder_pairs
            }
            fn attention_input() -> impl for<'a> DeviceFn<AttentionInputArguments<'a, Self>> {
                input_embedder_attention_input
            }
            fn layer() -> impl for<'a> DeviceFn<LayerArguments<'a, Self>> {
                input_embedder_layer
            }
            fn last_layer() -> impl for<'a> DeviceFn<LastLayerArguments<'a, Self>> {
                input_embedder_last_layer
            }
            fn atom_rows() -> impl for<'a> DeviceFn<AtomRowsArguments<'a, Self>> {
                input_embedder_atom_rows
            }
        }

        /// The input embedder's atom encoder, first launch: `c`, each atom's pair terms and the layers' AdaLN terms.
        #[device(chip = 1)]
        pub fn input_embedder_atoms(
            device: &mut Device,
            features: &HbmTensor<bf16, Chip, m![Window, Query, Features]>,
            position: &HbmTensor<f32, Chip, m![Window, Query, Position]>,
            w_features: &HbmTensor<bf16, Chip, m![Channels, Features]>,
            b_features: &HbmTensor<f32, Chip, m![Channels]>,
            w_query_key: &HbmTensor<bf16, Chip, m![Two, PairChannels, Channels]>,
            w_position: &HbmTensor<bf16, Chip, m![PairChannels, Position]>,
            pair_vectors: &HbmTensor<f32, Chip, m![Four, PairChannels]>,
            term_weights: &HbmTensor<bf16, Chip, m![Terms, TwoBlocks, Block, Channels]>,
            term_vectors: &HbmTensor<f32, Chip, m![Terms, Channels]>,
            out_c: &mut HbmTensor<bf16, Chip, m![Window, Query, Channels]>,
            out_key_conditioning: &mut HbmTensor<bf16, Chip, m![Window, Query, PairChannels]>,
            out_key_position: &mut HbmTensor<f32, Chip, m![Window, Query, PairChannels]>,
            out_query_conditioning: &mut HbmTensor<bf16, Chip, m![Window, Query, PairChannels]>,
            out_query_position: &mut HbmTensor<f32, Chip, m![Window, Query, PairChannels]>,
            out_terms: &mut HbmTensor<bf16, Chip, m![Terms, Window, Query, Channels]>,
        ) {
            crate::kernel::atom_conditioning::embed_atoms::<Window>(
                device, features, position, w_features, b_features, w_query_key, w_position, pair_vectors,
                term_weights, term_vectors, out_c, out_key_conditioning, out_key_position, out_query_conditioning,
                out_query_position, out_terms,
            )
        }

        pairs_entry! {
            /// The input embedder's atom encoder, second launch: the pair bias of the three atom layers.
            pub fn input_embedder_pairs => crate::kernel::atom_conditioning::embed_pairs,
            vectors: pair_vectors: &HbmTensor<f32, Chip, m![Four, PairChannels]>,
            tail: [
                w_bias: &HbmTensor<bf16, Chip, m![PairOutputs, Flits, PairChannels]>,
                out_bias: &mut HbmTensor<f32, Chip, m![Window, Query, PairChannels, Key]>,
            ]
        }

        /// The step-invariant AdaLN terms of one atom transformer from the conditioning `c`.
        #[device(chip = 1)]
        pub fn layer_terms(
            device: &mut Device,
            c: &HbmTensor<bf16, Chip, m![Window, Query, Channels]>,
            weights: &TermWeights,
            vectors: &HbmTensor<f32, Chip, m![Terms, Channels]>,
            out: &mut HbmTensor<bf16, Chip, m![Terms, Window, Query, Channels]>,
        ) {
            crate::kernel::atom_conditioning::layer_terms::<Window, Fast>(device, c, weights, vectors, out)
        }

        /// [`layer_terms`] of the faithful score model, FP32 from the faithful conditioning's FP32 `c`.
        #[device(chip = 1)]
        pub fn faithful_layer_terms(
            device: &mut Device,
            c: &HbmTensor<f32, Chip, m![Window, Query, Channels]>,
            weights: &Halves<TermWeights>,
            vectors: &HbmTensor<f32, Chip, m![Terms, Channels]>,
            out: &mut HbmTensor<f32, Chip, m![Terms, Window, Query, Channels]>,
        ) {
            crate::kernel::atom_conditioning::layer_terms::<Window, Faithful>(device, c, weights, vectors, out)
        }

        pair_terms_entry! {
            /// The diffusion conditioning's pair terms of each atom, the tables [`conditioning_pairs`] gathers from.
            pub fn conditioning_pair_terms,
            precision: Fast,
            element: bf16,
            projections: PairProjectionWeights,
            positions: PositionProjectionWeights,
        }

        pair_terms_entry! {
            /// [`conditioning_pair_terms`] of the faithful conditioning: FP32 from the halves of `relu(c)`, the
            /// positions and the weights.
            pub fn faithful_conditioning_pair_terms,
            precision: Faithful,
            element: f32,
            projections: Halves<PairProjectionWeights>,
            positions: Halves<PositionProjectionWeights>,
        }

        pairs_entry! {
            /// The diffusion conditioning's atom pairs and the encoder's and decoder's pair biases.
            pub fn conditioning_pairs => crate::kernel::atom_conditioning::pair_conditioning,
            precision: Fast,
            element: bf16,
            mlp: &PairMlpWeights,
            vectors: vectors: &HbmTensor<f32, Chip, m![Vectors, PairChannels]>,
            tail: [
                projections: &HbmTensor<bf16, Chip, m![BiasHeads, PairOutputs, Flits, PairChannels]>,
                pair_rows: &HbmTensor<bf16, Chip, m![PairRows, PairChannels]>,
                pair_index: &HbmTensor<i32, Chip, m![Window, Query, Key]>,
                atom_mask: &HbmTensor<f32, Chip, m![Window, Query]>,
                out_p: &mut HbmTensor<f32, Chip, m![Window, Query, PairChannels, Key]>,
                out_encoder: &mut HbmTensor<f32, Chip, m![Window, Query, PairChannels, Key]>,
                out_decoder: &mut HbmTensor<f32, Chip, m![Window, Query, PairChannels, Key]>,
            ]
        }

        pairs_entry! {
            /// [`conditioning_pairs`] of the faithful conditioning: `p` from FP32 terms, `z_to_p`, `p_mlp`.
            pub fn faithful_conditioning_pairs => crate::kernel::atom_conditioning::pair_conditioning,
            precision: Faithful,
            element: f32,
            mlp: &Halves<PairMlpWeights>,
            vectors: vectors: &HbmTensor<f32, Chip, m![Vectors, PairChannels]>,
            tail: [
                projections: &HbmTensor<bf16, Chip, m![BiasHeads, PairOutputs, Flits, PairChannels]>,
                pair_rows: &HbmTensor<f32, Chip, m![PairRows, PairChannels]>,
                pair_index: &HbmTensor<i32, Chip, m![Window, Query, Key]>,
                atom_mask: &HbmTensor<f32, Chip, m![Window, Query]>,
                out_p: &mut HbmTensor<f32, Chip, m![Window, Query, PairChannels, Key]>,
                out_encoder: &mut HbmTensor<f32, Chip, m![Window, Query, PairChannels, Key]>,
                out_decoder: &mut HbmTensor<f32, Chip, m![Window, Query, PairChannels, Key]>,
            ]
        }

        /// The input embedder's first atom-layer launch: layer 0's attention input.
        #[device(chip = 1)]
        pub fn input_embedder_attention_input(
            device: &mut Device,
            c: &HbmTensor<bf16, Chip, m![Window, Query, Channels]>,
            terms: &HbmTensor<bf16, Chip, m![Terms, Window, Query, Channels]>,
            out_b: &mut HbmTensor<bf16, Chip, m![Window, Query, Channels]>,
        ) {
            crate::kernel::atom_transformer::embed_attention_input::<Window>(device, c, terms, out_b)
        }

        layer_entry! {
            /// Input-embedder atom layer 0 or 1, chosen at run time, and the next layer's attention input.
            embed pub fn input_embedder_layer => crate::kernel::atom_transformer::embed_layer,
            tail: [
                layer: &HbmScalar<usize>,
                out_a: &mut HbmTensor<bf16, Chip, m![Window, Query, Channels]>,
                out_b: &mut HbmTensor<bf16, Chip, m![Window, Query, Channels]>,
            ]
        }

        layer_entry! {
            /// The input embedder's last atom layer, the atom rows `q` its token stage pools.
            embed pub fn input_embedder_last_layer => crate::kernel::atom_transformer::embed_last_layer,
            tail: [
                out_a: &mut HbmTensor<bf16, Chip, m![Window, Query, Channels]>,
            ]
        }

        /// The diffusion encoder's first launch: `q + r_to_q_trans(r)` and its layer-0 attention input.
        #[device(chip = 1)]
        pub fn encoder_input(
            device: &mut Device,
            q: &HbmTensor<f32, Chip, m![Window, Query, Channels]>,
            terms: &HbmTensor<bf16, Chip, m![Terms, Window, Query, Channels]>,
            r: &HbmTensor<f32, Chip, m![Window, Query, Position]>,
            w_r: &CoordinateWeights,
            out_a: &mut HbmTensor<f32, Chip, m![Window, Query, Channels]>,
            out_b: &mut HbmTensor<bf16, Chip, m![Window, Query, Channels]>,
        ) {
            crate::kernel::atom_transformer::encoder_input::<Window, Fast>(device, q, terms, r, w_r, out_a, out_b)
        }

        /// [`encoder_input`] of the faithful score model: `W_r · r` to FP32 precision, FP32 terms and the halves of
        /// the attention input.
        #[device(chip = 1)]
        pub fn faithful_encoder_input(
            device: &mut Device,
            rows: &HbmTensor<f32, Chip, m![Window, Query, Channels]>,
            terms: &HbmTensor<f32, Chip, m![Terms, Window, Query, Channels]>,
            coordinates: &HbmTensor<f32, Chip, m![Window, Query, Position]>,
            w_r: &CoordinateWeights,
            out_a: &mut HbmTensor<f32, Chip, m![Window, Query, Channels]>,
            out_b: &mut Halves<HbmTensor<bf16, Chip, m![Window, Query, Channels]>>,
        ) {
            crate::kernel::atom_transformer::encoder_input::<Window, Faithful>(
                device, rows, terms, coordinates, w_r, out_a, out_b,
            )
        }

        /// The diffusion decoder's first launch: its layer-0 attention input.
        #[device(chip = 1)]
        pub fn decoder_input(
            device: &mut Device,
            q: &HbmTensor<f32, Chip, m![Window, Query, Channels]>,
            terms: &HbmTensor<bf16, Chip, m![Terms, Window, Query, Channels]>,
            out_b: &mut HbmTensor<bf16, Chip, m![Window, Query, Channels]>,
        ) {
            crate::kernel::atom_transformer::decoder_input::<Window, Fast>(device, q, terms, out_b)
        }

        /// [`decoder_input`] of the faithful score model: FP32 terms and the halves of the attention input.
        #[device(chip = 1)]
        pub fn faithful_decoder_input(
            device: &mut Device,
            rows: &HbmTensor<f32, Chip, m![Window, Query, Channels]>,
            terms: &HbmTensor<f32, Chip, m![Terms, Window, Query, Channels]>,
            out_b: &mut Halves<HbmTensor<bf16, Chip, m![Window, Query, Channels]>>,
        ) {
            crate::kernel::atom_transformer::decoder_input::<Window, Faithful>(device, rows, terms, out_b)
        }

        layer_entry! {
            /// Diffusion atom layer 0 or 1, chosen at run time, and the next layer's attention input.
            diffusion pub fn atom_layer => crate::kernel::atom_transformer::atom_layer,
            precision: Fast,
            tail: [
                layer: &HbmScalar<usize>,
                out_a: &mut HbmTensor<f32, Chip, m![Window, Query, Channels]>,
                out_b: &mut HbmTensor<bf16, Chip, m![Window, Query, Channels]>,
            ]
        }

        layer_entry! {
            /// [`atom_layer`] of the faithful score model.
            diffusion pub fn faithful_atom_layer => crate::kernel::atom_transformer::atom_layer,
            precision: Faithful,
            tail: [
                layer: &HbmScalar<usize>,
                out_a: &mut HbmTensor<f32, Chip, m![Window, Query, Channels]>,
                out_b: &mut Halves<HbmTensor<bf16, Chip, m![Window, Query, Channels]>>,
            ]
        }

        layer_entry! {
            /// The diffusion encoder's last layer, the decoder's skip rows.
            diffusion pub fn encoder_last_layer => crate::kernel::atom_transformer::encoder_last_layer,
            precision: Fast,
            tail: [
                out_q: &mut HbmTensor<f32, Chip, m![Window, Query, Channels]>,
            ]
        }

        layer_entry! {
            /// [`encoder_last_layer`] of the faithful score model.
            diffusion pub fn faithful_encoder_last_layer => crate::kernel::atom_transformer::encoder_last_layer,
            precision: Faithful,
            tail: [
                out_q: &mut HbmTensor<f32, Chip, m![Window, Query, Channels]>,
            ]
        }

        layer_entry! {
            /// The diffusion decoder's last layer and its position update.
            diffusion pub fn decoder_last_layer => crate::kernel::atom_transformer::decoder_last_layer,
            precision: Fast,
            tail: [
                head_norm: &HbmTensor<f32, Chip, m![Two, Channels]>,
                w_head: &PositionWeights,
                out_update: &mut HbmTensor<bf16, Chip, m![Window, Query, Update]>,
            ]
        }

        layer_entry! {
            /// [`decoder_last_layer`] of the faithful score model: the position update in FP32.
            diffusion pub fn faithful_decoder_last_layer => crate::kernel::atom_transformer::decoder_last_layer,
            precision: Faithful,
            tail: [
                head_norm: &HbmTensor<f32, Chip, m![Two, Channels]>,
                w_head: &Halves<PositionWeights>,
                out_update: &mut HbmTensor<f32, Chip, m![Window, Query, Update]>,
            ]
        }

        impl DiffusionWindows<Fast> for Window {
            fn pair_terms() -> impl for<'a> DeviceFn<PairTermsArguments<'a, Self, Fast>, Output = ()> {
                conditioning_pair_terms
            }
            fn pair_conditioning() -> impl for<'a> DeviceFn<PairConditioningArguments<'a, Self, Fast>, Output = ()> {
                conditioning_pairs
            }
            fn layer_terms() -> impl for<'a> DeviceFn<TermsArguments<'a, Self, Fast>, Output = ()> {
                layer_terms
            }
            fn encoder_input() -> impl for<'a> DeviceFn<EncoderInputArguments<'a, Self, Fast>, Output = ()> {
                encoder_input
            }
            fn decoder_input() -> impl for<'a> DeviceFn<DecoderInputArguments<'a, Self, Fast>, Output = ()> {
                decoder_input
            }
            fn layer() -> impl for<'a> DeviceFn<AtomLayerArguments<'a, Self, Fast>, Output = ()> {
                atom_layer
            }
            fn encoder_output() -> impl for<'a> DeviceFn<EncoderOutputArguments<'a, Self, Fast>, Output = ()> {
                encoder_last_layer
            }
            fn decoder_output() -> impl for<'a> DeviceFn<DecoderOutputArguments<'a, Self, Fast>, Output = ()> {
                decoder_last_layer
            }
            fn atom_to_token_rows() -> impl for<'a> DeviceFn<TokenRowsArguments<'a, Self, Fast>, Output = ()> {
                atom_to_token_rows
            }
        }

        impl DiffusionWindows<Faithful> for Window {
            fn pair_terms() -> impl for<'a> DeviceFn<PairTermsArguments<'a, Self, Faithful>, Output = ()> {
                faithful_conditioning_pair_terms
            }
            fn pair_conditioning() -> impl for<'a> DeviceFn<PairConditioningArguments<'a, Self, Faithful>, Output = ()> {
                faithful_conditioning_pairs
            }
            fn layer_terms() -> impl for<'a> DeviceFn<TermsArguments<'a, Self, Faithful>, Output = ()> {
                faithful_layer_terms
            }
            fn encoder_input() -> impl for<'a> DeviceFn<EncoderInputArguments<'a, Self, Faithful>, Output = ()> {
                faithful_encoder_input
            }
            fn decoder_input() -> impl for<'a> DeviceFn<DecoderInputArguments<'a, Self, Faithful>, Output = ()> {
                faithful_decoder_input
            }
            fn layer() -> impl for<'a> DeviceFn<AtomLayerArguments<'a, Self, Faithful>, Output = ()> {
                faithful_atom_layer
            }
            fn encoder_output() -> impl for<'a> DeviceFn<EncoderOutputArguments<'a, Self, Faithful>, Output = ()> {
                faithful_encoder_last_layer
            }
            fn decoder_output() -> impl for<'a> DeviceFn<DecoderOutputArguments<'a, Self, Faithful>, Output = ()> {
                faithful_decoder_last_layer
            }
            fn atom_to_token_rows() -> impl for<'a> DeviceFn<TokenRowsArguments<'a, Self, Faithful>, Output = ()> {
                faithful_atom_to_token_rows
            }
        }

        /// The encoder's `atom_to_token_trans` rows of every atom, the table its token means pool from.
        #[device(chip = 1)]
        pub fn atom_to_token_rows(
            device: &mut Device,
            q: &HbmTensor<f32, Chip, m![Window, Query, Channels]>,
            weights: &AtomToTokenWeights,
            out: &mut HbmTensor<bf16, Chip, m![Window, Query, BridgeChannels]>,
        ) {
            crate::kernel::bridge::atom_to_token_rows::<Window, Fast>(device, q, weights, out)
        }

        /// [`atom_to_token_rows`] of the faithful score model: FP32 rows from the halves of the rows and weight.
        #[device(chip = 1)]
        pub fn faithful_atom_to_token_rows(
            device: &mut Device,
            rows: &HbmTensor<f32, Chip, m![Window, Query, Channels]>,
            weights: &Halves<AtomToTokenWeights>,
            out: &mut HbmTensor<f32, Chip, m![Window, Query, BridgeChannels]>,
        ) {
            crate::kernel::bridge::atom_to_token_rows::<Window, Faithful>(device, rows, weights, out)
        }

        /// The input embedder's `atom_to_token_trans` rows of every atom, the table its token launch pools from.
        #[device(chip = 1)]
        pub fn input_embedder_atom_rows(
            device: &mut Device,
            q: &HbmTensor<bf16, Chip, m![Window, Query, Channels]>,
            w_tokens: &HbmTensor<bf16, Chip, m![SixBlocks, Block, Channels]>,
            out: &mut HbmTensor<bf16, Chip, m![Window, Query, SingleChannels]>,
        ) {
            crate::kernel::bridge::embed_atom_rows::<Window>(device, q, w_tokens, out)
        }
    };
}

/// Declares the kernels of a token count on a window count, one-line entries around the generic bodies.
macro_rules! token_entries {
    () => {
        impl EmbedderTokens for Tok {
            type Windows = Window;
            fn tokens() -> impl for<'a> DeviceFn<TokenArguments<'a, Self, Self::Windows>> {
                input_embedder_tokens
            }
        }

        impl BridgeTokens<Fast> for Tok {
            type Windows = Window;
            fn atoms_to_tokens() -> impl for<'a> DeviceFn<PoolArguments<'a, Window, Self, Fast>, Output = ()> {
                atoms_to_tokens
            }
            fn token_to_atom_rows() -> impl for<'a> DeviceFn<TokenToAtomArguments<'a, Self, Fast>, Output = ()> {
                token_to_atom_rows
            }
        }

        impl BridgeTokens<Faithful> for Tok {
            type Windows = Window;
            fn atoms_to_tokens() -> impl for<'a> DeviceFn<PoolArguments<'a, Window, Self, Faithful>, Output = ()> {
                faithful_atoms_to_tokens
            }
            fn token_to_atom_rows() -> impl for<'a> DeviceFn<TokenToAtomArguments<'a, Self, Faithful>, Output = ()> {
                faithful_token_to_atom_rows
            }
        }

        /// [`atoms_to_tokens`] of the faithful score model: FP32 tokens pooled from FP32 rows, unrounded.
        #[device(chip = 1)]
        pub fn faithful_atoms_to_tokens(
            device: &mut Device,
            rows: &HbmTensor<f32, Chip, m![Window, Query, BridgeChannels]>,
            pool_index: &HbmTensor<i32, Chip, m![Tok, TokenAtoms]>,
            pool_weights: &HbmTensor<f32, Chip, m![Tok, TokenAtoms]>,
            out: &mut HbmTensor<f32, Chip, m![Tok, BridgeChannels]>,
        ) {
            crate::kernel::bridge::pool_tokens_unrounded::<Tok, _, m![Window, Query], f32>(
                device, rows, pool_index, pool_weights, out,
            )
        }

        /// [`token_to_atom_rows`] of the faithful score model: `W · a` in FP32 from the halves of `a` and `W`.
        #[device(chip = 1)]
        pub fn faithful_token_to_atom_rows(
            device: &mut Device,
            tokens: &HbmTensor<f32, Chip, m![Tok, BridgeChannels]>,
            weights: &Halves<TokenToAtomWeights>,
            out: &mut HbmTensor<f32, Chip, m![Tok, Channels]>,
        ) {
            crate::kernel::bridge::faithful_token_to_atom_rows::<Tok>(device, tokens, weights, out)
        }

        /// The encoder's tokens `[Tok, 768]` pooled from the atom rows of [`atom_to_token_rows`].
        #[device(chip = 1)]
        pub fn atoms_to_tokens(
            device: &mut Device,
            rows: &HbmTensor<bf16, Chip, m![Window, Query, BridgeChannels]>,
            pool_index: &HbmTensor<i32, Chip, m![Tok, TokenAtoms]>,
            pool_weights: &HbmTensor<f32, Chip, m![Tok, TokenAtoms]>,
            out: &mut HbmTensor<f32, Chip, m![Tok, BridgeChannels]>,
        ) {
            crate::kernel::bridge::pool_tokens::<Tok, _, m![Window, Query]>(
                device, rows, pool_index, pool_weights, out,
            )
        }

        /// The decoder's `a_to_q_trans` rows `[Tok, 128]`, the table [`tokens_to_atoms`] gathers each atom's row from.
        #[device(chip = 1)]
        pub fn token_to_atom_rows(
            device: &mut Device,
            a: &HbmTensor<f32, Chip, m![Tok, BridgeChannels]>,
            w: &HbmTensor<bf16, Chip, m![FourBlocks, HalfBlock, BridgeChannels]>,
            out: &mut HbmTensor<f32, Chip, m![Tok, Channels]>,
        ) {
            crate::kernel::bridge::token_to_atom_rows::<Tok>(device, a, w, out)
        }

        /// The decoder's atom rows from the token rows of [`token_to_atom_rows`] and the encoder's skip rows.
        #[device(chip = 1)]
        pub fn tokens_to_atoms(
            device: &mut Device,
            rows: &HbmTensor<f32, Chip, m![Tok, Channels]>,
            atom_token: &HbmTensor<i32, Chip, m![Window, Query]>,
            atom_mask: &HbmTensor<f32, Chip, m![Window, Query]>,
            q_skip: &HbmTensor<f32, Chip, m![Window, Query, Channels]>,
            out: &mut HbmTensor<f32, Chip, m![Window, Query, Channels]>,
        ) {
            crate::kernel::bridge::tokens_to_atoms::<Window, Tok>(device, rows, atom_token, atom_mask, q_skip, out)
        }

        /// The embedder's `s_inputs` `[Tok, 384]` from the rows of [`input_embedder_atom_rows`] and token features.
        #[device(chip = 1)]
        pub fn input_embedder_tokens(
            device: &mut Device,
            rows: &HbmTensor<bf16, Chip, m![Window, Query, SingleChannels]>,
            pool_index: &HbmTensor<i32, Chip, m![Tok, TokenAtoms]>,
            pool_weights: &HbmTensor<f32, Chip, m![Tok, TokenAtoms]>,
            token_features: &HbmTensor<bf16, Chip, m![Two, Tok, TokenLanes]>,
            w_token_features: &HbmTensor<bf16, Chip, m![Two, SixBlocks, Block, TokenLanes]>,
            embedding: &HbmTensor<f32, Chip, m![EmbeddingRows, SingleChannels]>,
            embedding_index: &HbmTensor<i32, Chip, m![Tok, Embeddings]>,
            out: &mut HbmTensor<f32, Chip, m![Tok, SingleChannels]>,
        ) {
            crate::kernel::bridge::embed_tokens::<Tok, _, m![Window, Query]>(
                device, rows, pool_index, pool_weights, token_features, w_token_features, embedding, embedding_index,
                out,
            )
        }

        conditioning_token_entries! {
            precision: Fast,
            element: bf16,
            pair_table: token_pair_table(PairTableWeights),
            single_table: token_single_table(SingleWeights),
            atoms: conditioning_atoms(FeatureRows<Window>, FeatureWeights),
        }

        conditioning_token_entries! {
            precision: Faithful,
            element: f32,
            pair_table: faithful_token_pair_table(Halves<PairTableWeights>),
            single_table: faithful_token_single_table(Halves<SingleWeights>),
            atoms: faithful_conditioning_atoms(Halves<FeatureRows<Window>>, Halves<FeatureWeights>),
        }
    };
}

macro_rules! token_bucket {
    (
        $(#[$meta:meta])*
        $name:ident,
        tokens = $tokens:literal,
        cluster = [$($cluster:tt)+],
        slice = [$($slice:tt)+],
        load_cluster = [$($load_cluster:tt)+],
        load_slice = [$($load_slice:tt)+]
        $(, extra { $($extra:item)* })?
    ) => {
        $(#[$meta])*
        pub mod $name {
            use super::*;
            axes![Tok = $tokens, Partners = $tokens];

            impl TokenPlacement for Tok {
                type Cluster = m![$($cluster)+];
                type Slice = m![$($slice)+];
                type LoadCluster = m![$($load_cluster)+];
                type LoadSlice = m![$($load_slice)+];
                type Partners = m![Partners];
            }

            token_entries!();
            $($($extra)*)?
        }
    };
}

/// 8 windows of 32 atoms (256 atoms) on cluster 0.
pub mod w8 {
    use super::*;
    pub use super::super::ops_diffusion_attention::window8::{Channels, Chip, Dim, Head, Key, Output, Query, Sect, Window};
    axes![Atom = 256, GeometryRows = 257, PairChunks = 16, PairRows = 4096];

    impl AtomWindows for Window {
        type RowSlice = m![Window # 64, Query / 8];
        type LoadCluster = m![1 # 2];
        type LoadSlice = m![Window # 64, Query / 8];
        type Atoms = m![Atom];
        type GeometryRows = m![GeometryRows];
        type PairChunks = m![PairChunks];
        type PairRows = m![PairRows];
    }

    impl AlignPlacement for Atom {
        type Slice = m![Atom / 1];
        type Rows = m![Atom % 1];
    }

    pub type Coordinates = crate::rigid_align::Coordinates<Atom>;

    rigid_align_entry!();
    window_entries!();

    token_bucket!(
        n128,
        tokens = 128,
        cluster = [1 # 2],
        slice = [Tok # 256],
        load_cluster = [1 # 2],
        load_slice = [Tok # 256]
    );
}

/// 128 windows of 32 atoms (4096 atoms), 64 windows on each cluster.
pub mod w128 {
    use super::*;
    pub use super::super::ops_diffusion_attention::window128::{
        Channels, Chip, Dim, Head, Key, Output, Query, Sect, Window,
    };
    axes![Atom = 4096, GeometryRows = 4097, PairChunks = 4, PairRows = 16384];

    impl AtomWindows for Window {
        type RowSlice = m![Window % 64, Query / 8];
        type LoadCluster = m![2];
        type LoadSlice = m![256];
        type Atoms = m![Atom];
        type GeometryRows = m![GeometryRows];
        type PairChunks = m![PairChunks];
        type PairRows = m![PairRows];
    }

    impl AlignPlacement for Atom {
        type Slice = m![Atom / 16];
        type Rows = m![Atom % 16];
    }

    pub type Coordinates = crate::rigid_align::Coordinates<Atom>;

    rigid_align_entry!();
    window_entries!();
    /// One chunk's `relu(W · bf16(q))` rows into the chunk-major table of the chunked encoder.
    #[device(chip = 1)]
    pub fn atom_to_token_chunk(
        device: &mut Device,
        q: &HbmTensor<f32, Chip, m![Window, Query, Channels]>,
        weights: &AtomToTokenWeights,
        chunk: &HbmScalar<usize>,
        out: &mut HbmTensor<bf16, Chip, m![Chunks, Window, Query, BridgeChannels]>,
    ) {
        crate::kernel::bridge::atom_to_token_chunk::<Window, Fast>(device, q, weights, chunk, out)
    }

    /// [`atom_to_token_chunk`] of the faithful score model: FP32 rows from the halves of the atom rows and the weight.
    #[device(chip = 1)]
    pub fn faithful_atom_to_token_chunk(
        device: &mut Device,
        rows: &HbmTensor<f32, Chip, m![Window, Query, Channels]>,
        weights: &Halves<AtomToTokenWeights>,
        chunk: &HbmScalar<usize>,
        out: &mut HbmTensor<f32, Chip, m![Chunks, Window, Query, BridgeChannels]>,
    ) {
        crate::kernel::bridge::atom_to_token_chunk::<Window, Faithful>(device, rows, weights, chunk, out)
    }

    /// The sampler's position update gathered from the chunk-major decoder output.
    #[device(chip = 1)]
    pub fn gather_update(
        device: &mut Device,
        chunks: &HbmTensor<bf16, Chip, m![Chunks, Window, Query, Update]>,
        index: &HbmTensor<i32, Chip, m![ChunkedAtoms]>,
        out: &mut HbmTensor<bf16, Chip, m![ChunkedAtoms, Update]>,
    ) {
        crate::kernel::bridge::gather_update::<Window, bf16>(device, chunks, index, out)
    }

    /// [`gather_update`] of the faithful score model's FP32 update.
    #[device(chip = 1)]
    pub fn faithful_gather_update(
        device: &mut Device,
        chunks: &HbmTensor<f32, Chip, m![Chunks, Window, Query, Update]>,
        index: &HbmTensor<i32, Chip, m![ChunkedAtoms]>,
        out: &mut HbmTensor<f32, Chip, m![ChunkedAtoms, Update]>,
    ) {
        crate::kernel::bridge::gather_update::<Window, f32>(device, chunks, index, out)
    }

    token_bucket!(
        n128,
        tokens = 128,
        cluster = [1 # 2],
        slice = [Tok # 256],
        load_cluster = [1 # 2],
        load_slice = [Tok # 256]
    );

    token_bucket!(
        n256,
        tokens = 256,
        cluster = [1 # 2],
        slice = [Tok],
        load_cluster = [1 # 2],
        load_slice = [Tok]
    );

    token_bucket!(
        /// 512 tokens, 256 on each cluster. Inputs of 257 to 384 tokens run here too (rows past the input are masked):
        /// a 192-token cluster split does not lower (DMA "cannot factorize common axis Tok").
        n512,
        tokens = 512,
        cluster = [Tok / 256],
        slice = [Tok % 256],
        load_cluster = [2],
        load_slice = [256],
        extra {
            /// The input embedder's `s_inputs` pooled from the assembled table of every chunk's atom rows.
            #[device(chip = 1)]
            pub fn input_embedder_tokens_global(
                device: &mut Device,
                rows: &HbmTensor<bf16, Chip, m![ChunkedAtoms, SingleChannels]>,
                pool_index: &HbmTensor<i32, Chip, m![Tok, TokenAtoms]>,
                pool_weights: &HbmTensor<f32, Chip, m![Tok, TokenAtoms]>,
                token_features: &HbmTensor<bf16, Chip, m![Two, Tok, TokenLanes]>,
                w_token_features: &HbmTensor<bf16, Chip, m![Two, SixBlocks, Block, TokenLanes]>,
                embedding: &HbmTensor<f32, Chip, m![EmbeddingRows, SingleChannels]>,
                embedding_index: &HbmTensor<i32, Chip, m![Tok, Embeddings]>,
                out: &mut HbmTensor<f32, Chip, m![Tok, SingleChannels]>,
            ) {
                crate::kernel::bridge::embed_tokens::<Tok, _, m![ChunkedAtoms]>(
                    device, rows, pool_index, pool_weights, token_features, w_token_features, embedding, embedding_index,
                    out,
                )
            }

            /// The chunked encoder's tokens pooled from every chunk's rows.
            #[device(chip = 1)]
            pub fn chunks_to_tokens(
                device: &mut Device,
                rows: &HbmTensor<bf16, Chip, m![Chunks, Window, Query, BridgeChannels]>,
                pool_index: &HbmTensor<i32, Chip, m![Tok, TokenAtoms]>,
                pool_weights: &HbmTensor<f32, Chip, m![Tok, TokenAtoms]>,
                out: &mut HbmTensor<f32, Chip, m![Tok, BridgeChannels]>,
            ) {
                crate::kernel::bridge::pool_tokens::<Tok, _, m![Chunks, Window, Query]>(
                    device, rows, pool_index, pool_weights, out,
                )
            }

            /// [`chunks_to_tokens`] of the faithful score model: FP32 tokens pooled from FP32 rows, unrounded.
            #[device(chip = 1)]
            pub fn faithful_chunks_to_tokens(
                device: &mut Device,
                rows: &HbmTensor<f32, Chip, m![Chunks, Window, Query, BridgeChannels]>,
                pool_index: &HbmTensor<i32, Chip, m![Tok, TokenAtoms]>,
                pool_weights: &HbmTensor<f32, Chip, m![Tok, TokenAtoms]>,
                out: &mut HbmTensor<f32, Chip, m![Tok, BridgeChannels]>,
            ) {
                crate::kernel::bridge::pool_tokens_unrounded::<Tok, _, m![Chunks, Window, Query], f32>(
                    device, rows, pool_index, pool_weights, out,
                )
            }
        }
    );
}

/// 16384 atoms, 64 in each slice of cluster 0: the chunked atom path's alignment on the sampler's coordinates.
pub mod g16384 {
    use super::*;
    pub type Chip = m![1];
    axes![Atom = 16384];

    impl AlignPlacement for Atom {
        type Slice = m![Atom / 64];
        type Rows = m![Atom % 64];
    }

    pub type Coordinates = crate::rigid_align::Coordinates<Atom>;

    rigid_align_entry!();
}
