//! Boltz-2's `AttentionPairBias` (`boltz/model/layers/attention.py`, v2) on the trunk's single track:
//! `s + o(sigmoid(g) · softmax(q · kᵀ / √24 + w_b · LN(z) + mask) · v)` with `q, k, v, g` projected from `LN(s)`, 16
//! heads of 24 channels padded to 32, BF16 weights and every product rounded to BF16 once.
use crate::nn::ops::attention::{Projections, Width24, section};
use crate::nn::ops::layer_norm::{
    deviation, divided_mean, divided_mean_widened_registered, divided_normalize,
    divided_normalize_widened, divided_rows_into, divided_rows_widened_into, divided_variance,
    divided_variance_widened, deviation_registered, feature_registers, mean,
    mean_widened_registered, root, root_registered, row_registers, squared_deviation,
    squared_deviation_widened, statistic_registers,
};
use crate::nn::ops::linear::{
    biased_projection, contract_rows, contract_rows_into, head_projection, stationary,
};
use crate::nn::ops::switch::{Context, InterTranspose, Route, replicate, switch_registers};
use crate::nn::ops::{
    AddZipped, AttentionContext, AttentionScores, MaskedSoftmax, SigmoidGate, Transpose, registers,
};
use crate::nn::{Chip, Module};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

axes![
    Channels = 384,
    Projected = 2048,
    PairChannels = 128,
    PairHeads = 16,
    Heads = 16,
    Width = 32,
    Sections = 4,
    Outputs = 384,
    Concatenated = 512,
    Groups = 16,
    GroupLanes = 16,
    ClusterPair = 2,
    QueryRing = 32,
    EverySlice = 256
];

type HeadCluster = m![Heads / 8];

type HeadSlice<Query> = m![Heads % 8, Query % 32];

type HeadRows<Query> = m![Query / 32];

pub type SliceProjections<Query> =
    Projections<HeadCluster, HeadSlice<Query>, Sections, HeadRows<Query>, Width>;

/// `x + attention(norm(x))` of the single track, its children in upstream's order (see the module documentation).
pub struct AttentionPairBias<Norm, Project, Bias, Attend, Output, Finish> {
    pub norm: Norm,
    pub projections: Project,
    pub pair_bias: Bias,
    pub attention: Attend,
    pub output: Output,
    pub finish: Finish,
}

impl<
    'x,
    Single,
    PairTrack,
    Mask,
    Norm,
    Project,
    Bias,
    Attend,
    Output,
    Finish,
    Normalized,
    Packed,
    PairBiasRows,
    Attended,
    Projection,
> Module<(&'x Single, &'x PairTrack, &'x Mask)>
    for AttentionPairBias<Norm, Project, Bias, Attend, Output, Finish>
where
    Norm: Module<&'x Single, Output = Normalized>,
    Project: for<'a> Module<&'a Normalized, Output = Packed>,
    Bias: Module<&'x PairTrack, Output = PairBiasRows>,
    Attend: for<'a> Module<(&'a Packed, &'a PairBiasRows, &'x Mask), Output = Attended>,
    Output: for<'a> Module<&'a Attended, Output = Projection>,
    Finish: Module<(&'x Single, Projection)>,
{
    type Output = Finish::Output;

    fn forward(
        &self,
        device: &mut Device,
        (single, pair, mask): (&'x Single, &'x PairTrack, &'x Mask),
    ) -> Self::Output {
        let normalized = self.norm.forward(device, single);
        let projections = self.projections.forward(device, &normalized);
        let bias = self.pair_bias.forward(device, pair);
        let context = self.attention.forward(device, (&projections, &bias, mask));
        let update = self.output.forward(device, &context);
        self.finish.forward(device, (single, update))
    }
}

/// The LayerNorm parameters staged in every slice by a switch broadcast of HBM pieces (128 and 256 tokens).
pub struct Replicated;

/// The LayerNorm parameters loaded whole into every slice by DMA (512 tokens).
pub struct Loaded;

/// `bf16(LN(s))` of the single track, `Σx / N` statistics in FP32, one token in each slice of `[Cluster, Slice]`.
pub struct SingleNorm<'w, Tokens, Cluster, Slice, Staging> {
    pub weight: &'w HbmTensor<f32, Chip, m![Channels]>,
    pub bias: &'w HbmTensor<f32, Chip, m![Channels]>,
    pub placement: PhantomData<(Tokens, Cluster, Slice, Staging)>,
}

type NormalizedRows<Cluster, Slice> = DmTensor<bf16, Chip, Cluster, Slice, m![Channels]>;

/// Rows read as 16-element packets, statistics straight into the registers, parameters replicated by the switch.
impl<'x, 'w, Tokens: AxisName, Cluster: M, Slice: M>
    Module<&'x HbmTensor<f32, Chip, m![Tokens, Channels]>>
    for SingleNorm<'w, Tokens, Cluster, Slice, Replicated>
{
    type Output = NormalizedRows<Cluster, Slice>;

    fn forward(
        &self,
        device: &mut Device,
        single: &'x HbmTensor<f32, Chip, m![Tokens, Channels]>,
    ) -> Self::Output {
        let rows: DmTensor<f32, Chip, Cluster, Slice, m![Channels]> =
            single.to_dm(&mut device.tdma);
        let mean = divided_mean_widened_registered::<Channels, _, _>(device, &rows);
        let variance = divided_variance_widened::<Channels, _, _>(device, &rows, &mean);
        let deviation = root_registered(device, &variance);
        let weight = replicate_channels::<Cluster, Slice>(device, self.weight);
        let bias = replicate_channels::<Cluster, Slice>(device, self.bias);
        let weight = feature_registers(device, &weight);
        let bias = feature_registers(device, &bias);
        divided_normalize_widened(device, &rows, &mean, &deviation, &weight, &bias)
    }
}

/// Rows read as 8 FP32 lanes, statistics through DM, parameters loaded whole.
impl<'x, 'w, Tokens: AxisName, Cluster: M, Slice: M>
    Module<&'x HbmTensor<f32, Chip, m![Tokens, Channels]>>
    for SingleNorm<'w, Tokens, Cluster, Slice, Loaded>
{
    type Output = NormalizedRows<Cluster, Slice>;

    fn forward(
        &self,
        device: &mut Device,
        single: &'x HbmTensor<f32, Chip, m![Tokens, Channels]>,
    ) -> Self::Output {
        let rows: DmTensor<f32, Chip, Cluster, Slice, m![Channels]> =
            single.to_dm(&mut device.tdma);
        let mean = divided_mean::<Channels, _, _>(device, &rows);
        let mean = statistic_registers(device, &mean);
        let variance = divided_variance::<Channels, _, _>(device, &rows, &mean);
        let deviation = root(device, &variance);
        let deviation = statistic_registers(device, &deviation);
        let weight: DmTensor<f32, Chip, Cluster, Slice, m![Channels]> =
            self.weight.to_dm(&mut device.tdma);
        let bias: DmTensor<f32, Chip, Cluster, Slice, m![Channels]> =
            self.bias.to_dm(&mut device.tdma);
        let weight = feature_registers(device, &weight);
        let bias = feature_registers(device, &bias);
        divided_normalize(device, &rows, &mean, &deviation, &weight, &bias)
    }
}

/// A `[Channels]` parameter in every slice: twelve 32-channel pieces per 16-slice group, gathered by the switch.
fn replicate_channels<Cluster: M, Slice: M>(
    device: &mut Device,
    vector: &HbmTensor<f32, Chip, m![Channels]>,
) -> DmTensor<f32, Chip, Cluster, Slice, m![Channels]> {
    replicate::<
        CustomBroadcast<16>,
        m![Groups],
        m![GroupLanes],
        m![Groups, Channels / 32 # 16],
        m![Channels % 32],
        m![Channels / 32],
        Channels,
        Cluster,
        Slice,
    >(device, vector)
}

type ProjectionCluster = m![Projected / 1024];

type ProjectionSlice<Tokens> = m![Projected / 64 % 16, Tokens % 16];

/// The packed `q, k, v, g` projections: `wqkvg` `[2048, 384]` (each head's 24 channels padded to 32) and the query
/// bias.
pub struct SingleProjections<'w, Tokens, Query, Gather> {
    weight: ProjectionWeight,
    bias: &'w HbmTensor<f32, Chip, m![Projected]>,
    axes: PhantomData<(Tokens, Query, Gather)>,
}

type ProjectionWeight = DmTensor<
    bf16,
    Chip,
    ProjectionCluster,
    m![Projected / 64 % 16, Channels / 32 # 16],
    m![Projected % 64, Channels % 32],
>;

impl<'w, Tokens, Query, Gather> SingleProjections<'w, Tokens, Query, Gather> {
    pub fn stage(
        device: &mut Device,
        weight: &HbmTensor<bf16, Chip, m![Projected, Channels]>,
        bias: &'w HbmTensor<f32, Chip, m![Projected]>,
    ) -> Self {
        Self {
            weight: weight.to_dm(&mut device.tdma),
            bias,
            axes: PhantomData,
        }
    }
}

/// The normalized tokens of each 16-slice ring gathered by a switch along `Way` (128 and 256 tokens).
pub struct Gathered<Way>(PhantomData<Way>);

/// The normalized tokens moved by DMA into the ring order first, then gathered along `Way` (512 tokens).
pub struct Reordered<Way>(PhantomData<Way>);

type GatherSlice<Tokens> = m![Tokens % 16, Projected / 64 % 16];

/// Gathers the normalized tokens onto the projection slices, then `bf16(LN(s) · Wᵀ + b)`.
fn project<Tokens: AxisName, Query: AxisName>(
    device: &mut Device,
    gathered: DmTensor<
        bf16,
        Chip,
        ProjectionCluster,
        GatherSlice<Tokens>,
        m![Tokens / 16, Channels],
    >,
    weight: &ProjectionWeight,
    bias: &HbmTensor<f32, Chip, m![Projected]>,
) -> SliceProjections<Query> {
    let rows: DmTensor<
        bf16,
        Chip,
        ProjectionCluster,
        ProjectionSlice<Tokens>,
        m![Tokens / 16, Channels],
    > = gathered.to_dm(&mut device.tdma);
    let weight: TrfTensor<
        bf16,
        Chip,
        ProjectionCluster,
        ProjectionSlice<Tokens>,
        m![Projected % 8],
        m![Projected / 8 % 8, Channels],
    > = switch_registers::<
        CustomBroadcast<16>,
        m![Projected % 8, Projected / 8 % 8],
        m![Channels % 32],
        ProjectionSlice<Tokens>,
        m![Projected % 8, Projected / 8 % 8, Channels / 32],
        m![Projected % 8, Projected / 8 % 8, Channels / 16],
        m![Channels % 16],
        _,
        _,
        _,
        _,
        _,
    >(device, weight.view());
    let bias: DmTensor<f32, Chip, ProjectionCluster, ProjectionSlice<Tokens>, m![Projected % 64]> =
        bias.to_dm(&mut device.tdma);
    let bias: VrfTensor<f32, Chip, ProjectionCluster, ProjectionSlice<Tokens>, m![Projected % 64]> =
        registers::<m![Projected / 8 % 8], m![Projected % 8], _, _, _, _>(device, bias.view());
    let projected = biased_projection::<
        _,
        _,
        m![Tokens / 16],
        Channels,
        m![Projected % 64],
        m![Projected / 8 % 8],
        m![Projected % 8],
    >(device, &rows, &weight, &bias);
    // SAFETY: the host packs the outputs as [head, section, width].
    let projected: DmTensor<
        bf16,
        Chip,
        HeadCluster,
        m![Heads % 8, Sections / 2, Query % 16],
        m![Query / 16, Sections % 2, Width],
    > = unsafe { projected.reshape() };
    Sub::switch::<
        InterTranspose<2, 16, 2>,
        m![Query / 32, Query / 16 % 2, Sections % 2],
        m![Width],
        HeadSlice<Query>,
        m![Query / 32, Sections % 2, Sections / 2],
        m![Query / 32, Sections % 2, Sections / 2, Width / 16],
        m![Width % 16],
        m![Width % 16],
        m![Sections, Query / 32, Width],
        _,
        _,
        _,
        _,
    >(device, projected.view())
}

impl<'x, 'w, Tokens: AxisName, Query: AxisName, Way: Route>
    Module<&'x NormalizedRows<ProjectionCluster, m![Tokens % 16, Tokens / 16 # 16]>>
    for SingleProjections<'w, Tokens, Query, Gathered<Way>>
{
    type Output = SliceProjections<Query>;

    fn forward(
        &self,
        device: &mut Device,
        normalized: &'x NormalizedRows<ProjectionCluster, m![Tokens % 16, Tokens / 16 # 16]>,
    ) -> Self::Output {
        let gathered = Sub::switch::<
            Way,
            m![Channels / 16],
            m![Channels % 16],
            GatherSlice<Tokens>,
            m![Channels / 16, Tokens / 16],
            m![Channels / 16, Tokens / 16],
            m![Channels % 16],
            m![Channels % 16],
            m![Tokens / 16, Channels],
            _,
            _,
            _,
            _,
        >(device, normalized.view());
        project::<Tokens, Query>(device, gathered, &self.weight, self.bias)
    }
}

impl<'x, 'w, Tokens: AxisName, Query: AxisName, Cluster: M, Slice: M, Way: Route>
    Module<&'x NormalizedRows<Cluster, Slice>>
    for SingleProjections<'w, Tokens, Query, Reordered<Way>>
{
    type Output = SliceProjections<Query>;

    fn forward(
        &self,
        device: &mut Device,
        normalized: &'x NormalizedRows<Cluster, Slice>,
    ) -> Self::Output {
        let ordered: DmTensor<
            bf16,
            Chip,
            ProjectionCluster,
            m![Tokens % 16, Tokens / 16 % 16],
            m![Tokens / 256, Channels],
        > = normalized.to_dm(&mut device.tdma);
        let gathered = Sub::switch::<
            Way,
            m![Tokens / 256, Channels / 16],
            m![Channels % 16],
            GatherSlice<Tokens>,
            m![Tokens / 256, Channels / 16, Tokens / 16 % 16],
            m![Tokens / 256, Channels / 16, Tokens / 16 % 16],
            m![Channels % 16],
            m![Channels % 16],
            m![Tokens / 16, Channels],
            _,
            _,
            _,
            _,
        >(device, ordered.view());
        project::<Tokens, Query>(device, gathered, &self.weight, self.bias)
    }
}

/// The pair bias of every head: `bf16(w_b · bf16(LN(z)))` `[16, Pairs]`, FP32 LayerNorm statistics, moved so each
/// (head, query group) slice holds its rows `[Query / 32, Key]`.
pub struct PairBias<'w, Pairs, Query, Key, Cluster, Slice, Packed, PackedRows, Staging> {
    pub norm_weight: &'w HbmTensor<f32, Chip, m![PairChannels]>,
    pub norm_bias: &'w HbmTensor<f32, Chip, m![PairChannels]>,
    pub weight: &'w HbmTensor<bf16, Chip, m![PairHeads, PairChannels]>,
    pub placement: PhantomData<(
        Pairs,
        Query,
        Key,
        Cluster,
        Slice,
        Packed,
        PackedRows,
        Staging,
    )>,
}

type SliceBias<Query, Key> =
    DmTensor<bf16, Chip, HeadCluster, HeadSlice<Query>, m![Query / 32, Key]>;

/// The projection weight `w_b` in every slice: one copy per cluster broadcast to all 256 slices by the switch.
fn bias_weight<Cluster: M, Slice: M>(
    device: &mut Device,
    weight: &HbmTensor<bf16, Chip, m![PairHeads, PairChannels]>,
) -> DmTensor<bf16, Chip, Cluster, Slice, m![PairHeads, PairChannels]> {
    let pieces: DmTensor<
        bf16,
        Chip,
        m![ClusterPair],
        m![PairHeads, PairChannels / 8],
        m![PairChannels % 8],
    > = weight.to_dm(&mut device.tdma);
    let everywhere: DmTensor<
        bf16,
        Chip,
        m![ClusterPair],
        m![EverySlice],
        m![PairHeads, PairChannels],
    > = Sub::switch::<
        Broadcast1<256, 1>,
        m![1],
        m![PairChannels % 8],
        m![EverySlice],
        m![PairHeads, PairChannels / 8],
        m![PairHeads, PairChannels / 8],
        m![PairChannels % 8 # 16],
        m![PairChannels % 8],
        m![PairHeads, PairChannels],
        _,
        _,
        _,
        _,
    >(device, pieces.view());
    // SAFETY: every slice holds the whole weight under both names.
    unsafe { everywhere.reshape() }
}

/// A `[PairChannels]` parameter in every slice: 16 pieces of 8 channels per 16-slice group, gathered by the switch.
fn replicate_pair_channels<Cluster: M, Slice: M>(
    device: &mut Device,
    vector: &HbmTensor<f32, Chip, m![PairChannels]>,
) -> DmTensor<f32, Chip, Cluster, Slice, m![PairChannels]> {
    replicate::<
        Broadcast1<16, 1>,
        m![Groups],
        m![GroupLanes],
        m![Groups, PairChannels / 8],
        m![PairChannels % 8],
        m![PairChannels / 8],
        PairChannels,
        Cluster,
        Slice,
    >(device, vector)
}

/// 128 pairs a slice in two LayerNorm halves of 64; rows read as 16-element packets, statistics straight into the
/// registers, parameters replicated by the switch (128 and 256 tokens).
impl<'x, 'w, Pairs, Query, Key, Cluster, Slice, Packed, PackedRows>
    Module<&'x HbmTensor<f32, Chip, m![Pairs, PairChannels]>>
    for PairBias<'w, Pairs, Query, Key, Cluster, Slice, Packed, PackedRows, Replicated>
where
    Pairs: AxisName,
    Query: AxisName,
    Key: AxisName,
    Cluster: M,
    Slice: M,
    Packed: M,
    PackedRows: M,
{
    type Output = SliceBias<Query, Key>;

    fn forward(
        &self,
        device: &mut Device,
        pair: &'x HbmTensor<f32, Chip, m![Pairs, PairChannels]>,
    ) -> Self::Output {
        let weight = replicate_pair_channels::<Cluster, Slice>(device, self.norm_weight);
        let bias = replicate_pair_channels::<Cluster, Slice>(device, self.norm_bias);
        let weight = feature_registers(device, &weight);
        let bias = feature_registers(device, &bias);
        let mut normalized: DmTensor<bf16, Chip, Cluster, Slice, m![Pairs % 128, PairChannels]> =
            DmTensor::new();
        #[unroll]
        for half in 0..2 {
            let rows: DmTensor<f32, Chip, Cluster, Slice, m![Pairs % 64, PairChannels]> = pair
                .view()
                .tile::<m![Pairs / 64 % 2], 1, m![Pairs / 128, 1 # 2, Pairs % 64, PairChannels]>(
                    half,
                )
                .to_dm(&mut device.tdma);
            let mean = mean_widened_registered::<PairChannels, _, _, m![Pairs % 64]>(device, &rows);
            let squares = squared_deviation_widened::<PairChannels, _, _, m![Pairs % 64]>(
                device, &rows, &mean,
            );
            let deviation =
                deviation_registered::<PairChannels, _, _, m![Pairs % 64]>(device, &squares);
            divided_rows_widened_into(
                device,
                &rows,
                &mean,
                &deviation,
                &weight,
                &bias,
                normalized
                    .view_mut()
                    .tile::<m![Pairs % 128 / 64], 1, m![1 #{!} 2, Pairs % 64, PairChannels]>(half),
            );
        }
        let normalized =
            stationary::<_, _, m![Pairs % 128], PairChannels, _>(device, normalized.view());
        let weight = bias_weight::<Cluster, Slice>(device, self.weight);
        let bias: DmTensor<bf16, Chip, Cluster, Slice, m![PairHeads, Pairs % 128]> =
            contract_rows::<_, _, m![PairHeads], m![Pairs % 128], PairChannels, _>(
                device,
                weight.view(),
                &normalized,
            );
        let bias: DmTensor<bf16, Chip, m![PairHeads / 8], Packed, PackedRows> =
            bias.to_dm(&mut device.tdma);
        // SAFETY: `Packed` × `PackedRows` lays each head's bias rows out as the attention slices read them.
        unsafe { bias.reshape() }
    }
}

/// 512 pairs a slice in four blocks of two LayerNorm halves; rows read as 8 FP32 lanes, statistics through DM,
/// parameters loaded whole, each block's bias projected two heads at a time (512 tokens).
impl<'x, 'w, Pairs, Query, Key, Cluster, Slice, Packed, PackedRows>
    Module<&'x HbmTensor<f32, Chip, m![Pairs, PairChannels]>>
    for PairBias<'w, Pairs, Query, Key, Cluster, Slice, Packed, PackedRows, Loaded>
where
    Pairs: AxisName,
    Query: AxisName,
    Key: AxisName,
    Cluster: M,
    Slice: M,
    Packed: M,
    PackedRows: M,
{
    type Output = SliceBias<Query, Key>;

    fn forward(
        &self,
        device: &mut Device,
        pair: &'x HbmTensor<f32, Chip, m![Pairs, PairChannels]>,
    ) -> Self::Output {
        let weight: DmTensor<f32, Chip, Cluster, Slice, m![PairChannels]> =
            self.norm_weight.to_dm(&mut device.tdma);
        let bias: DmTensor<f32, Chip, Cluster, Slice, m![PairChannels]> =
            self.norm_bias.to_dm(&mut device.tdma);
        let weight = feature_registers(device, &weight);
        let bias = feature_registers(device, &bias);
        let projection = bias_weight::<Cluster, Slice>(device, self.weight);
        let mut projected: DmTensor<bf16, Chip, Cluster, Slice, m![PairHeads, Pairs % 512]> =
            DmTensor::new();
        #[unroll]
        for block in 0..4 {
            let mut normalized: DmTensor<
                bf16,
                Chip,
                Cluster,
                Slice,
                m![Pairs % 128, PairChannels],
            > = DmTensor::new();
            #[unroll]
            for half in 0..2 {
                let rows: DmTensor<f32, Chip, Cluster, Slice, m![Pairs % 64, PairChannels]> = pair
                    .view()
                    .tile::<m![Pairs / 128 % 4], 1, m![Pairs / 512, 1 # 4, Pairs % 128, PairChannels]>(block)
                    .tile::<m![Pairs / 64 % 2], 1, m![Pairs / 512, 1 # 4, 1 # 2, Pairs % 64, PairChannels]>(half)
                    .to_dm(&mut device.tdma);
                let mean = mean::<PairChannels, _, _, m![Pairs % 64]>(device, &rows);
                let mean = row_registers(device, &mean);
                let squares =
                    squared_deviation::<PairChannels, _, _, m![Pairs % 64]>(device, &rows, &mean);
                let deviation = deviation::<PairChannels, _, _, m![Pairs % 64]>(device, &squares);
                let deviation = row_registers(device, &deviation);
                divided_rows_into(
                    device,
                    &rows,
                    &mean,
                    &deviation,
                    &weight,
                    &bias,
                    normalized
                        .view_mut()
                        .tile::<m![Pairs % 128 / 64], 1, m![1 #{!} 2, Pairs % 64, PairChannels]>(
                            half,
                        ),
                );
            }
            let normalized =
                stationary::<_, _, m![Pairs % 128], PairChannels, _>(device, normalized.view());
            #[unroll]
            for heads in 0..8 {
                contract_rows_into::<_, _, m![PairHeads % 2], m![Pairs % 128], PairChannels, _, _>(
                    device,
                    projection.view().tile::<m![PairHeads / 2], 1, m![1 # 8, PairHeads % 2, PairChannels]>(heads),
                    &normalized,
                    projected
                        .view_mut()
                        .tile::<m![PairHeads / 2], 1, m![1 #{!} 8, PairHeads % 2, Pairs % 512]>(heads)
                        .tile::<m![Pairs / 128 % 4], 1, m![1 #{!} 8, PairHeads % 2, 1 #{!} 4, Pairs % 128]>(block),
                );
            }
        }
        let bias: DmTensor<bf16, Chip, m![PairHeads / 8], Packed, PackedRows> =
            projected.to_dm(&mut device.tdma);
        // SAFETY: `Packed` × `PackedRows` lays each head's bias rows out as the attention slices read them.
        unsafe { bias.reshape() }
    }
}

/// The attention of each head over its keys, gated: scores, masked softmax with the pair bias, context and the gate
/// `bf16(bf16(sigmoid(g)) · context)`.
pub struct HeadAttention<Query, Key, Gather, Scores, Masking, Softmax, Product> {
    pub forms: PhantomData<(Query, Key, Gather, Scores, Masking, Softmax, Product)>,
}

/// The key mask gathered by the switch: `Groups` × `Lanes` slices, one piece of 8 keys a slice, along `Way`.
pub struct GroupedMask<Groups, Lanes, Way>(PhantomData<(Groups, Lanes, Way)>);

/// The key mask loaded whole into every slice under anonymous broadcasts, then named.
pub struct BroadcastMask;

/// How the key mask reaches every attention slice.
pub trait MaskStaging<Query: AxisName, Key: AxisName> {
    fn stage(
        device: &mut Device,
        mask: &HbmTensor<f32, Chip, m![Key]>,
    ) -> DmTensor<f32, Chip, HeadCluster, HeadSlice<Query>, m![Key]>;
}

impl<Query: AxisName, Key: AxisName, Groups: AxisName, Lanes: AxisName, Way: Route>
    MaskStaging<Query, Key> for GroupedMask<Groups, Lanes, Way>
{
    fn stage(
        device: &mut Device,
        mask: &HbmTensor<f32, Chip, m![Key]>,
    ) -> DmTensor<f32, Chip, HeadCluster, HeadSlice<Query>, m![Key]> {
        replicate::<
            Way,
            m![Groups],
            m![Lanes],
            m![Groups, Key / 8],
            m![Key % 8],
            m![Key / 8],
            Key,
            HeadCluster,
            HeadSlice<Query>,
        >(device, mask)
    }
}

impl<Query: AxisName, Key: AxisName> MaskStaging<Query, Key> for BroadcastMask {
    fn stage(
        device: &mut Device,
        mask: &HbmTensor<f32, Chip, m![Key]>,
    ) -> DmTensor<f32, Chip, HeadCluster, HeadSlice<Query>, m![Key]> {
        // 0.10.0 refuses a vector broadcast DMA straight into a placement of sub-axes the source lacks.
        let everywhere: DmTensor<f32, Chip, m![ClusterPair], m![EverySlice], m![Key]> =
            mask.to_dm(&mut device.tdma);
        // SAFETY: every slice holds the whole mask under both names.
        unsafe { everywhere.reshape() }
    }
}

/// One section of a head's projections, the keys (1) or the values (2), in each of its 32 query slices.
fn head_section<Query: AxisName, Key: AxisName, Gather: Context>(
    device: &mut Device,
    projections: &SliceProjections<Query>,
    index: usize,
) -> DmTensor<bf16, Chip, HeadCluster, HeadSlice<Query>, m![Key, Width]> {
    // SAFETY: the queries of a head are its keys: the same tokens in the same slices.
    let keys: DmTensorView<
        '_,
        bf16,
        Chip,
        HeadCluster,
        m![Heads % 8, Key % 32],
        m![Sections, Key / 32, Width],
    > = unsafe { projections.view().reshape() };
    let gathered: DmTensor<
        bf16,
        Chip,
        HeadCluster,
        m![Heads % 8, QueryRing],
        m![Key / 32, Key % 32, Width],
    > = Gather::switch::<
        Broadcast1<32, 1>,
        m![Key / 32],
        m![Width],
        m![Heads % 8, QueryRing],
        m![Key / 32, Key % 32],
        m![Key / 32, Key % 32, Width / 16],
        m![Width % 16],
        m![Width % 16],
        m![Key / 32, Key % 32, Width],
        _,
        _,
        _,
        _,
    >(
        device,
        keys.tile::<m![Sections], 1, m![1 # 4, Key / 32, Width]>(index),
    );
    // SAFETY: the ring's 32 slices are the head's query slices, each now holding every key.
    unsafe { gathered.reshape() }
}

impl<'x, 'm, Query, Key, Gather, Scores, Masking, Softmax, Product>
    Module<(
        &'x SliceProjections<Query>,
        &'x SliceBias<Query, Key>,
        &'m HbmTensor<f32, Chip, m![Key]>,
    )> for HeadAttention<Query, Key, Gather, Scores, Masking, Softmax, Product>
where
    Query: AxisName,
    Key: AxisName,
    Gather: Context,
    Masking: MaskStaging<Query, Key>,
    AttentionScores<HeadRows<Query>, Scores>: for<'a> Module<
            (
                &'a SliceProjections<Query>,
                &'a DmTensor<bf16, Chip, HeadCluster, HeadSlice<Query>, m![Key, Width]>,
            ),
            Output = DmTensor<bf16, Chip, HeadCluster, HeadSlice<Query>, m![Query / 32, Key]>,
        >,
    MaskedSoftmax<HeadRows<Query>, Width24, Softmax>: for<'a> Module<
            (
                &'a DmTensor<bf16, Chip, HeadCluster, HeadSlice<Query>, m![Query / 32, Key]>,
                &'a SliceBias<Query, Key>,
                &'a DmTensor<f32, Chip, HeadCluster, HeadSlice<Query>, m![Key]>,
            ),
            Output = DmTensor<bf16, Chip, HeadCluster, HeadSlice<Query>, m![Query / 32, Key]>,
        >,
    SigmoidGate<HeadRows<Query>, Width, Product>: for<'a> Module<
            (
                DmTensorView<
                    'a,
                    bf16,
                    Chip,
                    HeadCluster,
                    HeadSlice<Query>,
                    m![1 # ({ m![Sections] }), Query / 32, Width],
                >,
                &'a DmTensor<bf16, Chip, HeadCluster, HeadSlice<Query>, m![Query / 32, Width]>,
            ),
            Output = DmTensor<bf16, Chip, HeadCluster, HeadSlice<Query>, m![Query / 32, Width]>,
        >,
{
    type Output = DmTensor<bf16, Chip, HeadCluster, HeadSlice<Query>, m![Query / 32, Width]>;

    fn forward(
        &self,
        device: &mut Device,
        (projections, bias, mask): (
            &'x SliceProjections<Query>,
            &'x SliceBias<Query, Key>,
            &'m HbmTensor<f32, Chip, m![Key]>,
        ),
    ) -> Self::Output {
        let keys = head_section::<Query, Key, Gather>(device, projections, 1);
        let values = head_section::<Query, Key, Gather>(device, projections, 2);
        let scores = AttentionScores::<HeadRows<Query>, Scores>::new();
        let scores = scores.forward(device, (projections, &keys));
        let mask = Masking::stage(device, mask);
        let softmax = MaskedSoftmax::<HeadRows<Query>, Width24, Softmax>::new();
        let probabilities = softmax.forward(device, (&scores, bias, &mask));
        let transpose = Transpose::<Key, Width>::new();
        let values = transpose.forward(device, &values);
        let context = AttentionContext::<HeadRows<Query>>::new();
        let context = context.forward(device, (&probabilities, &values));
        let gate = SigmoidGate::<HeadRows<Query>, Width, Product>::new();
        gate.forward(device, (section(projections, 3), &context))
    }
}

/// The output projection over all heads: `bf16(o · W_oᵀ)` with `W_o` `[384, 512]` (each head's 24 inputs padded to 32).
pub struct HeadOutput<'w, Query, Cluster, Slice> {
    pub weight: &'w HbmTensor<bf16, Chip, m![Outputs, Concatenated]>,
    pub placement: PhantomData<(Query, Cluster, Slice)>,
}

type OutputCluster = m![Outputs / 192];

type OutputSlice<Query> = m![Outputs / 24 % 8, Query % 32];

impl<'x, 'w, Query: AxisName, Cluster: M, Slice: M>
    Module<&'x DmTensor<bf16, Chip, HeadCluster, HeadSlice<Query>, m![Query / 32, Width]>>
    for HeadOutput<'w, Query, Cluster, Slice>
{
    type Output = DmTensor<bf16, Chip, Cluster, Slice, m![Outputs]>;

    fn forward(
        &self,
        device: &mut Device,
        context: &'x DmTensor<bf16, Chip, HeadCluster, HeadSlice<Query>, m![Query / 32, Width]>,
    ) -> Self::Output {
        let context: DmTensor<
            bf16,
            Chip,
            OutputCluster,
            OutputSlice<Query>,
            m![Heads, Query / 32, Width],
        > = context.to_dm(&mut device.tdma);
        // SAFETY: `[Outputs, Concatenated]` is `[Outputs, Heads, Width]` row-major.
        let weight: HbmTensorView<'_, bf16, Chip, m![Outputs, Heads, Width]> =
            unsafe { self.weight.view().reshape() };
        let weight: DmTensor<
            bf16,
            Chip,
            OutputCluster,
            m![Outputs / 24 % 8, Heads # 32],
            m![Outputs % 24, Width],
        > = weight.to_dm(&mut device.tdma);
        let weight: TrfTensor<
            bf16,
            Chip,
            OutputCluster,
            OutputSlice<Query>,
            m![Outputs % 8],
            m![Outputs / 8 % 3, Heads, Width],
        > = switch_registers::<
            CustomBroadcast<32>,
            m![Outputs % 8, Outputs / 8 % 3],
            m![Width],
            OutputSlice<Query>,
            m![Outputs % 8, Outputs / 8 % 3, Heads],
            m![Outputs % 8, Outputs / 8 % 3, Heads, Width / 16],
            m![Width % 16],
            _,
            _,
            _,
            _,
            _,
        >(device, weight.view());
        let projected = head_projection::<
            _,
            _,
            m![Query / 32],
            Heads,
            Width,
            m![Outputs % 24],
            m![Outputs / 8 % 3],
            m![Outputs % 8],
        >(device, &context, &weight);
        projected.to_dm(&mut device.tdma)
    }
}

/// `s + f32(update)` of the single track, one FP32 rounding, stored as a fresh FP32 tensor.
pub struct Residual<Tokens, Query, Cluster, Slice>(
    pub PhantomData<(Tokens, Query, Cluster, Slice)>,
);

impl<'x, Tokens: AxisName, Query: AxisName, Cluster: M, Slice: M>
    Module<(
        &'x HbmTensor<f32, Chip, m![Tokens, Channels]>,
        DmTensor<bf16, Chip, Cluster, Slice, m![Outputs]>,
    )> for Residual<Tokens, Query, Cluster, Slice>
{
    type Output = HbmTensor<f32, Chip, m![Query, Outputs]>;

    fn forward(
        &self,
        device: &mut Device,
        (single, update): (
            &'x HbmTensor<f32, Chip, m![Tokens, Channels]>,
            DmTensor<bf16, Chip, Cluster, Slice, m![Outputs]>,
        ),
    ) -> Self::Output {
        // SAFETY: the tokens are the queries, and the 384 channels the 384 outputs.
        let single: HbmTensorView<'_, f32, Chip, m![Query, Outputs]> =
            unsafe { single.view().reshape() };
        let single: DmTensor<f32, Chip, Cluster, Slice, m![Outputs]> =
            single.to_dm(&mut device.tdma);
        let add = AddZipped;
        let sum = add.forward(device, (&single, &update));
        sum.to_hbm(&mut device.tdma)
    }
}

/// The BF16 update alone; the caller adds it.
pub struct Update<Query>(pub PhantomData<Query>);

impl<'x, Single, Query: AxisName, Cluster: M, Slice: M>
    Module<(
        &'x Single,
        DmTensor<bf16, Chip, Cluster, Slice, m![Outputs]>,
    )> for Update<Query>
{
    type Output = HbmTensor<bf16, Chip, m![Query, Outputs]>;

    fn forward(
        &self,
        device: &mut Device,
        (_, update): (
            &'x Single,
            DmTensor<bf16, Chip, Cluster, Slice, m![Outputs]>,
        ),
    ) -> Self::Output {
        update.to_hbm(&mut device.tdma)
    }
}

pub use crate::nn::ops::attention::{Interleaved as BiasInterleaved, KeyBlocks, QueryTiles, Whole};
pub use crate::nn::ops::gate::{Interleaved as ProductInterleaved, Registered as ProductRegistered};
pub use crate::nn::ops::switch::{Broadcast1, CustomBroadcast, Main, Sub};

/// 256-token tiled online-softmax `AttentionPairBias` primitives (`N = 256 * k`, `N > 512`).
pub mod tiled256 {
    use super::*;
    use crate::nn::ops::attention::HeadWidth;

    axes![
        Tokens = 256,
        Query = 256,
        Key = 256,
        Pairs = 65536,
        MaskGroups = 8,
        MaskLanes = 32,
        G2 = 2,
        StatisticLanes = 8
    ];

    pub type ProjTile =
        HbmTensor<bf16, Chip, m![Heads / 8, Heads % 8, Query % 32, Sections, Query / 32, Width]>;

    pub type AccTile = HbmTensor<f32, Chip, m![Heads / 8, Heads % 8, Query % 32, Query / 32, Width]>;

    pub type StatTile =
        HbmTensor<f32, Chip, m![Heads / 8, Heads % 8, Query % 32, Query / 32, StatisticLanes]>;

    /// Normalizes and projects one `[256, 384]` single tile into its packed `q, k, v, g` tile.
    #[allow(clippy::too_many_arguments)]
    pub fn project_single_tile(
        device: &mut Device,
        single: &HbmTensor<f32, Chip, m![Tokens, Channels]>,
        norm_weight: &HbmTensor<f32, Chip, m![Channels]>,
        norm_bias: &HbmTensor<f32, Chip, m![Channels]>,
        projection: &HbmTensor<bf16, Chip, m![Projected, Channels]>,
        query_bias: &HbmTensor<f32, Chip, m![Projected]>,
        proj_out: &mut ProjTile,
    ) {
        let projections = SingleProjections::<Tokens, Query, Gathered<Broadcast1<16, 1>>>::stage(
            device, projection, query_bias,
        );
        let norm = SingleNorm::<
            Tokens,
            m![Projected / 1024],
            m![Tokens % 16, Tokens / 16 # 16],
            Replicated,
        > {
            weight: norm_weight,
            bias: norm_bias,
            placement: PhantomData,
        };
        let normalized = norm.forward(device, single);
        let projected = projections.forward(device, &normalized);
        projected
            .view()
            .to_hbm_view(&mut device.tdma, proj_out.view_mut());
    }

    /// One FlashAttention-2 FP32 online-softmax step over a 256-key tile and its `[256, 256, 128]` pair tile.
    #[allow(clippy::too_many_arguments)]
    pub fn attend_online_step(
        device: &mut Device,
        q_proj_hbm: &ProjTile,
        kv_proj_hbm: &ProjTile,
        pair: &HbmTensor<f32, Chip, m![Pairs, PairChannels]>,
        mask: &HbmTensor<f32, Chip, m![Key]>,
        pair_norm_weight: &HbmTensor<f32, Chip, m![PairChannels]>,
        pair_norm_bias: &HbmTensor<f32, Chip, m![PairChannels]>,
        pair_projection: &HbmTensor<bf16, Chip, m![PairHeads, PairChannels]>,
        prev_acc: &AccTile,
        prev_max: &StatTile,
        prev_sum: &StatTile,
        next_acc: &mut AccTile,
        next_max: &mut StatTile,
        next_sum: &mut StatTile,
    ) {
        let q_proj: SliceProjections<Query> = q_proj_hbm.to_dm(&mut device.tdma);
        let kv_proj: SliceProjections<Query> = kv_proj_hbm.to_dm(&mut device.tdma);
        let keys = head_section::<Query, Key, Main>(device, &kv_proj, 1);
        let values = head_section::<Query, Key, Main>(device, &kv_proj, 2);

        let scores = AttentionScores::<HeadRows<Query>, Whole>::new()
            .forward(device, (&q_proj, &keys));
        let bias = PairBias::<
            Pairs,
            Query,
            Key,
            m![Pairs / 32768],
            m![Pairs / 128 % 256],
            m![PairHeads % 8, Pairs / 256 % 32],
            m![Pairs / 8192, Pairs % 256],
            Replicated,
        > {
            norm_weight: pair_norm_weight,
            norm_bias: pair_norm_bias,
            weight: pair_projection,
            placement: PhantomData,
        }
        .forward(device, pair);

        let mask_dm =
            GroupedMask::<MaskGroups, MaskLanes, Broadcast1<32, 1>>::stage(device, mask);
        let mask_bias: VrfTensor<f32, Chip, HeadCluster, HeadSlice<Query>, m![Key]> = device
            .sub
            .begin(mask_dm.view())
            .fetch::<m![Key / 8], m![Key % 8]>()
            .collect::<m![Key / 8], m![Key % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Key / 4], m![Key % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, 1.0f32)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 1e6f32)
            .vector_widen_concat::<m![Key / 8], m![Key % 8]>()
            .vector_final()
            .to_vrf();

        let scaled_masked: DmTensor<
            bf16,
            Chip,
            HeadCluster,
            HeadSlice<Query>,
            m![Query / 32, Key],
        > = device
            .main
            .begin(scores.view())
            .fetch::<m![Query / 32, Key / 16], m![Key % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Query / 32, Key / 8], m![Key % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Query / 32, Key / 4], m![Key % 4]>()
            .vector_fp_div(Width24::ROOT)
            .vector_widen_concat::<m![Query / 32, Key / 8], m![Key % 8]>()
            .vector_clip(ClipBinaryOpF32::Add, &mask_bias)
            .vector_final()
            .cast::<bf16, m![Key % 8 # 16]>()
            .commit_trim::<m![Key % 8]>()
            .commit();

        let logits: DmTensor<f32, Chip, HeadCluster, HeadSlice<Query>, m![Query / 32, Key]> =
            device
                .main
                .begin_interleaved::<G2, _, _, _, _, _>(scaled_masked.view(), bias.view())
                .fetch::<m![Query / 32, Key / 16, G2], m![Key % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![Query / 32, Key / 16, G2, Key % 16 / 8], m![Key % 8]>()
                .vector_init()
                .vector_intra_slice_unzip::<G2, m![Query / 32, Key / 16, Key % 16 / 8]>()
                .vector_clip_zip(ClipBinaryOpF32::Add)
                .vector_final()
                .commit_trim::<m![Key % 8]>()
                .commit();

        let prev_acc_dm: DmTensor<f32, Chip, HeadCluster, HeadSlice<Query>, m![Query / 32, Width]> =
            prev_acc.to_dm(&mut device.tdma);
        let prev_max_rows: DmTensor<f32, Chip, HeadCluster, HeadSlice<Query>, m![Query / 32, StatisticLanes]> =
            prev_max.to_dm(&mut device.tdma);
        let prev_sum_rows: DmTensor<f32, Chip, HeadCluster, HeadSlice<Query>, m![Query / 32, StatisticLanes]> =
            prev_sum.to_dm(&mut device.tdma);
        // SAFETY: the same 32-byte rows, the statistic in the first lane.
        let prev_max_dm: DmTensor<f32, Chip, HeadCluster, HeadSlice<Query>, m![Query / 32, 1 # 8]> =
            unsafe { prev_max_rows.reshape() };
        let prev_sum_dm: DmTensor<f32, Chip, HeadCluster, HeadSlice<Query>, m![Query / 32, 1 # 8]> =
            unsafe { prev_sum_rows.reshape() };

        let prev_max_vrf: VrfTensor<
            f32,
            Chip,
            HeadCluster,
            HeadSlice<Query>,
            m![Query / 32, 1 # 8],
        > = device
            .sub
            .begin(prev_max_dm.view())
            .fetch::<m![Query / 32], m![1 # 8]>()
            .collect::<m![Query / 32], m![1 # 8]>()
            .to_vrf();

        let new_max_dm: DmTensor<f32, Chip, HeadCluster, HeadSlice<Query>, m![Query / 32, 1 # 8]> =
            device
                .main
                .begin(logits.view())
                .fetch::<m![Query / 32, Key / 8], m![Key % 8]>()
                .collect::<m![Query / 32, Key / 8], m![Key % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Query / 32, Key / 4], m![Key % 4]>()
                .vector_intra_slice_reduce::<Key, m![Query / 32], m![1 # 4]>(
                    IntraSliceReduceOpF32::Max,
                )
                .vector_widen_pad::<m![1 # 8]>()
                .vector_clip(ClipBinaryOpF32::Max, &prev_max_vrf)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
        // SAFETY: the same 32-byte rows; storing all eight lanes writes whole rows.
        unsafe {
            new_max_dm
                .view()
                .reshape::<Chip, HeadCluster, HeadSlice<Query>, m![Query / 32, StatisticLanes]>()
        }
        .to_hbm_view(&mut device.tdma, next_max.view_mut());
        let new_max_vrf: VrfTensor<
            f32,
            Chip,
            HeadCluster,
            HeadSlice<Query>,
            m![Query / 32, 1 # 8],
        > = device
            .sub
            .begin(new_max_dm.view())
            .fetch::<m![Query / 32], m![1 # 8]>()
            .collect::<m![Query / 32], m![1 # 8]>()
            .to_vrf();

        let alpha_vrf: VrfTensor<
            f32,
            Chip,
            HeadCluster,
            HeadSlice<Query>,
            m![Query / 32, 1 # 8],
        > = device
            .main
            .begin(prev_max_dm.view())
            .fetch::<m![Query / 32], m![1 # 8]>()
            .collect::<m![Query / 32], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &new_max_vrf)
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf(&mut device.sub);

        let tile_sum_vrf: VrfTensor<
            f32,
            Chip,
            HeadCluster,
            HeadSlice<Query>,
            m![Query / 32, 1 # 8],
        > = device
            .main
            .begin(logits.view())
            .fetch::<m![Query / 32, Key / 8], m![Key % 8]>()
            .collect::<m![Query / 32, Key / 8], m![Key % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Query / 32, Key / 4], m![Key % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &new_max_vrf)
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_intra_slice_reduce::<Key, m![Query / 32], m![1 # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf(&mut device.sub);

        let next_sum_dm: DmTensor<
            f32,
            Chip,
            HeadCluster,
            HeadSlice<Query>,
            m![Query / 32, 1 # 8],
        > = device
            .main
            .begin(prev_sum_dm.view())
            .fetch::<m![Query / 32], m![1 # 8]>()
            .collect::<m![Query / 32], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &alpha_vrf)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Add, &tile_sum_vrf)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        // SAFETY: the same 32-byte rows; storing all eight lanes writes whole rows.
        unsafe {
            next_sum_dm
                .view()
                .reshape::<Chip, HeadCluster, HeadSlice<Query>, m![Query / 32, StatisticLanes]>()
        }
        .to_hbm_view(&mut device.tdma, next_sum.view_mut());

        let unnorm_probs: DmTensor<
            bf16,
            Chip,
            HeadCluster,
            HeadSlice<Query>,
            m![Query / 32, Key],
        > = device
            .main
            .begin(logits.view())
            .fetch::<m![Query / 32, Key / 8], m![Key % 8]>()
            .collect::<m![Query / 32, Key / 8], m![Key % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Query / 32, Key / 4], m![Key % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &new_max_vrf)
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_concat::<m![Query / 32, Key / 8], m![Key % 8]>()
            .vector_final()
            .cast::<bf16, m![Key % 8 # 16]>()
            .commit_trim::<m![Key % 8]>()
            .commit();

        let v_transposed = Transpose::<Key, Width>::new().forward(device, &values);
        let v_trf: TrfTensor<
            bf16,
            Chip,
            HeadCluster,
            HeadSlice<Query>,
            m![Width % 8],
            m![Width / 8, Key],
        > = device
            .sub
            .begin(v_transposed.view())
            .fetch::<m![Width % 8, Width / 8, Key / 16], m![Key % 16]>()
            .collect::<m![Width % 8, Width / 8, Key / 16], m![Key % 16]>()
            .to_trf();

        let tile_out: DmTensor<f32, Chip, HeadCluster, HeadSlice<Query>, m![Query / 32, Width]> =
            device
                .main
                .begin(unnorm_probs.view())
                .fetch::<m![Query / 32, Key / 16], m![Key % 16]>()
                .collect::<m![Query / 32, Key / 16], m![Key % 16]>()
                .contract_outer::<m![Query / 32, Key / 32, Width / 8], m![Key % 32], _, _, _>(
                    &v_trf,
                )
                .contract_packet::<m![1]>()
                .contract_time::<m![Query / 32, Width / 8]>()
                .contract_lane::<m![Query / 32, Width / 8], m![Width % 8]>(LaneMode::Interleaved)
                .commit_trim::<m![Width % 8]>()
                .commit();

        let scaled_prev: DmTensor<
            f32,
            Chip,
            HeadCluster,
            HeadSlice<Query>,
            m![Query / 32, Width],
        > = device
            .main
            .begin(prev_acc_dm.view())
            .fetch::<m![Query / 32, Width / 8], m![Width % 8]>()
            .collect::<m![Query / 32, Width / 8], m![Width % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Query / 32, Width / 4], m![Width % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &alpha_vrf)
            .vector_widen_concat::<m![Query / 32, Width / 8], m![Width % 8]>()
            .vector_final()
            .commit_trim::<m![Width % 8]>()
            .commit();

        let next_acc_dm: DmTensor<
            f32,
            Chip,
            HeadCluster,
            HeadSlice<Query>,
            m![Query / 32, Width],
        > = device
            .main
            .begin_interleaved::<G2, _, _, _, _, _>(scaled_prev.view(), tile_out.view())
            .fetch::<m![Query / 32, Width / 8, G2], m![Width % 8]>()
            .collect::<m![Query / 32, Width / 8, G2], m![Width % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<G2, m![Query / 32, Width / 8]>()
            .vector_clip_zip(ClipBinaryOpF32::Add)
            .vector_final()
            .commit_trim::<m![Width % 8]>()
            .commit();
        next_acc_dm
            .view()
            .to_hbm_view(&mut device.tdma, next_acc.view_mut());
    }

    /// Normalizes `acc / row_sum`, applies the sigmoid gate, projects `W_o`, and adds the FP32 residual `s`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn finish_tile<Out: M>(
        device: &mut Device,
        single: &HbmTensor<f32, Chip, m![Tokens, Channels]>,
        q_proj_hbm: &ProjTile,
        acc: &AccTile,
        row_sum: &StatTile,
        output: &HbmTensor<bf16, Chip, m![Outputs, Concatenated]>,
    ) -> HbmTensor<f32, Chip, Out> {
        let q_proj: SliceProjections<Query> = q_proj_hbm.to_dm(&mut device.tdma);
        let acc_dm: DmTensor<f32, Chip, HeadCluster, HeadSlice<Query>, m![Query / 32, Width]> =
            acc.to_dm(&mut device.tdma);
        let sum_rows: DmTensor<f32, Chip, HeadCluster, HeadSlice<Query>, m![Query / 32, StatisticLanes]> =
            row_sum.to_dm(&mut device.tdma);
        // SAFETY: the same 32-byte rows, the sum in the first lane.
        let sum_dm: DmTensor<f32, Chip, HeadCluster, HeadSlice<Query>, m![Query / 32, 1 # 8]> =
            unsafe { sum_rows.reshape() };
        let sum_vrf: VrfTensor<
            f32,
            Chip,
            HeadCluster,
            HeadSlice<Query>,
            m![Query / 32, 1 # 8],
        > = device
            .sub
            .begin(sum_dm.view())
            .fetch::<m![Query / 32], m![1 # 8]>()
            .collect::<m![Query / 32], m![1 # 8]>()
            .to_vrf();
        let context: DmTensor<bf16, Chip, HeadCluster, HeadSlice<Query>, m![Query / 32, Width]> =
            device
                .main
                .begin(acc_dm.view())
                .fetch::<m![Query / 32, Width / 8], m![Width % 8]>()
                .collect::<m![Query / 32, Width / 8], m![Width % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Query / 32, Width / 4], m![Width % 4]>()
                .vector_fp_div(&sum_vrf)
                .vector_widen_concat::<m![Query / 32, Width / 8], m![Width % 8]>()
                .vector_final()
                .cast::<bf16, m![Width % 8 # 16]>()
                .commit_trim::<m![Width % 8]>()
                .commit();
        let gated = SigmoidGate::<HeadRows<Query>, Width, ProductInterleaved>::new()
            .forward(device, (section(&q_proj, 3), &context));
        let update = HeadOutput::<Query, m![Query / 128], m![Query % 128 # 256]> {
            weight: output,
            placement: PhantomData,
        }
        .forward(device, &gated);
        let res = Residual::<Tokens, Query, m![Query / 128], m![Query % 128 # 256]>(PhantomData)
            .forward(device, (single, update));
        unsafe { res.reshape() }
    }
}
