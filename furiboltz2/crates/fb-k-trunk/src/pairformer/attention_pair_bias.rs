//! Attention with pair bias on the single track ([`fb_prim::nn::attention_pair_bias`]) at 128, 256 and 512 tokens.
use core::marker::PhantomData;
use fb_prim::nn::attention_pair_bias::*;
use fb_prim::nn::{Chip, Module};
use furiosa_opt_std::prelude::*;

pub mod tokens128 {
    use super::*;
    axes![
        Tokens = 128,
        Query = 128,
        Key = 128,
        Pairs = 16384,
        MaskGroups = 16,
        MaskLanes = 16
    ];

    /// `s + attention_pair_bias(s, z, mask)` of the FP32 single track, rounded once to FP32.
    #[device(chip = 1)]
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        device: &mut Device,
        single: &HbmTensor<f32, Chip, m![Tokens, Channels]>,
        pair: &HbmTensor<f32, Chip, m![Pairs, PairChannels]>,
        mask: &HbmTensor<f32, Chip, m![Key]>,
        norm_weight: &HbmTensor<f32, Chip, m![Channels]>,
        norm_bias: &HbmTensor<f32, Chip, m![Channels]>,
        pair_norm_weight: &HbmTensor<f32, Chip, m![PairChannels]>,
        pair_norm_bias: &HbmTensor<f32, Chip, m![PairChannels]>,
        projection: &HbmTensor<bf16, Chip, m![Projected, Channels]>,
        query_bias: &HbmTensor<f32, Chip, m![Projected]>,
        pair_projection: &HbmTensor<bf16, Chip, m![PairHeads, PairChannels]>,
        output: &HbmTensor<bf16, Chip, m![Outputs, Concatenated]>,
    ) -> HbmTensor<f32, Chip, m![Query, Outputs]> {
        let projections = SingleProjections::<Tokens, Query, Gathered<CustomBroadcast<16>>>::stage(
            device, projection, query_bias,
        );
        let attention = AttentionPairBias {
            norm: SingleNorm::<
                Tokens,
                m![Projected / 1024],
                m![Tokens % 16, Tokens / 16 # 16],
                Replicated,
            > {
                weight: norm_weight,
                bias: norm_bias,
                placement: PhantomData,
            },
            projections,
            pair_bias: PairBias::<
                Pairs,
                Query,
                Key,
                m![Pairs / 8192],
                m![Pairs / 128 % 64 # 256],
                m![PairHeads % 8, Pairs / 128 % 32],
                m![Pairs / 4096, Pairs % 128],
                Replicated,
            > {
                norm_weight: pair_norm_weight,
                norm_bias: pair_norm_bias,
                weight: pair_projection,
                placement: PhantomData,
            },
            attention: HeadAttention::<
                Query,
                Key,
                Main,
                Whole,
                GroupedMask<MaskGroups, MaskLanes, Broadcast1<16, 1>>,
                BiasInterleaved,
                ProductInterleaved,
            > {
                forms: PhantomData,
            },
            output: HeadOutput::<Query, m![Query / 64], m![Query % 64 # 256]> {
                weight: output,
                placement: PhantomData,
            },
            finish: Residual::<Tokens, Query, m![Query / 64], m![Query % 64 # 256]>(PhantomData),
        };
        attention.forward(device, (single, pair, mask))
    }
}

pub mod tokens256 {
    use super::*;
    axes![
        Tokens = 256,
        Query = 256,
        Key = 256,
        Pairs = 65536,
        MaskGroups = 8,
        MaskLanes = 32
    ];

    /// `s + attention_pair_bias(s, z, mask)` of the FP32 single track, rounded once to FP32.
    #[device(chip = 1)]
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        device: &mut Device,
        single: &HbmTensor<f32, Chip, m![Tokens, Channels]>,
        pair: &HbmTensor<f32, Chip, m![Pairs, PairChannels]>,
        mask: &HbmTensor<f32, Chip, m![Key]>,
        norm_weight: &HbmTensor<f32, Chip, m![Channels]>,
        norm_bias: &HbmTensor<f32, Chip, m![Channels]>,
        pair_norm_weight: &HbmTensor<f32, Chip, m![PairChannels]>,
        pair_norm_bias: &HbmTensor<f32, Chip, m![PairChannels]>,
        projection: &HbmTensor<bf16, Chip, m![Projected, Channels]>,
        query_bias: &HbmTensor<f32, Chip, m![Projected]>,
        pair_projection: &HbmTensor<bf16, Chip, m![PairHeads, PairChannels]>,
        output: &HbmTensor<bf16, Chip, m![Outputs, Concatenated]>,
    ) -> HbmTensor<f32, Chip, m![Query, Outputs]> {
        let projections = SingleProjections::<Tokens, Query, Gathered<Broadcast1<16, 1>>>::stage(
            device, projection, query_bias,
        );
        let attention = AttentionPairBias {
            norm: SingleNorm::<
                Tokens,
                m![Projected / 1024],
                m![Tokens % 16, Tokens / 16 # 16],
                Replicated,
            > {
                weight: norm_weight,
                bias: norm_bias,
                placement: PhantomData,
            },
            projections,
            pair_bias: PairBias::<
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
            },
            attention: HeadAttention::<
                Query,
                Key,
                Main,
                Whole,
                GroupedMask<MaskGroups, MaskLanes, Broadcast1<32, 1>>,
                BiasInterleaved,
                ProductInterleaved,
            > {
                forms: PhantomData,
            },
            output: HeadOutput::<Query, m![Query / 128], m![Query % 128 # 256]> {
                weight: output,
                placement: PhantomData,
            },
            finish: Residual::<Tokens, Query, m![Query / 128], m![Query % 128 # 256]>(PhantomData),
        };
        attention.forward(device, (single, pair, mask))
    }
}

pub mod tokens512 {
    use super::*;
    axes![Tokens = 512, Query = 512, Key = 512, Pairs = 262144];

    /// `attention_pair_bias(s, z, mask)` in BF16; the caller adds the residual.
    #[device(chip = 1)]
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        device: &mut Device,
        single: &HbmTensor<f32, Chip, m![Tokens, Channels]>,
        pair: &HbmTensor<f32, Chip, m![Pairs, PairChannels]>,
        mask: &HbmTensor<f32, Chip, m![Key]>,
        norm_weight: &HbmTensor<f32, Chip, m![Channels]>,
        norm_bias: &HbmTensor<f32, Chip, m![Channels]>,
        pair_norm_weight: &HbmTensor<f32, Chip, m![PairChannels]>,
        pair_norm_bias: &HbmTensor<f32, Chip, m![PairChannels]>,
        projection: &HbmTensor<bf16, Chip, m![Projected, Channels]>,
        query_bias: &HbmTensor<f32, Chip, m![Projected]>,
        pair_projection: &HbmTensor<bf16, Chip, m![PairHeads, PairChannels]>,
        output: &HbmTensor<bf16, Chip, m![Outputs, Concatenated]>,
    ) -> HbmTensor<bf16, Chip, m![Query, Outputs]> {
        let projections = SingleProjections::<Tokens, Query, Reordered<Broadcast1<16, 1>>>::stage(
            device, projection, query_bias,
        );
        let attention = AttentionPairBias {
            norm: SingleNorm::<Tokens, m![Tokens / 256], m![Tokens % 16, Tokens / 16 % 16], Loaded> {
                weight: norm_weight,
                bias: norm_bias,
                placement: PhantomData,
            },
            projections,
            pair_bias: PairBias::<
                Pairs,
                Query,
                Key,
                m![Pairs / 131072],
                m![Pairs / 512 % 256],
                m![PairHeads % 8, Pairs / 512 % 32],
                m![Pairs / 16384, Pairs % 512],
                Loaded,
            > {
                norm_weight: pair_norm_weight,
                norm_bias: pair_norm_bias,
                weight: pair_projection,
                placement: PhantomData,
            },
            attention: HeadAttention::<
                Query,
                Key,
                Sub,
                KeyBlocks<m![Key / 256], m![Key % 256]>,
                BroadcastMask,
                QueryTiles<m![Query / 64], m![Query / 32 % 2]>,
                ProductRegistered,
            > {
                forms: PhantomData,
            },
            output: HeadOutput::<Query, m![Query / 256], m![Query % 256]> {
                weight: output,
                placement: PhantomData,
            },
            finish: Update::<Query>(PhantomData),
        };
        attention.forward(device, (single, pair, mask))
    }
}

pub mod tiled256 {
    pub use fb_prim::nn::attention_pair_bias::tiled256::*;
    pub use fb_prim::nn::attention_pair_bias::{
        Channels, Concatenated, Heads, Outputs, PairChannels, PairHeads, Projected, Sections, Width,
    };
    use fb_prim::nn::attention_pair_bias::tiled256 as schedule;
    use fb_prim::nn::Chip;
    use furiosa_opt_std::prelude::*;

    #[device(chip = 1)]
    #[allow(clippy::too_many_arguments)]
    pub fn project_single(
        device: &mut Device,
        single: &HbmTensor<f32, Chip, m![Tokens, Channels]>,
        norm_weight: &HbmTensor<f32, Chip, m![Channels]>,
        norm_bias: &HbmTensor<f32, Chip, m![Channels]>,
        projection: &HbmTensor<bf16, Chip, m![Projected, Channels]>,
        query_bias: &HbmTensor<f32, Chip, m![Projected]>,
        proj_out: &mut ProjTile,
    ) {
        schedule::project_single_tile(
            device,
            single,
            norm_weight,
            norm_bias,
            projection,
            query_bias,
            proj_out,
        );
    }

    #[device(chip = 1)]
    #[allow(clippy::too_many_arguments)]
    pub fn attend_online_step(
        device: &mut Device,
        q_proj: &ProjTile,
        kv_proj: &ProjTile,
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
        schedule::attend_online_step(
            device,
            q_proj,
            kv_proj,
            pair,
            mask,
            pair_norm_weight,
            pair_norm_bias,
            pair_projection,
            prev_acc,
            prev_max,
            prev_sum,
            next_acc,
            next_max,
            next_sum,
        );
    }

    #[device(chip = 1)]
    #[allow(clippy::too_many_arguments)]
    pub fn finish(
        device: &mut Device,
        single: &HbmTensor<f32, Chip, m![Tokens, Channels]>,
        q_proj_hbm: &ProjTile,
        acc: &AccTile,
        row_sum: &StatTile,
        output: &HbmTensor<bf16, Chip, m![Outputs, Concatenated]>,
        out: &mut HbmTensor<f32, Chip, m![Query, Outputs]>,
    ) {
        use core::marker::PhantomData;
        use fb_prim::nn::Module;
        use fb_prim::nn::attention_pair_bias::{HeadOutput, SliceProjections};
        use fb_prim::nn::ops::AddZipped;

        let q_proj: SliceProjections<Query> = q_proj_hbm.to_dm(&mut device.tdma);
        let acc_dm: DmTensor<
            f32,
            Chip,
            m![Heads / 8],
            m![Heads % 8, Query % 32],
            m![Query / 32, Width],
        > = acc.to_dm(&mut device.tdma);
        let sum_rows: DmTensor<
            f32,
            Chip,
            m![Heads / 8],
            m![Heads % 8, Query % 32],
            m![Query / 32, StatisticLanes],
        > = row_sum.to_dm(&mut device.tdma);
        // SAFETY: the same 32-byte rows, the sum in the first lane.
        let sum_dm: DmTensor<
            f32,
            Chip,
            m![Heads / 8],
            m![Heads % 8, Query % 32],
            m![Query / 32, 1 # 8],
        > = unsafe { sum_rows.reshape() };
        let sum_vrf: VrfTensor<
            f32,
            Chip,
            m![Heads / 8],
            m![Heads % 8, Query % 32],
            m![Query / 32, 1 # 8],
        > = device
            .sub
            .begin(sum_dm.view())
            .fetch::<m![Query / 32], m![1 # 8]>()
            .collect::<m![Query / 32], m![1 # 8]>()
            .to_vrf();
        let context: DmTensor<
            bf16,
            Chip,
            m![Heads / 8],
            m![Heads % 8, Query % 32],
            m![Query / 32, Width],
        > = device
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
        let gate_sig: DmTensor<
            bf16,
            Chip,
            m![Heads / 8],
            m![Heads % 8, Query % 32],
            m![Query / 32, Width],
        > = device
            .main
            .begin(
                q_proj
                    .view()
                    .tile::<m![Sections], 1, m![1 # 4, Query / 32, Width]>(3),
            )
            .fetch::<m![Query / 32, Width / 16], m![Width % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Query / 32, Width / 8], m![Width % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Query / 32, Width / 4], m![Width % 4]>()
            .vector_fp_unary(FpUnaryOp::Sigmoid)
            .vector_widen_concat::<m![Query / 32, Width / 8], m![Width % 8]>()
            .vector_final()
            .cast::<bf16, m![Width % 8 # 16]>()
            .commit_trim::<m![Width % 8]>()
            .commit();
        let gated: DmTensor<
            bf16,
            Chip,
            m![Heads / 8],
            m![Heads % 8, Query % 32],
            m![Query / 32, Width],
        > = device
            .main
            .begin_interleaved::<G2, _, _, _, _, _>(context.view(), gate_sig.view())
            .fetch::<m![Query / 32, G2], m![Width]>()
            .fetch_cast::<f32>()
            .collect::<m![Query / 32, G2, Width / 8], m![Width % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<G2, m![Query / 32, Width / 8]>()
            .vector_narrow_split::<m![Query / 32, Width / 4], m![Width % 4]>()
            .vector_fp_zip(FpBinaryOp::MulF(FpMulAlu::Mul0))
            .vector_widen_concat::<m![Query / 32, Width / 8], m![Width % 8]>()
            .vector_final()
            .cast::<bf16, m![Width % 8 # 16]>()
            .commit_trim::<m![Width % 8]>()
            .commit();
        let update = HeadOutput::<Query, m![Query / 128], m![Query % 128 # 256]> {
            weight: output,
            placement: PhantomData,
        }
        .forward(device, &gated);
        let single_view: HbmTensorView<'_, f32, Chip, m![Query, Outputs]> =
            unsafe { single.view().reshape() };
        let single_dm: DmTensor<f32, Chip, m![Query / 128], m![Query % 128 # 256], m![Outputs]> =
            single_view.to_dm(&mut device.tdma);
        let add = AddZipped;
        let sum = add.forward(device, (&single_dm, &update));
        sum.view().to_hbm_view(&mut device.tdma, out.view_mut());
    }
}
