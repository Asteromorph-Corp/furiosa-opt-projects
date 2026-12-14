//! Triangle attention around the starting and the ending node ([`fb_prim::nn::triangle_attention`]) at 128, 256 and 512
//! tokens, and the transposed pair mask the ending node reads.

pub mod tokens128 {
    pub use fb_prim::nn::triangle_attention::row_per_slice::*;
    use fb_prim::nn::triangle_attention::row_per_slice as schedule;
    use furiosa_opt_std::prelude::*;

    /// The starting node of each pair row, the BF16 update `attention(LN(z))`; the caller adds it.
    #[device(chip = 1)]
    #[allow(clippy::too_many_arguments)]
    pub fn starting_node(
        device: &mut Device,
        z: &HbmTensor<f32, Chip, m![I, J, C]>,
        mask: &HbmTensor<f32, Chip, m![I, K]>,
        gamma: &HbmTensor<f32, Chip, m![C]>,
        beta: &HbmTensor<f32, Chip, m![C]>,
        qkg_weight: &HbmTensor<bf16, Chip, m![H, P3, D, C]>,
        value_weight: &HbmTensor<bf16, Chip, m![H, D, C]>,
        bias_weight: &HbmTensor<bf16, Chip, m![H, C]>,
        output_weight: &HbmTensor<bf16, Chip, m![H, O, D]>,
    ) -> HbmTensor<bf16, Chip, m![I, J, O]> {
        schedule::forward::<m![I, J, C], m![I, J, O]>(
            device,
            z,
            mask,
            gamma,
            beta,
            qkg_weight,
            value_weight,
            bias_weight,
            output_weight,
        )
    }

    /// The ending node of each pair row, the BF16 update `attention(LN(z))`; the caller adds it.
    #[device(chip = 1)]
    #[allow(clippy::too_many_arguments)]
    pub fn ending_node(
        device: &mut Device,
        z: &HbmTensor<f32, Chip, m![J, I, C]>,
        mask: &HbmTensor<f32, Chip, m![I, K]>,
        gamma: &HbmTensor<f32, Chip, m![C]>,
        beta: &HbmTensor<f32, Chip, m![C]>,
        qkg_weight: &HbmTensor<bf16, Chip, m![H, P3, D, C]>,
        value_weight: &HbmTensor<bf16, Chip, m![H, D, C]>,
        bias_weight: &HbmTensor<bf16, Chip, m![H, C]>,
        output_weight: &HbmTensor<bf16, Chip, m![H, O, D]>,
    ) -> HbmTensor<bf16, Chip, m![J, I, O]> {
        schedule::forward::<m![J, I, C], m![J, I, O]>(
            device,
            z,
            mask,
            gamma,
            beta,
            qkg_weight,
            value_weight,
            bias_weight,
            output_weight,
        )
    }
}

pub mod tokens256 {
    pub use fb_prim::nn::triangle_attention::two_waves::*;
    use fb_prim::nn::triangle_attention::two_waves as schedule;
    use furiosa_opt_std::prelude::*;

    /// The starting node of each pair row, the BF16 update `attention(LN(z))`; the caller adds it.
    #[device(chip = 1)]
    #[allow(clippy::too_many_arguments)]
    pub fn starting_node(
        device: &mut Device,
        z: &HbmTensor<f32, Chip, m![I, J, C]>,
        mask: &HbmTensor<f32, Chip, m![I, K]>,
        gamma: &HbmTensor<f32, Chip, m![C]>,
        beta: &HbmTensor<f32, Chip, m![C]>,
        qkgv_weight: &HbmTensor<bf16, Chip, m![H, P4, D, C]>,
        bias_weight: &HbmTensor<bf16, Chip, m![H, L8, C]>,
        output_weight: &HbmTensor<bf16, Chip, m![H, O, D]>,
    ) -> HbmTensor<bf16, Chip, m![I, J, O]> {
        schedule::forward::<m![I, J, C], m![I, J, O], m![I / 128, 1 #{!} 2, I % 64, J, O]>(
            device,
            z,
            mask,
            gamma,
            beta,
            qkgv_weight,
            bias_weight,
            output_weight,
        )
    }

    /// The ending node of each pair row, the BF16 update `attention(LN(z))`; the caller adds it.
    #[device(chip = 1)]
    #[allow(clippy::too_many_arguments)]
    pub fn ending_node(
        device: &mut Device,
        z: &HbmTensor<f32, Chip, m![J, I, C]>,
        mask: &HbmTensor<f32, Chip, m![I, K]>,
        gamma: &HbmTensor<f32, Chip, m![C]>,
        beta: &HbmTensor<f32, Chip, m![C]>,
        qkgv_weight: &HbmTensor<bf16, Chip, m![H, P4, D, C]>,
        bias_weight: &HbmTensor<bf16, Chip, m![H, L8, C]>,
        output_weight: &HbmTensor<bf16, Chip, m![H, O, D]>,
    ) -> HbmTensor<bf16, Chip, m![J, I, O]> {
        schedule::forward::<m![J, I, C], m![J, I, O], m![J, I / 128, 1 #{!} 2, I % 64, O]>(
            device,
            z,
            mask,
            gamma,
            beta,
            qkgv_weight,
            bias_weight,
            output_weight,
        )
    }
}

pub mod tokens512 {
    pub use fb_prim::nn::triangle_attention::four_waves::*;
    use fb_prim::nn::triangle_attention::four_waves as schedule;
    use furiosa_opt_std::prelude::*;

    /// The starting node of each pair row, `z + attention(LN(z))` in FP32.
    #[device(chip = 1)]
    #[allow(clippy::too_many_arguments)]
    pub fn starting_node(
        device: &mut Device,
        z: &HbmTensor<f32, Chip, m![I, J, C]>,
        mask: &HbmTensor<f32, Chip, m![I, K]>,
        gamma: &HbmTensor<f32, Chip, m![C]>,
        beta: &HbmTensor<f32, Chip, m![C]>,
        qkgv_weight: &HbmTensor<bf16, Chip, m![H, P4, D, C]>,
        bias_weight: &HbmTensor<bf16, Chip, m![H2, H, C]>,
        output_weight: &HbmTensor<bf16, Chip, m![H, O, D]>,
    ) -> HbmTensor<f32, Chip, m![I, J, O]> {
        schedule::forward::<
            m![I, J, C],
            m![I / 256, 1 # 4, I % 64, J, C],
            m![I, J, O],
            m![I / 256, 1 #{!} 4, I % 64, J, O],
        >(
            device,
            z,
            mask,
            gamma,
            beta,
            qkgv_weight,
            bias_weight,
            output_weight,
        )
    }

    /// The ending node of each pair row, `z + attention(LN(z))` in FP32.
    #[device(chip = 1)]
    #[allow(clippy::too_many_arguments)]
    pub fn ending_node(
        device: &mut Device,
        z: &HbmTensor<f32, Chip, m![J, I, C]>,
        mask: &HbmTensor<f32, Chip, m![I, K]>,
        gamma: &HbmTensor<f32, Chip, m![C]>,
        beta: &HbmTensor<f32, Chip, m![C]>,
        qkgv_weight: &HbmTensor<bf16, Chip, m![H, P4, D, C]>,
        bias_weight: &HbmTensor<bf16, Chip, m![H2, H, C]>,
        output_weight: &HbmTensor<bf16, Chip, m![H, O, D]>,
    ) -> HbmTensor<f32, Chip, m![J, I, O]> {
        schedule::forward::<
            m![J, I, C],
            m![J, I / 256, 1 # 4, I % 64, C],
            m![J, I, O],
            m![J, I / 256, 1 #{!} 4, I % 64, O],
        >(
            device,
            z,
            mask,
            gamma,
            beta,
            qkgv_weight,
            bias_weight,
            output_weight,
        )
    }
}

pub mod tiled256 {
    pub use fb_prim::nn::triangle_attention::tiled256::*;
    use fb_prim::nn::triangle_attention::tiled256 as schedule;
    use furiosa_opt_std::prelude::*;

    #[device(chip = 1)]
    pub fn project_bias_starting(
        device: &mut Device,
        z: &HbmTensor<f32, Chip, m![I, J, C]>,
        gamma: &HbmTensor<f32, Chip, m![C]>,
        beta: &HbmTensor<f32, Chip, m![C]>,
        bias_weight: &HbmTensor<bf16, Chip, m![H, L8, C]>,
        bias_out: &mut BiasTile,
    ) {
        schedule::project_bias_tile::<m![I, J, C]>(device, z, gamma, beta, bias_weight, bias_out);
    }

    #[device(chip = 1)]
    pub fn project_bias_ending(
        device: &mut Device,
        z: &HbmTensor<f32, Chip, m![J, I, C]>,
        gamma: &HbmTensor<f32, Chip, m![C]>,
        beta: &HbmTensor<f32, Chip, m![C]>,
        bias_weight: &HbmTensor<bf16, Chip, m![H, L8, C]>,
        bias_out: &mut BiasTile,
    ) {
        schedule::project_bias_tile::<m![J, I, C]>(device, z, gamma, beta, bias_weight, bias_out);
    }

    #[device(chip = 1)]
    #[allow(clippy::too_many_arguments)]
    pub fn project_qkvg_starting(
        device: &mut Device,
        z: &HbmTensor<f32, Chip, m![I, J, C]>,
        gamma: &HbmTensor<f32, Chip, m![C]>,
        beta: &HbmTensor<f32, Chip, m![C]>,
        qkgv_weight: &HbmTensor<bf16, Chip, m![H, P4, D, C]>,
        q_out: &mut QTile,
        k_out: &mut KTile,
        v_out: &mut VTile,
        gate_out: &mut GateTile,
    ) {
        schedule::project_qkvg_tile::<m![I, J, C]>(
            device,
            z,
            gamma,
            beta,
            qkgv_weight,
            q_out,
            k_out,
            v_out,
            gate_out,
        );
    }

    #[device(chip = 1)]
    #[allow(clippy::too_many_arguments)]
    pub fn project_qkvg_ending(
        device: &mut Device,
        z: &HbmTensor<f32, Chip, m![J, I, C]>,
        gamma: &HbmTensor<f32, Chip, m![C]>,
        beta: &HbmTensor<f32, Chip, m![C]>,
        qkgv_weight: &HbmTensor<bf16, Chip, m![H, P4, D, C]>,
        q_out: &mut QTile,
        k_out: &mut KTile,
        v_out: &mut VTile,
        gate_out: &mut GateTile,
    ) {
        schedule::project_qkvg_tile::<m![J, I, C]>(
            device,
            z,
            gamma,
            beta,
            qkgv_weight,
            q_out,
            k_out,
            v_out,
            gate_out,
        );
    }

    #[device(chip = 1)]
    #[allow(clippy::too_many_arguments)]
    pub fn attend_online_w0_h0(
        device: &mut Device,
        q_tile: &QTile,
        k_tile: &KTile,
        v_tile: &VTile,
        bias_tile: &BiasTile,
        mask_tile: &HbmTensor<f32, Chip, m![I, K]>,
        prev_acc: &AccTile,
        prev_max: &StatTile,
        prev_sum: &StatTile,
        next_acc: &mut AccTile,
        next_max: &mut StatTile,
        next_sum: &mut StatTile,
    ) {
        schedule::attend_online_step_slice::<0, 0>(
            device, q_tile, k_tile, v_tile, bias_tile, mask_tile, prev_acc, prev_max, prev_sum,
            next_acc, next_max, next_sum,
        );
    }

    #[device(chip = 1)]
    #[allow(clippy::too_many_arguments)]
    pub fn attend_online_w0_h1(
        device: &mut Device,
        q_tile: &QTile,
        k_tile: &KTile,
        v_tile: &VTile,
        bias_tile: &BiasTile,
        mask_tile: &HbmTensor<f32, Chip, m![I, K]>,
        prev_acc: &AccTile,
        prev_max: &StatTile,
        prev_sum: &StatTile,
        next_acc: &mut AccTile,
        next_max: &mut StatTile,
        next_sum: &mut StatTile,
    ) {
        schedule::attend_online_step_slice::<0, 1>(
            device, q_tile, k_tile, v_tile, bias_tile, mask_tile, prev_acc, prev_max, prev_sum,
            next_acc, next_max, next_sum,
        );
    }

    #[device(chip = 1)]
    #[allow(clippy::too_many_arguments)]
    pub fn attend_online_w1_h0(
        device: &mut Device,
        q_tile: &QTile,
        k_tile: &KTile,
        v_tile: &VTile,
        bias_tile: &BiasTile,
        mask_tile: &HbmTensor<f32, Chip, m![I, K]>,
        prev_acc: &AccTile,
        prev_max: &StatTile,
        prev_sum: &StatTile,
        next_acc: &mut AccTile,
        next_max: &mut StatTile,
        next_sum: &mut StatTile,
    ) {
        schedule::attend_online_step_slice::<1, 0>(
            device, q_tile, k_tile, v_tile, bias_tile, mask_tile, prev_acc, prev_max, prev_sum,
            next_acc, next_max, next_sum,
        );
    }

    #[device(chip = 1)]
    #[allow(clippy::too_many_arguments)]
    pub fn attend_online_w1_h1(
        device: &mut Device,
        q_tile: &QTile,
        k_tile: &KTile,
        v_tile: &VTile,
        bias_tile: &BiasTile,
        mask_tile: &HbmTensor<f32, Chip, m![I, K]>,
        prev_acc: &AccTile,
        prev_max: &StatTile,
        prev_sum: &StatTile,
        next_acc: &mut AccTile,
        next_max: &mut StatTile,
        next_sum: &mut StatTile,
    ) {
        schedule::attend_online_step_slice::<1, 1>(
            device, q_tile, k_tile, v_tile, bias_tile, mask_tile, prev_acc, prev_max, prev_sum,
            next_acc, next_max, next_sum,
        );
    }

    #[device(chip = 1)]
    #[allow(clippy::too_many_arguments)]
    pub fn finish_starting(
        device: &mut Device,
        z: &HbmTensor<f32, Chip, m![I, J, C]>,
        acc: &AccTile,
        row_sum: &StatTile,
        gate: &GateTile,
        output_weight: &HbmTensor<bf16, Chip, m![H, O, D]>,
        out: &mut HbmTensor<f32, Chip, m![I, J, O]>,
    ) {
        schedule::finish_tile::<
            m![I, J, C],
            m![I / 128, 1 # 2, I % 64, J, C],
            m![I, J, O],
            m![I / 128, 1 #{!} 2, I % 64, J, O],
        >(device, z, acc, row_sum, gate, output_weight, out);
    }

    #[device(chip = 1)]
    #[allow(clippy::too_many_arguments)]
    pub fn finish_ending(
        device: &mut Device,
        z: &HbmTensor<f32, Chip, m![J, I, C]>,
        acc: &AccTile,
        row_sum: &StatTile,
        gate: &GateTile,
        output_weight: &HbmTensor<bf16, Chip, m![H, O, D]>,
        out: &mut HbmTensor<f32, Chip, m![J, I, O]>,
    ) {
        schedule::finish_tile::<
            m![J, I, C],
            m![J, I / 128, 1 # 2, I % 64, C],
            m![J, I, O],
            m![J, I / 128, 1 #{!} 2, I % 64, O],
        >(device, z, acc, row_sum, gate, output_weight, out);
    }
}

pub mod transposed_mask {
    pub mod tokens128 {
        pub use fb_prim::nn::triangle_attention::transposed_mask::tokens128::{I, K};
        use fb_prim::nn::triangle_attention::transposed_mask::tokens128 as schedule;
        use fb_prim::nn::Chip;
        use furiosa_opt_std::prelude::*;

        #[device(chip = 1)]
        pub fn forward(
            device: &mut Device,
            mask: &HbmTensor<f32, Chip, m![K, I]>,
        ) -> HbmTensor<f32, Chip, m![I, K]> {
            schedule::forward(device, mask)
        }
    }

    pub mod tokens256 {
        pub use fb_prim::nn::triangle_attention::transposed_mask::tokens256::{I, K};
        use fb_prim::nn::triangle_attention::transposed_mask::tokens256 as schedule;
        use fb_prim::nn::Chip;
        use furiosa_opt_std::prelude::*;

        #[device(chip = 1)]
        pub fn forward(
            device: &mut Device,
            mask: &HbmTensor<f32, Chip, m![K, I]>,
        ) -> HbmTensor<f32, Chip, m![I, K]> {
            schedule::forward(device, mask)
        }
    }

    pub mod tokens512 {
        pub use fb_prim::nn::triangle_attention::transposed_mask::tokens512::{I, K};
        use fb_prim::nn::triangle_attention::transposed_mask::tokens512 as schedule;
        use fb_prim::nn::Chip;
        use furiosa_opt_std::prelude::*;

        #[device(chip = 1)]
        pub fn forward(
            device: &mut Device,
            mask: &HbmTensor<f32, Chip, m![K, I]>,
        ) -> HbmTensor<f32, Chip, m![I, K]> {
            schedule::forward(device, mask)
        }
    }
}
