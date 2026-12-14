//! Triangle multiplication over the outgoing and the incoming edges ([`fb_prim::nn::triangle_multiplication`]) at 128,
//! 256 and 512 tokens.

pub mod tokens128 {
    pub use fb_prim::nn::triangle_multiplication::tokens128::*;
    use fb_prim::nn::triangle_multiplication::tokens128 as schedule;
    use furiosa_opt_std::prelude::*;
    use fb_prim::nn::Chip;

    #[device(chip = 1)]
    #[allow(clippy::too_many_arguments)]
    pub fn outgoing(
        device: &mut Device,
        z: &HbmTensor<f32, Chip, m![I, K, F]>,
        input_gamma: &HbmTensor<f32, Chip, m![F]>,
        input_beta: &HbmTensor<f32, Chip, m![F]>,
        front_weight: &HbmTensor<bf16, Chip, m![T, C, F]>,
        gate_weight: &HbmTensor<bf16, Chip, m![C, F]>,
        mask: &HbmTensor<f32, Chip, m![I,K,1 #8]>,
        a: &mut HbmTensor<bf16, Chip, m![C, I, K]>,
        b: &mut HbmTensor<bf16, Chip, m![C, I, K]>,
        gate: &mut HbmTensor<bf16, Chip, m![I, K, C]>,
        output_gamma: &HbmTensor<f32, Chip, m![F]>,
        output_beta: &HbmTensor<f32, Chip, m![F]>,
        output_weight: &HbmTensor<bf16, Chip, m![C, F]>,
        output: &mut HbmTensor<f32, Chip, m![I, J, C]>,
    ) {
        schedule::outgoing(
            device,
            z,
            input_gamma,
            input_beta,
            front_weight,
            gate_weight,
            mask,
            a,
            b,
            gate,
            output_gamma,
            output_beta,
            output_weight,
            output,
        )
    }

    #[device(chip = 1)]
    #[allow(clippy::too_many_arguments)]
    pub fn incoming(
        device: &mut Device,
        z: &HbmTensor<f32, Chip, m![I, K, F]>,
        input_gamma: &HbmTensor<f32, Chip, m![F]>,
        input_beta: &HbmTensor<f32, Chip, m![F]>,
        front_weight: &HbmTensor<bf16, Chip, m![T, C, F]>,
        gate_weight: &HbmTensor<bf16, Chip, m![C, F]>,
        mask: &HbmTensor<f32, Chip, m![K,I,1 #8]>,
        a: &mut HbmTensor<bf16, Chip, m![C, K, I]>,
        b: &mut HbmTensor<bf16, Chip, m![C, K, I]>,
        gate: &mut HbmTensor<bf16, Chip, m![I, K, C]>,
        output_gamma: &HbmTensor<f32, Chip, m![F]>,
        output_beta: &HbmTensor<f32, Chip, m![F]>,
        output_weight: &HbmTensor<bf16, Chip, m![C, F]>,
        output: &mut HbmTensor<f32, Chip, m![I, J, C]>,
    ) {
        schedule::incoming(
            device,
            z,
            input_gamma,
            input_beta,
            front_weight,
            gate_weight,
            mask,
            a,
            b,
            gate,
            output_gamma,
            output_beta,
            output_weight,
            output,
        )
    }
}

pub mod tokens256 {
    pub use fb_prim::nn::triangle_multiplication::tokens256::*;
    use fb_prim::nn::triangle_multiplication::tokens256 as schedule;
    use furiosa_opt_std::prelude::*;
    use fb_prim::nn::Chip;

    #[device(chip = 1)]
    #[allow(clippy::too_many_arguments)]
    pub fn outgoing(
        device: &mut Device,
        z: &HbmTensor<f32, Chip, m![I, K, F]>,
        input_gamma: &HbmTensor<f32, Chip, m![F]>,
        input_beta: &HbmTensor<f32, Chip, m![F]>,
        front_weight: &HbmTensor<bf16, Chip, m![T, C, F]>,
        gate_weight: &HbmTensor<bf16, Chip, m![C, F]>,
        mask: &HbmTensor<f32, Chip, m![I,K,1 #8]>,
        a: &mut HbmTensor<bf16, Chip, m![C, I, K]>,
        b: &mut HbmTensor<bf16, Chip, m![C, I, K]>,
        gate: &mut HbmTensor<bf16, Chip, m![I, K, C]>,
        output_gamma: &HbmTensor<f32, Chip, m![F]>,
        output_beta: &HbmTensor<f32, Chip, m![F]>,
        output_weight: &HbmTensor<bf16, Chip, m![C, F]>,
        output: &mut HbmTensor<f32, Chip, m![I, J, C]>,
    ) {
        schedule::outgoing(
            device,
            z,
            input_gamma,
            input_beta,
            front_weight,
            gate_weight,
            mask,
            a,
            b,
            gate,
            output_gamma,
            output_beta,
            output_weight,
            output,
        )
    }

    #[device(chip = 1)]
    #[allow(clippy::too_many_arguments)]
    pub fn incoming(
        device: &mut Device,
        z: &HbmTensor<f32, Chip, m![I, K, F]>,
        input_gamma: &HbmTensor<f32, Chip, m![F]>,
        input_beta: &HbmTensor<f32, Chip, m![F]>,
        front_weight: &HbmTensor<bf16, Chip, m![T, C, F]>,
        gate_weight: &HbmTensor<bf16, Chip, m![C, F]>,
        mask: &HbmTensor<f32, Chip, m![K,I,1 #8]>,
        a: &mut HbmTensor<bf16, Chip, m![C, K, I]>,
        b: &mut HbmTensor<bf16, Chip, m![C, K, I]>,
        gate: &mut HbmTensor<bf16, Chip, m![I, K, C]>,
        output_gamma: &HbmTensor<f32, Chip, m![F]>,
        output_beta: &HbmTensor<f32, Chip, m![F]>,
        output_weight: &HbmTensor<bf16, Chip, m![C, F]>,
        output: &mut HbmTensor<f32, Chip, m![I, J, C]>,
    ) {
        schedule::incoming(
            device,
            z,
            input_gamma,
            input_beta,
            front_weight,
            gate_weight,
            mask,
            a,
            b,
            gate,
            output_gamma,
            output_beta,
            output_weight,
            output,
        )
    }

    #[device(chip = 1)]
    pub fn expand_mask(
        device: &mut Device,
        pair_mask: &HbmTensor<f32, Chip, m![MaskRows, MaskKeys]>,
    ) -> HbmTensor<f32, Chip, m![I, K, 1 # 8]> {
        schedule::expand_mask(device, pair_mask)
    }
}

pub mod tokens512 {
    pub use fb_prim::nn::triangle_multiplication::tokens512::*;
    use fb_prim::nn::triangle_multiplication::tokens512 as schedule;
    use furiosa_opt_std::prelude::*;
    use fb_prim::nn::Chip;

    #[device(chip = 1)]
    #[allow(clippy::too_many_arguments)]
    pub fn outgoing_front(
        device: &mut Device,
        z: &HbmTensor<f32, Chip, m![P, C]>,
        gamma: &HbmTensor<f32, Chip, m![C]>,
        beta: &HbmTensor<f32, Chip, m![C]>,
        p_weight: &HbmTensor<bf16, Chip, m![D, C]>,
        g_weight: &HbmTensor<bf16, Chip, m![D, C]>,
        mask: &HbmTensor<f32, Chip, m![P,1 #8]>,
        normalized_input: &mut HbmTensor<bf16, Chip, m![I, K, C]>,
        a: &mut HbmTensor<bf16, Chip, m![C, I, K]>,
        b: &mut HbmTensor<bf16, Chip, m![C, I, K]>,
    ) {
        schedule::outgoing_front(
            device,
            z,
            gamma,
            beta,
            p_weight,
            g_weight,
            mask,
            normalized_input,
            a,
            b,
        )
    }

    #[device(chip = 1)]
    #[allow(clippy::too_many_arguments)]
    pub fn incoming_front(
        device: &mut Device,
        z: &HbmTensor<f32, Chip, m![P, C]>,
        gamma: &HbmTensor<f32, Chip, m![C]>,
        beta: &HbmTensor<f32, Chip, m![C]>,
        p_weight: &HbmTensor<bf16, Chip, m![D, C]>,
        g_weight: &HbmTensor<bf16, Chip, m![D, C]>,
        mask: &HbmTensor<f32, Chip, m![P,1 #8]>,
        normalized_input: &mut HbmTensor<bf16, Chip, m![I, K, C]>,
        a: &mut HbmTensor<bf16, Chip, m![C, K, I]>,
        b: &mut HbmTensor<bf16, Chip, m![C, K, I]>,
    ) {
        schedule::incoming_front(
            device,
            z,
            gamma,
            beta,
            p_weight,
            g_weight,
            mask,
            normalized_input,
            a,
            b,
        )
    }

    #[device(chip = 1)]
    #[allow(clippy::too_many_arguments)]
    pub fn epilogue(
        device: &mut Device,
        product: &HbmTensor<bf16, Chip, m![C, J / 128, I, J % 128]>,
        normalized_input: &HbmTensor<bf16, Chip, m![I, K, C]>,
        gamma: &HbmTensor<f32, Chip, m![C]>,
        beta: &HbmTensor<f32, Chip, m![C]>,
        p_weight: &HbmTensor<bf16, Chip, m![E, C]>,
        g_weight: &HbmTensor<bf16, Chip, m![E, C]>,
    ) -> HbmTensor<bf16, Chip, m![P, C]> {
        schedule::epilogue(
            device,
            product,
            normalized_input,
            gamma,
            beta,
            p_weight,
            g_weight,
        )
    }
}

pub mod planar_contraction {
    pub use fb_prim::nn::triangle_multiplication::tokens512::planar::*;
    use fb_prim::nn::triangle_multiplication::tokens512::planar as schedule;
    use furiosa_opt_std::prelude::*;
    use fb_prim::nn::Chip;

    #[device(chip = 1)]
    #[allow(clippy::too_many_arguments)]
    pub fn contraction(
        device: &mut Device,
        a: &HbmTensor<bf16, Chip, m![C, I, K]>,
        b: &HbmTensor<bf16, Chip, m![C, I, K]>,
        output: &mut HbmTensor<bf16, Chip, m![C, J / 128, I, J % 128]>,
    ) {
        schedule::contraction(device, a, b, output)
    }
}

pub mod streamed512 {
    pub use fb_prim::nn::triangle_multiplication::streamed512::*;
    use fb_prim::nn::triangle_multiplication::streamed512 as schedule;
    use furiosa_opt_std::prelude::*;
    use fb_prim::nn::Chip;

    #[device(chip = 1)]
    #[allow(clippy::too_many_arguments)]
    pub fn outgoing_front(
        device: &mut Device,
        z: &HbmTensor<f32, Chip, m![I, K, F]>,
        gamma: &HbmTensor<f32, Chip, m![F]>,
        beta: &HbmTensor<f32, Chip, m![F]>,
        front_weight: &HbmTensor<bf16, Chip, m![T, C, F]>,
        gate_weight: &HbmTensor<bf16, Chip, m![C, F]>,
        mask: &HbmTensor<f32, Chip, m![I,K,1 #8]>,
        out_a: &mut HbmTensor<bf16, Chip, m![C, I, K]>,
        out_b: &mut HbmTensor<bf16, Chip, m![C, I, K]>,
        gate: &mut HbmTensor<bf16, Chip, m![I, K, C]>,
    ) {
        schedule::outgoing_front(
            device,
            z,
            gamma,
            beta,
            front_weight,
            gate_weight,
            mask,
            out_a,
            out_b,
            gate,
        )
    }

    #[device(chip = 1)]
    #[allow(clippy::too_many_arguments)]
    pub fn incoming_front(
        device: &mut Device,
        z: &HbmTensor<f32, Chip, m![I, K, F]>,
        gamma: &HbmTensor<f32, Chip, m![F]>,
        beta: &HbmTensor<f32, Chip, m![F]>,
        front_weight: &HbmTensor<bf16, Chip, m![T, C, F]>,
        gate_weight: &HbmTensor<bf16, Chip, m![C, F]>,
        mask: &HbmTensor<f32, Chip, m![K,I,1 #8]>,
        out_a: &mut HbmTensor<bf16, Chip, m![C, K, I]>,
        out_b: &mut HbmTensor<bf16, Chip, m![C, K, I]>,
        gate: &mut HbmTensor<bf16, Chip, m![I, K, C]>,
    ) {
        schedule::incoming_front(
            device,
            z,
            gamma,
            beta,
            front_weight,
            gate_weight,
            mask,
            out_a,
            out_b,
            gate,
        )
    }

    #[device(chip = 1)]
    #[allow(clippy::too_many_arguments)]
    pub fn epilogue(
        device: &mut Device,
        product: &HbmTensor<bf16, Chip, m![C, J / 128, I, J % 128]>,
        gate: &HbmTensor<bf16, Chip, m![I, K, C]>,
        gamma: &HbmTensor<f32, Chip, m![F]>,
        beta: &HbmTensor<f32, Chip, m![F]>,
        output_weight: &HbmTensor<bf16, Chip, m![C, F]>,
        output: &mut HbmTensor<bf16, Chip, m![I, J, C]>,
    ) {
        schedule::epilogue(device, product, gate, gamma, beta, output_weight, output)
    }
}

pub mod tiled256 {
    pub use fb_prim::nn::triangle_multiplication::tokens256::{
        C, F, I, J, K, T, TileAcc,
    };
    use fb_prim::nn::Chip;
    use fb_prim::nn::triangle_multiplication::tokens256 as schedule;
    use furiosa_opt_std::prelude::*;

    #[device(chip = 1)]
    #[allow(clippy::too_many_arguments)]
    pub fn front_out(
        device: &mut Device,
        z: &HbmTensor<f32, Chip, m![I, K, F]>,
        input_gamma: &HbmTensor<f32, Chip, m![F]>,
        input_beta: &HbmTensor<f32, Chip, m![F]>,
        front_weight: &HbmTensor<bf16, Chip, m![T, C, F]>,
        gate_weight: &HbmTensor<bf16, Chip, m![C, F]>,
        mask: &HbmTensor<f32, Chip, m![I, K, 1 # 8]>,
        a: &mut HbmTensor<bf16, Chip, m![C, I, K]>,
        b: &mut HbmTensor<bf16, Chip, m![C, I, K]>,
        gate: &mut HbmTensor<bf16, Chip, m![I, K, C]>,
    ) {
        schedule::front_out_tile(
            device,
            z,
            input_gamma,
            input_beta,
            front_weight,
            gate_weight,
            mask,
            a,
            b,
            gate,
        )
    }

    #[device(chip = 1)]
    #[allow(clippy::too_many_arguments)]
    pub fn front_in(
        device: &mut Device,
        z: &HbmTensor<f32, Chip, m![I, K, F]>,
        input_gamma: &HbmTensor<f32, Chip, m![F]>,
        input_beta: &HbmTensor<f32, Chip, m![F]>,
        front_weight: &HbmTensor<bf16, Chip, m![T, C, F]>,
        gate_weight: &HbmTensor<bf16, Chip, m![C, F]>,
        mask: &HbmTensor<f32, Chip, m![K, I, 1 # 8]>,
        a: &mut HbmTensor<bf16, Chip, m![C, K, I]>,
        b: &mut HbmTensor<bf16, Chip, m![C, K, I]>,
        gate: &mut HbmTensor<bf16, Chip, m![I, K, C]>,
    ) {
        schedule::front_in_tile(
            device,
            z,
            input_gamma,
            input_beta,
            front_weight,
            gate_weight,
            mask,
            a,
            b,
            gate,
        )
    }

    #[device(chip = 1)]
    pub fn contract_init(
        device: &mut Device,
        a: &HbmTensor<bf16, Chip, m![C, I, K]>,
        b: &HbmTensor<bf16, Chip, m![C, I, K]>,
        acc: &mut TileAcc,
    ) {
        schedule::contract_init_tile(device, a, b, acc)
    }

    #[device(chip = 1)]
    pub fn contract_accumulate(
        device: &mut Device,
        a: &HbmTensor<bf16, Chip, m![C, I, K]>,
        b: &HbmTensor<bf16, Chip, m![C, I, K]>,
        acc: &mut TileAcc,
    ) {
        schedule::contract_accumulate_tile(device, a, b, acc)
    }

    #[device(chip = 1)]
    #[allow(clippy::too_many_arguments)]
    pub fn epilogue(
        device: &mut Device,
        z: &HbmTensor<f32, Chip, m![I, K, F]>,
        acc: &TileAcc,
        gate: &HbmTensor<bf16, Chip, m![I, K, C]>,
        output_gamma: &HbmTensor<f32, Chip, m![F]>,
        output_beta: &HbmTensor<f32, Chip, m![F]>,
        output_weight: &HbmTensor<bf16, Chip, m![C, F]>,
        output: &mut HbmTensor<f32, Chip, m![I, J, C]>,
    ) {
        schedule::epilogue_tile(
            device,
            z,
            acc,
            gate,
            output_gamma,
            output_beta,
            output_weight,
            output,
        )
    }
}
