//! Expression-level macros for repeated vector-engine (VE) chains.
//!
//! `furiosa-opt` 0.10.0 does not allow SDK stream types (`TuTensor`, `VectorTensor`) to cross function boundaries, so
//! these helpers are expression macros that expand into the exact SDK method chain.

/// Reduces each row of a 2D tile to its mean (`sum(x * (1 / feat))`).
#[macro_export]
macro_rules! ve_row_mean {
    ($tu:expr, $input:expr, cast_f32, [$($rows:tt)+], $feat:ident) => {
        $tu
            .begin($input)
            .fetch::<m![$($rows)+, $feat / 16], m![$feat % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![$($rows)+, $feat / 8], m![$feat % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![$($rows)+, $feat / 4], m![$feat % 4]>()
            .vector_fp_binary(
                FpBinaryOp::MulF(FpMulAlu::Mul0),
                const { 1.0f32 / $feat::SIZE as f32 },
            )
            .vector_intra_slice_reduce::<$feat, m![$($rows)+], m![1 # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit()
    };
    ($tu:expr, $input:expr, f32, [$($rows:tt)+], $feat:ident) => {
        $tu
            .begin($input)
            .fetch::<m![$($rows)+, $feat / 8], m![$feat % 8]>()
            .collect::<m![$($rows)+, $feat / 8], m![$feat % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![$($rows)+, $feat / 4], m![$feat % 4]>()
            .vector_fp_binary(
                FpBinaryOp::MulF(FpMulAlu::Mul0),
                const { 1.0f32 / $feat::SIZE as f32 },
            )
            .vector_intra_slice_reduce::<$feat, m![$($rows)+], m![1 # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit()
    };
    ($tu:expr, $input:expr, cast_f32, [$($rows:tt)+], $feat:ident, to_vrf $sub_tu:expr) => {
        $tu
            .begin($input)
            .fetch::<m![$($rows)+, $feat / 16], m![$feat % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![$($rows)+, $feat / 8], m![$feat % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![$($rows)+, $feat / 4], m![$feat % 4]>()
            .vector_fp_binary(
                FpBinaryOp::MulF(FpMulAlu::Mul0),
                const { 1.0f32 / $feat::SIZE as f32 },
            )
            .vector_intra_slice_reduce::<$feat, m![$($rows)+], m![1 # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf($sub_tu)
    };
    ($tu:expr, $input:expr, f32, [$($rows:tt)+], $feat:ident, to_vrf $sub_tu:expr) => {
        $tu
            .begin($input)
            .fetch::<m![$($rows)+, $feat / 8], m![$feat % 8]>()
            .collect::<m![$($rows)+, $feat / 8], m![$feat % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![$($rows)+, $feat / 4], m![$feat % 4]>()
            .vector_fp_binary(
                FpBinaryOp::MulF(FpMulAlu::Mul0),
                const { 1.0f32 / $feat::SIZE as f32 },
            )
            .vector_intra_slice_reduce::<$feat, m![$($rows)+], m![1 # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf($sub_tu)
    };
}

/// Loads a per-row scalar statistic (`m![rows, 1 # 8]`) from DM into VRF.
#[macro_export]
macro_rules! ve_stat_to_vrf {
    ($tu:expr, $input:expr, [$($rows:tt)+]) => {
        $tu
            .begin($input)
            .fetch::<m![$($rows)+], m![1 # 8]>()
            .collect::<m![$($rows)+], m![1 # 8]>()
            .to_vrf()
    };
}

/// Computes the per-row sum of squared deviations (`sum((x - mean)^2)`).
#[macro_export]
macro_rules! ve_row_square_sum {
    ($tu:expr, $input:expr, $mean_vrf:expr, cast_f32, [$($rows:tt)+], $feat:ident) => {
        $tu
            .begin($input)
            .fetch::<m![$($rows)+, $feat / 16], m![$feat % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![$($rows)+, $feat / 8], m![$feat % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![$($rows)+, $feat / 4], m![$feat % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, $mean_vrf)
            .vector_fp_binary_with_mode(
                FpBinaryOp::MulF(FpMulAlu::Mul0),
                BinaryArgMode::Mode00,
                0.0f32,
            )
            .vector_intra_slice_reduce::<$feat, m![$($rows)+], m![1 # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit()
    };
    ($tu:expr, $input:expr, $mean_vrf:expr, f32, [$($rows:tt)+], $feat:ident) => {
        $tu
            .begin($input)
            .fetch::<m![$($rows)+, $feat / 8], m![$feat % 8]>()
            .collect::<m![$($rows)+, $feat / 8], m![$feat % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![$($rows)+, $feat / 4], m![$feat % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, $mean_vrf)
            .vector_fp_binary_with_mode(
                FpBinaryOp::MulF(FpMulAlu::Mul0),
                BinaryArgMode::Mode00,
                0.0f32,
            )
            .vector_intra_slice_reduce::<$feat, m![$($rows)+], m![1 # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit()
    };
}

/// Computes per-row standard deviation (`sqrt(square_sum * (1 / feat) + eps)`).
#[macro_export]
macro_rules! ve_row_std {
    ($tu:expr, $square_sum:expr, [$($rows:tt)+], $feat:ident, $eps:expr) => {
        $tu
            .begin($square_sum)
            .fetch::<m![$($rows)+], m![1 # 8]>()
            .collect::<m![$($rows)+], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(
                FpBinaryOp::MulF(FpMulAlu::Mul0),
                const { 1.0f32 / $feat::SIZE as f32 },
            )
            .vector_fp_binary(FpBinaryOp::AddF, $eps)
            .vector_fp_unary(FpUnaryOp::Sqrt)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit()
    };
    ($tu:expr, $square_sum:expr, [$($rows:tt)+], $feat:ident, $eps:expr, to_vrf $sub_tu:expr) => {
        $tu
            .begin($square_sum)
            .fetch::<m![$($rows)+], m![1 # 8]>()
            .collect::<m![$($rows)+], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(
                FpBinaryOp::MulF(FpMulAlu::Mul0),
                const { 1.0f32 / $feat::SIZE as f32 },
            )
            .vector_fp_binary(FpBinaryOp::AddF, $eps)
            .vector_fp_unary(FpUnaryOp::Sqrt)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf($sub_tu)
    };
}

/// Computes per-row reciprocal (`1.0 / x`) on scalar statistics (`m![rows, 1 # 8]`).
#[macro_export]
macro_rules! ve_row_reciprocal {
    ($tu:expr, $input:expr, [$($rows:tt)+]) => {
        $tu
            .begin($input)
            .fetch::<m![$($rows)+], m![1 # 8]>()
            .collect::<m![$($rows)+], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit()
    };
}

/// Standardizes each row in FP32 using either multiplication by `rstd` (`mul`) or division by
/// `std` (`div`).
#[macro_export]
macro_rules! ve_normalize_rows {
    ($tu:expr, $input:expr, $mean_vrf:expr, mul $scale_vrf:expr, cast_f32, [$($rows:tt)+], $feat:ident) => {
        $tu
            .begin($input)
            .fetch::<m![$($rows)+, $feat / 16], m![$feat % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![$($rows)+, $feat / 8], m![$feat % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![$($rows)+, $feat / 4], m![$feat % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, $mean_vrf)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), $scale_vrf)
            .vector_widen_concat::<m![$($rows)+, $feat / 8], m![$feat % 8]>()
            .vector_final()
            .commit_trim::<m![$feat % 8]>()
            .commit()
    };
    ($tu:expr, $input:expr, $mean_vrf:expr, div $std_vrf:expr, cast_f32, [$($rows:tt)+], $feat:ident) => {
        $tu
            .begin($input)
            .fetch::<m![$($rows)+, $feat / 16], m![$feat % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![$($rows)+, $feat / 8], m![$feat % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![$($rows)+, $feat / 4], m![$feat % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, $mean_vrf)
            .vector_fp_div($std_vrf)
            .vector_widen_concat::<m![$($rows)+, $feat / 8], m![$feat % 8]>()
            .vector_final()
            .commit_trim::<m![$feat % 8]>()
            .commit()
    };
    ($tu:expr, $input:expr, $mean_vrf:expr, div $std_vrf:expr, f32, [$($rows:tt)+], [$($col:tt)+], $feat:ident) => {
        $tu
            .begin($input)
            .fetch::<m![$($rows)+, $($col)+ / 8], m![$feat % 8]>()
            .collect::<m![$($rows)+, $($col)+ / 8], m![$feat % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![$($rows)+, $($col)+ / 4], m![$feat % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, $mean_vrf)
            .vector_fp_div($std_vrf)
            .vector_widen_concat::<m![$($rows)+, $($col)+ / 8], m![$feat % 8]>()
            .vector_final()
            .commit_trim::<m![$feat % 8]>()
            .commit()
    };
}

/// Applies the LayerNorm affine transform (`x * gamma + beta`) in FP32, casts to BF16, and
/// commits into `$out_view`.
#[macro_export]
macro_rules! ve_affine_bf16 {
    ($tu:expr, $input:expr, $gamma:expr, $beta:expr, [$($rows:tt)+], $feat:ident, $out_view:expr) => {
        $tu
            .begin($input)
            .fetch::<m![$($rows)+, $feat / 8], m![$feat % 8]>()
            .collect::<m![$($rows)+, $feat / 8], m![$feat % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![$($rows)+, $feat / 4], m![$feat % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), $gamma)
            .vector_widen_concat::<m![$($rows)+, $feat / 8], m![$feat % 8]>()
            .vector_clip(ClipBinaryOpF32::Add, $beta)
            .vector_final()
            .cast::<bf16, m![$feat % 8 # 16]>()
            .commit_trim::<m![$feat % 8]>()
            .commit_view($out_view)
    };
}

/// Loads a tensor from DM into VRF with matching `fetch` and `collect` shapes.
#[macro_export]
macro_rules! ve_to_vrf {
    ($tu:expr, $input:expr, [$($outer:tt)+], [$($inner:tt)+]) => {
        $tu
            .begin($input)
            .fetch::<m![$($outer)+], m![$($inner)+]>()
            .collect::<m![$($outer)+], m![$($inner)+]>()
            .to_vrf()
    };
}

/// Standardizes each row by `(mean, std)` and applies LayerNorm scale `gamma` (and optional bias
/// `beta`) in a single VE pass.
#[macro_export]
macro_rules! ve_norm_affine {
    (
        $tu:expr, $input:expr, $mean_vrf:expr, $std_vrf:expr, gamma $gamma_vrf:expr,
        f32 -> bf16, [$($rows:tt)+], [$($col:tt)+], $feat:ident
    ) => {
        $tu
            .begin($input)
            .fetch::<m![$($rows)+, $($col)+ / 8], m![$feat % 8]>()
            .collect::<m![$($rows)+, $($col)+ / 8], m![$feat % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![$($rows)+, $($col)+ / 4], m![$feat % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, $mean_vrf)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), $gamma_vrf)
            .vector_fp_div($std_vrf)
            .vector_widen_concat::<m![$($rows)+, $($col)+ / 8], m![$feat % 8]>()
            .vector_final()
            .cast::<bf16, m![$feat % 8 # 16]>()
            .commit_trim::<m![$feat % 8]>()
            .commit()
    };
    (
        $tu:expr, $input:expr, $mean_vrf:expr, $std_vrf:expr, gamma $gamma_vrf:expr,
        f32 -> f32, [$($rows:tt)+], [$($col:tt)+], $feat:ident
    ) => {
        $tu
            .begin($input)
            .fetch::<m![$($rows)+, $($col)+ / 8], m![$feat % 8]>()
            .collect::<m![$($rows)+, $($col)+ / 8], m![$feat % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![$($rows)+, $($col)+ / 4], m![$feat % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, $mean_vrf)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), $gamma_vrf)
            .vector_fp_div($std_vrf)
            .vector_widen_concat::<m![$($rows)+, $($col)+ / 8], m![$feat % 8]>()
            .vector_final()
            .commit_trim::<m![$feat % 8]>()
            .commit()
    };
    (
        $tu:expr, $input:expr, $mean_vrf:expr, $std_vrf:expr, gamma $gamma_vrf:expr, beta $beta_vrf:expr,
        f32 -> bf16, [$($rows:tt)+], [$($col:tt)+], $feat:ident
    ) => {
        $tu
            .begin($input)
            .fetch::<m![$($rows)+, $($col)+ / 8], m![$feat % 8]>()
            .collect::<m![$($rows)+, $($col)+ / 8], m![$feat % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![$($rows)+, $($col)+ / 4], m![$feat % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, $mean_vrf)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), $gamma_vrf)
            .vector_fp_div($std_vrf)
            .vector_widen_concat::<m![$($rows)+, $($col)+ / 8], m![$feat % 8]>()
            .vector_clip(ClipBinaryOpF32::Add, $beta_vrf)
            .vector_final()
            .cast::<bf16, m![$feat % 8 # 16]>()
            .commit_trim::<m![$feat % 8]>()
            .commit()
    };
    (
        $tu:expr, $input:expr, $mean_vrf:expr, $std_vrf:expr, gamma $gamma_vrf:expr, beta $beta_vrf:expr,
        cast_f32 -> bf16, [$($rows:tt)+], [$($col:tt)+], $feat:ident
    ) => {
        $tu
            .begin($input)
            .fetch::<m![$($rows)+, $($col)+ / 16], m![$feat % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![$($rows)+, $($col)+ / 8], m![$feat % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![$($rows)+, $($col)+ / 4], m![$feat % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, $mean_vrf)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), $gamma_vrf)
            .vector_fp_div($std_vrf)
            .vector_widen_concat::<m![$($rows)+, $($col)+ / 8], m![$feat % 8]>()
            .vector_clip(ClipBinaryOpF32::Add, $beta_vrf)
            .vector_final()
            .cast::<bf16, m![$feat % 8 # 16]>()
            .commit_trim::<m![$feat % 8]>()
            .commit()
    };
    (
        $tu:expr, $input:expr, $mean_vrf:expr, $std_vrf:expr, gamma $gamma_vrf:expr, beta $beta_vrf:expr,
        f32 -> f32, [$($rows:tt)+], [$($col:tt)+], $feat:ident
    ) => {
        $tu
            .begin($input)
            .fetch::<m![$($rows)+, $($col)+ / 8], m![$feat % 8]>()
            .collect::<m![$($rows)+, $($col)+ / 8], m![$feat % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![$($rows)+, $($col)+ / 4], m![$feat % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, $mean_vrf)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), $gamma_vrf)
            .vector_fp_div($std_vrf)
            .vector_widen_concat::<m![$($rows)+, $($col)+ / 8], m![$feat % 8]>()
            .vector_clip(ClipBinaryOpF32::Add, $beta_vrf)
            .vector_final()
            .commit_trim::<m![$feat % 8]>()
            .commit()
    };
}

/// Casts an FP32 DM tensor to BF16 and commits.
#[macro_export]
macro_rules! ve_cast_bf16 {
    ($tu:expr, $input:expr, [$($rows:tt)+], $feat:ident) => {
        $tu
            .begin($input)
            .fetch::<m![$($rows)+, $feat / 8], m![$feat % 8]>()
            .collect::<m![$($rows)+, $feat / 8], m![$feat % 8]>()
            .cast::<bf16, m![$feat % 8 # 16]>()
            .commit_trim::<m![$feat % 8]>()
            .commit()
    };
}

/// Widens a BF16 DM tensor to FP32 and commits.
#[macro_export]
macro_rules! ve_widen_f32 {
    ($tu:expr, $input:expr, [$($rows:tt)+], [$($col:tt)+], $feat:ident) => {
        $tu
            .begin($input)
            .fetch::<m![$($rows)+, $($col)+ / 16], m![$feat % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![$($rows)+, $($col)+ / 8], m![$feat % 8]>()
            .commit_trim::<m![$feat % 8]>()
            .commit()
    };
}

/// Applies a single FP32 unary VE op to a 2D tile and commits in FP32.
#[macro_export]
macro_rules! ve_unary_f32 {
    ($tu:expr, $input:expr, $op:expr, f32, [$($rows:tt)+], [$($col:tt)+], $feat:ident) => {
        $tu
            .begin($input)
            .fetch::<m![$($rows)+, $($col)+ / 8], m![$feat % 8]>()
            .collect::<m![$($rows)+, $($col)+ / 8], m![$feat % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![$($rows)+, $($col)+ / 4], m![$feat % 4]>()
            .vector_fp_unary($op)
            .vector_widen_concat::<m![$($rows)+, $($col)+ / 8], m![$feat % 8]>()
            .vector_final()
            .commit_trim::<m![$feat % 8]>()
            .commit()
    };
    ($tu:expr, $input:expr, $op:expr, cast_f32, [$($rows:tt)+], [$($col:tt)+], $feat:ident) => {
        $tu
            .begin($input)
            .fetch::<m![$($rows)+, $($col)+ / 16], m![$feat % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![$($rows)+, $($col)+ / 8], m![$feat % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![$($rows)+, $($col)+ / 4], m![$feat % 4]>()
            .vector_fp_unary($op)
            .vector_widen_concat::<m![$($rows)+, $($col)+ / 8], m![$feat % 8]>()
            .vector_final()
            .commit_trim::<m![$feat % 8]>()
            .commit()
    };
}

/// Zips two FP32 tiles with a binary VE op, casts to BF16, and commits.
#[macro_export]
macro_rules! ve_zip_to_bf16 {
    ($tu:expr, $lhs:expr, $rhs:expr, $op:expr, $two:ident, [$($rows:tt)+], [$($col:tt)+], $feat:ident) => {
        $tu
            .begin_interleaved::<$two, _, _, _, _, _>($lhs, $rhs)
            .fetch::<m![$($rows)+, $($col)+ / 8, $two], m![$feat % 8]>()
            .collect::<m![$($rows)+, $($col)+ / 8, $two], m![$feat % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<$two, m![$($rows)+, $($col)+ / 8]>()
            .vector_narrow_split::<m![$($rows)+, $($col)+ / 4], m![$feat % 4]>()
            .vector_fp_zip($op)
            .vector_widen_concat::<m![$($rows)+, $($col)+ / 8], m![$feat % 8]>()
            .vector_final()
            .cast::<bf16, m![$feat % 8 # 16]>()
            .commit_trim::<m![$feat % 8]>()
            .commit()
    };
}

/// Adds a VRF bias to an FP32 2D tile, casts to BF16, and commits.
#[macro_export]
macro_rules! ve_add_bias_bf16 {
    ($tu:expr, $input:expr, $bias_vrf:expr, [$($rows:tt)+], [$($col:tt)+], $feat:ident) => {
        $tu
            .begin($input)
            .fetch::<m![$($rows)+, $($col)+ / 8], m![$feat % 8]>()
            .collect::<m![$($rows)+, $($col)+ / 8], m![$feat % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![$($rows)+, $($col)+ / 4], m![$feat % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, $bias_vrf)
            .vector_widen_concat::<m![$($rows)+, $($col)+ / 8], m![$feat % 8]>()
            .vector_final()
            .cast::<bf16, m![$feat % 8 # 16]>()
            .commit_trim::<m![$feat % 8]>()
            .commit()
    };
}
