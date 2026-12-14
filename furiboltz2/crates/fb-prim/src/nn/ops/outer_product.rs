//! Boltz-2's outer-product mean (`OuterProductMean` in `boltz/model/layers/outer_product_mean.py`): for each pair
//! `(i, j)`, `o[i, j] = Σ_m a[m, i] ⊗ b[m, j] / Σ_m mask[m, i] · mask[m, j]` over the MSA rows `m`.
//!
//! Each operand carries 32 projected channels and then 32 copies of its row mask ([`MaskedOperands`]), so the corner
//! block of the FP32 sums of [`OuterProduct`] is exactly the pair count.
use crate::nn::{Chip, Module};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// An operand of the outer product, `[Query, Operand, Msa]` with `Operand = 64`: `bf16(a · mask)` of 32 channels of one
/// half of the projection, then 32 copies of `bf16(0 · a + mask)`, MSA rows last, 128 at a time.
pub struct MaskedOperands<Cluster, Slice, Operand>(PhantomData<(Cluster, Slice, Operand)>);

impl<Cluster, Slice, Operand> MaskedOperands<Cluster, Slice, Operand> {
    pub fn new() -> Self {
        Self(PhantomData)
    }
}

/// The projection `p`, its row mask and which 32-channel half of `p` (0 for `a`, 1 for `b`).
impl<'x, Cluster, Slice, Msa, Query, Channels, Operand>
    Module<(
        &'x HbmTensor<bf16, Chip, m![Msa, Query, Channels]>,
        &'x HbmTensor<f32, Chip, m![Msa, Query, 1 # 8]>,
        usize,
    )> for MaskedOperands<Cluster, Slice, Operand>
where
    Cluster: M,
    Slice: M,
    Msa: AxisName,
    Query: AxisName,
    Channels: AxisName,
    Operand: AxisName,
{
    type Output = HbmTensor<bf16, Chip, m![Query, Operand, Msa]>;

    fn forward(
        &self,
        d: &mut Device,
        (p, mask, role): (
            &'x HbmTensor<bf16, Chip, m![Msa, Query, Channels]>,
            &'x HbmTensor<f32, Chip, m![Msa, Query, 1 # 8]>,
            usize,
        ),
    ) -> Self::Output {
        let mut output = HbmTensor::new();
        for tile in 0..Msa::SIZE / 128 {
            // Unused, but part of the kernel image these operands reproduce.
            let _tile = if Msa::SIZE == 128 { 0 } else { tile };
            let p = p
                .view()
                .tile::<m![Msa / 128], 1, m![1 # ({ m![Msa / 128] }), Msa % 128, Query, Channels]>(0)
                .tile::<m![Channels / 32], 1, m![1 # ({ m![Msa / 128] }), Msa % 128, Query, 1 # 4, Channels % 32]>(role);
            let p: DmTensor<bf16, Chip, Cluster, Slice, m![Msa % 128, Channels % 32]> =
                p.to_dm(&mut d.tdma);
            let m: DmTensor<f32, Chip, Cluster, Slice, m![Msa % 128, 1 # 8]> = mask
                .view()
                .tile::<m![Msa / 128], 1, m![1 # ({ m![Msa / 128] }), Msa % 128, Query, 1 # 8]>(0)
                .to_dm(&mut d.tdma);
            let wide = masked_operand::<Msa, Channels, Operand, _, _, _>(d, &p, &m);
            wide.view().to_hbm_view(
                &mut d.tdma,
                output
                    .view_mut()
                    .tile::<m![Msa / 128], 1, m![Query, Operand, 1 #{!} ({ m![Msa / 128] }), Msa % 128]>(0),
            );
        }
        output
    }
}

/// One tile of 128 MSA rows already in DM: the projection `p`, its row mask and which 32-channel half of `p` to use.
impl<'x, Cluster, Slice, Msa, Channels, Operand>
    Module<(
        &'x DmTensor<bf16, Chip, Cluster, Slice, m![Msa % 128, Channels]>,
        &'x DmTensor<f32, Chip, Cluster, Slice, m![Msa % 128, 1 # 8]>,
        usize,
    )> for MaskedOperands<Cluster, Slice, Operand>
where
    Cluster: M,
    Slice: M,
    Msa: AxisName,
    Channels: AxisName,
    Operand: AxisName,
{
    type Output = DmTensor<bf16, Chip, Cluster, Slice, m![Operand, Msa % 128]>;

    fn forward(
        &self,
        d: &mut Device,
        (p, mask, role): (
            &'x DmTensor<bf16, Chip, Cluster, Slice, m![Msa % 128, Channels]>,
            &'x DmTensor<f32, Chip, Cluster, Slice, m![Msa % 128, 1 # 8]>,
            usize,
        ),
    ) -> Self::Output {
        masked_operand::<Msa, Channels, Operand, _, _, _>(d, &(p, role), mask)
    }
}

/// The 32 channels of one half of a projection in DM, `[Msa % 128, Channels % 32]` of each slice.
trait OperandChannels<Cluster: M, Slice: M, Msa: AxisName, Channels: AxisName> {
    type Element: M;

    fn channels(&self) -> DmTensorView<'_, bf16, Chip, Cluster, Slice, Self::Element>;
}

impl<Cluster: M, Slice: M, Msa: AxisName, Channels: AxisName> OperandChannels<Cluster, Slice, Msa, Channels>
    for DmTensor<bf16, Chip, Cluster, Slice, m![Msa % 128, Channels % 32]>
{
    type Element = m![Msa % 128, Channels % 32];

    fn channels(&self) -> DmTensorView<'_, bf16, Chip, Cluster, Slice, Self::Element> {
        self.view()
    }
}

/// Half `role` of the whole projection `[Msa % 128, Channels]`, each pass reading its tile.
impl<Cluster: M, Slice: M, Msa: AxisName, Channels: AxisName> OperandChannels<Cluster, Slice, Msa, Channels>
    for (&DmTensor<bf16, Chip, Cluster, Slice, m![Msa % 128, Channels]>, usize)
{
    type Element = m![Msa % 128, 1 # 4, Channels % 32];

    fn channels(&self) -> DmTensorView<'_, bf16, Chip, Cluster, Slice, Self::Element> {
        self.0
            .view()
            .tile::<m![Channels / 32], 1, m![Msa % 128, 1 # 4, Channels % 32]>(self.1)
    }
}

/// `[bf16(a · mask) | bf16(0 · a + mask)]` of one tile of 128 MSA rows, each half transposed to `[32, Msa % 128]` and
/// copied into its place in the operand.
fn masked_operand<Msa, Channels, Operand, Cluster, Slice, Source>(
    d: &mut Device,
    p: &Source,
    m: &DmTensor<f32, Chip, Cluster, Slice, m![Msa % 128, 1 # 8]>,
) -> DmTensor<bf16, Chip, Cluster, Slice, m![Operand, Msa % 128]>
where
    Msa: AxisName,
    Channels: AxisName,
    Operand: AxisName,
    Cluster: M,
    Slice: M,
    Source: OperandChannels<Cluster, Slice, Msa, Channels>,
{
    let mv: VrfTensor<f32, Chip, Cluster, Slice, m![Msa % 128, 1 # 8]> = d
        .sub
        .begin(m.view())
        .fetch::<m![Msa % 128], m![1 # 8]>()
        .collect::<m![Msa % 128], m![1 # 8]>()
        .to_vrf();
    let mut wide: DmTensor<bf16, Chip, Cluster, Slice, m![Operand, Msa % 128]> = DmTensor::new();
    for part in 0..2 {
        let read = p.channels();
        let x: DmTensor<bf16, Chip, Cluster, Slice, m![Msa % 128, Channels % 32]> = if part == 0 {
            d.main
                .begin(read)
                .fetch::<m![Msa % 128, Channels % 32 / 16], m![Channels % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![Msa % 128, Channels % 32 / 8], m![Channels % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Msa % 128, Channels % 32 / 4], m![Channels % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &mv)
                .vector_widen_concat::<m![Msa % 128, Channels % 32 / 8], m![Channels % 8]>()
                .vector_final()
                .cast::<bf16, m![Channels % 8 # 16]>()
                .commit_trim::<m![Channels % 8]>()
                .commit()
        } else {
            d.main
                .begin(read)
                .fetch::<m![Msa % 128, Channels % 32 / 16], m![Channels % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![Msa % 128, Channels % 32 / 8], m![Channels % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Msa % 128, Channels % 32 / 4], m![Channels % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 0f32)
                .vector_fp_binary(FpBinaryOp::AddF, &mv)
                .vector_widen_concat::<m![Msa % 128, Channels % 32 / 8], m![Channels % 8]>()
                .vector_final()
                .cast::<bf16, m![Channels % 8 # 16]>()
                .commit_trim::<m![Channels % 8]>()
                .commit()
        };
        let x: DmTensor<bf16, Chip, Cluster, Slice, m![Channels % 32, Msa % 128]> = d
            .main
            .begin(x.view())
            .fetch::<m![Msa % 128 / 4, Channels % 32 / 16, Msa % 4], m![Channels % 16]>()
            .collect::<m![Msa % 128 / 4, Channels % 32 / 16, Msa % 4], m![Channels % 16]>()
            .transpose::<m![Msa % 128 / 4, Channels % 32], m![Msa % 4 # 16]>()
            .commit_trim::<m![Msa % 4]>()
            .commit();
        // SAFETY: 32 channels and the 32 operand rows of one half lay out alike.
        unsafe {
            x.view()
                .reshape::<Chip, Cluster, Slice, m![Operand % 32, Msa % 128]>()
        }
        .to_dm_view(
            &mut d.tdma,
            wide.view_mut()
                .tile::<m![Operand / 32], 1, m![1 #{!} 2, Operand % 32, Msa % 128]>(part),
        );
    }
    wide
}

/// The outer-product mean of every pair: `left` stays in DM, each partner's operand is broadcast into the tensor
/// registers by the switch, and one contraction over the MSA rows gives the FP32 sums of a `[64, 64]` block.
pub struct OuterProduct<Cluster, Slice, Partner, Right, Product>(
    PhantomData<(Cluster, Slice, Partner, Right, Product)>,
);

impl<Cluster, Slice, Partner, Right, Product>
    OuterProduct<Cluster, Slice, Partner, Right, Product>
{
    pub fn new() -> Self {
        Self(PhantomData)
    }
}

/// `o = bf16(f32(bf16(s[c, d])) / max(s[32 + c, 32 + d], 1))` for the 32 × 32 value channels `c, d` of each pair:
/// the raw sum rounds to BF16 once, then the quotient by the pair count rounds once more.
impl<'x, Cluster, Slice, Query, Partner, Left, Right, Msa, Product>
    Module<(
        &'x HbmTensor<bf16, Chip, m![Query, Left, Msa]>,
        &'x HbmTensor<bf16, Chip, m![Query, Left, Msa]>,
    )> for OuterProduct<Cluster, Slice, Partner, Right, Product>
where
    Cluster: M,
    Slice: M,
    Query: AxisName,
    Partner: AxisName,
    Left: AxisName,
    Right: AxisName,
    Msa: AxisName,
    Product: AxisName,
{
    type Output = HbmTensor<bf16, Chip, m![Query, Partner, Product]>;

    fn forward(
        &self,
        d: &mut Device,
        (a, b): (
            &'x HbmTensor<bf16, Chip, m![Query, Left, Msa]>,
            &'x HbmTensor<bf16, Chip, m![Query, Left, Msa]>,
        ),
    ) -> Self::Output {
        let left: DmTensor<bf16, Chip, Cluster, Slice, m![Left, Msa]> = a.to_dm(&mut d.tdma);
        let mut output = HbmTensor::new();
        for j in 0..Partner::SIZE {
            // SAFETY: the right operand is the same `[token, channel, row]` tensor under partner names.
            let bv = unsafe { b.view().reshape::<Chip, m![Partner, Right, Msa]>() }
                .tile::<m![Partner], 1, m![1 # ({ m![Partner] }), Right, Msa]>(j);
            let part: DmTensor<bf16, Chip, Cluster, m![Right % 8, Right / 8, Query % 4], m![Msa]> =
                bv.to_dm(&mut d.tdma);
            let bt: TrfTensor<bf16, Chip, Cluster, Slice, m![Right % 8], m![Right / 8, Msa]> = d
                .sub
                .begin(part.view())
                .fetch::<m![1], m![Msa]>()
                .switch::<Slice, m![Right % 8, Right / 8]>(SwitchConfig::Broadcast1 {
                    slice1: 64,
                    slice0: 4,
                })
                .collect::<m![Right % 8, Right / 8, Msa / 16], m![Msa % 16]>()
                .to_trf();
            let sum: DmTensor<f32, Chip, Cluster, Slice, m![Left, Right]> = d
                .main
                .begin(left.view())
                .fetch::<m![Left, Msa / 16], m![Msa % 16]>()
                .collect::<m![Left, Msa / 16], m![Msa % 16]>()
                .contract_outer::<m![Left, Msa / 32, Right / 8], m![Msa % 32], _, _, _>(&bt)
                .contract_packet::<m![1]>()
                .contract_time::<m![Left, Right / 8]>()
                .contract_lane::<m![Left, Right / 8], m![Right % 8]>(LaneMode::Interleaved)
                .commit_trim::<m![Right % 8]>()
                .commit();
            let count = sum
                .view()
                .tile::<m![Left / 32], 1, m![1 # 2, Left % 32, Right]>(1)
                .tile::<m![Right / 32], 1, m![1 # 2, Left % 32, 1 # 2, Right % 32]>(1);
            let count: DmTensor<f32, Chip, Cluster, Slice, m![Left % 32, Right % 32]> = d
                .main
                .begin(count)
                .fetch::<m![Left % 32, Right % 32 / 8], m![Right % 8]>()
                .collect::<m![Left % 32, Right % 32 / 8], m![Right % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Left % 32, Right % 32 / 4], m![Right % 4]>()
                .vector_widen_concat::<m![Left % 32, Right % 32 / 8], m![Right % 8]>()
                .vector_clip(ClipBinaryOpF32::Max, 1f32)
                .vector_final()
                .commit_trim::<m![Right % 8]>()
                .commit();
            let count: VrfTensor<f32, Chip, Cluster, Slice, m![Left % 32, Right % 32]> = d
                .sub
                .begin(count.view())
                .fetch::<m![Left % 32, Right % 32 / 8], m![Right % 8]>()
                .collect::<m![Left % 32, Right % 32 / 8], m![Right % 8]>()
                .to_vrf();
            let raw = sum
                .view()
                .tile::<m![Left / 32], 1, m![1 # 2, Left % 32, Right]>(0)
                .tile::<m![Right / 32], 1, m![1 # 2, Left % 32, 1 # 2, Right % 32]>(0);
            let raw: DmTensor<bf16, Chip, Cluster, Slice, m![Left % 32, Right % 32]> = d
                .main
                .begin(raw)
                .fetch::<m![Left % 32, Right % 32 / 8], m![Right % 8]>()
                .collect::<m![Left % 32, Right % 32 / 8], m![Right % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .cast::<bf16, m![Right % 8 # 16]>()
                .commit_trim::<m![Right % 8]>()
                .commit();
            let y: DmTensor<bf16, Chip, Cluster, Slice, m![Left % 32, Right % 32]> = d
                .main
                .begin(raw.view())
                .fetch::<m![Left % 32, Right % 32 / 16], m![Right % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![Left % 32, Right % 32 / 8], m![Right % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Left % 32, Right % 32 / 4], m![Right % 4]>()
                .vector_fp_div(&count)
                .vector_widen_concat::<m![Left % 32, Right % 32 / 8], m![Right % 8]>()
                .vector_final()
                .cast::<bf16, m![Right % 8 # 16]>()
                .commit_trim::<m![Right % 8]>()
                .commit();
            // SAFETY: the 32 × 32 values of a pair lay out as its `Product` features.
            unsafe { y.view().reshape::<Chip, Cluster, Slice, m![Product]>() }.to_hbm_view(
                &mut d.tdma,
                output
                    .view_mut()
                    .tile::<m![Partner], 1, m![Query, 1 #{!} ({ m![Partner] }), Product]>(j),
            );
        }
        output
    }
}
