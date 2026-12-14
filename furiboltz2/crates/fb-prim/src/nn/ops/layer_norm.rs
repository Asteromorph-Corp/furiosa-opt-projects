//! LayerNorm over the features of each row: `(x - mean(x)) / sqrt(var(x) + epsilon) * weight + bias`, with
//! FP32 statistics and one rounding to BF16 at the end.
use super::{Half, Lanes, Narrow, Spread, Time, registers};
use crate::nn::{AllClusters, AllSlices, Chip, Module};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// `torch.nn.LayerNorm`'s default epsilon.
const EPSILON: f32 = 1e-5;

pub(crate) type Statistic<Cluster, Slice, Rows> =
    DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, 1 # 8]>;

pub(crate) type RowRegisters<Cluster, Slice, Rows> =
    VrfTensor<f32, Chip, Cluster, Slice, m![{ Rows }, 1 # 8]>;

pub(crate) type FeatureRegisters<Cluster, Slice, Features> =
    VrfTensor<f32, Chip, Cluster, Slice, m![Features]>;

/// LayerNorm with its weight and bias staged as `Parameters`, rounding in the order `Order` names.
pub struct LayerNorm<Parameters, Order> {
    parameters: Parameters,
    order: PhantomData<Order>,
}

impl<Parameters, Order> LayerNorm<Parameters, Order> {
    pub fn new(parameters: Parameters) -> Self {
        Self {
            parameters,
            order: PhantomData,
        }
    }
}

/// `bf16(normalize(x))` of each row, with `mean` and the per-row scale from FP32 passes over the row.
impl<'x, Parameters, Order, Features, Cluster, Slice, Rows>
    Module<&'x Spread<f32, Cluster, Slice, Rows, m![Features]>> for LayerNorm<Parameters, Order>
where
    Parameters: NormParameters<Cluster, Slice, Features>,
    Order: Rounding,
    Features: AxisName,
    Cluster: M,
    Slice: M,
    Rows: M,
{
    type Output = Spread<bf16, Cluster, Slice, Rows, m![Features]>;

    fn forward(
        &self,
        device: &mut Device,
        rows: &'x Spread<f32, Cluster, Slice, Rows, m![Features]>,
    ) -> Self::Output {
        let mean = mean(device, rows);
        let mean = registers::<Rows, m![1 # 8], _, _, _, _>(device, mean.view());
        let squares = squared_deviation(device, rows, &mean);
        let scale = Order::scale::<Features, _, _, _>(device, &squares);
        let scale = registers::<Rows, m![1 # 8], _, _, _, _>(device, scale.view());
        let (weight, bias) = self.parameters.registers(device);
        Order::normalize(device, rows, &mean, &scale, &weight, &bias)
    }
}

/// A LayerNorm's weight and bias in DM, read into each slice's vector registers when a pass needs them.
pub trait NormParameters<Cluster: M, Slice: M, Features: AxisName> {
    fn weight(&self, device: &mut Device) -> FeatureRegisters<Cluster, Slice, Features>;

    fn bias(&self, device: &mut Device) -> FeatureRegisters<Cluster, Slice, Features>;

    fn registers(
        &self,
        device: &mut Device,
    ) -> (
        FeatureRegisters<Cluster, Slice, Features>,
        FeatureRegisters<Cluster, Slice, Features>,
    ) {
        let weight = self.weight(device);
        (weight, self.bias(device))
    }
}

/// A LayerNorm's weight and bias in HBM, as a kernel receives them.
pub trait NormWeights<Cluster: M, Slice: M, Features: AxisName> {
    type Staged: NormParameters<Cluster, Slice, Features>;

    fn stage(self, device: &mut Device) -> Self::Staged;
}

/// Weight and bias as two FP32 vectors in DM.
pub struct Separate<Cluster: M, Slice: M, Features: AxisName> {
    weight: DmTensor<f32, Chip, Cluster, Slice, m![Features]>,
    bias: DmTensor<f32, Chip, Cluster, Slice, m![Features]>,
}

/// Each vector lands under anonymous broadcasts of all clusters and slices, then a relabel names it: 0.10.0 refuses
/// a broadcast DMA straight into a mapping with padded slices.
impl<'w, Cluster: M, Slice: M, Features: AxisName> NormWeights<Cluster, Slice, Features>
    for (
        &'w HbmTensor<f32, Chip, m![Features]>,
        &'w HbmTensor<f32, Chip, m![Features]>,
    )
{
    type Staged = Separate<Cluster, Slice, Features>;

    fn stage(self, device: &mut Device) -> Self::Staged {
        let (weight, bias) = self;
        Separate {
            weight: broadcast(device, weight),
            bias: broadcast(device, bias),
        }
    }
}

impl<Cluster: M, Slice: M, Features: AxisName> Separate<Cluster, Slice, Features> {
    pub fn new(
        weight: DmTensor<f32, Chip, Cluster, Slice, m![Features]>,
        bias: DmTensor<f32, Chip, Cluster, Slice, m![Features]>,
    ) -> Self {
        Self { weight, bias }
    }
}

/// An FP32 vector copied into the DM of every slice of the chip, then named by `Cluster` and `Slice`.
fn broadcast<Cluster: M, Slice: M, Features: AxisName>(
    device: &mut Device,
    vector: &HbmTensor<f32, Chip, m![Features]>,
) -> DmTensor<f32, Chip, Cluster, Slice, m![Features]> {
    let everywhere = vector.to_dm::<AllClusters, AllSlices, m![Features]>(&mut device.tdma);
    // SAFETY: each slice holds the whole vector under both names.
    unsafe { everywhere.reshape() }
}

impl<Cluster: M, Slice: M, Features: AxisName> NormParameters<Cluster, Slice, Features>
    for Separate<Cluster, Slice, Features>
{
    fn weight(&self, device: &mut Device) -> FeatureRegisters<Cluster, Slice, Features> {
        registers::<m![Features / 8], Lanes<Features>, _, _, _, _>(device, self.weight.view())
    }

    fn bias(&self, device: &mut Device) -> FeatureRegisters<Cluster, Slice, Features> {
        registers::<m![Features / 8], Lanes<Features>, _, _, _, _>(device, self.bias.view())
    }
}

/// Weight and bias packed in one FP32 tensor `[Pack, Features]` in DM, the weight first.
pub struct Packed<Cluster: M, Slice: M, Pack: AxisName, Features: AxisName> {
    parameters: DmTensor<f32, Chip, Cluster, Slice, m![Pack, Features]>,
}

impl<Cluster: M, Slice: M, Pack: AxisName, Features: AxisName> Packed<Cluster, Slice, Pack, Features> {
    pub fn new(parameters: DmTensor<f32, Chip, Cluster, Slice, m![Pack, Features]>) -> Self {
        Self { parameters }
    }
}

impl<Cluster: M, Slice: M, Pack: AxisName, Features: AxisName> NormWeights<Cluster, Slice, Features>
    for &HbmTensor<f32, Chip, m![Pack, Features]>
{
    type Staged = Packed<Cluster, Slice, Pack, Features>;

    fn stage(self, device: &mut Device) -> Self::Staged {
        Packed {
            parameters: self.to_dm(&mut device.tdma),
        }
    }
}

impl<Cluster: M, Slice: M, Pack: AxisName, Features: AxisName>
    NormParameters<Cluster, Slice, Features> for Packed<Cluster, Slice, Pack, Features>
{
    fn weight(&self, device: &mut Device) -> FeatureRegisters<Cluster, Slice, Features> {
        (&self.parameters).weight(device)
    }

    fn bias(&self, device: &mut Device) -> FeatureRegisters<Cluster, Slice, Features> {
        (&self.parameters).bias(device)
    }
}

/// A packed `[Pack, Features]` weight and bias already in DM, borrowed by several LayerNorms.
impl<Cluster: M, Slice: M, Pack: AxisName, Features: AxisName> NormParameters<Cluster, Slice, Features>
    for &DmTensor<f32, Chip, Cluster, Slice, m![Pack, Features]>
{
    fn weight(&self, device: &mut Device) -> FeatureRegisters<Cluster, Slice, Features> {
        let weight = self.view().tile::<m![Pack], 1, m![1 # Pack, Features]>(0);
        registers::<m![Features / 8], Lanes<Features>, _, _, _, _>(device, weight)
    }

    fn bias(&self, device: &mut Device) -> FeatureRegisters<Cluster, Slice, Features> {
        let bias = self.view().tile::<m![Pack], 1, m![1 # Pack, Features]>(1);
        registers::<m![Features / 8], Lanes<Features>, _, _, _, _>(device, bias)
    }
}

/// Where a LayerNorm rounds: the per-row scale it takes from the variance, and the order of its products.
pub trait Rounding {
    fn scale<Features: AxisName, Cluster: M, Slice: M, Rows: M>(
        device: &mut Device,
        squares: &Statistic<Cluster, Slice, Rows>,
    ) -> Statistic<Cluster, Slice, Rows>;

    fn normalize<Features: AxisName, Cluster: M, Slice: M, Rows: M>(
        device: &mut Device,
        rows: &Spread<f32, Cluster, Slice, Rows, m![Features]>,
        mean: &RowRegisters<Cluster, Slice, Rows>,
        scale: &RowRegisters<Cluster, Slice, Rows>,
        weight: &FeatureRegisters<Cluster, Slice, Features>,
        bias: &FeatureRegisters<Cluster, Slice, Features>,
    ) -> Spread<bf16, Cluster, Slice, Rows, m![Features]>;
}

macro_rules! ve_row_pass {
    (@tail $stream:expr; [ $( .$op:ident $(::< $($ot:ty),+ >)? ( $($oa:expr),* $(,)? ) )* ]; => vrf($sub:expr)) => {
        $stream
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            $( .$op $(::< $($ot),+ >)? ( $($oa),* ) )*
            .vector_final()
            .to_vrf($sub)
    };
    (@tail $stream:expr; [ $( .$op:ident $(::< $($ot:ty),+ >)? ( $($oa:expr),* $(,)? ) )* ]; => commit($trim:ty)) => {
        $stream
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            $( .$op $(::< $($ot),+ >)? ( $($oa),* ) )*
            .vector_final()
            .commit_trim::<$trim>()
            .commit()
    };
    (@tail $stream:expr; [ $( .$op:ident $(::< $($ot:ty),+ >)? ( $($oa:expr),* $(,)? ) )* ]; => bf16($cast:ty, $trim:ty)) => {
        $stream
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            $( .$op $(::< $($ot),+ >)? ( $($oa),* ) )*
            .vector_final()
            .cast::<bf16, $cast>()
            .commit_trim::<$trim>()
            .commit()
    };
    (@tail $stream:expr; [ $( .$op:ident $(::< $($ot:ty),+ >)? ( $($oa:expr),* $(,)? ) )* ]; => bf16_into($cast:ty, $trim:ty, $dst:expr)) => {
        $stream
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            $( .$op $(::< $($ot),+ >)? ( $($oa),* ) )*
            .vector_final()
            .cast::<bf16, $cast>()
            .commit_trim::<$trim>()
            .commit_view($dst)
    };

    ($ctx:expr, $src:expr, fetch($ft:ty, $fp:ty) => collect($ct:ty, $cp:ty); $( .$op:ident $(::< $($ot:ty),+ >)? ( $($oa:expr),* $(,)? ) )*; => $($tail:tt)+) => {
        ve_row_pass!(@tail
            $ctx.begin($src)
                .fetch::<$ft, $fp>()
                .collect::<$ct, $cp>();
            [ $( .$op $(::< $($ot),+ >)? ( $($oa),* ) )* ];
            => $($tail)+
        )
    };
    ($ctx:expr, $src:expr, widened($ft:ty, $fp:ty) => collect($ct:ty, $cp:ty); $( .$op:ident $(::< $($ot:ty),+ >)? ( $($oa:expr),* $(,)? ) )*; => $($tail:tt)+) => {
        ve_row_pass!(@tail
            $ctx.begin($src)
                .fetch::<$ft, $fp>()
                .fetch_cast::<f32>()
                .collect::<$ct, $cp>();
            [ $( .$op $(::< $($ot),+ >)? ( $($oa),* ) )* ];
            => $($tail)+
        )
    };
}

macro_rules! ve_stat_pass {
    ($ctx:expr, $src:expr, $rows:ty; $( .$op:ident ( $($oa:expr),* $(,)? ) )*; => commit) => {
        $ctx
            .begin($src)
            .fetch::<$rows, m![1 # 8]>()
            .collect::<$rows, m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            $( .$op ( $($oa),* ) )*
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit()
    };
    ($ctx:expr, $src:expr, $rows:ty; $( .$op:ident ( $($oa:expr),* $(,)? ) )*; => vrf($sub:expr)) => {
        $ctx
            .begin($src)
            .fetch::<$rows, m![1 # 8]>()
            .collect::<$rows, m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            $( .$op ( $($oa),* ) )*
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf($sub)
    };
}

/// `Order`'s normalization with the output left in FP32, without the final rounding to BF16.
pub struct Unrounded<Order>(PhantomData<Order>);

/// An order whose last pass can commit its FP32 result instead of rounding it.
pub trait KeepsFp32: Rounding {
    fn normalize_unrounded<Features: AxisName, Cluster: M, Slice: M, Rows: M>(
        device: &mut Device,
        rows: &Spread<f32, Cluster, Slice, Rows, m![Features]>,
        mean: &RowRegisters<Cluster, Slice, Rows>,
        scale: &RowRegisters<Cluster, Slice, Rows>,
        weight: &FeatureRegisters<Cluster, Slice, Features>,
        bias: &FeatureRegisters<Cluster, Slice, Features>,
    ) -> Spread<f32, Cluster, Slice, Rows, m![Features]>;
}

macro_rules! impl_norm_order {
    ($order:ident, scale = $scale_fn:ident, single($mean:ident, $scale:ident, $weight:ident, $bias:ident) => $( .$op:ident ( $($oa:expr),* ) )+) => {
        impl Rounding for $order {
            fn scale<Features: AxisName, Cluster: M, Slice: M, Rows: M>(
                device: &mut Device,
                squares: &Statistic<Cluster, Slice, Rows>,
            ) -> Statistic<Cluster, Slice, Rows> {
                $scale_fn::<Features, _, _, _>(device, squares)
            }

            fn normalize<Features: AxisName, Cluster: M, Slice: M, Rows: M>(
                device: &mut Device,
                rows: &Spread<f32, Cluster, Slice, Rows, m![Features]>,
                $mean: &RowRegisters<Cluster, Slice, Rows>,
                $scale: &RowRegisters<Cluster, Slice, Rows>,
                $weight: &FeatureRegisters<Cluster, Slice, Features>,
                $bias: &FeatureRegisters<Cluster, Slice, Features>,
            ) -> Spread<bf16, Cluster, Slice, Rows, m![Features]> {
                ve_row_pass!(
                    device.main,
                    rows.view(),
                    fetch(Time<Rows, Features>, Lanes<Features>) => collect(Time<Rows, Features>, Lanes<Features>);
                    .vector_narrow_split::<Narrow<Rows, Features>, Half<Features>>()
                    $( .$op ( $($oa),* ) )+
                    .vector_widen_concat::<Time<Rows, Features>, Lanes<Features>>()
                    .vector_clip(ClipBinaryOpF32::Add, $bias);
                    => bf16(m![Features % 8 # 16], Lanes<Features>)
                )
            }
        }

        impl KeepsFp32 for $order {
            fn normalize_unrounded<Features: AxisName, Cluster: M, Slice: M, Rows: M>(
                device: &mut Device,
                rows: &Spread<f32, Cluster, Slice, Rows, m![Features]>,
                $mean: &RowRegisters<Cluster, Slice, Rows>,
                $scale: &RowRegisters<Cluster, Slice, Rows>,
                $weight: &FeatureRegisters<Cluster, Slice, Features>,
                $bias: &FeatureRegisters<Cluster, Slice, Features>,
            ) -> Spread<f32, Cluster, Slice, Rows, m![Features]> {
                ve_row_pass!(
                    device.main,
                    rows.view(),
                    fetch(Time<Rows, Features>, Lanes<Features>) => collect(Time<Rows, Features>, Lanes<Features>);
                    .vector_narrow_split::<Narrow<Rows, Features>, Half<Features>>()
                    $( .$op ( $($oa),* ) )+
                    .vector_widen_concat::<Time<Rows, Features>, Lanes<Features>>()
                    .vector_clip(ClipBinaryOpF32::Add, $bias);
                    => commit(Lanes<Features>)
                )
            }
        }
    };

    ($order:ident, scale = $scale_fn:ident, two_pass($mean:ident, $scale:ident) => $( .$op:ident ( $($oa:expr),* ) )+) => {
        impl Rounding for $order {
            fn scale<Features: AxisName, Cluster: M, Slice: M, Rows: M>(
                device: &mut Device,
                squares: &Statistic<Cluster, Slice, Rows>,
            ) -> Statistic<Cluster, Slice, Rows> {
                $scale_fn::<Features, _, _, _>(device, squares)
            }

            fn normalize<Features: AxisName, Cluster: M, Slice: M, Rows: M>(
                device: &mut Device,
                rows: &Spread<f32, Cluster, Slice, Rows, m![Features]>,
                $mean: &RowRegisters<Cluster, Slice, Rows>,
                $scale: &RowRegisters<Cluster, Slice, Rows>,
                weight: &FeatureRegisters<Cluster, Slice, Features>,
                bias: &FeatureRegisters<Cluster, Slice, Features>,
            ) -> Spread<bf16, Cluster, Slice, Rows, m![Features]> {
                let standardized: Spread<f32, Cluster, Slice, Rows, m![Features]> = ve_row_pass!(
                    device.main,
                    rows.view(),
                    fetch(Time<Rows, Features>, Lanes<Features>) => collect(Time<Rows, Features>, Lanes<Features>);
                    .vector_narrow_split::<Narrow<Rows, Features>, Half<Features>>()
                    $( .$op ( $($oa),* ) )+
                    .vector_widen_concat::<Time<Rows, Features>, Lanes<Features>>();
                    => commit(Lanes<Features>)
                );
                ve_row_pass!(
                    device.main,
                    standardized.view(),
                    fetch(Time<Rows, Features>, Lanes<Features>) => collect(Time<Rows, Features>, Lanes<Features>);
                    .vector_narrow_split::<Narrow<Rows, Features>, Half<Features>>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), weight)
                    .vector_widen_concat::<Time<Rows, Features>, Lanes<Features>>()
                    .vector_clip(ClipBinaryOpF32::Add, bias);
                    => bf16(m![Features % 8 # 16], Lanes<Features>)
                )
            }
        }

        impl KeepsFp32 for $order {
            fn normalize_unrounded<Features: AxisName, Cluster: M, Slice: M, Rows: M>(
                device: &mut Device,
                rows: &Spread<f32, Cluster, Slice, Rows, m![Features]>,
                $mean: &RowRegisters<Cluster, Slice, Rows>,
                $scale: &RowRegisters<Cluster, Slice, Rows>,
                weight: &FeatureRegisters<Cluster, Slice, Features>,
                bias: &FeatureRegisters<Cluster, Slice, Features>,
            ) -> Spread<f32, Cluster, Slice, Rows, m![Features]> {
                let standardized: Spread<f32, Cluster, Slice, Rows, m![Features]> = ve_row_pass!(
                    device.main,
                    rows.view(),
                    fetch(Time<Rows, Features>, Lanes<Features>) => collect(Time<Rows, Features>, Lanes<Features>);
                    .vector_narrow_split::<Narrow<Rows, Features>, Half<Features>>()
                    $( .$op ( $($oa),* ) )+
                    .vector_widen_concat::<Time<Rows, Features>, Lanes<Features>>();
                    => commit(Lanes<Features>)
                );
                ve_row_pass!(
                    device.main,
                    standardized.view(),
                    fetch(Time<Rows, Features>, Lanes<Features>) => collect(Time<Rows, Features>, Lanes<Features>);
                    .vector_narrow_split::<Narrow<Rows, Features>, Half<Features>>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), weight)
                    .vector_widen_concat::<Time<Rows, Features>, Lanes<Features>>()
                    .vector_clip(ClipBinaryOpF32::Add, bias);
                    => commit(Lanes<Features>)
                )
            }
        }
    };
}

/// `bf16((x - mean) * weight / deviation + bias)` with `deviation = sqrt(s / N + epsilon)`, in FP32.
pub struct Divided;

impl_norm_order!(
    Divided,
    scale = deviation,
    single(mean, deviation, weight, bias) =>
        .vector_fp_binary(FpBinaryOp::SubF, mean)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), weight)
        .vector_fp_div(deviation)
);

/// `bf16(((x - mean) * reciprocal) * weight + bias)`, the first product kept in FP32 DM: torch's order under autocast.
pub struct ScaledFirst;

impl_norm_order!(
    ScaledFirst,
    scale = reciprocal_deviation,
    two_pass(mean, reciprocal) =>
        .vector_fp_binary(FpBinaryOp::SubF, mean)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), reciprocal)
);

/// `bf16(((x - mean) / deviation) * weight + bias)`, the quotient kept in FP32 DM: PyTorch's LayerNorm order.
pub struct DividedFirst;

impl_norm_order!(
    DividedFirst,
    scale = deviation,
    two_pass(mean, deviation) =>
        .vector_fp_binary(FpBinaryOp::SubF, mean)
        .vector_fp_div(deviation)
);

/// A weight and a bias still in HBM, copied into DM when the normalization needs them, after its statistics.
pub struct Direct<'w, Features: AxisName> {
    pub weight: &'w HbmTensor<f32, Chip, m![Features]>,
    pub bias: &'w HbmTensor<f32, Chip, m![Features]>,
}

impl<Features: AxisName> Clone for Direct<'_, Features> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Features: AxisName> Copy for Direct<'_, Features> {}

impl<Cluster: M, Slice: M, Features: AxisName> NormWeights<Cluster, Slice, Features>
    for Direct<'_, Features>
{
    type Staged = Separate<Cluster, Slice, Features>;

    fn stage(self, device: &mut Device) -> Self::Staged {
        Separate {
            weight: self.weight.to_dm(&mut device.tdma),
            bias: self.bias.to_dm(&mut device.tdma),
        }
    }
}

/// `normalize(x)` of each row in FP32; the weight and bias stage between the statistics and the normalization.
impl<'x, Weights, Order, Features, Cluster, Slice, Rows>
    Module<&'x Spread<f32, Cluster, Slice, Rows, m![Features]>>
    for LayerNorm<Weights, Unrounded<Order>>
where
    Weights: NormWeights<Cluster, Slice, Features> + Copy,
    Order: KeepsFp32,
    Features: AxisName,
    Cluster: M,
    Slice: M,
    Rows: M,
{
    type Output = Spread<f32, Cluster, Slice, Rows, m![Features]>;

    fn forward(
        &self,
        device: &mut Device,
        rows: &'x Spread<f32, Cluster, Slice, Rows, m![Features]>,
    ) -> Self::Output {
        let mean = mean(device, rows);
        let mean = registers::<Rows, m![1 # 8], _, _, _, _>(device, mean.view());
        let squares = squared_deviation(device, rows, &mean);
        let scale = Order::scale::<Features, _, _, _>(device, &squares);
        let scale = registers::<Rows, m![1 # 8], _, _, _, _>(device, scale.view());
        let parameters = self.parameters.stage(device);
        let weight = parameters.weight(device);
        let bias = parameters.bias(device);
        Order::normalize_unrounded(device, rows, &mean, &scale, &weight, &bias)
    }
}

/// `sum(x / N)` over the `N` features of each row, accumulated in FP32.
pub(crate) fn mean<Features: AxisName, Cluster: M, Slice: M, Rows: M>(
    device: &mut Device,
    rows: &Spread<f32, Cluster, Slice, Rows, m![Features]>,
) -> Statistic<Cluster, Slice, Rows> {
    ve_row_pass!(
        device.main,
        rows.view(),
        fetch(Time<Rows, Features>, Lanes<Features>) => collect(Time<Rows, Features>, Lanes<Features>);
        .vector_narrow_split::<Narrow<Rows, Features>, Half<Features>>()
        .vector_fp_binary(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            const { 1.0f32 / Features::SIZE as f32 },
        )
        .vector_intra_slice_reduce::<Features, Rows, m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>();
        => commit(m![1 # 8])
    )
}

/// `sum((x - mean)²)` over the features of each row, accumulated in FP32, `mean` held in the registers.
pub(crate) fn squared_deviation<Features: AxisName, Cluster: M, Slice: M, Rows: M>(
    device: &mut Device,
    rows: &Spread<f32, Cluster, Slice, Rows, m![Features]>,
    mean: &RowRegisters<Cluster, Slice, Rows>,
) -> Statistic<Cluster, Slice, Rows> {
    ve_row_pass!(
        device.main,
        rows.view(),
        fetch(Time<Rows, Features>, Lanes<Features>) => collect(Time<Rows, Features>, Lanes<Features>);
        .vector_narrow_split::<Narrow<Rows, Features>, Half<Features>>()
        .vector_fp_binary(FpBinaryOp::SubF, mean)
        .vector_fp_binary_with_mode(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            BinaryArgMode::Mode00,
            0.0f32,
        )
        .vector_intra_slice_reduce::<Features, Rows, m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>();
        => commit(m![1 # 8])
    )
}

/// `sqrt(s / N + EPSILON)` of each row's squared deviation `s` over its `N` features, in FP32.
pub(crate) fn deviation<Features: AxisName, Cluster: M, Slice: M, Rows: M>(
    device: &mut Device,
    squares: &Statistic<Cluster, Slice, Rows>,
) -> Statistic<Cluster, Slice, Rows> {
    ve_stat_pass!(
        device.main,
        squares.view(),
        Rows;
        .vector_fp_binary(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            const { 1.0f32 / Features::SIZE as f32 },
        )
        .vector_fp_binary(FpBinaryOp::AddF, EPSILON)
        .vector_fp_unary(FpUnaryOp::Sqrt);
        => commit
    )
}

/// `1 / sqrt(s / N + EPSILON)` of each row's squared deviation `s` over its `N` features, in FP32.
fn reciprocal_deviation<Features: AxisName, Cluster: M, Slice: M, Rows: M>(
    device: &mut Device,
    squares: &Statistic<Cluster, Slice, Rows>,
) -> Statistic<Cluster, Slice, Rows> {
    ve_stat_pass!(
        device.main,
        squares.view(),
        Rows;
        .vector_fp_binary(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            const { 1.0f32 / Features::SIZE as f32 },
        )
        .vector_fp_binary(FpBinaryOp::AddF, EPSILON)
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32);
        => commit
    )
}

// The passes below differ from [`LayerNorm`]'s in how they read rows and hand statistics on, which changes the kernel
// image but not the values: `…_widened` reads 16-element packets, `…_registered` keeps statistics in registers, and
// `divided_…` divides the sums by `N` instead of scaling each value by `1 / N` first.

type SliceStatistic<Cluster, Slice> = DmTensor<f32, Chip, Cluster, Slice, m![1 # 8]>;

pub(crate) type SliceRegisters<Cluster, Slice> = VrfTensor<f32, Chip, Cluster, Slice, m![1 # 8]>;

pub(crate) fn statistic_registers<Cluster: M, Slice: M>(
    device: &mut Device,
    statistic: &SliceStatistic<Cluster, Slice>,
) -> SliceRegisters<Cluster, Slice> {
    device
        .sub
        .begin(statistic.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf()
}

/// `Σx / N` of the one row of `N` features each slice holds, read as 16-element packets, into the registers.
pub(crate) fn divided_mean_widened_registered<Features: AxisName, Cluster: M, Slice: M>(
    device: &mut Device,
    row: &DmTensor<f32, Chip, Cluster, Slice, m![Features]>,
) -> SliceRegisters<Cluster, Slice> {
    ve_row_pass!(
        device.main,
        row.view(),
        widened(m![Features / 16], m![Features % 16]) => collect(m![Features / 8], m![Features % 8]);
        .vector_narrow_split::<m![Features / 4], m![Features % 4]>()
        .vector_intra_slice_reduce::<Features, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_fp_div(const { Features::SIZE as f32 })
        .vector_widen_pad::<m![1 # 8]>();
        => vrf(&mut device.sub)
    )
}

/// `Σx / N` of the one row of `N` features each slice holds.
pub(crate) fn divided_mean<Features: AxisName, Cluster: M, Slice: M>(
    device: &mut Device,
    row: &DmTensor<f32, Chip, Cluster, Slice, m![Features]>,
) -> SliceStatistic<Cluster, Slice> {
    ve_row_pass!(
        device.main,
        row.view(),
        fetch(m![Features / 8], m![Features % 8]) => collect(m![Features / 8], m![Features % 8]);
        .vector_narrow_split::<m![Features / 4], m![Features % 4]>()
        .vector_intra_slice_reduce::<Features, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_fp_div(const { Features::SIZE as f32 })
        .vector_widen_pad::<m![1 # 8]>();
        => commit(m![1 # 8])
    )
}

/// `Σ(x − μ)² / N + ε` of the one row each slice holds, read as 16-element packets, `μ` in the registers.
pub(crate) fn divided_variance_widened<Features: AxisName, Cluster: M, Slice: M>(
    device: &mut Device,
    row: &DmTensor<f32, Chip, Cluster, Slice, m![Features]>,
    mean: &SliceRegisters<Cluster, Slice>,
) -> SliceStatistic<Cluster, Slice> {
    ve_row_pass!(
        device.main,
        row.view(),
        widened(m![Features / 16], m![Features % 16]) => collect(m![Features / 8], m![Features % 8]);
        .vector_narrow_split::<m![Features / 4], m![Features % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, mean)
        .vector_fp_binary_with_mode(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            BinaryArgMode::Mode00,
            0.0f32,
        )
        .vector_intra_slice_reduce::<Features, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_fp_div(const { Features::SIZE as f32 })
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Add, EPSILON);
        => commit(m![1 # 8])
    )
}

/// `Σ(x − μ)² / N + ε` of the one row each slice holds, `μ` in the registers.
pub(crate) fn divided_variance<Features: AxisName, Cluster: M, Slice: M>(
    device: &mut Device,
    row: &DmTensor<f32, Chip, Cluster, Slice, m![Features]>,
    mean: &SliceRegisters<Cluster, Slice>,
) -> SliceStatistic<Cluster, Slice> {
    ve_row_pass!(
        device.main,
        row.view(),
        fetch(m![Features / 8], m![Features % 8]) => collect(m![Features / 8], m![Features % 8]);
        .vector_narrow_split::<m![Features / 4], m![Features % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, mean)
        .vector_fp_binary_with_mode(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            BinaryArgMode::Mode00,
            0.0f32,
        )
        .vector_intra_slice_reduce::<Features, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_fp_div(const { Features::SIZE as f32 })
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Add, EPSILON);
        => commit(m![1 # 8])
    )
}

/// `sqrt(v)` of a slice's variance (ε already added), into the registers.
pub(crate) fn root_registered<Cluster: M, Slice: M>(
    device: &mut Device,
    variance: &SliceStatistic<Cluster, Slice>,
) -> SliceRegisters<Cluster, Slice> {
    ve_stat_pass!(
        device.main,
        variance.view(),
        m![1];
        .vector_fp_unary(FpUnaryOp::Sqrt);
        => vrf(&mut device.sub)
    )
}

/// `sqrt(v)` of a slice's variance (ε already added).
pub(crate) fn root<Cluster: M, Slice: M>(
    device: &mut Device,
    variance: &SliceStatistic<Cluster, Slice>,
) -> SliceStatistic<Cluster, Slice> {
    ve_stat_pass!(
        device.main,
        variance.view(),
        m![1];
        .vector_fp_unary(FpUnaryOp::Sqrt);
        => commit
    )
}

pub(crate) fn feature_registers<Features: AxisName, Cluster: M, Slice: M>(
    device: &mut Device,
    vector: &DmTensor<f32, Chip, Cluster, Slice, m![Features]>,
) -> FeatureRegisters<Cluster, Slice, Features> {
    registers::<m![Features / 8], Lanes<Features>, _, _, _, _>(device, vector.view())
}

/// `bf16((x − μ) · γ / σ + β)` of the one row each slice holds, read as 16-element packets, in FP32.
pub(crate) fn divided_normalize_widened<Features: AxisName, Cluster: M, Slice: M>(
    device: &mut Device,
    row: &DmTensor<f32, Chip, Cluster, Slice, m![Features]>,
    mean: &SliceRegisters<Cluster, Slice>,
    deviation: &SliceRegisters<Cluster, Slice>,
    weight: &FeatureRegisters<Cluster, Slice, Features>,
    bias: &FeatureRegisters<Cluster, Slice, Features>,
) -> DmTensor<bf16, Chip, Cluster, Slice, m![Features]> {
    ve_row_pass!(
        device.main,
        row.view(),
        widened(m![Features / 16], m![Features % 16]) => collect(m![Features / 8], m![Features % 8]);
        .vector_narrow_split::<m![Features / 4], m![Features % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, mean)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), weight)
        .vector_fp_div(deviation)
        .vector_widen_concat::<m![Features / 8], m![Features % 8]>()
        .vector_clip(ClipBinaryOpF32::Add, bias);
        => bf16(m![Features % 8 # 16], m![Features % 8])
    )
}

/// `bf16((x − μ) · γ / σ + β)` of the one row each slice holds, in FP32.
pub(crate) fn divided_normalize<Features: AxisName, Cluster: M, Slice: M>(
    device: &mut Device,
    row: &DmTensor<f32, Chip, Cluster, Slice, m![Features]>,
    mean: &SliceRegisters<Cluster, Slice>,
    deviation: &SliceRegisters<Cluster, Slice>,
    weight: &FeatureRegisters<Cluster, Slice, Features>,
    bias: &FeatureRegisters<Cluster, Slice, Features>,
) -> DmTensor<bf16, Chip, Cluster, Slice, m![Features]> {
    ve_row_pass!(
        device.main,
        row.view(),
        fetch(m![Features / 8], m![Features % 8]) => collect(m![Features / 8], m![Features % 8]);
        .vector_narrow_split::<m![Features / 4], m![Features % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, mean)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), weight)
        .vector_fp_div(deviation)
        .vector_widen_concat::<m![Features / 8], m![Features % 8]>()
        .vector_clip(ClipBinaryOpF32::Add, bias);
        => bf16(m![Features % 8 # 16], m![Features % 8])
    )
}

/// `Σ(x · 1 / N)` of each of a slice's rows, read as 16-element packets, into the registers.
pub(crate) fn mean_widened_registered<Features: AxisName, Cluster: M, Slice: M, Rows: M>(
    device: &mut Device,
    rows: &Spread<f32, Cluster, Slice, Rows, m![Features]>,
) -> RowRegisters<Cluster, Slice, Rows> {
    ve_row_pass!(
        device.main,
        rows.view(),
        widened(m![{ Rows }, Features / 16], m![Features % 16]) => collect(Time<Rows, Features>, Lanes<Features>);
        .vector_narrow_split::<Narrow<Rows, Features>, Half<Features>>()
        .vector_fp_binary(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            const { 1.0f32 / Features::SIZE as f32 },
        )
        .vector_intra_slice_reduce::<Features, Rows, m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>();
        => vrf(&mut device.sub)
    )
}

/// `Σ(x − μ)²` of each of a slice's rows, read as 16-element packets, `μ` in the registers.
pub(crate) fn squared_deviation_widened<Features: AxisName, Cluster: M, Slice: M, Rows: M>(
    device: &mut Device,
    rows: &Spread<f32, Cluster, Slice, Rows, m![Features]>,
    mean: &RowRegisters<Cluster, Slice, Rows>,
) -> Statistic<Cluster, Slice, Rows> {
    ve_row_pass!(
        device.main,
        rows.view(),
        widened(m![{ Rows }, Features / 16], m![Features % 16]) => collect(Time<Rows, Features>, Lanes<Features>);
        .vector_narrow_split::<Narrow<Rows, Features>, Half<Features>>()
        .vector_fp_binary(FpBinaryOp::SubF, mean)
        .vector_fp_binary_with_mode(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            BinaryArgMode::Mode00,
            0.0f32,
        )
        .vector_intra_slice_reduce::<Features, Rows, m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>();
        => commit(m![1 # 8])
    )
}

/// `sqrt(s / N + ε)` of each row's squared deviation `s`, into the registers.
pub(crate) fn deviation_registered<Features: AxisName, Cluster: M, Slice: M, Rows: M>(
    device: &mut Device,
    squares: &Statistic<Cluster, Slice, Rows>,
) -> RowRegisters<Cluster, Slice, Rows> {
    ve_stat_pass!(
        device.main,
        squares.view(),
        Rows;
        .vector_fp_binary(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            const { 1.0f32 / Features::SIZE as f32 },
        )
        .vector_fp_binary(FpBinaryOp::AddF, EPSILON)
        .vector_fp_unary(FpUnaryOp::Sqrt);
        => vrf(&mut device.sub)
    )
}

pub(crate) fn row_registers<Cluster: M, Slice: M, Rows: M>(
    device: &mut Device,
    statistic: &Statistic<Cluster, Slice, Rows>,
) -> RowRegisters<Cluster, Slice, Rows> {
    registers::<Rows, m![1 # 8], _, _, _, _>(device, statistic.view())
}

/// `bf16((x − μ) · γ / σ + β)` of each of a slice's rows into `output`, read as 16-element packets, in FP32.
pub(crate) fn divided_rows_widened_into<
    Features: AxisName,
    Cluster: M,
    Slice: M,
    Rows: M,
    Output: M,
>(
    device: &mut Device,
    rows: &Spread<f32, Cluster, Slice, Rows, m![Features]>,
    mean: &RowRegisters<Cluster, Slice, Rows>,
    deviation: &RowRegisters<Cluster, Slice, Rows>,
    weight: &FeatureRegisters<Cluster, Slice, Features>,
    bias: &FeatureRegisters<Cluster, Slice, Features>,
    output: DmTensorViewMut<'_, bf16, Chip, Cluster, Slice, Output>,
) {
    ve_row_pass!(
        device.main,
        rows.view(),
        widened(m![{ Rows }, Features / 16], m![Features % 16]) => collect(Time<Rows, Features>, Lanes<Features>);
        .vector_narrow_split::<Narrow<Rows, Features>, Half<Features>>()
        .vector_fp_binary(FpBinaryOp::SubF, mean)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), weight)
        .vector_fp_div(deviation)
        .vector_widen_concat::<Time<Rows, Features>, Lanes<Features>>()
        .vector_clip(ClipBinaryOpF32::Add, bias);
        => bf16_into(m![Features % 8 # 16], Lanes<Features>, output)
    );
}

/// `bf16((x − μ) · γ / σ + β)` of each of a slice's rows into `output`, in FP32.
pub(crate) fn divided_rows_into<Features: AxisName, Cluster: M, Slice: M, Rows: M, Output: M>(
    device: &mut Device,
    rows: &Spread<f32, Cluster, Slice, Rows, m![Features]>,
    mean: &RowRegisters<Cluster, Slice, Rows>,
    deviation: &RowRegisters<Cluster, Slice, Rows>,
    weight: &FeatureRegisters<Cluster, Slice, Features>,
    bias: &FeatureRegisters<Cluster, Slice, Features>,
    output: DmTensorViewMut<'_, bf16, Chip, Cluster, Slice, Output>,
) {
    ve_row_pass!(
        device.main,
        rows.view(),
        fetch(Time<Rows, Features>, Lanes<Features>) => collect(Time<Rows, Features>, Lanes<Features>);
        .vector_narrow_split::<Narrow<Rows, Features>, Half<Features>>()
        .vector_fp_binary(FpBinaryOp::SubF, mean)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), weight)
        .vector_fp_div(deviation)
        .vector_widen_concat::<Time<Rows, Features>, Lanes<Features>>()
        .vector_clip(ClipBinaryOpF32::Add, bias);
        => bf16_into(m![Features % 8 # 16], Lanes<Features>, output)
    );
}

/// A rounded LayerNorm reads [`Direct`] weights as they reach DM, by direct DMA into its own placement.
impl<Cluster: M, Slice: M, Features: AxisName> NormParameters<Cluster, Slice, Features>
    for Direct<'_, Features>
{
    fn weight(&self, device: &mut Device) -> FeatureRegisters<Cluster, Slice, Features> {
        let weight: DmTensor<f32, Chip, Cluster, Slice, m![Features]> = self.weight.to_dm(&mut device.tdma);
        registers::<m![Features / 8], Lanes<Features>, _, _, _, _>(device, weight.view())
    }

    fn bias(&self, device: &mut Device) -> FeatureRegisters<Cluster, Slice, Features> {
        let bias: DmTensor<f32, Chip, Cluster, Slice, m![Features]> = self.bias.to_dm(&mut device.tdma);
        registers::<m![Features / 8], Lanes<Features>, _, _, _, _>(device, bias.view())
    }

    fn registers(
        &self,
        device: &mut Device,
    ) -> (
        FeatureRegisters<Cluster, Slice, Features>,
        FeatureRegisters<Cluster, Slice, Features>,
    ) {
        let weight: DmTensor<f32, Chip, Cluster, Slice, m![Features]> = self.weight.to_dm(&mut device.tdma);
        let bias: DmTensor<f32, Chip, Cluster, Slice, m![Features]> = self.bias.to_dm(&mut device.tdma);
        let weight = registers::<m![Features / 8], Lanes<Features>, _, _, _, _>(device, weight.view());
        let bias = registers::<m![Features / 8], Lanes<Features>, _, _, _, _>(device, bias.view());
        (weight, bias)
    }
}

/// [`ScaledFirst`]'s order with `reciprocal = 1 / deviation` as a pass of its own: the same values, another kernel
/// image.
pub struct ScaledFirstReciprocalPass;

impl Rounding for ScaledFirstReciprocalPass {
    fn scale<Features: AxisName, Cluster: M, Slice: M, Rows: M>(
        device: &mut Device,
        squares: &Statistic<Cluster, Slice, Rows>,
    ) -> Statistic<Cluster, Slice, Rows> {
        let deviation = deviation::<Features, _, _, _>(device, squares);
        ve_stat_pass!(
            device.sub,
            deviation.view(),
            Rows;
            .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32);
            => commit
        )
    }

    fn normalize<Features: AxisName, Cluster: M, Slice: M, Rows: M>(
        device: &mut Device,
        rows: &Spread<f32, Cluster, Slice, Rows, m![Features]>,
        mean: &RowRegisters<Cluster, Slice, Rows>,
        reciprocal: &RowRegisters<Cluster, Slice, Rows>,
        weight: &FeatureRegisters<Cluster, Slice, Features>,
        bias: &FeatureRegisters<Cluster, Slice, Features>,
    ) -> Spread<bf16, Cluster, Slice, Rows, m![Features]> {
        ScaledFirst::normalize(device, rows, mean, reciprocal, weight, bias)
    }
}

impl KeepsFp32 for ScaledFirstReciprocalPass {
    fn normalize_unrounded<Features: AxisName, Cluster: M, Slice: M, Rows: M>(
        device: &mut Device,
        rows: &Spread<f32, Cluster, Slice, Rows, m![Features]>,
        mean: &RowRegisters<Cluster, Slice, Rows>,
        reciprocal: &RowRegisters<Cluster, Slice, Rows>,
        weight: &FeatureRegisters<Cluster, Slice, Features>,
        bias: &FeatureRegisters<Cluster, Slice, Features>,
    ) -> Spread<f32, Cluster, Slice, Rows, m![Features]> {
        ScaledFirst::normalize_unrounded(device, rows, mean, reciprocal, weight, bias)
    }
}
