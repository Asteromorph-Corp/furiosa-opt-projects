//! Upstream's `ContactPotentital` (sic) on the moving set: a flat-bottom energy on the distance of each contact pair,
//! combined over a union group by a softmax. The pairs of a group sit on one slice; pair planes are 0 the threshold, 1
//! the slope σ, 2 the mask, 3 the padding; step parameter rows are w, −w, λ, −λ.
use super::geometry::{SlotRows, difference, endpoints, to_rows};
use super::passes::{Components, Plane, Registers, Shape, Values, binary, clipped, divided, registers, root_plus};
use super::{Chip, Cluster, Groups, Lanes, MovingRows, PairEndpoints, PairPlaneTable, PairSlots, ParameterRows, StepParameters};
use furiosa_opt_std::prelude::*;

type PairPlane = Plane<PairSlots>;

type PairComponents = Components<PairSlots>;

pub(super) struct GroupScalar;

impl Shape for GroupScalar {
    type Cluster = Cluster;
    type Slice = m![Groups];
    type Element = m![1 # 8];
    type Time = m![1];
    type Packet = m![1 # 8];
    type Narrow = m![1];
    type Half = m![1 # 4];
}

pub(super) struct PairTables<'a> {
    pub(super) first: &'a PairEndpoints,
    pub(super) second: &'a PairEndpoints,
    pub(super) planes: &'a PairPlaneTable,
}

fn plane_registers(device: &mut Device, planes: &PairPlaneTable, index: usize) -> Registers<PairPlane> {
    let plane = Values::<PairPlane>(planes.view().tile::<m![ParameterRows], 1, m![1 # 4, Groups, PairSlots]>(index).to_dm(&mut device.tdma));
    registers(device, &plane)
}

/// A per-slice scalar in the registers, by a plain sub-context load: `.to_vrf(&mut device.sub)` stalled the launch past
/// 5 s.
fn scalar_registers(device: &mut Device, scalar: &Values<GroupScalar>) -> Registers<GroupScalar> {
    registers(device, scalar)
}

/// Step parameter row `i` (all lanes equal) as a scalar on the group slices.
fn step_scalar(device: &mut Device, parameters: &StepParameters, index: usize) -> Registers<GroupScalar> {
    let row: DmTensor<f32, Chip, Cluster, m![Groups], m![Lanes]> =
        parameters.view().tile::<m![ParameterRows], 1, m![1 # 4, Lanes]>(index).to_dm(&mut device.tdma);
    // SAFETY: lane 0 of the 8 lanes is the scalar; both mappings are one 32-byte flit.
    let row: DmTensor<f32, Chip, Cluster, m![Groups], m![1 # 8]> = unsafe { row.reshape() };
    let scalar = Values::<GroupScalar>(
        device
            .main
            .begin(row.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit(),
    );
    scalar_registers(device, &scalar)
}

fn lambdas(device: &mut Device, parameters: &StepParameters) -> (Registers<GroupScalar>, Registers<GroupScalar>) {
    (step_scalar(device, parameters, 2), step_scalar(device, parameters, 3))
}

fn sum(device: &mut Device, values: &Values<PairPlane>, floor: f32) -> Registers<GroupScalar> {
    let total = Values::<GroupScalar>(
        device
            .main
            .begin(values.0.view())
            .fetch::<m![PairSlots / 8], m![PairSlots % 8]>()
            .collect::<m![PairSlots / 8], m![PairSlots % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![PairSlots / 4], m![PairSlots % 4]>()
            .vector_intra_slice_reduce::<PairSlots, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Max, floor)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit(),
    );
    scalar_registers(device, &total)
}

fn sum_product(device: &mut Device, lhs: &Values<PairPlane>, rhs: &Registers<PairPlane>) -> Registers<GroupScalar> {
    let total = Values::<GroupScalar>(
        device
            .main
            .begin(lhs.0.view())
            .fetch::<m![PairSlots / 8], m![PairSlots % 8]>()
            .collect::<m![PairSlots / 8], m![PairSlots % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![PairSlots / 4], m![PairSlots % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &rhs.0)
            .vector_intra_slice_reduce::<PairSlots, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit(),
    );
    scalar_registers(device, &total)
}

/// The separations `r = x_i − x_j` of every pair and their distances `d = sqrt(Σ r²) + pad` at the moving positions
/// `x`; `pad` keeps `r / d` finite on padding pairs.
fn distance(device: &mut Device, positions: &MovingRows, tables: &PairTables<'_>) -> (Values<PairComponents>, Values<PairPlane>) {
    let xi = endpoints(device, positions, tables.first);
    let xj = endpoints(device, positions, tables.second);
    let sep = difference(device, &xi, &xj);
    let squared = Values::<PairPlane>(
        device
            .main
            .begin(sep.0.view())
            .fetch::<m![PairSlots / 8, Lanes], m![PairSlots % 8]>()
            .collect::<m![PairSlots / 8, Lanes], m![PairSlots % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![PairSlots / 8, Lanes, PairSlots % 8 / 4], m![PairSlots % 4]>()
            .vector_fp_binary_with_mode(FpBinaryOp::MulF(FpMulAlu::Mul0), BinaryArgMode::Mode00, 0.0f32)
            .vector_intra_slice_reduce::<Lanes, m![PairSlots / 8, PairSlots % 8 / 4], m![PairSlots % 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_concat::<m![PairSlots / 8], m![PairSlots % 8]>()
            .vector_final()
            .commit_trim::<m![PairSlots % 8]>()
            .commit(),
    );
    let dist = {
        let pad = plane_registers(device, tables.planes, 3);
        root_plus(device, &squared, &pad)
    };
    (sep, dist)
}

/// The flat bottom of each pair: `u = σ·(d − thr)`, `E = max(u, 0)` and `dE = σ·[u > 0]`. Returns `(dE, E)`.
fn energy(device: &mut Device, dist: &Values<PairPlane>, tables: &PairTables<'_>) -> (Values<PairPlane>, Values<PairPlane>) {
    let scaled_excess = {
        let (threshold, slope) = (plane_registers(device, tables.planes, 0), plane_registers(device, tables.planes, 1));
        Values::<PairPlane>(
            device
                .main
                .begin(dist.0.view())
                .fetch::<m![PairSlots / 8], m![PairSlots % 8]>()
                .collect::<m![PairSlots / 8], m![PairSlots % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![PairSlots / 8, PairSlots % 8 / 4], m![PairSlots % 4]>()
                .vector_fp_binary(FpBinaryOp::SubF, &threshold.0)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &slope.0)
                .vector_widen_concat::<m![PairSlots / 8], m![PairSlots % 8]>()
                .vector_final()
                .commit_trim::<m![PairSlots % 8]>()
                .commit(),
        )
    };
    let de = {
        let slope = plane_registers(device, tables.planes, 1);
        Values::<PairPlane>(
            device
                .main
                .begin(scaled_excess.0.view())
                .fetch::<m![PairSlots / 8], m![PairSlots % 8]>()
                .collect::<m![PairSlots / 8], m![PairSlots % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([Cmp::Greater(0.0f32), Cmp::False, Cmp::False, Cmp::False]))
                .vector_logic(LogicBinaryOpF32::BitAnd, 0f32)
                .vector_narrow_split::<m![PairSlots / 8, PairSlots % 8 / 4], m![PairSlots % 4]>()
                .vector_fp_binary(
                    FpBinaryOp::AddF,
                    Branched::imm(TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]), 1f32)
                        .imm(TagGuard::all(), 0f32),
                )
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &slope.0)
                .vector_widen_concat::<m![PairSlots / 8], m![PairSlots % 8]>()
                .vector_final()
                .commit_trim::<m![PairSlots % 8]>()
                .commit(),
        )
    };
    let pair_energy = clipped(device, &scaled_excess, ClipBinaryOpF32::Max, 0.0);
    (de, pair_energy)
}

fn union(
    device: &mut Device,
    pair_energy: &Values<PairPlane>,
    tables: &PairTables<'_>,
    negative_lambda: &Registers<GroupScalar>,
) -> Values<PairPlane> {
    let ex = {
        let mask = plane_registers(device, tables.planes, 2);
        Values::<PairPlane>(
            device
                .main
                .begin(pair_energy.0.view())
                .fetch::<m![PairSlots / 8], m![PairSlots % 8]>()
                .collect::<m![PairSlots / 8], m![PairSlots % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![PairSlots / 8, PairSlots % 8 / 4], m![PairSlots % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &negative_lambda.0)
                .vector_fp_unary(FpUnaryOp::Exp)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &mask.0)
                .vector_widen_concat::<m![PairSlots / 8], m![PairSlots % 8]>()
                .vector_final()
                .commit_trim::<m![PairSlots % 8]>()
                .commit(),
        )
    };
    // Upstream sets s = 0 where Σ ex = 0 (every term underflowed): dividing by max(Σ ex, FLT_MIN) gives that.
    let total = sum(device, &ex, 1.175_494_4e-38_f32);
    divided(device, &ex, &total)
}

fn scaled_gradient(
    device: &mut Device,
    pair_energy: &Values<PairPlane>,
    softmax: &Values<PairPlane>,
    de: &Values<PairPlane>,
    lambda: &Registers<GroupScalar>,
) -> Values<PairPlane> {
    let factor = {
        let expected_energy = {
            let sv = registers(device, softmax);
            sum_product(device, pair_energy, &sv)
        };
        Values::<PairPlane>(
            device
                .main
                .begin(pair_energy.0.view())
                .fetch::<m![PairSlots / 8], m![PairSlots % 8]>()
                .collect::<m![PairSlots / 8], m![PairSlots % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![PairSlots / 8, PairSlots % 8 / 4], m![PairSlots % 4]>()
                .vector_fp_binary(FpBinaryOp::SubF, &expected_energy.0)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &lambda.0)
                .vector_widen_concat::<m![PairSlots / 8], m![PairSlots % 8]>()
                .vector_clip(ClipBinaryOpF32::Add, 1.0f32)
                .vector_final()
                .commit_trim::<m![PairSlots % 8]>()
                .commit(),
        )
    };
    let (dev, av) = (registers(device, de), registers(device, &factor));
    Values(
        device
            .main
            .begin(softmax.0.view())
            .fetch::<m![PairSlots / 8], m![PairSlots % 8]>()
            .collect::<m![PairSlots / 8], m![PairSlots % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![PairSlots / 8, PairSlots % 8 / 4], m![PairSlots % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &dev.0)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &av.0)
            .vector_widen_concat::<m![PairSlots / 8], m![PairSlots % 8]>()
            .vector_final()
            .commit_trim::<m![PairSlots % 8]>()
            .commit(),
    )
}

fn pair_rows(
    device: &mut Device,
    sep: &Values<PairComponents>,
    dist: &Values<PairPlane>,
    ds: &Values<PairPlane>,
) -> SlotRows<PairSlots> {
    let unit = {
        let dv = registers(device, dist);
        divided(device, sep, &dv)
    };
    let contrib = {
        let dsv = registers(device, ds);
        binary(device, &unit, &dsv, FpBinaryOp::MulF(FpMulAlu::Mul0))
    };
    to_rows(device, &contrib)
}

/// The contribution rows of every contact pair at the moving positions `x`.
pub(super) fn contributions(
    device: &mut Device,
    positions: &MovingRows,
    first: &PairEndpoints,
    second: &PairEndpoints,
    planes: &PairPlaneTable,
    parameters: &StepParameters,
) -> SlotRows<PairSlots> {
    let (lambda, negative_lambda) = lambdas(device, parameters);
    let tables = PairTables { first, second, planes };
    let (sep, dist) = distance(device, positions, &tables);
    let (de, pair_energy) = energy(device, &dist, &tables);
    let softmax = union(device, &pair_energy, &tables, &negative_lambda);
    let ds = scaled_gradient(device, &pair_energy, &softmax, &de, &lambda);
    pair_rows(device, &sep, &dist, &ds)
}

pub(super) fn energies(
    device: &mut Device,
    positions: &MovingRows,
    first: &PairEndpoints,
    second: &PairEndpoints,
    planes: &PairPlaneTable,
    parameters: &StepParameters,
) -> Values<PairPlane> {
    let tables = PairTables { first, second, planes };
    let (_lambda, negative_lambda) = lambdas(device, parameters);
    let (_sep, dist) = distance(device, positions, &tables);
    let (_de, pair_energy) = energy(device, &dist, &tables);
    let softmax = union(device, &pair_energy, &tables, &negative_lambda);
    let sv = registers(device, &softmax);
    binary(device, &pair_energy, &sv, FpBinaryOp::MulF(FpMulAlu::Mul0))
}
