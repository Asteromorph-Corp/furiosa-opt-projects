//! The variables of upstream's potentials (`DistancePotential` and `DihedralPotential.compute_variable`) and their
//! gradients on terms in component blocks: endpoint rows gathered from a position table and transposed to `[Slots / 8,
//! Lanes, Slots % 8]`, so each per-term value is a plane `[Slots / 8, Slots % 8]` and each vector three planes.
use super::flat_bottom;
use super::passes::{
    Components, Plane, Registers, Values, affine, binary, clamped, divided, fused_multiply_add, horner, positive,
    registers, root, root_plus, scaled, sign, with, zip,
};
use super::{
    Chip, Cluster, DihedralContributionRows, Groups, Lanes, MovingRows, Roles, Slots, TermEndpoints,
    TermPlaneTable, TermPlanes,
};
use furiosa_opt_std::prelude::*;

pub(super) type TermPlane = Plane<Slots>;

pub(super) type TermComponents = Components<Slots>;

pub(super) type SlotRows<S> = DmTensor<f32, Chip, Cluster, m![Groups], m![S, Lanes]>;

/// The endpoint tables of a set of terms and their planes `[TermPlanes, Groups, Slots]`: 0 the lower bound, 1 the upper
/// bound, 2 the absolute-value flag of a dihedral, 3 the padding (1 on padding terms, so their norms are positive).
pub struct TermTables<'a> {
    pub endpoints: [&'a TermEndpoints; 4],
    pub planes: &'a TermPlaneTable,
}

/// The endpoint rows of every slot, gathered from the position rows `table` by byte offset, as component blocks.
pub(super) fn endpoints<Rows: AxisName, S: AxisName>(
    device: &mut Device,
    table: &HbmTensor<f32, Chip, m![Rows, Lanes]>,
    offsets: &HbmTensor<i32, Chip, m![Groups, S]>,
) -> Values<Components<S>> {
    let rows: SlotRows<S> = table.gather::<m![Rows], m![Lanes]>().by_byte_offsets::<m![Groups, S]>(offsets).to_dm(&mut device.tdma);
    Values(
        device
            .main
            .begin(rows.view())
            .fetch::<m![S / 2, S % 2], m![Lanes]>()
            .collect::<m![S / 2, S % 2], m![Lanes]>()
            .transpose::<m![S / 2, Lanes], m![S % 2 # 8]>()
            .commit_trim::<m![S % 2]>()
            .commit(),
    )
}

pub(super) fn difference<S: AxisName>(
    device: &mut Device,
    lhs: &Values<Components<S>>,
    rhs: &Values<Components<S>>,
) -> Values<Components<S>> {
    zip(device, lhs, rhs, FpBinaryOp::SubF)
}

/// Component blocks back to slot rows `[S, Lanes]`, through the transpose engine.
pub(super) fn to_rows<S: AxisName>(device: &mut Device, components: &Values<Components<S>>) -> SlotRows<S> {
    device
        .main
        .begin(components.0.view())
        .fetch::<m![S / 8, Lanes / 2, Lanes % 2], m![S % 8]>()
        .collect::<m![S / 8, Lanes / 2, Lanes % 2], m![S % 8]>()
        .transpose::<m![S / 8, Lanes / 2, S % 8], m![Lanes % 2 # 8]>()
        .commit_trim::<m![Lanes % 2]>()
        .commit()
}

pub(super) fn term_plane(device: &mut Device, planes: &TermPlaneTable, index: usize) -> Values<TermPlane> {
    Values(planes.view().tile::<m![TermPlanes], 1, m![1 # 8, Groups, Slots]>(index).to_dm(&mut device.tdma))
}

pub(super) fn term_plane_registers(device: &mut Device, planes: &TermPlaneTable, index: usize) -> Registers<TermPlane> {
    let plane = term_plane(device, planes, index);
    registers(device, &plane)
}

fn component(device: &mut Device, vec: &Values<TermComponents>, axis: usize) -> Values<TermPlane> {
    Values(
        device
            .main
            .begin(vec.0.view().tile::<m![Lanes], 1, m![Slots / 8, Lanes = 1 # 8, Slots % 8]>(axis))
            .fetch::<m![Slots / 8], m![Slots % 8]>()
            .collect::<m![Slots / 8], m![Slots % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .commit_trim::<m![Slots % 8]>()
            .commit(),
    )
}

fn component_product(
    device: &mut Device,
    lhs: &Values<TermComponents>,
    lhs_axis: usize,
    rhs: &Values<TermComponents>,
    rhs_axis: usize,
) -> Values<TermPlane> {
    let bl: VrfTensor<f32, Chip, Cluster, m![Groups], m![Slots / 8, Slots % 8]> = device
        .sub
        .begin(rhs.0.view().tile::<m![Lanes], 1, m![Slots / 8, Lanes = 1 # 8, Slots % 8]>(rhs_axis))
        .fetch::<m![Slots / 8], m![Slots % 8]>()
        .collect::<m![Slots / 8], m![Slots % 8]>()
        .to_vrf();
    Values(
        device
            .main
            .begin(lhs.0.view().tile::<m![Lanes], 1, m![Slots / 8, Lanes = 1 # 8, Slots % 8]>(lhs_axis))
            .fetch::<m![Slots / 8], m![Slots % 8]>()
            .collect::<m![Slots / 8], m![Slots % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Slots / 8, Slots % 8 / 4], m![Slots % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &bl)
            .vector_widen_concat::<m![Slots / 8], m![Slots % 8]>()
            .vector_final()
            .commit_trim::<m![Slots % 8]>()
            .commit(),
    )
}

/// The components rotated by `k`: component `c` of the result is component `(c + k) % 3` of `a`; lanes 3 and up are 0.
fn rotated(device: &mut Device, vec: &Values<TermComponents>, shift: usize) -> Values<TermComponents> {
    let mut out: DmTensor<f32, Chip, Cluster, m![Groups], m![Slots / 8, Lanes, Slots % 8]> = DmTensor::new();
    out.view_mut().memset(0.0, &mut device.sub);
    #[unroll]
    for axis in 0..3 {
        device
            .main
            .begin(vec.0.view().tile::<m![Lanes], 1, m![Slots / 8, Lanes = 1 # 8, Slots % 8]>((axis + shift) % 3))
            .fetch::<m![Slots / 8], m![Slots % 8]>()
            .collect::<m![Slots / 8], m![Slots % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .commit_trim::<m![Slots % 8]>()
            .commit_view(out.view_mut().tile::<m![Lanes], 1, m![Slots / 8, 1 #{!} 8, Slots % 8]>(axis));
    }
    Values(out)
}

/// `torch.cross(a, b)` bit for bit: component `c` is `fma(a_{c+1}, b_{c+2}, −(a_{c+2}·b_{c+1}))`, as torch's CPU kernel
/// contracts it.
fn cross(device: &mut Device, lhs: &Values<TermComponents>, rhs: &Values<TermComponents>) -> Values<TermComponents> {
    let (a1, a2, b1, b2) = (rotated(device, lhs, 1), rotated(device, lhs, 2), rotated(device, rhs, 1), rotated(device, rhs, 2));
    let negated = {
        let b1 = registers(device, &b1);
        let prod = binary(device, &a2, &b1, FpBinaryOp::MulF(FpMulAlu::Mul0));
        affine(device, &prod, -1.0, 0.0)
    };
    fused_multiply_add(device, &a1, &b2, &negated)
}

/// `torch.linalg.norm(x, dim=-1) + pad` bit for bit: `sqrt(fma(x2, x2, fma(x1, x1, x0²)))`, as torch's CPU kernel
/// contracts it.
pub(super) fn norm(device: &mut Device, vec: &Values<TermComponents>, pad: &Registers<TermPlane>) -> Values<TermPlane> {
    let (x0, x1, x2) = (component(device, vec, 0), component(device, vec, 1), component(device, vec, 2));
    let sum_sq = with(device, &x0, &x0, FpBinaryOp::MulF(FpMulAlu::Mul0));
    let sum_sq = fused_multiply_add(device, &x1, &x1, &sum_sq);
    let sum_sq = fused_multiply_add(device, &x2, &x2, &sum_sq);
    root_plus(device, &sum_sq, pad)
}

/// The dot product of a 1×3 by 3×1 matmul: `(a0·b0 + a1·b1) + a2·b2`, plain FP32.
fn dot(device: &mut Device, lhs: &Values<TermComponents>, rhs: &Values<TermComponents>) -> Values<TermPlane> {
    let p0 = component_product(device, lhs, 0, rhs, 0);
    let p1 = component_product(device, lhs, 1, rhs, 1);
    let p2 = component_product(device, lhs, 2, rhs, 2);
    let sum = with(device, &p0, &p1, FpBinaryOp::AddF);
    with(device, &sum, &p2, FpBinaryOp::AddF)
}

/// FP32 `arccos(c)` on [−1, 1]: Abramowitz–Stegun 4.4.46 on `|c|` (error at most 2e-8), then `π − θ` where `c < 0`. The
/// coefficients are literals, because 0.10.0 refuses an indexed `const [f32; N]` in device code.
fn arccos(device: &mut Device, cos: &Values<TermPlane>) -> Values<TermPlane> {
    let negative = {
        let neg_cos = affine(device, cos, -1.0, 0.0);
        positive(device, &neg_cos)
    };
    let flip = {
        let sign_flip = affine(device, &negative, -2.0, 1.0);
        registers(device, &sign_flip)
    };
    let abs_cos = binary(device, cos, &flip, FpBinaryOp::MulF(FpMulAlu::Mul0));
    let xv = registers(device, &abs_cos);
    let poly = affine(device, &abs_cos, -0.0012624911, 0.006_670_09);
    let poly = horner(device, &poly, &xv, -0.017_088_126);
    let poly = horner(device, &poly, &xv, 0.030_891_88);
    let poly = horner(device, &poly, &xv, -0.050_174_303);
    let poly = horner(device, &poly, &xv, 0.088_978_99);
    let poly = horner(device, &poly, &xv, -0.214_598_8);
    // A fitted coefficient one f32 ulp below π/2: FRAC_PI_2 would change the result.
    #[allow(clippy::approx_constant)]
    let poly = horner(device, &poly, &xv, 1.570_796_3);
    let sqrt_term = {
        let one_minus = affine(device, &abs_cos, -1.0, 1.0);
        let rooted = root(device, &one_minus);
        registers(device, &rooted)
    };
    let theta = binary(device, &poly, &sqrt_term, FpBinaryOp::MulF(FpMulAlu::Mul0));
    // θ' = (1 − n)·θ + n·(π − θ) with n = [c < 0].
    let reflected = affine(device, &theta, -1.0, core::f32::consts::PI);
    let nv = registers(device, &negative);
    let reflected_part = binary(device, &reflected, &nv, FpBinaryOp::MulF(FpMulAlu::Mul0));
    let keep = {
        let keep_mask = affine(device, &negative, -1.0, 1.0);
        registers(device, &keep_mask)
    };
    let direct_part = binary(device, &theta, &keep, FpBinaryOp::MulF(FpMulAlu::Mul0));
    let bv = registers(device, &reflected_part);
    binary(device, &direct_part, &bv, FpBinaryOp::AddF)
}

pub(super) fn distance(
    device: &mut Device,
    positions: &MovingRows,
    tables: &TermTables<'_>,
) -> (Values<TermComponents>, Values<TermPlane>) {
    let xi = endpoints(device, positions, tables.endpoints[0]);
    let xj = endpoints(device, positions, tables.endpoints[1]);
    let sep = difference(device, &xi, &xj);
    let pad = term_plane_registers(device, tables.planes, 3);
    let dist = norm(device, &sep, &pad);
    (sep, dist)
}

/// The contribution `c = dE·(r / d)` of every distance term to endpoint i; endpoint j takes `−c` through its incidence
/// sign.
pub(super) fn distance_contributions(device: &mut Device, positions: &MovingRows, tables: &TermTables<'_>) -> SlotRows<Slots> {
    let (sep, dist) = distance(device, positions, tables);
    let de = flat_bottom::gradient(device, &dist, tables.planes);
    let unit = {
        let dv = registers(device, &dist);
        divided(device, &sep, &dv)
    };
    let contrib = {
        let dev = registers(device, &de);
        scaled(device, &unit, &dev, 1.0)
    };
    to_rows(device, &contrib)
}

/// The pieces of `DihedralPotential.compute_variable`: the separations, the plane normals, their norms and the signed
/// angle φ.
pub(super) struct Dihedral {
    rij: Values<TermComponents>,
    rkj: Values<TermComponents>,
    rkl: Values<TermComponents>,
    n1: Values<TermComponents>,
    n2: Values<TermComponents>,
    nkj: Values<TermPlane>,
    nn1: Values<TermPlane>,
    nn2: Values<TermPlane>,
    pub(super) phi: Values<TermPlane>,
}

/// The dihedral of every term: `φ = sign(r_kj·(n_ijk × n_jkl))·arccos(cos φ)`, `cos φ` clamped to [−1, 1].
pub(super) fn dihedral(device: &mut Device, positions: &MovingRows, tables: &TermTables<'_>) -> Dihedral {
    let xi = endpoints(device, positions, tables.endpoints[0]);
    let xj = endpoints(device, positions, tables.endpoints[1]);
    let xk = endpoints(device, positions, tables.endpoints[2]);
    let rij = difference(device, &xi, &xj);
    let rkj = difference(device, &xk, &xj);
    let rkl = {
        let xl = endpoints(device, positions, tables.endpoints[3]);
        difference(device, &xk, &xl)
    };
    let n1 = cross(device, &rij, &rkj);
    let n2 = cross(device, &rkj, &rkl);
    let pad = term_plane_registers(device, tables.planes, 3);
    let nkj = norm(device, &rkj, &pad);
    let nn1 = norm(device, &n1, &pad);
    let nn2 = norm(device, &n2, &pad);
    // sign(r_kj·(n_ijk × n_jkl)) = sign(|r_kj|²·(r_ij·n_jkl)), a vector identity, and |r_kj|² > 0.
    let sg = {
        let t3 = dot(device, &rij, &n2);
        sign(device, &t3)
    };
    let cos = {
        let dot = dot(device, &n1, &n2);
        let den = {
            let n2v = registers(device, &nn2);
            binary(device, &nn1, &n2v, FpBinaryOp::MulF(FpMulAlu::Mul0))
        };
        let dv = registers(device, &den);
        let ratio = divided(device, &dot, &dv);
        // In FP32, −1 + 1e-8 = −1 and 1 − 1e-8 = 1, so upstream's clamp to ±(1 − 1e-8) is a clamp to ±1.
        clamped(device, &ratio, -1.0, 1.0)
    };
    let theta = arccos(device, &cos);
    let phi = {
        let sv = registers(device, &sg);
        binary(device, &theta, &sv, FpBinaryOp::MulF(FpMulAlu::Mul0))
    };
    Dihedral { rij, rkj, rkl, n1, n2, nkj, nn1, nn2, phi }
}

/// The variable of a dihedral term and its gradient's sign: `v = |φ|`, `f = −1` where `φ < 0` for the absolute kinds,
/// else `v = φ`, `f = 1`.
pub(super) fn dihedral_value(
    device: &mut Device,
    phi: &Values<TermPlane>,
    planes: &TermPlaneTable,
) -> (Values<TermPlane>, Values<TermPlane>) {
    let sign_factor = {
        let negative = {
            let neg_phi = affine(device, phi, -1.0, 0.0);
            positive(device, &neg_phi)
        };
        let absolute = term_plane_registers(device, planes, 2);
        let flipped = binary(device, &negative, &absolute, FpBinaryOp::MulF(FpMulAlu::Mul0));
        affine(device, &flipped, -2.0, 1.0)
    };
    let value = {
        let fv = registers(device, &sign_factor);
        binary(device, phi, &fv, FpBinaryOp::MulF(FpMulAlu::Mul0))
    };
    (value, sign_factor)
}

/// The gradients of φ for the roles i, j, k and l in upstream's closed form, and `dE·f` in the registers.
fn dihedral_gradients(
    device: &mut Device,
    positions: &MovingRows,
    tables: &TermTables<'_>,
) -> ([Values<TermComponents>; 4], Registers<TermPlane>) {
    let dihe = dihedral(device, positions, tables);
    let (value, sign_factor) = dihedral_value(device, &dihe.phi, tables.planes);
    let def = {
        let de = flat_bottom::gradient(device, &value, tables.planes);
        let fv = registers(device, &sign_factor);
        binary(device, &de, &fv, FpBinaryOp::MulF(FpMulAlu::Mul0))
    };
    let rkj_sq = {
        let nv = registers(device, &dihe.nkj);
        binary(device, &dihe.nkj, &nv, FpBinaryOp::MulF(FpMulAlu::Mul0))
    };
    let qv = registers(device, &rkj_sq);
    let proj_ij = {
        let proj_dot = dot(device, &dihe.rij, &dihe.rkj);
        divided(device, &proj_dot, &qv)
    };
    let proj_kl = {
        let proj_dot = dot(device, &dihe.rkl, &dihe.rkj);
        divided(device, &proj_dot, &qv)
    };
    let gi = {
        let scale_i = {
            let squared = {
                let v1 = registers(device, &dihe.nn1);
                binary(device, &dihe.nn1, &v1, FpBinaryOp::MulF(FpMulAlu::Mul0))
            };
            let v2 = registers(device, &squared);
            let ratio = divided(device, &dihe.nkj, &v2);
            registers(device, &ratio)
        };
        scaled(device, &dihe.n1, &scale_i, 1.0)
    };
    let gl = {
        let scale_l = {
            let squared = {
                let v1 = registers(device, &dihe.nn2);
                binary(device, &dihe.nn2, &v1, FpBinaryOp::MulF(FpMulAlu::Mul0))
            };
            let v2 = registers(device, &squared);
            let ratio = divided(device, &dihe.nkj, &v2);
            registers(device, &ratio)
        };
        scaled(device, &dihe.n2, &scale_l, -1.0)
    };
    let gj = {
        let t1 = {
            let am = affine(device, &proj_ij, 1.0, -1.0);
            let coeff = registers(device, &am);
            scaled(device, &gi, &coeff, 1.0)
        };
        let t2 = {
            let coeff = registers(device, &proj_kl);
            scaled(device, &gl, &coeff, 1.0)
        };
        difference(device, &t1, &t2)
    };
    let gk = {
        let t1 = {
            let bm = affine(device, &proj_kl, 1.0, -1.0);
            let coeff = registers(device, &bm);
            scaled(device, &gl, &coeff, 1.0)
        };
        let t2 = {
            let coeff = registers(device, &proj_ij);
            scaled(device, &gi, &coeff, 1.0)
        };
        difference(device, &t1, &t2)
    };
    let def = registers(device, &def);
    ([gi, gj, gk, gl], def)
}

/// The contributions `c = (dE·f)·g` of every dihedral term to its four roles, written to `out` whole: each role is
/// committed into its tile of one DM tensor first, since a tiled HBM write per role read back as zeros on the NPU.
pub(super) fn dihedral_contributions(
    device: &mut Device,
    positions: &MovingRows,
    tables: &TermTables<'_>,
    out: &mut DihedralContributionRows,
) {
    let ([gi, gj, gk, gl], def) = dihedral_gradients(device, positions, tables);
    let mut all: RoleRows = DmTensor::new();
    role_contributions(device, &gi, &def, &mut all, 0);
    role_contributions(device, &gj, &def, &mut all, 1);
    role_contributions(device, &gk, &def, &mut all, 2);
    role_contributions(device, &gl, &def, &mut all, 3);
    all.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

type RoleRows = DmTensor<f32, Chip, Cluster, m![Groups], m![Roles, Slots, Lanes]>;

fn role_contributions(
    device: &mut Device,
    grad: &Values<TermComponents>,
    def: &Registers<TermPlane>,
    all: &mut RoleRows,
    role: usize,
) {
    let contrib = scaled(device, grad, def, 1.0);
    device
        .main
        .begin(contrib.0.view())
        .fetch::<m![Slots / 8, Lanes / 2, Lanes % 2], m![Slots % 8]>()
        .collect::<m![Slots / 8, Lanes / 2, Lanes % 2], m![Slots % 8]>()
        .transpose::<m![Slots / 8, Lanes / 2, Slots % 8], m![Lanes % 2 # 8]>()
        .commit_trim::<m![Lanes % 2]>()
        .commit_view(all.view_mut().tile::<m![Roles], 1, m![1 #{!} 4, Slots, Lanes]>(role));
}
