//! Upstream's `FlatBottomPotential` with `k = 1` on a term's variable `v`: zero between the lower bound `lb` (plane 0)
//! and the upper bound `ub` (plane 1), linear outside.
use super::TermPlaneTable;
use super::geometry::{TermPlane, term_plane, term_plane_registers};
use super::passes::{Values, binary, clipped, positive, registers};
use furiosa_opt_std::prelude::*;

pub(super) fn gradient(device: &mut Device, v: &Values<TermPlane>, planes: &TermPlaneTable) -> Values<TermPlane> {
    let above = {
        let ub = term_plane_registers(device, planes, 1);
        let over = binary(device, v, &ub, FpBinaryOp::SubF);
        positive(device, &over)
    };
    let below = {
        let vv = registers(device, v);
        let lb = term_plane(device, planes, 0);
        let under = binary(device, &lb, &vv, FpBinaryOp::SubF);
        let flag = positive(device, &under);
        registers(device, &flag)
    };
    binary(device, &above, &below, FpBinaryOp::SubF)
}

/// `E = max(lb − v, 0) + max(v − ub, 0)`; one of the two terms is an exact 0.
pub(super) fn energy(device: &mut Device, v: &Values<TermPlane>, planes: &TermPlaneTable) -> Values<TermPlane> {
    let low = {
        let vv = registers(device, v);
        let lb = term_plane(device, planes, 0);
        let under = binary(device, &lb, &vv, FpBinaryOp::SubF);
        clipped(device, &under, ClipBinaryOpF32::Max, 0.0)
    };
    let ub = term_plane_registers(device, planes, 1);
    let over = binary(device, v, &ub, FpBinaryOp::SubF);
    let high = clipped(device, &over, ClipBinaryOpF32::Max, 0.0);
    let lv = registers(device, &low);
    binary(device, &high, &lv, FpBinaryOp::AddF)
}
