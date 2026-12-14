//! The scores, softmax, context and gate of Boltz-2's `AttentionPairBias` in the token transformer: 16 heads over every
//! token of a bucket. Operands round to BF16 before each contraction and sums stay FP32; softmax runs in FP32 over `l =
//! bf16(s / sqrt(48)) + bias + (mask - 1) · 10^6`. The faithful forms (`faithful_*`) split each FP32 operand into two
//! BF16 halves (`x_hi·y_hi + x_lo·y_hi + x_hi·y_lo`, summed in FP32) and round nothing.
use super::super::ops_diffusion_step::{halves_product, zip_rows};
use super::super::ops_diffusion_step_layout::{Chip, Head};
use fb_prim::{ve_cast_bf16, ve_widen_f32, ve_zip_to_bf16};
use furiosa_opt_std::prelude::*;

axes![Dim = 64, Sect = 4, Residual2 = 2];

pub type Cl = m![Head / 8];
pub type Sl<Query> = m![Head % 8, Query % 32];
pub type KSl<Key> = m![Head % 8, Key % 32];
pub type ProjectedDm<Query> = DmTensor<f32,Chip,Cl,Sl<Query>,m![Query/32,Dim]>;
pub type KeyProjectedDm<Key> = DmTensor<f32,Chip,Cl,KSl<Key>,m![Key/32,Dim]>;
pub type BiasDm<Query, Key> = DmTensor<f32,Chip,Cl,Sl<Query>,m![Query/32,Key]>;
pub type MaskDm<Query, Key> = DmTensor<f32,Chip,Cl,Sl<Query>,m![Key]>;
type KVB<Query, Key> = DmTensor<bf16,Chip,Cl,Sl<Query>,m![Key,Dim]>;
type PROBB<Query, Key> = DmTensor<bf16,Chip,Cl,Sl<Query>,m![Query/32,Key]>;
type QB<Query> = DmTensor<bf16,Chip,Cl,Sl<Query>,m![Query/32,Dim]>;
pub type KvOperandDm<Query, Key> = KVB<Query, Key>;

fn round_queries<Query: AxisName>(device:&mut Device,x:&DmTensor<f32,Chip,Cl,Sl<Query>,m![Query/32,Dim]>)->DmTensor<bf16,Chip,Cl,Sl<Query>,m![Query/32,Dim]>{
 device.main.begin(x.view()).fetch::<m![Query/32,Dim/8],m![Dim%8]>().collect::<m![Query/32,Dim/8],m![Dim%8]>()
 .cast::<bf16,m![Dim%8 #16]>().commit_trim::<m![Dim%8]>().commit()
}
fn round_probabilities<Query: AxisName, Key: AxisName>(device:&mut Device,x:&DmTensor<f32,Chip,Cl,Sl<Query>,m![Query/32,Key]>)->DmTensor<bf16,Chip,Cl,Sl<Query>,m![Query/32,Key]>{
 device.main.begin(x.view()).fetch::<m![Query/32,Key/8],m![Key%8]>().collect::<m![Query/32,Key/8],m![Key%8]>()
 .cast::<bf16,m![Key%8 #16]>().commit_trim::<m![Key%8]>().commit()
}
/// `q · kᵀ` of one head: BF16 operands, FP32 sums.
fn ce_qk<Query: AxisName, Key: AxisName>(device:&mut Device,q:&QB<Query>,k:&KVB<Query, Key>)->BiasDm<Query, Key>{
 let kt:TrfTensor<bf16,Chip,Cl,Sl<Query>,m![Key%8],m![Key/8,Dim]>=device.sub.begin(k.view())
 .fetch::<m![Key%8,Key/8,Dim/16],m![Dim%16]>().collect::<m![Key%8,Key/8,Dim/16],m![Dim%16]>().to_trf();
 device.main.begin(q.view()).fetch::<m![Query/32,Dim/16],m![Dim%16]>().collect::<m![Query/32,Dim/16],m![Dim%16]>()
 .contract_outer::<m![Query/32,Dim/32,Key/8],m![Dim%32],_,_,_>(&kt).contract_packet::<m![1]>()
 .contract_time::<m![Query/32,Key/8]>().contract_lane::<m![Query/32,Key/8],m![Key%8]>(LaneMode::Interleaved).commit_trim::<m![Key%8]>().commit()
}
/// `p · v` of one head: BF16 operands, FP32 sums.
fn ce_av<Query: AxisName, Key: AxisName>(device:&mut Device,p:&PROBB<Query, Key>,v:&KVB<Query, Key>)->ProjectedDm<Query>{
 let vt_dm:DmTensor<bf16,Chip,Cl,Sl<Query>,m![Dim,Key]>=device.sub.begin(v.view()).fetch::<m![Key/4,Dim/8,Key%4],m![Dim%8]>()
 .collect::<m![Key/4,Dim/8,Key%4],m![Dim%8 #16]>().transpose::<m![Key/4,Dim/8,Dim%8],m![Key%4 #16]>().commit_trim::<m![Key%4]>().commit();
 let vt:TrfTensor<bf16,Chip,Cl,Sl<Query>,m![Dim%8],m![Dim/8,Key]>=device.sub.begin(vt_dm.view())
 .fetch::<m![Dim%8,Dim/8,Key/16],m![Key%16]>().collect::<m![Dim%8,Dim/8,Key/16],m![Key%16]>().to_trf();
 device.main.begin(p.view()).fetch::<m![Query/32,Key/16],m![Key%16]>().collect::<m![Query/32,Key/16],m![Key%16]>()
 .contract_outer::<m![Query/32,Key/32,Dim/8],m![Key%32],_,_,_>(&vt).contract_packet::<m![1]>()
 .contract_time::<m![Query/32,Dim/8]>().contract_lane::<m![Query/32,Dim/8],m![Dim%8]>(LaneMode::Interleaved).commit_trim::<m![Dim%8]>().commit()
}
/// `bf16(q) · kᵀ` in FP32, unscaled.
pub fn score_sums<Query: AxisName, Key: AxisName>(device:&mut Device,q:&ProjectedDm<Query>,k:&KvOperandDm<Query, Key>)->BiasDm<Query, Key>{
 let qh=round_queries::<Query>(device,q);

 ce_qk::<Query, Key>(device,&qh,k)
}
/// `bf16(p) · v` in FP32.
pub fn context_sums<Query: AxisName, Key: AxisName>(device:&mut Device,prob:&BiasDm<Query, Key>,v:&KvOperandDm<Query, Key>)->ProjectedDm<Query>{ let ph=round_probabilities::<Query, Key>(device,prob);

 ce_av::<Query, Key>(device,&ph,v)
}
pub fn key_operand<Query: AxisName, Key: AxisName>(device:&mut Device,x:&KeyProjectedDm<Key>)->KvOperandDm<Query, Key>{
 let operand:DmTensor<bf16,Chip,Cl,KSl<Key>,m![Key/32,Dim]>=device.main.begin(x.view()).fetch::<m![Key/32,Dim/8],m![Dim%8]>()
 .collect::<m![Key/32,Dim/8],m![Dim%8]>().cast::<bf16,m![Dim%8 #16]>().commit_trim::<m![Dim%8]>().commit();
 operand.to_dm(&mut device.tdma)
}
fn round_projected<Query: AxisName>(device:&mut Device,x:&ProjectedDm<Query>)->ProjectedDm<Query>{
 let r:DmTensor<bf16,Chip,Cl,Sl<Query>,m![Query/32,Dim]>=device.main.begin(x.view()).fetch::<m![Query/32,Dim/8],m![Dim%8]>()
 .collect::<m![Query/32,Dim/8],m![Dim%8]>().cast::<bf16,m![Dim%8 #16]>().commit_trim::<m![Dim%8]>().commit();
 device.sub.begin(r.view()).fetch::<m![Query/32,Dim/8],m![Dim%8]>().fetch_cast::<f32>()
 .collect::<m![Query/32,Dim/8],m![Dim%8]>().commit_trim::<m![Dim%8]>().commit()
}
fn round_scores<Query: AxisName, Key: AxisName>(device:&mut Device,x:&BiasDm<Query, Key>)->BiasDm<Query, Key>{
 let r:DmTensor<bf16,Chip,Cl,Sl<Query>,m![Query/32,Key]>=device.main.begin(x.view()).fetch::<m![Query/32,Key/8],m![Key%8]>()
 .collect::<m![Query/32,Key/8],m![Key%8]>().cast::<bf16,m![Key%8 #16]>().commit_trim::<m![Key%8]>().commit();
 device.sub.begin(r.view()).fetch::<m![Query/32,Key/8],m![Key%8]>().fetch_cast::<f32>()
 .collect::<m![Query/32,Key/8],m![Key%8]>().commit_trim::<m![Key%8]>().commit()
}
pub fn scores<Query: AxisName, Key: AxisName>(device:&mut Device,q:&ProjectedDm<Query>,k:&KvOperandDm<Query, Key>)->BiasDm<Query, Key>{let x=score_sums::<Query, Key>(device,q,k);round_scores::<Query, Key>(device,&x)}
fn mask_logits<Query: AxisName, Key: AxisName>(device:&mut Device,mask:&MaskDm<Query, Key>)->VrfTensor<f32,Chip,Cl,Sl<Query>,m![Key]>{
 device.sub.begin(mask.view()).fetch::<m![Key/8],m![Key%8]>().collect::<m![Key/8],m![Key%8]>()
 .vector_init().vector_intra_slice_tag(TagMode::Zero).vector_narrow_split::<m![Key/4],m![Key%4]>().vector_fp_binary(FpBinaryOp::SubF,1f32)
 .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0),1e6f32).vector_widen_concat::<m![Key/8],m![Key%8]>().vector_final().to_vrf()
}
pub(crate) fn scale_scores<Query: AxisName, Key: AxisName>(device:&mut Device,score:&BiasDm<Query, Key>)->BiasDm<Query, Key>{
 device.main.begin(score.view()).fetch::<m![Query/32,Key/8],m![Key%8]>().collect::<m![Query/32,Key/8],m![Key%8]>()
 .vector_init().vector_intra_slice_tag(TagMode::Zero).vector_narrow_split::<m![Query/32,Key/4],m![Key%4]>().vector_fp_div(6.928_203_f32)
 .vector_widen_concat::<m![Query/32,Key/8],m![Key%8]>().vector_final().commit_trim::<m![Key%8]>().commit()
}
fn softmax_of_scaled<Query: AxisName, Key: AxisName>(device:&mut Device,scaled:&BiasDm<Query, Key>,bias:&BiasDm<Query, Key>,mask_terms:&VrfTensor<f32,Chip,Cl,Sl<Query>,m![Key]>)->BiasDm<Query, Key>{
 let logits:BiasDm<Query, Key>=device.main.begin_interleaved::<Residual2,_,_,_,_,_>(scaled.view(),bias.view()).fetch::<m![Query/32,Key/8,Residual2],m![Key%8]>()
 .collect::<m![Query/32,Key/8,Residual2],m![Key%8]>().vector_init().vector_intra_slice_unzip::<Residual2,m![Query/32,Key/8]>()
 .vector_narrow_split::<m![Query/32,Key/4],m![Key%4]>().vector_fp_zip(FpBinaryOp::AddF)
 .vector_widen_concat::<m![Query/32,Key/8],m![Key%8]>().vector_clip(ClipBinaryOpF32::Add,mask_terms).vector_final().commit_trim::<m![Key%8]>().commit();
 let max:VrfTensor<f32,Chip,Cl,Sl<Query>,m![Query/32,1 #8]>=device.main.begin(logits.view()).fetch::<m![Query/32,Key/8],m![Key%8]>().collect::<m![Query/32,Key/8],m![Key%8]>()
 .vector_init().vector_intra_slice_tag(TagMode::Zero).vector_narrow_split::<m![Query/32,Key/4],m![Key%4]>().vector_intra_slice_reduce::<Key,m![Query/32],m![1 #4]>(IntraSliceReduceOpF32::Max)
 .vector_widen_pad::<m![1 #8]>().vector_final().to_vrf(&mut device.sub);
 let exp:BiasDm<Query, Key>=device.main.begin(logits.view()).fetch::<m![Query/32,Key/8],m![Key%8]>().collect::<m![Query/32,Key/8],m![Key%8]>()
 .vector_init().vector_intra_slice_tag(TagMode::Zero).vector_narrow_split::<m![Query/32,Key/4],m![Key%4]>().vector_fp_binary(FpBinaryOp::SubF,&max).vector_fp_unary(FpUnaryOp::Exp)
 .vector_widen_concat::<m![Query/32,Key/8],m![Key%8]>().vector_final().commit_trim::<m![Key%8]>().commit();
 let sum:VrfTensor<f32,Chip,Cl,Sl<Query>,m![Query/32,1 #8]>=device.main.begin(exp.view()).fetch::<m![Query/32,Key/8],m![Key%8]>().collect::<m![Query/32,Key/8],m![Key%8]>()
 .vector_init().vector_intra_slice_tag(TagMode::Zero).vector_narrow_split::<m![Query/32,Key/4],m![Key%4]>().vector_intra_slice_reduce::<Key,m![Query/32],m![1 #4]>(IntraSliceReduceOpF32::Add)
 .vector_widen_pad::<m![1 #8]>().vector_final().to_vrf(&mut device.sub);
 device.main.begin(exp.view()).fetch::<m![Query/32,Key/8],m![Key%8]>().collect::<m![Query/32,Key/8],m![Key%8]>()
 .vector_init().vector_intra_slice_tag(TagMode::Zero).vector_narrow_split::<m![Query/32,Key/4],m![Key%4]>().vector_fp_div(&sum)
 .vector_widen_concat::<m![Query/32,Key/8],m![Key%8]>().vector_final().commit_trim::<m![Key%8]>().commit()
}
/// The masked softmax over keys, in FP32.
pub fn softmax<Query: AxisName, Key: AxisName>(device:&mut Device,score:&BiasDm<Query, Key>,bias:&BiasDm<Query, Key>,mask:&MaskDm<Query, Key>)->BiasDm<Query, Key>{
 let mask_terms=mask_logits::<Query, Key>(device,mask);
 let scaled=scale_scores::<Query, Key>(device,score);
 let scaled=round_scores::<Query, Key>(device,&scaled);
 softmax_of_scaled::<Query, Key>(device,&scaled,bias,&mask_terms)
}
pub fn context<Query: AxisName, Key: AxisName>(device:&mut Device,p:&BiasDm<Query, Key>,v:&KvOperandDm<Query, Key>)->ProjectedDm<Query>{let x=context_sums::<Query, Key>(device,p,v);round_projected::<Query>(device,&x)}
fn sigmoid_rows<Query: AxisName>(device:&mut Device,logit:&ProjectedDm<Query>)->ProjectedDm<Query>{
 device.main.begin(logit.view()).fetch::<m![Query/32,Dim/8],m![Dim%8]>().collect::<m![Query/32,Dim/8],m![Dim%8]>()
 .vector_init().vector_intra_slice_tag(TagMode::Zero).vector_narrow_split::<m![Query/32,Dim/4],m![Dim%4]>().vector_fp_unary(FpUnaryOp::Sigmoid)
 .vector_widen_concat::<m![Query/32,Dim/8],m![Dim%8]>().vector_final().commit_trim::<m![Dim%8]>().commit()
}
fn product_rows<Query: AxisName>(
    device: &mut Device,
    lhs: &ProjectedDm<Query>,
    rhs: &ProjectedDm<Query>,
) -> ProjectedDm<Query> {
    zip_rows::<Cl, Sl<Query>, m![Query / 32, Dim], m![Query / 32, Dim / 8], m![Query / 32, Dim / 4], Dim>(
        device,
        lhs,
        rhs,
        FpBinaryOp::MulF(FpMulAlu::Mul0),
    )
}
pub fn gate<Query: AxisName>(device:&mut Device,context:&ProjectedDm<Query>,logit:&ProjectedDm<Query>)->ProjectedDm<Query>{
 let gate=sigmoid_rows::<Query>(device,logit);
 let gate=round_projected::<Query>(device,&gate);
 let product=product_rows::<Query>(device,context,&gate);
 round_projected::<Query>(device,&product)
}

pub(crate) fn halves<Query: AxisName, Feature: AxisName>(
    device: &mut Device,
    rows: &DmTensor<f32, Chip, Cl, Sl<Query>, m![Query / 32, Feature]>,
) -> (
    DmTensor<bf16, Chip, Cl, Sl<Query>, m![Query / 32, Feature]>,
    DmTensor<bf16, Chip, Cl, Sl<Query>, m![Query / 32, Feature]>,
) {
    let high: DmTensor<bf16, Chip, Cl, Sl<Query>, m![Query / 32, Feature]> =
        ve_cast_bf16!(device.main, rows.view(), [Query / 32], Feature);
    let wide: DmTensor<f32, Chip, Cl, Sl<Query>, m![Query / 32, Feature]> =
        ve_widen_f32!(device.sub, high.view(), [Query / 32], [Feature], Feature);
    let low =
        ve_zip_to_bf16!(device.main, rows.view(), wide.view(), FpBinaryOp::SubF, Residual2, [Query / 32], [Feature], Feature);
    (high, low)
}

fn add<Query: AxisName, Feature: AxisName>(
    device: &mut Device,
    lhs: &DmTensor<f32, Chip, Cl, Sl<Query>, m![Query / 32, Feature]>,
    rhs: &DmTensor<f32, Chip, Cl, Sl<Query>, m![Query / 32, Feature]>,
) -> DmTensor<f32, Chip, Cl, Sl<Query>, m![Query / 32, Feature]> {
    zip_rows::<
        Cl,
        Sl<Query>,
        m![Query / 32, Feature],
        m![Query / 32, Feature / 8],
        m![Query / 32, Feature / 4],
        Feature,
    >(device, lhs, rhs, FpBinaryOp::AddF)
}

/// The faithful scores `q · kᵀ` in FP32: `q_hi·k_hi + q_lo·k_hi + q_hi·k_lo`, unscaled.
pub fn faithful_scores<Query: AxisName, Key: AxisName>(
    device: &mut Device,
    queries: &ProjectedDm<Query>,
    keys: &(KvOperandDm<Query, Key>, KvOperandDm<Query, Key>),
) -> BiasDm<Query, Key> {
    let (high, low) = halves::<Query, Dim>(device, queries);
    halves_product(
        device,
        (&high, &low),
        (&keys.0, &keys.1),
        |device, queries, keys| ce_qk::<Query, Key>(device, queries, keys),
        |device, lhs, rhs| add::<Query, Key>(device, lhs, rhs),
    )
}

/// The faithful masked softmax: [`softmax`] without the scaled scores' rounding.
pub fn faithful_softmax<Query: AxisName, Key: AxisName>(
    device: &mut Device,
    score: &BiasDm<Query, Key>,
    bias: &BiasDm<Query, Key>,
    mask: &MaskDm<Query, Key>,
) -> BiasDm<Query, Key> {
    let mask_terms = mask_logits::<Query, Key>(device, mask);
    let scaled = scale_scores::<Query, Key>(device, score);
    softmax_of_scaled::<Query, Key>(device, &scaled, bias, &mask_terms)
}

/// The faithful context `p · v` in FP32: `p_hi·v_hi + p_lo·v_hi + p_hi·v_lo`.
pub fn faithful_context<Query: AxisName, Key: AxisName>(
    device: &mut Device,
    probabilities: &BiasDm<Query, Key>,
    values: &(KvOperandDm<Query, Key>, KvOperandDm<Query, Key>),
) -> ProjectedDm<Query> {
    let (high, low) = halves::<Query, Key>(device, probabilities);
    halves_product(
        device,
        (&high, &low),
        (&values.0, &values.1),
        |device, probabilities, values| ce_av::<Query, Key>(device, probabilities, values),
        |device, lhs, rhs| add::<Query, Dim>(device, lhs, rhs),
    )
}

/// The faithful gate `sigmoid(g) · context` in FP32.
pub fn faithful_gate<Query: AxisName>(device: &mut Device, context: &ProjectedDm<Query>, logit: &ProjectedDm<Query>) -> ProjectedDm<Query> {
    let gate = sigmoid_rows::<Query>(device, logit);
    product_rows::<Query>(device, context, &gate)
}
