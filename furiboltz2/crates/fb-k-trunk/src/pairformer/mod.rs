//! The Pairformer layer's kernels at the production token buckets, one module per sublayer.
pub mod attention_pair_bias;
pub mod residual_stream;
pub mod triangle_attention;
pub mod triangle_multiplication;
