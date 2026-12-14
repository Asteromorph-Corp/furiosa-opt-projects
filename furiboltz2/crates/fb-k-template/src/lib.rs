//! The template module's kernels ([`template`]) at the two token buckets that run templates, 256 ([`tokens256`]) and
//! 512 ([`tokens512`]). The module's `z_norm` and `z_proj` run as the MSA module's pair LayerNorm and 128-to-128
//! projection of the same bucket.
#![feature(proc_macro_hygiene)]
#![feature(register_tool)]
#![register_tool(furiosa_opt)]

pub mod template;

use fb_prim::nn::layout::Place;
use fb_prim::nn::ops::{AddHalves, RoundedSum, ScaledFirstReciprocalPass};
use fb_prim::nn::rows::{AsRows, InTiles, ProjectionLayout, RowLayout, RowNorm, RowProjection, Rowwise, Selected, Whole};
use fb_prim::nn::{Chip, Module};
pub use fb_prim::shape::PairChannels;
use furiosa_opt_std::prelude::*;
pub use template::{Channels, Copies, Feature, FeatureInputs};
use template::{AccumulateValid, MeanRelu, PairFeatures, PairPlace, PairTile};

pub mod tokens256 {
    use super::*;
    pub use fb_prim::shape::tokens256::{Partners, Tokens};

    axes![Pairs = 65536];

    pub type PairState = HbmTensor<f32, Chip, m![Tokens, Partners, PairChannels]>;

    pub type PairUpdate = HbmTensor<bf16, Chip, m![Tokens, Partners, PairChannels]>;

    pub type TemplateState = HbmTensor<f32, Chip, m![Tokens, Partners, Channels]>;

    impl<Features: AxisName> RowLayout<Features, PairTile> for Pairs {
        type Place = PairPlace<Pairs>;
    }

    impl RowLayout<PairChannels, Whole> for Pairs {
        type Place = Place<m![Pairs / 32768], m![Pairs / 128 % 256], m![Pairs % 128]>;
    }

    impl ProjectionLayout for Pairs {
        type Walk = Selected<InTiles<m![1024]>>;
    }

    impl<Features: AxisName> RowLayout<Features, Selected<InTiles<m![1024]>>> for Pairs {
        type Place = Place<m![Pairs % 1024 / 512], m![Pairs % 1024 / 2 % 256], m![Pairs % 1024 % 2]>;
    }

    #[device(chip = 1)]
    pub fn distance_bins(device: &mut Device, raw: &PairFeatures<Pairs>) -> PairFeatures<Pairs> {
        template::distance_bins(device, raw)
    }

    #[device(chip = 1)]
    pub fn frame_features(
        device: &mut Device,
        raw: &PairFeatures<Pairs>,
        features: &PairFeatures<Pairs>,
    ) -> PairFeatures<Pairs> {
        template::frame_features(device, raw, features)
    }

    #[device(chip = 1)]
    pub fn residue_features(
        device: &mut Device,
        raw: &PairFeatures<Pairs>,
        features: &PairFeatures<Pairs>,
    ) -> PairFeatures<Pairs, bf16> {
        template::residue_features(device, raw, features)
    }

    #[device(chip = 1)]
    pub fn project_features(
        device: &mut Device,
        features: &HbmTensor<bf16, Chip, m![Pairs, FeatureInputs]>,
        weight: &HbmTensor<bf16, Chip, m![PairChannels, FeatureInputs]>,
    ) -> HbmTensor<bf16, Chip, m![Pairs, PairChannels]> {
        RowProjection::<Pairs, FeatureInputs, _>::stage(device, weight).forward(device, features)
    }

    /// `z′ = z_proj(z_norm(z)) + a_proj(a_t)`: both rounded to BF16, as autocast leaves them, and the sum too.
    #[device(chip = 1)]
    pub fn add_projections(device: &mut Device, a: &PairUpdate, b: &PairUpdate) -> PairState {
        let sum = Rowwise::<_, Pairs, PairChannels, PairTile>::of(RoundedSum).forward(device, (AsRows::new(a), AsRows::new(b)));
        // SAFETY: the pair rows under the pair state's name.
        unsafe { sum.reshape() }
    }

    #[device(chip = 1)]
    pub fn add_pairs(device: &mut Device, a: &PairState, b: &PairState) -> PairState {
        let sum = Rowwise::<_, Pairs, PairChannels, PairTile>::of(AddHalves).forward(device, (AsRows::new(a), AsRows::new(b)));
        // SAFETY: the pair rows under the pair state's name.
        unsafe { sum.reshape() }
    }

    #[device(chip = 1)]
    pub fn copy_pairs(device: &mut Device, z: &PairState) -> PairState {
        let copy = template::copy_pairs::<Pairs, _>(device, z);
        // SAFETY: the pair rows under the pair state's name.
        unsafe { copy.reshape() }
    }

    #[device(chip = 1)]
    pub fn first_channels(device: &mut Device, z: &PairState) -> TemplateState {
        let first = template::first_channels::<Pairs, _>(device, z);
        // SAFETY: the template rows under the template state's name.
        unsafe { first.reshape() }
    }

    /// `v_norm(z_t)`: LayerNorm of each pair in FP32, `1 / σ` in a pass of its own.
    #[device(chip = 1)]
    pub fn normalize(
        device: &mut Device,
        state: &TemplateState,
        weight: &HbmTensor<f32, Chip, m![Channels]>,
        bias: &HbmTensor<f32, Chip, m![Channels]>,
    ) -> TemplateState {
        let norm = RowNorm::<Pairs, Channels, PairTile, ScaledFirstReciprocalPass>::new(weight, bias);
        // SAFETY: the template rows under the template state's name.
        unsafe { norm.forward(device, AsRows::new(state)).reshape() }
    }

    #[device(chip = 1)]
    pub fn accumulate(
        device: &mut Device,
        sum: &TemplateState,
        value: &TemplateState,
        valid: &HbmTensor<f32, Chip, m![1 # 8]>,
    ) -> TemplateState {
        let sum = Rowwise::<_, Pairs, Channels, PairTile>::of(AccumulateValid { valid }).forward(device, (AsRows::new(sum), AsRows::new(value)));
        // SAFETY: the template rows under the template state's name.
        unsafe { sum.reshape() }
    }

    /// `bf16(relu(sum / count))`.
    #[device(chip = 1)]
    pub fn mean_relu(
        device: &mut Device,
        sum: &TemplateState,
        count: &HbmTensor<f32, Chip, m![1 # 8]>,
    ) -> HbmTensor<bf16, Chip, m![Tokens, Partners, Channels]> {
        let mean = Rowwise::<_, Pairs, Channels, PairTile>::of(MeanRelu { count }).forward(device, AsRows::new(sum));
        // SAFETY: the template rows under the template state's name.
        unsafe { mean.reshape() }
    }

    #[device(chip = 1)]
    pub fn project_output(
        device: &mut Device,
        mean: &HbmTensor<bf16, Chip, m![Pairs, Channels]>,
        weight: &HbmTensor<bf16, Chip, m![PairChannels, Channels]>,
    ) -> HbmTensor<bf16, Chip, m![Pairs, PairChannels]> {
        RowProjection::<Pairs, Channels, _>::stage(device, weight).forward(device, mean)
    }

    /// The zero update of a request without a valid template. `z` is unread.
    #[device(chip = 1)]
    pub fn zeros(device: &mut Device, _z: &PairState) -> PairUpdate {
        let update = template::zeros::<Pairs>(device);
        // SAFETY: the pair rows under the pair update's name.
        unsafe { update.reshape() }
    }
}

pub mod tokens512 {
    use super::*;
    pub use fb_prim::shape::tokens512::{Partners, Tokens};

    axes![Pairs = 262144];

    pub type PairState = HbmTensor<f32, Chip, m![Tokens, Partners, PairChannels]>;

    pub type PairUpdate = HbmTensor<bf16, Chip, m![Tokens, Partners, PairChannels]>;

    pub type TemplateState = HbmTensor<f32, Chip, m![Tokens, Partners, Channels]>;

    impl<Features: AxisName> RowLayout<Features, PairTile> for Pairs {
        type Place = PairPlace<Pairs>;
    }

    impl RowLayout<PairChannels, Whole> for Pairs {
        type Place = Place<m![Pairs / 131072], m![Pairs / 512 % 256], m![Pairs % 512]>;
    }

    impl ProjectionLayout for Pairs {
        type Walk = Selected<InTiles<m![1024]>>;
    }

    impl<Features: AxisName> RowLayout<Features, Selected<InTiles<m![1024]>>> for Pairs {
        type Place = Place<m![Pairs % 1024 / 512], m![Pairs % 1024 / 2 % 256], m![Pairs % 1024 % 2]>;
    }

    #[device(chip = 1)]
    pub fn distance_bins(device: &mut Device, raw: &PairFeatures<Pairs>) -> PairFeatures<Pairs> {
        template::distance_bins(device, raw)
    }

    #[device(chip = 1)]
    pub fn frame_features(
        device: &mut Device,
        raw: &PairFeatures<Pairs>,
        features: &PairFeatures<Pairs>,
    ) -> PairFeatures<Pairs> {
        template::frame_features(device, raw, features)
    }

    #[device(chip = 1)]
    pub fn residue_features(
        device: &mut Device,
        raw: &PairFeatures<Pairs>,
        features: &PairFeatures<Pairs>,
    ) -> PairFeatures<Pairs, bf16> {
        template::residue_features(device, raw, features)
    }

    #[device(chip = 1)]
    pub fn project_features(
        device: &mut Device,
        features: &HbmTensor<bf16, Chip, m![Pairs, FeatureInputs]>,
        weight: &HbmTensor<bf16, Chip, m![PairChannels, FeatureInputs]>,
    ) -> HbmTensor<bf16, Chip, m![Pairs, PairChannels]> {
        RowProjection::<Pairs, FeatureInputs, _>::stage(device, weight).forward(device, features)
    }

    /// `z′ = z_proj(z_norm(z)) + a_proj(a_t)`: both rounded to BF16, as autocast leaves them, and the sum too.
    #[device(chip = 1)]
    pub fn add_projections(device: &mut Device, a: &PairUpdate, b: &PairUpdate) -> PairState {
        let sum = Rowwise::<_, Pairs, PairChannels, PairTile>::of(RoundedSum).forward(device, (AsRows::new(a), AsRows::new(b)));
        // SAFETY: the pair rows under the pair state's name.
        unsafe { sum.reshape() }
    }

    #[device(chip = 1)]
    pub fn add_pairs(device: &mut Device, a: &PairState, b: &PairState) -> PairState {
        let sum = Rowwise::<_, Pairs, PairChannels, PairTile>::of(AddHalves).forward(device, (AsRows::new(a), AsRows::new(b)));
        // SAFETY: the pair rows under the pair state's name.
        unsafe { sum.reshape() }
    }

    #[device(chip = 1)]
    pub fn copy_pairs(device: &mut Device, z: &PairState) -> PairState {
        let copy = template::copy_pairs::<Pairs, _>(device, z);
        // SAFETY: the pair rows under the pair state's name.
        unsafe { copy.reshape() }
    }

    #[device(chip = 1)]
    pub fn first_channels(device: &mut Device, z: &PairState) -> TemplateState {
        let first = template::first_channels::<Pairs, _>(device, z);
        // SAFETY: the template rows under the template state's name.
        unsafe { first.reshape() }
    }

    /// `v_norm(z_t)`: LayerNorm of each pair in FP32, `1 / σ` in a pass of its own.
    #[device(chip = 1)]
    pub fn normalize(
        device: &mut Device,
        state: &TemplateState,
        weight: &HbmTensor<f32, Chip, m![Channels]>,
        bias: &HbmTensor<f32, Chip, m![Channels]>,
    ) -> TemplateState {
        let norm = RowNorm::<Pairs, Channels, PairTile, ScaledFirstReciprocalPass>::new(weight, bias);
        // SAFETY: the template rows under the template state's name.
        unsafe { norm.forward(device, AsRows::new(state)).reshape() }
    }

    #[device(chip = 1)]
    pub fn accumulate(
        device: &mut Device,
        sum: &TemplateState,
        value: &TemplateState,
        valid: &HbmTensor<f32, Chip, m![1 # 8]>,
    ) -> TemplateState {
        let sum = Rowwise::<_, Pairs, Channels, PairTile>::of(AccumulateValid { valid }).forward(device, (AsRows::new(sum), AsRows::new(value)));
        // SAFETY: the template rows under the template state's name.
        unsafe { sum.reshape() }
    }

    /// `bf16(relu(sum / count))`.
    #[device(chip = 1)]
    pub fn mean_relu(
        device: &mut Device,
        sum: &TemplateState,
        count: &HbmTensor<f32, Chip, m![1 # 8]>,
    ) -> HbmTensor<bf16, Chip, m![Tokens, Partners, Channels]> {
        let mean = Rowwise::<_, Pairs, Channels, PairTile>::of(MeanRelu { count }).forward(device, AsRows::new(sum));
        // SAFETY: the template rows under the template state's name.
        unsafe { mean.reshape() }
    }

    #[device(chip = 1)]
    pub fn project_output(
        device: &mut Device,
        mean: &HbmTensor<bf16, Chip, m![Pairs, Channels]>,
        weight: &HbmTensor<bf16, Chip, m![PairChannels, Channels]>,
    ) -> HbmTensor<bf16, Chip, m![Pairs, PairChannels]> {
        RowProjection::<Pairs, Channels, _>::stage(device, weight).forward(device, mean)
    }

    /// The zero update of a request without a valid template. `z` is unread.
    #[device(chip = 1)]
    pub fn zeros(device: &mut Device, _z: &PairState) -> PairUpdate {
        let update = template::zeros::<Pairs>(device);
        // SAFETY: the pair rows under the pair update's name.
        unsafe { update.reshape() }
    }
}
