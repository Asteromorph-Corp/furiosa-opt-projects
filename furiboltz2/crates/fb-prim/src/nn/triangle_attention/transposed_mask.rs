use furiosa_opt_std::prelude::*;

pub mod tokens128 {
    use super::*;
    axes![I = 128, K = 128];
    use crate::nn::Chip;
    pub fn forward(
        device: &mut Device,
        mask: &HbmTensor<f32, Chip, m![K, I]>,
    ) -> HbmTensor<f32, Chip, m![I, K]> {
        let columns: DmTensor<
            f32,
            Chip,
            m![I / (128 / 2)],
            m![I / 8 % (128 / 16) # 256],
            m![K, I % 8],
        > = mask.to_dm(&mut device.tdma);
        let transposed: DmTensor<
            f32,
            Chip,
            m![I / (128 / 2)],
            m![I / 8 % (128 / 16) # 256],
            m![I % 8, K],
        > = device
            .main
            .begin(columns.view())
            .fetch::<m![K / 2, K % 2], m![I % 8]>()
            .collect::<m![K / 2, K % 2], m![I % 8]>()
            .transpose::<m![K / 2, I % 8], m![K % 2 # 8]>()
            .commit_trim::<m![K % 2]>()
            .commit();
        transposed.to_hbm(&mut device.tdma)
    }
}

pub mod tokens256 {
    use super::*;
    axes![I = 256, K = 256];
    use crate::nn::Chip;
    pub fn forward(
        device: &mut Device,
        mask: &HbmTensor<f32, Chip, m![K, I]>,
    ) -> HbmTensor<f32, Chip, m![I, K]> {
        let columns: DmTensor<
            f32,
            Chip,
            m![I / (256 / 2)],
            m![I / 8 % (256 / 16) # 256],
            m![K, I % 8],
        > = mask.to_dm(&mut device.tdma);
        let transposed: DmTensor<
            f32,
            Chip,
            m![I / (256 / 2)],
            m![I / 8 % (256 / 16) # 256],
            m![I % 8, K],
        > = device
            .main
            .begin(columns.view())
            .fetch::<m![K / 2, K % 2], m![I % 8]>()
            .collect::<m![K / 2, K % 2], m![I % 8]>()
            .transpose::<m![K / 2, I % 8], m![K % 2 # 8]>()
            .commit_trim::<m![K % 2]>()
            .commit();
        transposed.to_hbm(&mut device.tdma)
    }
}

pub mod tokens512 {
    use super::*;
    axes![I = 512, K = 512];
    use crate::nn::Chip;
    pub fn forward(
        device: &mut Device,
        mask: &HbmTensor<f32, Chip, m![K, I]>,
    ) -> HbmTensor<f32, Chip, m![I, K]> {
        let columns: DmTensor<
            f32,
            Chip,
            m![I / (512 / 2)],
            m![I / 8 % (512 / 16) # 256],
            m![K, I % 8],
        > = mask.to_dm(&mut device.tdma);
        let transposed: DmTensor<
            f32,
            Chip,
            m![I / (512 / 2)],
            m![I / 8 % (512 / 16) # 256],
            m![I % 8, K],
        > = device
            .main
            .begin(columns.view())
            .fetch::<m![K / 2, K % 2], m![I % 8]>()
            .collect::<m![K / 2, K % 2], m![I % 8]>()
            .transpose::<m![K / 2, I % 8], m![K % 2 # 8]>()
            .commit_trim::<m![K % 2]>()
            .commit();
        transposed.to_hbm(&mut device.tdma)
    }
}
