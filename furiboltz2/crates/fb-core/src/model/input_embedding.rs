//! Feature tensor decoding shared by the API's bucket selection and the input embedding.
use super::features::FeatureBundle;
use eyre::{Result, ensure};
pub fn floats(f: &FeatureBundle, n: &str) -> Result<Vec<f32>> {
    use safetensors::Dtype;
    let t = f.tensor(n)?;
    Ok(match t.dtype() {
        Dtype::F32 => t
            .data()
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect(),
        Dtype::I64 => t
            .data()
            .chunks_exact(8)
            .map(|c| {
                let i = i64::from_le_bytes(c.try_into().unwrap());
                ensure!(
                    (-16777216..=16777216).contains(&i),
                    "{n}: integer exceeds exact feature packing"
                );
                Ok(i as f32)
            })
            .collect::<Result<_>>()?,
        Dtype::BOOL => t.data().iter().map(|x| *x as f32).collect(),
        d => eyre::bail!("{n}: unsupported feature dtype {d:?}"),
    })
}
