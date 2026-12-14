//! Static confidence feature gates; no predicted or learned data is evaluated here.
use crate::model::{contact::Contacts, pipeline::StageId};
use eyre::{Result, ensure};
pub struct ConditioningFeatures {
    pub(super) n: usize,
    pub(super) bonds: Vec<f32>,
    pub(super) bond_types: Vec<i64>,
    pub(super) contact_kinds: Vec<i64>,
    /// Device-encoded contact rows when any pair is POCKET/BINDER/CONTACT; `contact_kinds` is then unused.
    pub(super) active: Option<Contacts>,
}
impl ConditioningFeatures {
    pub fn from_features(
        n: usize,
        bonds: &[f32],
        bond_types: &[i64],
        contacts: &[f32],
        thresholds: &[f32],
    ) -> Result<Self> {
        ensure!(
            (1..=512).contains(&n)
                && bonds.len() == n * n
                && bond_types.len() == n * n
                && contacts.len() == n * n * 5,
            "confidence conditioning feature shape"
        );
        ensure!(
            bonds.iter().all(|x| x.is_finite()),
            "nonfinite confidence bond feature"
        );
        ensure!(
            bond_types.iter().all(|x| (0..7).contains(x)),
            "confidence bond-type index outside native table"
        );
        let mut contact_kinds = Vec::with_capacity(n * n);
        let mut active = None;
        for contact in contacts.chunks_exact(5) {
            if contact == [1., 0., 0., 0., 0.] {
                contact_kinds.push(0);
            } else if contact == [0., 1., 0., 0., 0.] {
                contact_kinds.push(1);
            } else {
                active = Contacts::from_features(n, contacts, thresholds, StageId::Confidence)?;
                contact_kinds = vec![0; n * n];
                break;
            }
        }
        Ok(Self {
            n,
            bonds: bonds.to_vec(),
            bond_types: bond_types.to_vec(),
            contact_kinds,
            active,
        })
    }
}
