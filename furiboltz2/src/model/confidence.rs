//! Boltz-2's confidence module on the device (`boltz/model/modules/confidencev2.py`): conditioning, the eight-layer
//! Pairformer stack, the confidence heads and the scores. A [`ConfidenceBucket`] binds a bucket's kernels.

#[path = "confidence/bucket.rs"]
mod bucket;
#[path = "confidence/conditioning.rs"]
mod conditioning;
#[path = "confidence/crop.rs"]
mod crop;
#[path = "confidence/feature_contract.rs"]
mod feature_contract;
#[path = "confidence/frames.rs"]
mod frames;
#[path = "confidence/heads.rs"]
mod heads;
#[path = "confidence/ligand_frames.rs"]
mod ligand_frames;
#[path = "confidence/request.rs"]
mod request;
#[path = "confidence/scores.rs"]
mod scores;
#[path = "confidence/stage.rs"]
mod stage;
#[path = "confidence/tiled.rs"]
pub mod tiled;
#[path = "confidence/weights.rs"]
mod weights;

pub use bucket::{ConfidenceBucket, PairAxis, TokenAxis};
pub use frames::Diagnostics;
pub use request::integers;
pub use stage::{Confidence, ConfidenceOutput, Confidences, TrunkInputs};
