//! Voice and music separation for FilmCraft (layer L2).
//!
//! * [`catalog`] — the separation model's pinned weights file (always available, so the engine can
//!   report and download it in every build).
//! * [`pth`] — a restricted reader for legacy PyTorch checkpoints: tensors only, no code is run.
//! * [`stft`] — the model's short-time Fourier transform and its inverse.
//! * [`separate`] — splitting a stereo signal into voice and the rest with any magnitude
//!   estimator, in overlapping windows so memory stays bounded however long the input is.
//! * `Separator` (feature `umx`) — the Open-Unmix UMX-HQ vocals model on candle (CPU).
//!
//! The voice is estimated, and the music is the input minus the voice, so the two always add up to
//! the input exactly.

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable))]

pub mod catalog;
pub mod pth;
pub mod separate;
pub mod stft;
#[cfg(feature = "umx")]
mod umx;

/// Sample rate the separation runs at.
pub const SAMPLE_RATE: u32 = 44_100;

/// Why separation failed.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum SeparationError {
    #[error("the voice separation model is not downloaded yet")]
    NotInstalled,
    #[error("voice separation model: {0}")]
    Model(String),
    #[error("{0}")]
    Io(String),
    #[error("stopped")]
    Cancelled,
}

/// The two parts of a stereo signal, at [`SAMPLE_RATE`]: `[left, right]` each.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Stems {
    pub voice: [Vec<f32>; 2],
    pub music: [Vec<f32>; 2],
}

/// Progress as a fraction of the work; return false to stop.
pub type Progress<'a> = &'a mut dyn FnMut(f32) -> bool;

/// The Open-Unmix UMX-HQ vocals model, loaded.
#[cfg(feature = "umx")]
pub struct Separator {
    model: umx::Umx,
}

#[cfg(feature = "umx")]
impl Separator {
    /// Load the weights file of [`catalog::FILE`] from the package directory `dir`.
    pub fn load(dir: &std::path::Path) -> Result<Separator, SeparationError> {
        let path = dir.join(catalog::FILE.name);
        if !catalog::installed_in(dir) {
            return Err(SeparationError::NotInstalled);
        }
        let bytes = std::fs::read(&path).map_err(|e| SeparationError::Io(format!("{}: {e}", path.display())))?;
        let model = umx::Umx::load(pth::read(&bytes)?)?;
        if model.sample_rate != SAMPLE_RATE {
            return Err(SeparationError::Model(format!("the model runs at {} Hz, expected {SAMPLE_RATE}", model.sample_rate)));
        }
        Ok(Separator { model })
    }

    /// Split a stereo signal at [`SAMPLE_RATE`] (both channels the same length) into voice and music.
    pub fn separate(&self, left: &[f32], right: &[f32], progress: Progress) -> Result<Stems, SeparationError> {
        let stft = stft::Stft::new(self.model.window.clone());
        separate::separate(&stft, &|mag: &[f32]| self.model.estimate(mag), left, right, progress)
    }
}
