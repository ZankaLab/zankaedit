//! The voice separation model's weights: the vocals model of Open-Unmix UMX-HQ, pinned to its
//! release on Zenodo and checked against its SHA-256 when downloaded (by the engine, with the
//! verified downloader of `filmcraft-tts`).
//!
//! Licence: MIT, as the Zenodo record declares (record 3370489, version 1.0.1, 2019-08-14, by
//! Fabian-Robert Stöter and Antoine Liutkus). Pin verified 2026-12-12: the MD5 the record lists
//! and the SHA-256 below were computed from the downloaded file.

use std::path::{Path, PathBuf};

/// One file of the package.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WeightsFile {
    pub name: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
    pub size: u64,
}

/// Directory name of the package under the models directory.
pub const PACKAGE_ID: &str = "open-unmix-umxhq";
pub const PACKAGE_NAME: &str = "Voice separation model (Open-Unmix UMX-HQ)";
pub const LICENSE: &str = "MIT (Open-Unmix UMX-HQ weights by Fabian-Robert Stöter and Antoine Liutkus)";
pub const SOURCE: &str = "https://zenodo.org/records/3370489";

pub const FILE: WeightsFile = WeightsFile {
    name: "vocals-b62c91ce.pth",
    url: "https://zenodo.org/records/3370489/files/vocals-b62c91ce.pth?download=1",
    sha256: "b62c91cedbc7a066f1778ead5b5cecb377aa3a46a31af1cce7c5c8769339d083",
    size: 35_637_796,
};

/// The package's directory under the models directory `models`.
pub fn package_dir(models: &Path) -> PathBuf {
    models.join(PACKAGE_ID)
}

/// Whether the package directory `dir` holds the weights file at its pinned size (its contents
/// were verified when it was downloaded).
pub fn installed_in(dir: &Path) -> bool {
    std::fs::metadata(dir.join(FILE.name)).is_ok_and(|m| m.is_file() && m.len() == FILE.size)
}

/// Whether the package is installed under the models directory `models`.
pub fn installed(models: &Path) -> bool {
    installed_in(&package_dir(models))
}
