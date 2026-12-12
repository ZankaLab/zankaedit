//! Splitting a stereo signal into voice and music with a magnitude estimator.
//!
//! The signal is cut into overlapping windows ([`WINDOW`] samples, overlapping by [`OVERLAP`]) so
//! memory stays bounded. In each window both channels are transformed, the estimator gives the
//! voice's magnitude from the mixture's, and each bin gets the soft mask
//! `v² / (v² + r²)`, where `v` is the voice estimate and `r = max(|x| − v, 0)` what is left of the
//! mixture. The masked spectra are transformed back and the windows cross-faded linearly over their
//! overlap. The music is the input minus the voice.

use crate::stft::{BINS, Stft};
use crate::{Progress, SeparationError, Stems};

/// Window length and overlap, in samples at 44.1 kHz (30 s and 4 s).
pub const WINDOW: usize = 30 * 44_100;
pub const OVERLAP: usize = 4 * 44_100;

/// Estimates the voice's magnitude from the mixture's; both are `frames × 2 × BINS`.
pub type Estimator<'a> = dyn Fn(&[f32]) -> Result<Vec<f32>, SeparationError> + 'a;

/// Window starts covering `len` samples.
fn starts(len: usize) -> Vec<usize> {
    let step = WINDOW - OVERLAP;
    let mut v = vec![0];
    while v.last().is_some_and(|s| s + WINDOW < len) {
        let next = v.last().map_or(0, |s| s + step);
        v.push(next);
    }
    v
}

pub fn separate(stft: &Stft, estimate: &Estimator, left: &[f32], right: &[f32], progress: Progress) -> Result<Stems, SeparationError> {
    let len = left.len().min(right.len());
    let (left, right) = (&left[..len], &right[..len]);
    let mut voice = [vec![0f32; len], vec![0f32; len]];
    let windows = starts(len);
    for (w, &start) in windows.iter().enumerate() {
        if !progress(w as f32 / windows.len() as f32) {
            return Err(SeparationError::Cancelled);
        }
        let end = (start + WINDOW).min(len);
        let n = end - start;
        let specs = [stft.forward(&left[start..end]), stft.forward(&right[start..end])];
        let frames = specs[0].frames;
        let mut mag = vec![0f32; frames * 2 * BINS];
        for f in 0..frames {
            for (c, s) in specs.iter().enumerate() {
                let row = &mut mag[(f * 2 + c) * BINS..(f * 2 + c + 1) * BINS];
                for b in 0..BINS {
                    row[b] = s.re[f * BINS + b].hypot(s.im[f * BINS + b]);
                }
            }
        }
        let v = estimate(&mag)?;
        if v.len() != mag.len() {
            return Err(SeparationError::Model("the estimate does not match the spectrogram".into()));
        }
        let first = w == 0;
        let last = w + 1 == windows.len();
        for (c, mut s) in specs.into_iter().enumerate() {
            for f in 0..frames {
                for b in 0..BINS {
                    let i = (f * 2 + c) * BINS + b;
                    let (vm, xm) = (v[i], mag[i]);
                    let r = (xm - vm).max(0.0);
                    let (v2, r2) = (vm * vm, r * r);
                    let mask = if v2 + r2 > 0.0 { v2 / (v2 + r2) } else { 0.0 };
                    s.re[f * BINS + b] *= mask;
                    s.im[f * BINS + b] *= mask;
                }
            }
            let y = stft.inverse(&s, n);
            for (k, y) in y.into_iter().enumerate() {
                // linear cross-fade over the overlaps with the neighbouring windows
                let fade_in = if first { 1.0 } else { (k as f32 / OVERLAP as f32).min(1.0) };
                let fade_out = if last { 1.0 } else { ((n - k) as f32 / OVERLAP as f32).min(1.0) };
                voice[c][start + k] += y * fade_in * fade_out;
            }
        }
    }
    progress(1.0);
    let music = [left.iter().zip(&voice[0]).map(|(x, v)| x - v).collect(), right.iter().zip(&voice[1]).map(|(x, v)| x - v).collect()];
    Ok(Stems { voice, music })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An oracle that calls everything below `cut` "voice".
    fn low_pass(cut: usize) -> impl Fn(&[f32]) -> Result<Vec<f32>, SeparationError> {
        move |mag: &[f32]| Ok(mag.as_chunks::<BINS>().0.iter().flat_map(|row| row.iter().enumerate().map(|(b, m)| if b < cut { *m } else { 0.0 })).collect())
    }

    fn tone(len: usize, freq: f32) -> Vec<f32> {
        (0..len).map(|i| ((std::f64::consts::TAU * f64::from(freq) * i as f64 / 44_100.0).sin() * 0.4) as f32).collect()
    }

    #[test]
    fn voice_and_music_add_up_to_the_input() {
        let len = WINDOW * 2 + 12_345;
        let l: Vec<f32> = tone(len, 220.0).iter().zip(tone(len, 5_000.0)).map(|(a, b)| a + b).collect();
        let r = tone(len, 330.0);
        let s = separate(&Stft::default(), &low_pass(200), &l, &r, &mut |_| true).unwrap();
        for c in 0..2 {
            let input = if c == 0 { &l } else { &r };
            let err = input.iter().zip(&s.voice[c]).zip(&s.music[c]).map(|((x, v), m)| (x - v - m).abs()).fold(0f32, f32::max);
            assert!(err < 1e-6, "channel {c}: {err}");
        }
    }

    #[test]
    fn windows_join_without_a_seam() {
        // a 220 Hz tone (bin 20) is all voice: the estimate must match it across every window edge
        // (the input's own first and last frame are left out: the signal ends there)
        let len = WINDOW * 3;
        let x = tone(len, 220.0);
        let s = separate(&Stft::default(), &low_pass(200), &x, &x, &mut |_| true).unwrap();
        let edge = crate::stft::N_FFT;
        let (i, err) = x.iter().zip(&s.voice[0]).enumerate().take(len - edge).skip(edge).fold((0, 0f32), |m, (i, (a, b))| {
            let e = (a - b).abs();
            if e > m.1 { (i, e) } else { m }
        });
        assert!(err < 1e-3, "max error {err} at {i} of {len}");
    }

    #[test]
    fn the_estimate_decides_which_part_is_voice() {
        let len = 44_100 * 3;
        let low = tone(len, 220.0);
        let high = tone(len, 5_000.0);
        let mix: Vec<f32> = low.iter().zip(&high).map(|(a, b)| a + b).collect();
        let s = separate(&Stft::default(), &low_pass(200), &mix, &mix, &mut |_| true).unwrap();
        let energy = |x: &[f32]| x.iter().map(|v| v * v).sum::<f32>();
        let leak = |a: &[f32], b: &[f32]| energy(&a.iter().zip(b).map(|(x, y)| x - y).collect::<Vec<_>>()) / energy(b);
        assert!(leak(&s.voice[0], &low) < 1e-3);
        assert!(leak(&s.music[0], &high) < 1e-3);
    }

    #[test]
    fn stopping_returns_cancelled() {
        let x = tone(44_100, 220.0);
        assert_eq!(separate(&Stft::default(), &low_pass(10), &x, &x, &mut |_| false), Err(SeparationError::Cancelled));
    }

    #[test]
    fn short_and_empty_inputs_work() {
        for len in [0, 1, 100, 3000] {
            let x = tone(len, 220.0);
            let s = separate(&Stft::default(), &low_pass(10), &x, &x, &mut |_| true).unwrap();
            assert_eq!(s.voice[0].len(), len);
            assert_eq!(s.music[1].len(), len);
        }
    }
}
