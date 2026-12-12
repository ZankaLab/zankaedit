//! Short-time Fourier transform of the separation model: 4096-point frames every 1024 samples, a
//! periodic Hann window, frames centred on their hop (the signal is extended by reflection at both
//! ends), and the inverse by windowed overlap-add normalised by the summed squared window.

use filmcraft_audio_dsp::fft::Fft;

/// Frame length, hop and one-sided bins.
pub const N_FFT: usize = 4096;
pub const HOP: usize = 1024;
pub const BINS: usize = N_FFT / 2 + 1;

/// A complex spectrogram, frame-major: bin `b` of frame `f` is at `f * BINS + b`.
#[derive(Clone, Debug)]
pub struct Spectrogram {
    pub frames: usize,
    pub re: Vec<f32>,
    pub im: Vec<f32>,
}

/// The periodic Hann window of `N_FFT` points.
pub fn hann() -> Vec<f32> {
    (0..N_FFT).map(|i| (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / N_FFT as f64).cos()) as f32).collect()
}

/// Reflect index `i` (may be negative or past the end) into `0..n`, without repeating the edge.
fn reflect(i: isize, n: usize) -> usize {
    if n <= 1 {
        return 0;
    }
    let period = 2 * (n as isize - 1);
    let mut j = i.rem_euclid(period);
    if j >= n as isize {
        j = period - j;
    }
    j as usize
}

/// Number of frames for `len` samples.
pub fn frames_for(len: usize) -> usize {
    len / HOP + 1
}

pub struct Stft {
    fft: Fft,
    window: Vec<f32>,
}

impl Default for Stft {
    fn default() -> Self {
        Stft::new(hann())
    }
}

impl Stft {
    /// `window` must have `N_FFT` points.
    pub fn new(window: Vec<f32>) -> Stft {
        Stft { fft: Fft::new(N_FFT), window }
    }

    pub fn forward(&self, x: &[f32]) -> Spectrogram {
        let n = x.len();
        let frames = frames_for(n);
        let mut re = vec![0f32; frames * BINS];
        let mut im = vec![0f32; frames * BINS];
        let (mut fr, mut fi) = (vec![0f32; N_FFT], vec![0f32; N_FFT]);
        let half = (N_FFT / 2) as isize;
        for f in 0..frames {
            for k in 0..N_FFT {
                let i = (f * HOP) as isize + k as isize - half;
                fr[k] = if n == 0 { 0.0 } else { x[reflect(i, n)] * self.window[k] };
                fi[k] = 0.0;
            }
            self.fft.forward(&mut fr, &mut fi);
            re[f * BINS..(f + 1) * BINS].copy_from_slice(&fr[..BINS]);
            im[f * BINS..(f + 1) * BINS].copy_from_slice(&fi[..BINS]);
        }
        Spectrogram { frames, re, im }
    }

    /// The inverse of [`Stft::forward`], `len` samples long.
    pub fn inverse(&self, s: &Spectrogram, len: usize) -> Vec<f32> {
        let half = N_FFT / 2;
        let total = N_FFT + HOP * s.frames.saturating_sub(1);
        let mut out = vec![0f32; total];
        let mut norm = vec![0f32; total];
        let (mut fr, mut fi) = (vec![0f32; N_FFT], vec![0f32; N_FFT]);
        let scale = 1.0 / N_FFT as f32;
        for f in 0..s.frames {
            let (re, im) = (&s.re[f * BINS..(f + 1) * BINS], &s.im[f * BINS..(f + 1) * BINS]);
            fr[..BINS].copy_from_slice(re);
            fi[..BINS].copy_from_slice(im);
            // a real signal's spectrum is conjugate-symmetric
            for b in BINS..N_FFT {
                fr[b] = re[N_FFT - b];
                fi[b] = -im[N_FFT - b];
            }
            fi[0] = 0.0;
            fi[half] = 0.0;
            self.fft.inverse(&mut fr, &mut fi);
            let at = f * HOP;
            for k in 0..N_FFT {
                let w = self.window[k];
                out[at + k] += fr[k] * scale * w;
                norm[at + k] += w * w;
            }
        }
        (0..len)
            .map(|i| {
                let j = i + half;
                match (out.get(j), norm.get(j)) {
                    (Some(v), Some(n)) if *n > 1e-11 => v / n,
                    _ => 0.0,
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_restores_the_signal() {
        let x: Vec<f32> = (0..20_000).map(|i| ((i as f32 * 0.013).sin() + (i as f32 * 0.31).cos() * 0.3) * 0.5).collect();
        let st = Stft::default();
        let y = st.inverse(&st.forward(&x), x.len());
        let err = x.iter().zip(&y).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(err < 1e-4, "max error {err}");
    }

    #[test]
    fn a_tone_lands_in_its_bin() {
        let bin = 100;
        let x: Vec<f32> = (0..N_FFT * 4).map(|i| (std::f64::consts::TAU * bin as f64 * i as f64 / N_FFT as f64).sin() as f32).collect();
        let s = Stft::default().forward(&x);
        let f = 2 * BINS;
        let mag = |b: usize| s.re[f + b].hypot(s.im[f + b]);
        assert!(mag(bin) > 100.0 * mag(bin + 5));
    }
}
