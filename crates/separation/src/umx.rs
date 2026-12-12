//! The Open-Unmix spectrogram model (feature `umx`), inference only, on the CPU.
//!
//! Implemented from the Open-Unmix paper (Stöter, Uhlich, Liutkus and Mitsufuji, "Open-Unmix - A
//! Reference Implementation for Music Source Separation", JOSS 4(41) 1667, 2019), the PyTorch
//! documentation of `LSTM` (gate order input, forget, cell, output) and `BatchNorm1d` (ε = 1e-5),
//! and the tensor names and shapes in the released checkpoint. No reference code was read.
//!
//! Per frame, both channels' magnitudes up to the model's bandwidth are standardised, projected
//! to 512 values (fully connected, batch norm, tanh), run through a three-layer bidirectional LSTM
//! (256 per direction), joined with the LSTM's input, projected back up (two fully connected
//! layers with batch norm, ReLU between them) to every bin of both channels, de-standardised and
//! rectified, and multiplied by the mixture's magnitude.

use candle_core::{Device, Tensor};

use crate::SeparationError;
use crate::pth::Checkpoint;
use crate::stft::{BINS, N_FFT};

/// Hidden size and the per-direction LSTM size.
const HIDDEN: usize = 512;
const HALF: usize = HIDDEN / 2;
const GATES: usize = 4 * HALF;
const LAYERS: usize = 3;
const CHANNELS: usize = 2;
const BN_EPS: f32 = 1e-5;

fn err(e: impl std::fmt::Display) -> SeparationError {
    SeparationError::Model(e.to_string())
}

/// Batch normalisation (inference) folded into `x * mul + add`.
struct Norm {
    mul: Vec<f32>,
    add: Vec<f32>,
}

impl Norm {
    fn load(c: &mut Checkpoint, name: &str, n: usize) -> Result<Norm, SeparationError> {
        let w = c.take(&format!("{name}.weight"), &[n])?;
        let b = c.take(&format!("{name}.bias"), &[n])?;
        let mean = c.take(&format!("{name}.running_mean"), &[n])?;
        let var = c.take(&format!("{name}.running_var"), &[n])?;
        let mul: Vec<f32> = w.iter().zip(&var).map(|(w, v)| w / (v + BN_EPS).sqrt()).collect();
        let add = b.iter().zip(&mean).zip(&mul).map(|((b, m), k)| b - m * k).collect();
        Ok(Norm { mul, add })
    }

    /// Normalise every row of `x` (rows of `self.mul.len()`), then apply `f`.
    fn apply(&self, x: &mut [f32], f: impl Fn(f32) -> f32) {
        for row in x.chunks_exact_mut(self.mul.len()) {
            for ((v, m), a) in row.iter_mut().zip(&self.mul).zip(&self.add) {
                *v = f(*v * m + a);
            }
        }
    }
}

/// A weight `[out, in]` from the checkpoint, stored transposed (`[in, out]`) for `x · W`.
struct Linear {
    w: Tensor,
    inputs: usize,
    outputs: usize,
}

impl Linear {
    fn load(c: &mut Checkpoint, name: &str, outputs: usize, inputs: usize) -> Result<Linear, SeparationError> {
        let w = c.take(name, &[outputs, inputs])?;
        let w = Tensor::from_vec(w, (outputs, inputs), &Device::Cpu).and_then(|t| t.t()?.contiguous()).map_err(err)?;
        Ok(Linear { w, inputs, outputs })
    }

    /// `x` is `rows × inputs`, row-major; the result is `rows × outputs`.
    fn forward(&self, x: &[f32]) -> Result<Vec<f32>, SeparationError> {
        let rows = x.len() / self.inputs;
        if rows == 0 {
            return Ok(Vec::new());
        }
        let t = Tensor::from_slice(x, (rows, self.inputs), &Device::Cpu).map_err(err)?;
        let y = t.matmul(&self.w).and_then(|y| y.flatten_all()?.to_vec1::<f32>()).map_err(err)?;
        debug_assert_eq!(y.len(), rows * self.outputs);
        Ok(y)
    }
}

/// One direction of one LSTM layer.
struct Direction {
    input: Linear,
    /// `[GATES, HALF]`, row-major.
    recurrent: Vec<f32>,
    bias: Vec<f32>,
}

impl Direction {
    fn load(c: &mut Checkpoint, layer: usize, suffix: &str, inputs: usize) -> Result<Direction, SeparationError> {
        let input = Linear::load(c, &format!("lstm.weight_ih_l{layer}{suffix}"), GATES, inputs)?;
        let recurrent = c.take(&format!("lstm.weight_hh_l{layer}{suffix}"), &[GATES, HALF])?;
        let b_ih = c.take(&format!("lstm.bias_ih_l{layer}{suffix}"), &[GATES])?;
        let b_hh = c.take(&format!("lstm.bias_hh_l{layer}{suffix}"), &[GATES])?;
        let bias = b_ih.iter().zip(&b_hh).map(|(a, b)| a + b).collect();
        Ok(Direction { input, recurrent, bias })
    }

    /// Run over `x` (`frames × inputs`), forwards or backwards; `frames × HALF` out, in frame order.
    fn run(&self, x: &[f32], reverse: bool) -> Result<Vec<f32>, SeparationError> {
        let mut pre = self.input.forward(x)?;
        let frames = pre.len() / GATES;
        for row in pre.as_chunks_mut::<GATES>().0 {
            for (v, b) in row.iter_mut().zip(&self.bias) {
                *v += b;
            }
        }
        let mut out = vec![0f32; frames * HALF];
        let (mut h, mut c) = (vec![0f32; HALF], vec![0f32; HALF]);
        let mut g = vec![0f32; GATES];
        for step in 0..frames {
            let t = if reverse { frames - 1 - step } else { step };
            g.copy_from_slice(&pre[t * GATES..(t + 1) * GATES]);
            for (gj, w) in g.iter_mut().zip(self.recurrent.as_chunks::<HALF>().0) {
                *gj += dot(w, &h);
            }
            for k in 0..HALF {
                let i = sigmoid(g[k]);
                let f = sigmoid(g[HALF + k]);
                let cell = g[2 * HALF + k].tanh();
                let o = sigmoid(g[3 * HALF + k]);
                c[k] = f * c[k] + i * cell;
                h[k] = o * c[k].tanh();
            }
            out[t * HALF..(t + 1) * HALF].copy_from_slice(&h);
        }
        Ok(out)
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Dot product in eight independent lanes, so it vectorises.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ca, ra) = a.as_chunks::<8>();
    let (cb, rb) = b.as_chunks::<8>();
    for (x, y) in ca.iter().zip(cb) {
        for l in 0..8 {
            acc[l] += x[l] * y[l];
        }
    }
    let tail: f32 = ra.iter().zip(rb).map(|(x, y)| x * y).sum();
    acc.iter().sum::<f32>() + tail
}

/// A loaded Open-Unmix target model.
pub struct Umx {
    /// Bins the model reads (its bandwidth).
    max_bin: usize,
    input_mean: Vec<f32>,
    input_scale: Vec<f32>,
    output_scale: Vec<f32>,
    output_mean: Vec<f32>,
    fc1: Linear,
    bn1: Norm,
    lstm: Vec<[Direction; 2]>,
    fc2: Linear,
    bn2: Norm,
    fc3: Linear,
    bn3: Norm,
    pub window: Vec<f32>,
    pub sample_rate: u32,
}

impl Umx {
    pub fn load(mut c: Checkpoint) -> Result<Umx, SeparationError> {
        let max_bin = c.tensors.get("input_mean").and_then(|t| t.shape.first().copied()).ok_or_else(|| err("missing tensor `input_mean`"))?;
        if max_bin == 0 || max_bin > BINS {
            return Err(err(format!("the model reads {max_bin} bins; at most {BINS} are possible")));
        }
        let rate = c.take("sample_rate", &[])?;
        let sample_rate = rate.first().map_or(0, |r| *r as u32);
        let window = c.take("stft.window", &[N_FFT])?;
        let input_mean = c.take("input_mean", &[max_bin])?;
        let input_scale = c.take("input_scale", &[max_bin])?;
        let output_scale = c.take("output_scale", &[BINS])?;
        let output_mean = c.take("output_mean", &[BINS])?;
        let fc1 = Linear::load(&mut c, "fc1.weight", HIDDEN, CHANNELS * max_bin)?;
        let bn1 = Norm::load(&mut c, "bn1", HIDDEN)?;
        let mut lstm = Vec::with_capacity(LAYERS);
        for l in 0..LAYERS {
            lstm.push([Direction::load(&mut c, l, "", HIDDEN)?, Direction::load(&mut c, l, "_reverse", HIDDEN)?]);
        }
        let fc2 = Linear::load(&mut c, "fc2.weight", HIDDEN, 2 * HIDDEN)?;
        let bn2 = Norm::load(&mut c, "bn2", HIDDEN)?;
        let fc3 = Linear::load(&mut c, "fc3.weight", CHANNELS * BINS, HIDDEN)?;
        let bn3 = Norm::load(&mut c, "bn3", CHANNELS * BINS)?;
        Ok(Umx { max_bin, input_mean, input_scale, output_scale, output_mean, fc1, bn1, lstm, fc2, bn2, fc3, bn3, window, sample_rate })
    }

    /// The target's magnitude from the mixture's: both are `frames × 2 × BINS`.
    pub fn estimate(&self, mag: &[f32]) -> Result<Vec<f32>, SeparationError> {
        let frames = mag.len() / (CHANNELS * BINS);
        let mb = self.max_bin;
        let mut x = vec![0f32; frames * CHANNELS * mb];
        for (dst, src) in x.chunks_exact_mut(mb).zip(mag.as_chunks::<BINS>().0) {
            for b in 0..mb {
                dst[b] = (src[b] + self.input_mean[b]) * self.input_scale[b];
            }
        }
        let mut h = self.fc1.forward(&x)?;
        self.bn1.apply(&mut h, f32::tanh);
        let mut u = h.clone();
        for [fw, bw] in &self.lstm {
            let (a, b) = std::thread::scope(|s| {
                let back = s.spawn(|| bw.run(&u, true));
                let a = fw.run(&u, false);
                (a, back.join().unwrap_or_else(|_| Err(err("the LSTM thread stopped"))))
            });
            let (a, b) = (a?, b?);
            for t in 0..frames {
                u[t * HIDDEN..t * HIDDEN + HALF].copy_from_slice(&a[t * HALF..(t + 1) * HALF]);
                u[t * HIDDEN + HALF..(t + 1) * HIDDEN].copy_from_slice(&b[t * HALF..(t + 1) * HALF]);
            }
        }
        // skip connection: the LSTM's input next to its output
        let mut joined = vec![0f32; frames * 2 * HIDDEN];
        for t in 0..frames {
            joined[t * 2 * HIDDEN..t * 2 * HIDDEN + HIDDEN].copy_from_slice(&h[t * HIDDEN..(t + 1) * HIDDEN]);
            joined[t * 2 * HIDDEN + HIDDEN..(t + 1) * 2 * HIDDEN].copy_from_slice(&u[t * HIDDEN..(t + 1) * HIDDEN]);
        }
        let mut y = self.fc2.forward(&joined)?;
        self.bn2.apply(&mut y, |v| v.max(0.0));
        let mut y = self.fc3.forward(&y)?;
        self.bn3.apply(&mut y, |v| v);
        for (row, m) in y.as_chunks_mut::<BINS>().0.iter_mut().zip(mag.as_chunks::<BINS>().0) {
            for b in 0..BINS {
                row[b] = (row[b] * self.output_scale[b] + self.output_mean[b]).max(0.0) * m[b];
            }
        }
        Ok(y)
    }
}
