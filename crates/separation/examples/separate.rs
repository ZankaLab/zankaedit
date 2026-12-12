//! Split a 44.1 kHz WAV file (16-bit or 32-bit float, mono or stereo) into voice and music.
//!
//! `cargo run --release -p filmcraft-separation --features umx --example separate -- <package dir> <in.wav> <out prefix>`
//!
//! Writes `<out prefix>-voice.wav` and `<out prefix>-music.wav` (stereo 32-bit float).

use std::path::Path;

fn read_wav(path: &str) -> Result<(u32, [Vec<f32>; 2]), String> {
    let b = std::fs::read(path).map_err(|e| e.to_string())?;
    if b.len() < 12 || &b[0..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return Err("not a WAV file".into());
    }
    let (mut pos, mut fmt, mut data) = (12, None, None);
    while pos + 8 <= b.len() {
        let id = &b[pos..pos + 4];
        let n = u32::from_le_bytes([b[pos + 4], b[pos + 5], b[pos + 6], b[pos + 7]]) as usize;
        let body = &b[pos + 8..(pos + 8 + n).min(b.len())];
        if id == b"fmt " {
            fmt = Some(body);
        } else if id == b"data" {
            data = Some(body);
        }
        pos += 8 + n + (n & 1);
    }
    let (fmt, data) = (fmt.ok_or("no fmt chunk")?, data.ok_or("no data chunk")?);
    let tag = u16::from_le_bytes([fmt[0], fmt[1]]);
    let ch = usize::from(u16::from_le_bytes([fmt[2], fmt[3]]));
    let rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]);
    let bits = u16::from_le_bytes([fmt[14], fmt[15]]);
    let samples: Vec<f32> = match (tag, bits) {
        (1, 16) => data.as_chunks::<2>().0.iter().map(|s| f32::from(i16::from_le_bytes(*s)) / 32768.0).collect(),
        (3, 32) => data.as_chunks::<4>().0.iter().map(|s| f32::from_le_bytes(*s)).collect(),
        _ => return Err(format!("unsupported WAV format {tag} / {bits} bits")),
    };
    let frames = samples.len() / ch.max(1);
    let l: Vec<f32> = (0..frames).map(|i| samples[i * ch]).collect();
    let r: Vec<f32> = (0..frames).map(|i| samples[i * ch + (ch - 1).min(1)]).collect();
    Ok((rate, [l, r]))
}

fn write_wav(path: &str, rate: u32, ch: &[Vec<f32>; 2]) -> Result<(), String> {
    let frames = ch[0].len();
    let data_len = (frames * 8) as u32;
    let mut b = Vec::with_capacity(44 + data_len as usize);
    b.extend(b"RIFF");
    b.extend((36 + data_len).to_le_bytes());
    b.extend(b"WAVEfmt ");
    b.extend(16u32.to_le_bytes());
    b.extend(3u16.to_le_bytes());
    b.extend(2u16.to_le_bytes());
    b.extend(rate.to_le_bytes());
    b.extend((rate * 8).to_le_bytes());
    b.extend(8u16.to_le_bytes());
    b.extend(32u16.to_le_bytes());
    b.extend(b"data");
    b.extend(data_len.to_le_bytes());
    for i in 0..frames {
        b.extend(ch[0][i].to_le_bytes());
        b.extend(ch[1][i].to_le_bytes());
    }
    std::fs::write(path, b).map_err(|e| e.to_string())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let [_, dir, input, out] = args.as_slice() else {
        return Err("usage: separate <package dir> <in.wav> <out prefix>".into());
    };
    let (rate, [l, r]) = read_wav(input)?;
    if rate != filmcraft_separation::SAMPLE_RATE {
        return Err(format!("the input is {rate} Hz; resample it to 44.1 kHz first"));
    }
    let t0 = std::time::Instant::now();
    let sep = filmcraft_separation::Separator::load(Path::new(dir)).map_err(|e| e.to_string())?;
    eprintln!("loaded in {:.2} s", t0.elapsed().as_secs_f32());
    let t1 = std::time::Instant::now();
    let stems = sep.separate(&l, &r, &mut |f| {
        eprint!("\r{:3.0} %", f * 100.0);
        true
    });
    let stems = stems.map_err(|e| e.to_string())?;
    let secs = l.len() as f32 / rate as f32;
    eprintln!("\rseparated {secs:.1} s of audio in {:.2} s", t1.elapsed().as_secs_f32());
    write_wav(&format!("{out}-voice.wav"), rate, &stems.voice)?;
    write_wav(&format!("{out}-music.wav"), rate, &stems.music)?;
    Ok(())
}
