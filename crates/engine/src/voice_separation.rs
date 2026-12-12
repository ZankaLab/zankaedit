//! Separate Voice and Music: split a clip's audio into the voice and everything else, on this
//! computer, with the Open-Unmix UMX-HQ vocals model (`filmcraft-separation`).
//!
//! | command | does |
//! |---|---|
//! | `audio.voiceSeparationModel` | the model package: installed, size, licence, source, whether this build can run it |
//! | `audio.downloadVoiceSeparationModel` | download the model (34 MB, SHA-256 checked) as a background job |
//! | `clip.separateVoice` | separate the selected clip's audio in a background job, then add the parts to the timeline |
//!
//! **`clip.separateVoice {clip?, keep="both"|"voice"|"music", download=false, wait=false}`** works
//! on one clip: `clip`, else the first selected clip on an audio track, else the audio clip linked
//! to the first selected clip. The job decodes the part of the media the clip plays (at 44.1 kHz,
//! stereo; a mono source is used on both sides, a source with more channels gives its first two),
//! separates it and writes `<clip> Voice <n>.wav` and `<clip> Music <n>.wav` (stereo 32-bit float)
//! where voice-over recordings go. With `download: true` a missing model is downloaded first, in the
//! same job; without it a missing model is an error. When the job finishes, one undo step ("Separate
//! Voice and Music") imports the files beside the clip's media in the Project panel, adds a clip for
//! each kept part at the clip's position (same duration, speed, gain and effects) on the first free
//! audio tracks, adding tracks when none is free, and disables the original audio clip. `keep`
//! chooses the parts: both, only the voice (the music removed) or only the music (the voice
//! removed). The voice is the model's estimate and the music is the original minus the voice, so
//! the two together sound like the original.
//!
//! Not supported, and refused with a message: reversed clips, frame holds, clips longer than
//! [`MAX_SECONDS`], nested sequences and other items without media audio.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, PoisonError};

use filmcraft_project::{ClipId, ItemId, TrackId, TrackKind};
use filmcraft_separation as sep;
use filmcraft_time::{Tick, TimeRange};
use serde_json::{Value, json};

use crate::commands::{CommandSpec, always, bad, bool_p, has_seq, str_p, u64_p};
use crate::{EngineError, Result, Session};

const CMD: &str = "clip.separateVoice";
const UNDO_LABEL: &str = "Separate Voice and Music";

/// Longest clip one job separates (memory grows with the length: about 2 GB at this length).
pub const MAX_SECONDS: i64 = 20 * 60;

/// Which parts end up on the timeline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Keep {
    Both,
    Voice,
    Music,
}

impl Keep {
    fn parse(s: &str) -> Option<Keep> {
        match s {
            "both" => Some(Keep::Both),
            "voice" => Some(Keep::Voice),
            "music" => Some(Keep::Music),
            _ => None,
        }
    }
    fn voice(self) -> bool {
        self != Keep::Music
    }
    fn music(self) -> bool {
        self != Keep::Voice
    }
}

/// What a finished job wrote.
#[derive(Clone, Debug, Default)]
pub struct Written {
    voice: Option<String>,
    music: Option<String>,
}

/// A separation whose files are added to the project when its job finishes.
pub struct PendingSeparation {
    pub job: u64,
    seq: ItemId,
    clip: ClipId,
    results: Arc<Mutex<Option<Written>>>,
    /// `Session::document_epoch` when the job started: ids mean something else in another project.
    epoch: u64,
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Whether this build can run the separation model (feature `voice-separation`).
pub fn available() -> bool {
    cfg!(feature = "voice-separation")
}

fn package_dir() -> Option<std::path::PathBuf> {
    crate::transcript::models_dir().map(|d| sep::catalog::package_dir(&d))
}

/// Whether the model is downloaded.
pub fn installed() -> bool {
    package_dir().is_some_and(|d| sep::catalog::installed_in(&d))
}

fn package_json() -> Value {
    json!({
        "id": sep::catalog::PACKAGE_ID,
        "name": sep::catalog::PACKAGE_NAME,
        "installed": installed(),
        "size": sep::catalog::FILE.size,
        "license": sep::catalog::LICENSE,
        "source": sep::catalog::SOURCE,
        "available": available(),
    })
}

fn model(_s: &mut Session, _p: &Value) -> Result<Value> {
    Ok(package_json())
}

/// The audio clip the command works on.
pub fn target_clip(s: &Session, p: &Value) -> Option<ClipId> {
    let seq = s.active_sequence()?;
    let on_audio = |c: ClipId| seq.find_item(c).is_some_and(|(t, _)| seq.track(t).is_some_and(|t| t.kind == TrackKind::Audio));
    if let Some(c) = u64_p(p, "clip").map(ClipId) {
        if on_audio(c) {
            return Some(c);
        }
        return linked_audio(s, c);
    }
    s.state.selection.iter().copied().find(|c| on_audio(*c)).or_else(|| s.state.selection.first().and_then(|c| linked_audio(s, *c)))
}

fn linked_audio(s: &Session, c: ClipId) -> Option<ClipId> {
    let seq = s.active_sequence()?;
    let link = seq.find_item(c)?.1.link?;
    seq.audio_tracks.iter().flat_map(|t| t.items.iter()).find(|it| it.link == Some(link)).map(|it| it.id)
}

fn has_audio_clip(s: &Session) -> std::result::Result<(), String> {
    has_seq(s)?;
    target_clip(s, &Value::Null).map(|_| ()).ok_or_else(|| "select a clip with audio".into())
}

/// Download the model in the background.
fn download(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "audio.downloadVoiceSeparationModel";
    let dir = package_dir().ok_or_else(|| bad(cmd, "no data directory for models"))?;
    if sep::catalog::installed_in(&dir) {
        return Ok(json!({"job": null, "installed": true}));
    }
    if !available() {
        return Err(bad(cmd, "voice separation is not available in this build (built without the `voice-separation` feature)"));
    }
    let wait = bool_p(p, "wait").unwrap_or(false);
    let job = crate::narration::new_job(s, format!("Downloading {}", sep::catalog::PACKAGE_NAME));
    job.progress.total.store(sep::catalog::FILE.size, Ordering::Relaxed);
    let (prog, res) = (job.progress.clone(), job.result.clone());
    let id = crate::narration::spawn(s, job, wait, "filmcraft-separation-download", move || {
        let t0 = web_time::Instant::now();
        let r = fetch(&dir, &prog).map(|()| "Voice separation model installed".to_string());
        crate::narration::finish(&prog, &res, r, t0);
    })?;
    Ok(json!({"job": id, "installed": false}))
}

#[cfg(feature = "voice-separation")]
fn fetch(dir: &std::path::Path, prog: &filmcraft_export::Progress) -> std::result::Result<(), String> {
    let f = sep::catalog::FILE;
    let files = [filmcraft_tts::catalog::ModelFile { name: f.name, url: f.url, sha256: f.sha256, size: f.size }];
    let mut progress = |done: u64, total: u64, _file: &str| {
        prog.done.store(done, Ordering::Relaxed);
        prog.total.store(total, Ordering::Relaxed);
        *lock(&prog.status) = "Downloading the voice separation model".into();
        !prog.cancel.load(Ordering::Relaxed)
    };
    filmcraft_tts::download::download_files(dir, &files, &mut progress).map_err(|e| e.to_string())
}

#[cfg(not(feature = "voice-separation"))]
fn fetch(_: &std::path::Path, _: &filmcraft_export::Progress) -> std::result::Result<(), String> {
    Err("voice separation is not available in this build".into())
}

#[cfg(feature = "voice-separation")]
fn run_model(dir: &std::path::Path, l: &[f32], r: &[f32], progress: sep::Progress) -> std::result::Result<sep::Stems, sep::SeparationError> {
    sep::Separator::load(dir)?.separate(l, r, progress)
}

#[cfg(not(feature = "voice-separation"))]
fn run_model(_: &std::path::Path, _: &[f32], _: &[f32], _: sep::Progress) -> std::result::Result<sep::Stems, sep::SeparationError> {
    Err(sep::SeparationError::Model("voice separation is not available in this build".into()))
}

/// What the job needs, gathered before it starts.
struct Work {
    src: filmcraft_media::SharedSource,
    name: String,
    /// Media samples at 44.1 kHz the clip plays.
    start: i64,
    frames: usize,
    voice_path: Option<String>,
    music_path: Option<String>,
    dir: std::path::PathBuf,
    download: bool,
}

fn separate_voice(s: &mut Session, p: &Value) -> Result<Value> {
    let seq_id = s.state.active_sequence.ok_or(EngineError::NoSequence)?;
    let keep = match str_p(p, "keep") {
        Some(k) => Keep::parse(k).ok_or_else(|| bad(CMD, "`keep` is both, voice or music"))?,
        None => Keep::Both,
    };
    let download = bool_p(p, "download").unwrap_or(false);
    let clip = target_clip(s, p).ok_or_else(|| bad(CMD, "select a clip with audio"))?;
    if s.separation_jobs.iter().any(|j| j.clip == clip && j.seq == seq_id) {
        return Err(bad(CMD, "this clip is already being separated"));
    }
    if !available() {
        return Err(bad(CMD, "voice separation is not available in this build (built without the `voice-separation` feature)"));
    }
    let dir = package_dir().ok_or_else(|| bad(CMD, "no data directory for models"))?;
    if !download && !sep::catalog::installed_in(&dir) {
        return Err(bad(CMD, "the voice separation model is not downloaded yet: pass `download: true` or run audio.downloadVoiceSeparationModel"));
    }
    let seq = s.active_sequence().ok_or(EngineError::NoSequence)?;
    let it = seq.find_item(clip).map(|(_, it)| it.clone()).ok_or_else(|| bad(CMD, "no such clip"))?;
    if it.reverse || it.speed < 0.0 {
        return Err(bad(CMD, "reversed clips can't be separated yet; turn off Reverse Speed first"));
    }
    if it.frame_hold.is_some() {
        return Err(bad(CMD, "clips with a frame hold can't be separated"));
    }
    let src = s.source(it.item).ok_or_else(|| bad(CMD, format!("{}: the clip has no media to separate (offline media or a nested sequence)", it.name)))?;
    if src.info().audio().is_none() {
        return Err(bad(CMD, format!("{}: the clip has no audio", it.name)));
    }
    let (m0, m1) = (it.source_in, it.source_time_at(it.end()));
    let rate = i64::from(sep::SAMPLE_RATE);
    let start = m0.to_units_floor(rate).max(0);
    let end = m1.to_units_floor(rate).max(start);
    if end - start > MAX_SECONDS * rate {
        return Err(bad(CMD, format!("the clip is longer than {} minutes; cut it into shorter clips and separate each", MAX_SECONDS / 60)));
    }
    let frames = usize::try_from(end - start).map_err(|_| bad(CMD, "the clip is too long"))?;
    if frames == 0 {
        return Err(bad(CMD, "the clip is too short to separate"));
    }
    let out_dir = crate::voiceover::media_dir(s, p, "Separated Audio")?;
    let stem = std::path::Path::new(&it.name).file_stem().map(|x| x.to_string_lossy().into_owned()).unwrap_or_else(|| it.name.clone());
    let voice_path = keep.voice().then(|| crate::voiceover::unique_wav_path(s, &out_dir, &format!("{stem} Voice"))).transpose()?;
    let music_path = keep.music().then(|| crate::voiceover::unique_wav_path(s, &out_dir, &format!("{stem} Music"))).transpose()?;
    let work = Work { src, name: it.name.clone(), start, frames, voice_path, music_path, dir, download };

    let job = crate::narration::new_job(s, format!("Separating voice and music: {}", it.name));
    job.progress.total.store(1000, Ordering::Relaxed);
    let results: Arc<Mutex<Option<Written>>> = Arc::default();
    let (prog, res, out) = (job.progress.clone(), job.result.clone(), results.clone());
    let wait = bool_p(p, "wait").unwrap_or(false);
    s.separation_jobs.push(PendingSeparation { job: job.id, seq: seq_id, clip, results, epoch: s.document_epoch });
    let id = crate::narration::spawn(s, job, wait, "filmcraft-separation", move || {
        let t0 = web_time::Instant::now();
        let r = run(&work, &prog).map(|w| {
            *lock(&out) = Some(w);
            format!("Separated {}", work.name)
        });
        crate::narration::finish(&prog, &res, r, t0);
    })?;
    let mut reply = json!({"job": id, "clip": clip.0});
    if wait {
        if let Some(e) = s.jobs.iter().find(|j| j.id == id).and_then(|j| lock(&j.progress.error).clone()) {
            s.separation_jobs.retain(|j| j.job != id);
            return Err(bad(CMD, e));
        }
        let i = s.separation_jobs.iter().position(|j| j.job == id).ok_or_else(|| EngineError::Other("the separation job was lost".into()))?;
        let pj = s.separation_jobs.remove(i);
        let w = lock(&pj.results).take().ok_or_else(|| EngineError::Other("the separation wrote nothing".into()))?;
        let applied = apply(s, pj.seq, pj.clip, w)?;
        if let (Some(r), Some(a)) = (reply.as_object_mut(), applied.as_object()) {
            r.extend(a.clone());
        }
    }
    Ok(reply)
}

/// The job: download if asked, decode, separate, write the files.
fn run(w: &Work, prog: &filmcraft_export::Progress) -> std::result::Result<Written, String> {
    let stopped = || prog.cancel.load(Ordering::Relaxed);
    let status = |m: String| *lock(&prog.status) = m;
    if !sep::catalog::installed_in(&w.dir) {
        if !w.download {
            return Err("the voice separation model is not downloaded yet".into());
        }
        status("Downloading the voice separation model".into());
        fetch(&w.dir, prog)?;
        prog.total.store(1000, Ordering::Relaxed);
    }
    // decoding is the first 10 % of the progress, separating the next 80 %, writing the rest
    let rate = sep::SAMPLE_RATE;
    let block = rate as usize * 30;
    let (mut l, mut r) = (Vec::with_capacity(w.frames), Vec::with_capacity(w.frames));
    let mut at = 0usize;
    while at < w.frames {
        if stopped() {
            return Err("stopped".into());
        }
        status(format!("{}: reading the audio", w.name));
        let n = block.min(w.frames - at);
        let buf = w.src.audio(w.start + at as i64, n, rate).map_err(|e| format!("{}: {e}", w.name))?;
        let ch0 = buf.channels.first();
        let ch1 = buf.channels.get(1).or(ch0);
        for i in 0..n {
            l.push(ch0.and_then(|c| c.get(i)).copied().unwrap_or(0.0));
            r.push(ch1.and_then(|c| c.get(i)).copied().unwrap_or(0.0));
        }
        at += n;
        prog.done.store((100 * at / w.frames) as u64, Ordering::Relaxed);
    }
    status(format!("{}: separating voice and music", w.name));
    let mut progress = |f: f32| {
        prog.done.store(100 + (f.clamp(0.0, 1.0) * 800.0) as u64, Ordering::Relaxed);
        !stopped()
    };
    let stems = run_model(&w.dir, &l, &r, &mut progress).map_err(|e| e.to_string())?;
    drop((l, r));
    status(format!("{}: writing the files", w.name));
    if let Some(parent) = w.voice_path.as_deref().or(w.music_path.as_deref()).and_then(|p| std::path::Path::new(p).parent()) {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    let write = |path: &Option<String>, [a, b]: &[Vec<f32>; 2]| -> std::result::Result<(), String> {
        let Some(path) = path else { return Ok(()) };
        let inter: Vec<f32> = a.iter().zip(b).flat_map(|(x, y)| [*x, *y]).collect();
        let bytes = filmcraft_export::write_wav(&inter, 2, rate, filmcraft_export::SampleFormat::Float32).map_err(|e| e.to_string())?;
        std::fs::write(path, bytes).map_err(|e| format!("{path}: {e}"))
    };
    write(&w.voice_path, &stems.voice)?;
    prog.done.store(950, Ordering::Relaxed);
    write(&w.music_path, &stems.music)?;
    prog.done.store(1000, Ordering::Relaxed);
    Ok(Written { voice: w.voice_path.clone(), music: w.music_path.clone() })
}

/// Add finished separations to the project (one undo step each) and drop finished or cancelled
/// jobs. Called once per UI frame from [`Session::poll_persistence`].
pub fn poll(s: &mut Session) {
    let mut i = 0;
    while i < s.separation_jobs.len() {
        let job = s.jobs.iter().find(|j| j.id == s.separation_jobs[i].job);
        let finished = job.is_none_or(|j| j.progress.finished.load(Ordering::Acquire));
        let cancelled = job.is_some_and(|j| j.progress.cancel.load(Ordering::Relaxed));
        if !finished {
            i += 1;
            continue;
        }
        let pj = s.separation_jobs.remove(i);
        let Some(w) = lock(&pj.results).take().filter(|_| !cancelled) else { continue };
        if pj.epoch != s.document_epoch {
            s.error_toast(CMD, "Separate Voice and Music: another project was opened; the files were written but not added");
            continue;
        }
        match apply(s, pj.seq, pj.clip, w) {
            Ok(_) => s.toast("Voice and music separated"),
            Err(e) => s.error_toast(CMD, format!("Separate Voice and Music: {e}")),
        }
    }
}

fn track_is_free(s: &Session, seq: ItemId, track: TrackId, range: TimeRange) -> bool {
    s.project
        .sequence(seq)
        .and_then(|q| q.audio_tracks.iter().find(|t| t.id == track))
        .is_some_and(|t| !t.locked && !t.items.iter().any(|it| it.start < range.end() && range.start < it.end()))
}

/// A free audio track for `range` other than `taken`, adding one when none is free.
fn free_track(s: &mut Session, seq: ItemId, range: TimeRange, taken: &[TrackId]) -> Result<TrackId> {
    let tracks: Vec<TrackId> = s.project.sequence(seq).map(|q| q.audio_tracks.iter().map(|t| t.id).collect()).unwrap_or_default();
    if let Some(t) = tracks.iter().copied().find(|t| !taken.contains(t) && track_is_free(s, seq, *t, range)) {
        return Ok(t);
    }
    s.execute("sequence.addTracks", json!({"video": 0, "audio": 1, "audioAfter": "last"}))?;
    s.project
        .sequence(seq)
        .and_then(|q| q.audio_tracks.iter().map(|t| t.id).find(|id| !tracks.contains(id)))
        .ok_or_else(|| EngineError::Other("could not add an audio track".into()))
}

fn apply(s: &mut Session, seq: ItemId, clip: ClipId, w: Written) -> Result<Value> {
    if s.state.active_sequence != Some(seq) {
        return Err(bad(CMD, "the clip's sequence is no longer the open one; the files were written but not added"));
    }
    let orig = s
        .project
        .sequence(seq)
        .and_then(|q| q.find_item(clip).map(|(t, it)| (t, it.clone())))
        .ok_or_else(|| bad(CMD, "the clip was deleted; the files were written but not added"))?;
    let (orig_track, orig) = orig;
    let bin = s.project.root.parent_of(orig.item).filter(|b| *b != s.project.root.id);
    let range = TimeRange::new(orig.start, orig.duration);
    s.one_undo_step_or_none(UNDO_LABEL, |s| {
        let mut taken = vec![orig_track];
        let mut added = serde_json::Map::new();
        for (key, path) in [("voice", &w.voice), ("music", &w.music)] {
            let Some(path) = path else { continue };
            let item = crate::commands::import_streamed(s, path, bin)?;
            let track = free_track(s, seq, range, &taken)?;
            taken.push(track);
            let id = s.edit(UNDO_LABEL, |pr, _| {
                let name = pr.item(item).map(|i| i.name.clone()).unwrap_or_default();
                let mut it = orig.clone();
                it.id = ClipId(pr.alloc_id());
                it.item = item;
                it.name = name;
                it.source_in = Tick::ZERO;
                it.enabled = true;
                it.link = None;
                it.group = None;
                it.markers.clear();
                let id = it.id;
                let q = pr.sequence_mut(seq).ok_or(EngineError::NoSequence)?;
                let t = q.audio_tracks.iter_mut().find(|t| t.id == track).ok_or_else(|| bad(CMD, "the new audio track is missing"))?;
                let pos = t.items.partition_point(|x| x.start <= it.start);
                t.items.insert(pos, it);
                q.check().map_err(EngineError::Other)?;
                Ok(id)
            })?;
            let label = s.project.sequence(seq).map(|q| crate::mixer::strip_label(q, track)).unwrap_or_default();
            added.insert(key.into(), json!({"item": item.0, "clip": id.0, "track": label, "path": path}));
        }
        s.edit(UNDO_LABEL, |pr, st| {
            let q = pr.sequence_mut(seq).ok_or(EngineError::NoSequence)?;
            if let Some(it) = q.audio_tracks.iter_mut().flat_map(|t| t.items.iter_mut()).find(|it| it.id == clip) {
                it.enabled = false;
            }
            st.selection = added.values().filter_map(|v| v["clip"].as_u64().map(ClipId)).collect();
            Ok(())
        })?;
        Ok(json!({"added": added, "disabled": clip.0}))
    })
}

fn spec(
    id: &'static str,
    label: &'static str,
    params: &'static str,
    enabled: fn(&Session) -> std::result::Result<(), String>,
    run: fn(&mut Session, &Value) -> Result<Value>,
    journal: bool,
) -> CommandSpec {
    CommandSpec { id, label, menu: &[], shortcut: None, params, enabled, run, journal, named: crate::commands::NamedKeys::NONE }
}

pub fn commands() -> Vec<CommandSpec> {
    vec![
        spec("audio.voiceSeparationModel", "Voice Separation Model", "{}", always, model, false),
        spec("audio.downloadVoiceSeparationModel", "Download Voice Separation Model", r#"{"wait":bool?}"#, always, download, false),
        CommandSpec {
            id: CMD,
            label: "Separate Voice and Music…",
            menu: &["Clip"],
            shortcut: None,
            params: r#"{"clip":id?,"keep":"both|voice|music"="both","download":bool=false,"wait":bool=false,"dir":str?}"#,
            enabled: has_audio_clip,
            run: separate_voice,
            journal: true,
            named: crate::commands::NamedKeys::NONE,
        },
    ]
}

#[cfg(test)]
mod tests;
