//! Tests of [`crate::voice_separation`] that need no model: which clip the command takes, and how
//! a finished separation lands on the timeline.

use super::*;

fn demo() -> Session {
    let mut s = Session::default();
    s.execute("file.openDemoProject", json!({})).unwrap();
    s
}

/// The first clip on A1 (linked to a video clip in the demo) and its video partner.
fn first_pair(s: &Session) -> (ClipId, ClipId) {
    let q = s.active_sequence().unwrap();
    let a = q.audio_tracks[0].items[0].clone();
    let v = q.video_tracks.iter().flat_map(|t| t.items.iter()).find(|it| it.link == a.link).unwrap();
    (a.id, v.id)
}

fn write_parts(dir: &std::path::Path, seconds: f32) -> Written {
    let n = (seconds * sep::SAMPLE_RATE as f32) as usize * 2;
    let samples: Vec<f32> = (0..n).map(|i| (i as f32 * 0.01).sin() * 0.1).collect();
    let bytes = filmcraft_export::write_wav(&samples, 2, sep::SAMPLE_RATE, filmcraft_export::SampleFormat::Float32).unwrap();
    let (v, m) = (dir.join("Clip Voice 1.wav"), dir.join("Clip Music 1.wav"));
    std::fs::write(&v, &bytes).unwrap();
    std::fs::write(&m, &bytes).unwrap();
    Written { voice: Some(v.to_string_lossy().into_owned()), music: Some(m.to_string_lossy().into_owned()) }
}

fn clip(s: &Session, c: ClipId) -> filmcraft_project::TrackItem {
    s.active_sequence().unwrap().find_item(c).unwrap().1.clone()
}

#[test]
fn a_selected_video_clip_means_its_linked_audio() {
    let mut s = demo();
    let (audio, video) = first_pair(&s);
    s.state.selection = vec![video];
    assert_eq!(target_clip(&s, &Value::Null), Some(audio));
    assert_eq!(target_clip(&s, &json!({"clip": video.0})), Some(audio));
}

#[test]
fn the_parts_go_under_the_clip_on_free_tracks_and_the_original_is_disabled_in_one_undo_step() {
    let mut s = demo();
    let dir = tempfile::tempdir().unwrap();
    let (audio, _) = first_pair(&s);
    let orig = clip(&s, audio);
    let seq = s.state.active_sequence.unwrap();
    let before_clips = s.active_sequence().unwrap().all_tracks().map(|t| t.items.len()).sum::<usize>();
    let r = apply(&mut s, seq, audio, write_parts(dir.path(), 6.0)).unwrap();

    let q = s.active_sequence().unwrap();
    assert!(!clip(&s, audio).enabled, "the original is disabled");
    let mut tracks = Vec::new();
    for key in ["voice", "music"] {
        let c = ClipId(r["added"][key]["clip"].as_u64().unwrap());
        let (t, it) = q.find_item(c).unwrap();
        assert_eq!((it.start, it.duration, it.speed), (orig.start, orig.duration, orig.speed), "{key} plays where the original did");
        assert!(it.enabled && it.link.is_none());
        let track = q.track(t).unwrap();
        assert_eq!(track.kind, TrackKind::Audio);
        // nothing else on its track overlaps it
        assert!(track.items.iter().filter(|o| o.id != c).all(|o| o.end() <= it.start || o.start >= it.end()), "{key} overlaps a clip");
        tracks.push(t);
    }
    assert_ne!(tracks[0], tracks[1]);

    s.execute("edit.undo", json!({})).unwrap();
    let after = s.active_sequence().unwrap().all_tracks().map(|t| t.items.len()).sum::<usize>();
    assert_eq!(after, before_clips, "one undo removes both parts");
    assert!(clip(&s, audio).enabled, "and enables the original again");
}

#[test]
fn keeping_only_the_music_adds_one_part() {
    let mut s = demo();
    let dir = tempfile::tempdir().unwrap();
    let (audio, _) = first_pair(&s);
    let seq = s.state.active_sequence.unwrap();
    let mut w = write_parts(dir.path(), 6.0);
    w.voice = None;
    let r = apply(&mut s, seq, audio, w).unwrap();
    assert!(r["added"].get("voice").is_none());
    assert!(r["added"]["music"]["clip"].is_u64());
}

#[test]
fn a_bad_keep_is_refused() {
    let mut s = demo();
    let (audio, _) = first_pair(&s);
    assert!(s.execute(CMD, json!({"clip": audio.0, "keep": "drums"})).is_err());
}
