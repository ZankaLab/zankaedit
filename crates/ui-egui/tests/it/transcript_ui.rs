//! Headless UI test of the Text panel's Transcript tab: the Transcribe button, the word view,
//! clicking words (In/Out from the selection) and extracting the selected text.
//!
//! Set `FILMCRAFT_UI_SNAPSHOT_DIR=<dir>` to also render the window offscreen with wgpu and write
//! `transcript-*.png` there; without it no GPU is needed.

use crate::support::{Drive, Launch, builder, demo_session, driver, save_snapshot, with_snapshots};
use egui_kittest::kittest::Queryable as _;
use serde_json::{Value, json};

driver!(Driver);

impl Driver {
    fn demo() -> Self {
        Self::open(demo_session(), with_snapshots(builder()))
    }
    fn snapshot(&mut self, name: &str) {
        save_snapshot(self, 2, &format!("transcript-{name}.png"));
    }
}

#[test]
fn transcript_tab_selects_and_extracts_words() {
    let mut d = Driver::demo();
    d.ok("ui.set", json!({"workspace": "Captions and Graphics"}));
    d.frames(2);
    d.ok("ui.click", json!({"id": "text.tab.Transcript"}));
    d.frames(3);
    assert_eq!(d.ids("text.transcript.generate"), vec!["text.transcript.generate".to_string()], "empty state offers Transcribe");

    // bring a transcript for the first A1 clip's media (as an agent without a speech model would)
    let probe = demo_session();
    let a = probe.active_sequence().unwrap().audio_tracks[0].items[0].clone();
    let tk = |s: f64| a.source_in.0 + (s * filmcraft_time::TICKS_PER_SECOND as f64) as i64;
    let words: Vec<Value> = ["Hello", "um", "there", "friend."]
        .iter()
        .enumerate()
        .map(|(i, w)| json!({"text": w, "start": tk(0.5 + i as f64 * 0.5), "end": tk(0.9 + i as f64 * 0.5), "speaker": 0}))
        .collect();
    d.ok("engine.execute", json!({"command": "transcript.set", "params": {"item": a.item.0, "transcript": {"language": "en", "words": words}}}));
    d.frames(3);
    let ids = d.ids("text.transcript.word.");
    assert_eq!(ids.len(), 4, "{ids:?}");
    d.snapshot("words");

    d.ok("ui.click", json!({"id": "text.transcript.word.1"}));
    d.frames(3);
    d.ok("ui.click", json!({"id": "text.transcript.extract"}));
    d.frames(3);
    let r = d.ok("engine.execute", json!({"command": "transcript.inspect", "params": {}}));
    let left: Vec<&str> = r["words"].as_array().unwrap().iter().filter_map(|w| w["text"].as_str()).collect();
    assert_eq!(left, ["Hello", "there", "friend."]);
    assert_eq!(d.ids("text.transcript.word.").len(), 3);
}

/// The Transcript toolbar's Remove Pauses opens a review first: nothing is cut until Remove marked applies it.
#[test]
fn transcript_toolbar_removes_pauses() {
    let mut d = Driver::demo();
    d.ok("ui.set", json!({"workspace": "Captions and Graphics"}));
    d.frames(2);
    d.ok("ui.click", json!({"id": "text.tab.Transcript"}));
    d.frames(3);
    let probe = demo_session();
    let item = probe.active_sequence().unwrap().audio_tracks[0].items[0].clone();
    let tk = |s: f64| item.source_in.0 + (s * filmcraft_time::TICKS_PER_SECOND as f64) as i64;
    let words = json!([
        {"text": "Hello", "start": tk(0.5), "end": tk(0.9)},
        {"text": "there.", "start": tk(3.0), "end": tk(3.4)}
    ]);
    d.ok("engine.execute", json!({"command": "transcript.set", "params": {"item": item.item.0, "transcript": {"language": "en", "words": words}}}));
    d.frames(3);
    let gap = |d: &mut Driver| {
        let r = d.ok("engine.execute", json!({"command": "transcript.inspect", "params": {}}));
        let words = r["words"].as_array().unwrap();
        words[1]["start"].as_f64().unwrap() - words[0]["end"].as_f64().unwrap()
    };
    let before = gap(&mut d);
    assert!(before > 2.0, "the fixture starts with a long gap: {before}");
    assert!(d.ids("text.transcript.removePauses").iter().any(|id| id == "text.transcript.removePauses"), "the toolbar offers Remove Pauses");
    let _ = d.harness.get_by_role_and_label(egui::accesskit::Role::Button, filmcraft_ui_egui::i18n::t("Remove Pauses"));
    d.ok("ui.click", json!({"id": "text.transcript.removePauses"}));
    d.frames(3);
    assert_eq!(gap(&mut d), before, "the review cuts nothing yet");
    assert!(d.has("text.transcript.review.apply"), "the review strip offers to remove the marked cuts");
    d.ok("ui.click", json!({"id": "text.transcript.review.apply"}));
    d.frames(3);
    let after = gap(&mut d);
    assert!(after < before / 2.0, "the pause was removed: {before} -> {after}");
    assert!(!d.has("text.transcript.review.apply"), "applying ends the review");
}

/// A long pause shows as its own item with its length; in a review, clicking an item unmarks or marks it, and only the
/// marked items are cut, together.
#[test]
fn pauses_show_as_items_and_review_items_toggle_before_cutting() {
    let mut d = Driver::demo();
    d.ok("ui.set", json!({"workspace": "Captions and Graphics"}));
    d.frames(2);
    d.ok("ui.click", json!({"id": "text.tab.Transcript"}));
    d.frames(3);
    let probe = demo_session();
    let a = probe.active_sequence().unwrap().audio_tracks[0].items[0].clone();
    let tk = |s: f64| a.source_in.0 + (s * filmcraft_time::TICKS_PER_SECOND as f64) as i64;
    let words = json!([
        {"text": "Hello", "start": tk(0.5), "end": tk(0.9)},
        {"text": "um", "start": tk(1.0), "end": tk(1.3)},
        {"text": "there.", "start": tk(1.4), "end": tk(1.8)},
        {"text": "Friend.", "start": tk(4.0), "end": tk(4.4)}
    ]);
    d.ok("engine.execute", json!({"command": "transcript.set", "params": {"item": a.item.0, "transcript": {"language": "en", "words": words}}}));
    d.frames(3);
    let pause = "text.transcript.word.pause.2";
    let els = d.elements(pause);
    let label = els.iter().find(|e| e["id"] == pause).and_then(|e| e["label"].as_str().map(str::to_string)).expect("the pause after there. is an item");
    assert!(label.contains("2.2"), "the item says its length: {label}");
    assert!(!d.has("text.transcript.word.pause.0"), "short gaps between words are not items");
    let duration = |d: &mut Driver| d.app().session.active_sequence().unwrap().duration();
    let full = duration(&mut d);
    let review = |d: &mut Driver| d.ok("engine.execute", json!({"command": "transcript.reviewCuts", "params": {}}))["review"].clone();

    d.ok("ui.click", json!({"id": "text.transcript.removePauses"}));
    d.frames(3);
    d.ok("ui.click", json!({"id": "text.transcript.removeFillers"}));
    d.frames(3);
    let r = review(&mut d);
    assert_eq!(r["marked"], 2, "the filler and the pause are marked: {r}");
    assert_eq!(duration(&mut d), full, "a review cuts nothing");
    // clicking the pause unmarks it; clicking the filler unmarks it; nothing marked leaves nothing to apply
    d.ok("ui.click", json!({"id": pause}));
    d.frames(3);
    d.ok("ui.click", json!({"id": "text.transcript.word.1"}));
    d.frames(3);
    assert_eq!(review(&mut d)["marked"], 0);
    let apply = d.elements("text.transcript.review.apply");
    assert_eq!(apply.iter().find(|e| e["id"] == "text.transcript.review.apply").map(|e| e["enabled"].clone()), Some(json!(false)), "{apply:?}");
    // the filler marked again: applying removes it and keeps the pause
    d.ok("ui.click", json!({"id": "text.transcript.word.1"}));
    d.frames(3);
    d.ok("ui.click", json!({"id": "text.transcript.review.apply"}));
    d.frames(3);
    let left = duration(&mut d);
    assert!(left < full && left > full - filmcraft_time::Tick::from_seconds_f64(1.0), "only the filler went");
    assert!(d.has(pause.replace("pause.2", "pause.1").as_str()), "the pause is still an item, after the word before it now");
}

/// #5614: Remove Pauses and Create captions both remain available in a narrow Text panel.
#[test]
fn transcript_toolbar_keeps_captions_and_remove_pauses_in_a_narrow_panel() {
    let mut d = Driver::demo();
    d.ok("ui.set", json!({"workspace": "Captions and Graphics"}));
    d.frames(2);
    d.ok("ui.click", json!({"id": "text.tab.Transcript"}));
    d.frames(3);
    let probe = demo_session();
    let item = probe.active_sequence().unwrap().audio_tracks[0].items[0].clone();
    let tk = |s: f64| item.source_in.0 + (s * filmcraft_time::TICKS_PER_SECOND as f64) as i64;
    let words = json!([
        {"text": "Hello", "start": tk(0.5), "end": tk(0.9)},
        {"text": "there.", "start": tk(3.0), "end": tk(3.4)}
    ]);
    d.ok("engine.execute", json!({"command": "transcript.set", "params": {"item": item.item.0, "transcript": {"language": "en", "words": words}}}));
    d.frames(3);
    d.harness.set_size(egui::vec2(737.0, 980.0));
    d.frames(3);
    let panel = d.expect_rect("panel.Text");
    assert!((panel[2] - 230.0).abs() < 1.0, "the test uses a 230 pt Text panel: {panel:?}");
    let ids = d.ids("text.transcript.");
    assert!(ids.iter().any(|id| id == "text.transcript.removePauses"), "Remove Pauses must remain reachable at 230 pt: {ids:?}");
    assert!(ids.iter().any(|id| id == "text.transcript.createCaptions"), "Create captions must remain reachable at 230 pt: {ids:?}");
}

/// A transcript selection belongs to its sequence: showing another sequence drops it, so Extract and Lift never take
/// the other sequence's words at the same indices.
#[test]
fn another_sequence_drops_the_transcript_selection() {
    let mut d = Driver::demo();
    d.ok("ui.set", json!({"workspace": "Captions and Graphics"}));
    d.frames(2);
    d.ok("ui.click", json!({"id": "text.tab.Transcript"}));
    d.frames(3);
    let probe = demo_session();
    let a = probe.active_sequence().unwrap().audio_tracks[0].items[0].clone();
    let tk = |s: f64| a.source_in.0 + (s * filmcraft_time::TICKS_PER_SECOND as f64) as i64;
    let words: Vec<Value> = ["One", "two", "three", "four", "five", "six", "seven"]
        .iter()
        .enumerate()
        .map(|(i, w)| json!({"text": w, "start": tk(0.5 + i as f64 * 0.5), "end": tk(0.9 + i as f64 * 0.5), "speaker": 0}))
        .collect();
    d.ok("engine.execute", json!({"command": "transcript.set", "params": {"item": a.item.0, "transcript": {"language": "en", "words": words}}}));
    d.frames(3);
    d.ok("ui.click", json!({"id": "text.transcript.word.1"}));
    d.frames(3);
    assert!(d.app().ui.transcript_sel.is_some(), "a word is selected");
    // a second sequence of the same clip: its transcript has as many words
    d.ok("engine.execute", json!({"command": "file.newSequenceFromClip", "params": {"items": [a.item.0]}}));
    d.frames(3);
    assert!(d.app().ui.transcript_sel.is_none(), "the other sequence starts with no selection");
}

/// #2402: when speech-to-text is unavailable, Transcribe is disabled.
#[test]
fn transcribe_is_disabled_without_speech_to_text() {
    let mut d = Driver::demo();
    d.ok("ui.set", json!({"workspace": "Captions and Graphics", "speechAvailable": false}));
    d.frames(2);
    d.ok("ui.click", json!({"id": "text.tab.Transcript"}));
    d.frames(3);
    let els = d.ok("ui.elements", json!({"prefix": "text.transcript.generate"}));
    let button = els.as_array().unwrap().iter().find(|e| e["id"] == "text.transcript.generate").expect("the Transcribe button").clone();
    assert_eq!(button["enabled"], json!(false), "{button}");
}

/// A long transcript runs only the paragraphs in view: out-of-view paragraphs keep their size and add no nodes, and
/// scrolling to the end brings the last paragraph in.
#[test]
fn long_transcript_runs_only_the_paragraphs_in_view() {
    let mut d = Driver::demo();
    d.ok("ui.set", json!({"workspace": "Captions and Graphics"}));
    d.frames(2);
    d.ok("ui.click", json!({"id": "text.tab.Transcript"}));
    d.frames(3);
    let probe = demo_session();
    let a = probe.active_sequence().unwrap().audio_tracks[0].items[0].clone();
    let tk = |s: f64| a.source_in.0 + (s * filmcraft_time::TICKS_PER_SECOND as f64) as i64;
    let paragraphs = 60usize;
    let words: Vec<Value> = (0..paragraphs * 3)
        .map(|i| json!({"text": format!("w{i}"), "start": tk(0.5 + i as f64 * 0.02), "end": tk(0.51 + i as f64 * 0.02), "speaker": (i / 3) % 2}))
        .collect();
    d.ok("engine.execute", json!({"command": "transcript.set", "params": {"item": a.item.0, "transcript": {"language": "en", "words": words}}}));
    d.frames(4);
    let headings = |d: &mut Driver| d.ids("text.transcript.paragraph.").into_iter().filter(|id| id.ends_with(".heading")).collect::<Vec<_>>();
    let shown = headings(&mut d);
    assert!(!shown.is_empty(), "the first paragraphs are in view");
    assert!(shown.len() < paragraphs / 2, "a long transcript runs far fewer paragraphs than it has: {} of {paragraphs}", shown.len());
    let last = format!("text.transcript.paragraph.{}.heading", paragraphs - 1);
    assert!(!shown.contains(&last), "the last paragraph is out of view");

    let first = d.ok("ui.elements", json!({"prefix": "text.transcript.paragraph.0.heading"}));
    let rect = first[0]["rect"].as_array().expect("the first heading has a rect").iter().filter_map(Value::as_f64).collect::<Vec<_>>();
    for _ in 0..40 {
        d.ok("ui.scroll", json!({"x": rect[0] + rect[2] / 2.0, "y": rect[1] + rect[3] / 2.0, "dy": -2000.0}));
        d.frames(3);
        if headings(&mut d).contains(&last) {
            break;
        }
    }
    assert!(headings(&mut d).contains(&last), "scrolling to the end brings the last paragraph in");
}

/// Shortest pause sets which pauses show and which Remove Pauses reviews; List cuts gives each review item a check box
/// whose checked state is in the accessibility tree and follows its mark both ways.
#[test]
fn shortest_pause_and_listed_cuts_follow_the_review() {
    let mut d = Driver::demo();
    d.ok("ui.set", json!({"workspace": "Captions and Graphics"}));
    d.frames(2);
    d.ok("ui.click", json!({"id": "text.tab.Transcript"}));
    d.frames(3);
    let probe = demo_session();
    let a = probe.active_sequence().unwrap().audio_tracks[0].items[0].clone();
    let tk = |s: f64| a.source_in.0 + (s * filmcraft_time::TICKS_PER_SECOND as f64) as i64;
    let words = json!([
        {"text": "Hello", "start": tk(0.3), "end": tk(0.5)},
        {"text": "there.", "start": tk(0.55), "end": tk(0.7)},
        {"text": "Pause", "start": tk(1.9), "end": tk(2.0)},
        {"text": "here.", "start": tk(4.3), "end": tk(4.4)}
    ]);
    d.ok("engine.execute", json!({"command": "transcript.set", "params": {"item": a.item.0, "transcript": {"language": "en", "words": words}}}));
    d.frames(3);
    let (short, long) = ("text.transcript.word.pause.1", "text.transcript.word.pause.2");
    assert!(d.has(short) && d.has(long), "both pauses are longer than the default shortest pause: {:?}", d.ids("text.transcript.word."));
    let marked = |d: &mut Driver| d.ok("engine.execute", json!({"command": "transcript.reviewCuts", "params": {}}))["review"]["marked"].clone();

    // a shortest pause between the two lengths (1.2 s and 2.3 s; a whole number reads the same in every language) hides the shorter pause and leaves it out of the review
    d.click("text.transcript.pauseSeconds");
    d.ok("ui.key", json!({"key": "Cmd+A"}));
    d.ok("ui.type", json!({"text": "2"}));
    d.ok("ui.key", json!({"key": "Enter"}));
    d.frames(3);
    assert!(!d.has(short) && d.has(long), "only the pause longer than the shortest pause shows");
    d.ok("ui.click", json!({"id": "text.transcript.removePauses"}));
    d.frames(3);
    assert_eq!(marked(&mut d), 1, "Remove Pauses reviews only the longer pause");

    // listed, the cut is a checked check box; unchecking it unmarks the cut, and unmarking the word unchecks it
    let item = "text.transcript.review.item.0";
    let toggled = |d: &Driver| {
        use egui_kittest::kittest::{By, NodeT as _};
        d.harness.query(By::new().predicate(|node| node.author_id() == Some(item))).and_then(|node| node.accesskit_node().toggled())
    };
    assert!(!d.has(item), "the list is off until asked for");
    d.ok("ui.click", json!({"id": "text.transcript.review.list"}));
    d.frames(3);
    assert_eq!(toggled(&d), Some(egui::accesskit::Toggled::True), "a marked cut reads as checked");
    d.ok("ui.click", json!({"id": item}));
    d.frames(3);
    assert_eq!(marked(&mut d), 0, "unchecking unmarks the cut");
    assert_eq!(toggled(&d), Some(egui::accesskit::Toggled::False));
    d.ok("ui.click", json!({"id": long}));
    d.frames(3);
    assert_eq!(toggled(&d), Some(egui::accesskit::Toggled::True), "marking the pause in the text checks its box");
}
