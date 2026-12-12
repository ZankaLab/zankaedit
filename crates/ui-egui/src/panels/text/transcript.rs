//! Transcript search, selection and editing.
//!
//! Pauses of at least [`crate::panels::transcript_cache::SHOWN_PAUSE_SECONDS`] show as items with their length between the words. Remove Filler Words
//! and Remove Pauses first open a review (`transcript.*` with `preview`): the words and pauses that would go are struck
//! through, suggestions (ambiguous words such as Portuguese "um") are underlined and unmarked, and the timeline shades
//! the marked stretches. Clicking an item marks or unmarks it (`transcript.markCuts`); the review strip applies the
//! marked cuts in one undo step (`transcript.applyCuts`) or cancels.

use craft::behavior::IconId;
use craft::behavior::fit::FitKeep;
use craft::keymap::CommandRef;
use craft::ui::bars::{Bar, BarItem, BarItems, BarKind};
use craft::ui::contract::{Bind, Gap, Lazy, Pad, Politeness, Props as _, Scroll, Show as _, ShowContainer as _, announce};
use craft::ui::display::{Shade, Text};
use craft::ui::layout_components::Stack;
use craft::ui::notices::{NoticeAction, NoticeIcon};
use craft::ui::primitives::IconSpec;
use craft::ui::runtime::env::Env as UiEnv;
use craft::ui::style::{Span, SurfaceKind, TypeRole};
use craft::ui::text::{RunWord, TextField, WordRange, WordRun, WordState};
use filmcraft_edit::transcript::CutKind;
use filmcraft_time::{TICKS_PER_SECOND, Tick, TimeDisplay, format_time};
use serde_json::{Value, json};

use crate::FilmcraftApp;
use crate::dock::PanelKind;

/// A word of the transcript, or the pause after word `word`, in reading order. Word keys read as the word's index
/// (`text.transcript.word.3`) and pause keys as `pause.<index of the word before>` (`text.transcript.word.pause.3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct Tok {
    word: usize,
    pause: bool,
}

impl Tok {
    fn word(word: usize) -> Self {
        Tok { word, pause: false }
    }
    fn pause_after(word: usize) -> Self {
        Tok { word, pause: true }
    }
}

impl std::fmt::Display for Tok {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.pause { write!(f, "pause.{}", self.word) } else { write!(f, "{}", self.word) }
    }
}

/// The words `range` covers: a pause at its start or end adds none.
fn words_of(range: &WordRange<Tok>) -> Option<(usize, usize)> {
    let (first, last) = (range.first(), range.last());
    let from = if first.pause { first.word + 1 } else { first.word };
    (from <= last.word).then_some((from, last.word))
}

fn seconds(t: Tick) -> String {
    format!("{:.1}", t.0 as f64 / TICKS_PER_SECOND as f64)
}

/// What the review strip says: how many items are marked and how long they remove.
fn review_summary(marked: usize, total: usize, removes: Tick) -> String {
    tlf!("{marked} of {total} marked, {seconds} s to remove", marked = marked, total = total, seconds = seconds(removes))
}

/// Remove Filler Words and Remove Pauses from the interface (a menu, the transcript strip, `ui.click`) without
/// `preview` open the review instead of cutting, and bring the Transcript tab forward; from `engine.execute` the
/// commands cut at once, as their parameters say.
pub(crate) fn route(app: &mut FilmcraftApp, id: &str, params: &Value, menu: bool) -> Option<Result<Value, String>> {
    if !menu || !matches!(id, "transcript.removeFillers" | "transcript.removePauses") || params.get("preview").is_some() {
        return None;
    }
    let mut params = params.clone();
    if !params.is_object() {
        params = json!({});
    }
    params["preview"] = json!(true);
    let result = app.session.execute(id, params).map_err(|e| e.to_string());
    app.ui.text_tab = "Transcript".into();
    app.show_panel(PanelKind::Text);
    Some(result)
}

/// Whether speech generation is available, including a held availability value.
pub(crate) fn filmcraft_speech_available(app: &FilmcraftApp) -> bool {
    app.holds.speech_available.unwrap_or_else(|| app.session.transcriber.is_some() || filmcraft_engine::transcript::speech_available())
}

/// The transcript selection (`app.ui.transcript_sel`), dropped once another sequence or document is shown: its word
/// indices are the sequence's it was made in, and would pick other words of another.
pub(crate) fn selection(app: &mut FilmcraftApp) -> Option<(usize, usize)> {
    let now = (app.session.document_epoch, app.session.state.active_sequence);
    if app.ui.transcript_sel_of.is_some_and(|of| of != now) {
        app.ui.transcript_sel = None;
    }
    app.ui.transcript_sel_of = Some(now);
    app.ui.transcript_sel
}

/// Shows the transcript and its editing actions.
pub(super) fn show(app: &mut FilmcraftApp, ui: &mut egui::Ui, rect: egui::Rect) {
    let selected = selection(app);
    let mut child = ui.new_child(egui::UiBuilder::new().max_rect(rect).id_salt("text-transcript"));
    if app.session.active_sequence().is_none() {
        crate::panels::empty_state(tl!("Open a sequence to see its transcript")).show(&mut child);
        return;
    }
    // Transcribe without the speech model asked to download it (G19): the notice stands above the transcript, in place
    // of the invitation to transcribe while there is none
    if app.ui.speech_download.is_some() {
        Stack::new().pad(Pad::Regular).fill_width().show(&mut child, |ui, _| crate::panels::speech_model::show(app, ui));
        if app.transcript_cache.content(&app.session).words.is_empty() {
            return;
        }
    }
    let content = app.transcript_cache.content(&app.session);
    let words = &content.words;
    if words.is_empty() {
        let note = if filmcraft_speech_available(app) {
            tl!("Speech-to-text turns the dialogue into editable text.")
        } else {
            tl!("This build has no speech-to-text; import a transcript with transcript.set.")
        };
        let notice = crate::panels::empty_state(note)
            .icon(NoticeIcon::Custom(IconSpec::svg(IconId::new("captions"))))
            .title(tl!("Transcribe sequence"))
            .action(NoticeAction::command("transcript.generate").part("generate"))
            .automation_key("text.transcript");
        crate::panels::show_feature_empty_state(notice, &mut child);
        return;
    }
    let mut range = selected.filter(|(a, b)| *a < words.len() && *b < words.len()).map(|(anchor, end)| WordRange::new(Tok::word(anchor), Tok::word(end)));
    let mut actions = Vec::new();
    // The review of cuts, while nothing has changed since it was found: each item's place in the text and its mark.
    let review = filmcraft_engine::transcript::review(&app.session).cloned();
    let mut marks: std::collections::HashMap<Tok, (usize, bool)> = std::collections::HashMap::new();
    let mut pause_len: std::collections::BTreeMap<usize, Tick> = content.pauses.iter().map(|p| (p.words.start.saturating_sub(1), p.span.duration)).collect();
    if let Some(r) = &review {
        for (ri, c) in r.items.iter().enumerate() {
            if c.kind == CutKind::Pause {
                let after = c.words.start.saturating_sub(1);
                pause_len.insert(after, c.span.duration);
                marks.insert(Tok::pause_after(after), (ri, c.marked));
            } else {
                for w in c.words.clone() {
                    marks.insert(Tok::word(w), (ri, c.marked));
                }
            }
        }
    }
    Stack::new().fill().show(&mut child, |ui, _| {
        Bar::new(tl!("Transcript"), BarKind::Tool).show(ui, |ui, _| {
            // Select Find Box focuses the shown tab's search field by the Text panel's find key.
            let mut search = TextField::search(tl!("Search transcript"), Bind::bound(&mut app.ui.transcript_search))
                .placeholder(tl!("Search"))
                .automation_key("text.transcript.search");
            if let Some(key) = crate::panels::keyboard::find_key(PanelKind::Text) {
                search = search.doc_key(key);
            }
            search.show(ui);
            let params = range.as_ref().and_then(words_of).map_or_else(|| json!({}), |(from, to)| json!({"from": from, "to": to}));
            let items = [
                ("extract", "transcript.extract", true),
                ("lift", "transcript.lift", true),
                ("removeFillers", "transcript.removeFillers", false),
                ("removePauses", "transcript.removePauses", false),
                ("createCaptions", "transcript.createCaptions", false),
            ]
            .into_iter()
            .map(|(part, command, needs_range)| {
                // Removing filler words or pauses opens the review first.
                let p = match command {
                    _ if needs_range => params.clone(),
                    "transcript.removeFillers" | "transcript.removePauses" => json!({"preview": true}),
                    _ => json!({}),
                };
                let command = CommandRef::with_params(command, p);
                // The selection actions stay on the strip beside the search field; the rest may move into "More".
                let keep = if needs_range { FitKeep::Pinned } else { FitKeep::Free };
                BarItem::new(command).keep(keep).automation_key(format!("text.transcript.{part}")).enabled(!needs_range || range.is_some())
            })
            .collect();
            BarItems::new(items).show(ui);
        });
        if let Some(r) = &review {
            let (marked, removes) = r.marked();
            let has_suggestions = r.items.iter().any(|c| c.kind == CutKind::Suggestion);
            Bar::new(tl!("Cut review"), BarKind::Tool).show(ui, |ui, _| {
                Text::new(review_summary(marked, r.items.len(), removes)).automation_key("text.transcript.review.summary").show(ui);
                let mut items = vec![
                    BarItem::new(CommandRef::with_params("transcript.applyCuts", json!({})))
                        .label(tl!("Remove marked"))
                        .keep(FitKeep::Pinned)
                        .enabled(marked > 0)
                        .automation_key("text.transcript.review.apply"),
                    BarItem::new(CommandRef::with_params("transcript.markCuts", json!({"kind": "all", "marked": true})))
                        .label(tl!("Mark all"))
                        .automation_key("text.transcript.review.markAll"),
                    BarItem::new(CommandRef::with_params("transcript.markCuts", json!({"kind": "all", "marked": false})))
                        .label(tl!("Unmark all"))
                        .automation_key("text.transcript.review.unmarkAll"),
                ];
                if has_suggestions {
                    items.push(
                        BarItem::new(CommandRef::with_params("transcript.markCuts", json!({"kind": "suggestion", "marked": true})))
                            .label(tl!("Mark suggestions"))
                            .automation_key("text.transcript.review.markSuggestions"),
                    );
                }
                items.push(
                    BarItem::new(CommandRef::with_params("transcript.cancelCuts", json!({})))
                        .label(tl!("Cancel review"))
                        .keep(FitKeep::Pinned)
                        .automation_key("text.transcript.review.cancel"),
                );
                BarItems::new(items).show(ui);
            });
        }
        let highlights = app.transcript_cache.highlights(&app.ui.transcript_search);
        let current = filmcraft_edit::transcript::word_at(words, app.session.playhead());
        let rate = app.session.sequence_rate();
        let df = app.session.active_sequence().is_some_and(|seq| seq.settings.drop_frame);
        // The words sit in a sunken well under the toolbar, as production set them apart from the panel.
        Stack::new().fill().surface(SurfaceKind::Sunken).pad(Pad::Control).gap(Gap::Item).scroll(Scroll::vertical()).show(ui, |ui, _| {
            // A paragraph out of view does not run: it keeps the size of its last run, and a paragraph never shown takes
            // an upper estimate from its type roles' line heights and its word count.
            let (heading_line, body_line, body_size) = {
                let type_env = UiEnv::of(ui);
                let type_tokens = &type_env.tokens.typography;
                (type_tokens.get(TypeRole::Caption).line_height, type_tokens.get(TypeRole::Body).line_height, type_tokens.get(TypeRole::Body).size)
            };
            for (pi, paragraph) in content.paragraphs.iter().enumerate() {
                let characters: usize = paragraph.clone().map(|i| words[i].text.chars().count() + 1).sum();
                let lines = (characters as f32 * body_size / ui.available_width().max(body_size)).ceil().max(1.0);
                Lazy::new(pi, heading_line + lines * body_line).show(ui, |ui| {
                    let first = &words[paragraph.start];
                    let heading = format!(
                        "{}  {}",
                        first.speaker.as_deref().unwrap_or(tl!("Speaker")),
                        format_time(first.start, rate, df, TimeDisplay::Timecode, 48_000)
                    );
                    // The speaker line reads muted, not bold, as production drew it.
                    Text::styled(vec![Span::new(heading)])
                        .role(TypeRole::Caption)
                        .shade(Shade::Muted)
                        .automation_key(format!("text.transcript.paragraph.{pi}.heading"))
                        .show(ui);
                    let state = |key: Tok, matched: bool| match marks.get(&key) {
                        // what applying removes reads struck through; what it would leave is underlined
                        Some((_, true)) => WordState::Struck,
                        Some((_, false)) => WordState::Underlined,
                        None if matched => WordState::Match,
                        None => WordState::Normal,
                    };
                    let mut run = Vec::with_capacity(paragraph.len());
                    for i in paragraph.clone() {
                        run.push(RunWord {
                            key: Tok::word(i),
                            text: words[i].text.clone(),
                            state: state(Tok::word(i), highlights.get(i).copied().unwrap_or(false)),
                        });
                        if let Some(len) = pause_len.get(&i) {
                            let key = Tok::pause_after(i);
                            run.push(RunWord { key, text: tlf!("Pause {seconds} s", seconds = seconds(*len)), state: state(key, false) });
                        }
                    }
                    let out = WordRun::new(tl!("Transcript words"), &run, Bind::bound(&mut range))
                        .current(current.map(Tok::word))
                        .automation_key(format!("text.transcript.paragraph.{pi}"))
                        // production's word keys, by the word's place in the whole transcript
                        .word_keys("text.transcript.word")
                        .show(ui);
                    match out.edit.value() {
                        // A click (Space or Enter) on a word or pause of the review marks or unmarks it.
                        Some(Some(picked)) if picked.anchor == picked.end && marks.contains_key(&picked.end) => {
                            if let Some((ri, _)) = marks.get(&picked.end) {
                                actions.push(("transcript.markCuts".into(), json!({"items": [ri]})));
                            }
                        }
                        Some(Some(picked)) => {
                            if let Some((from, to)) = words_of(picked) {
                                app.ui.transcript_sel =
                                    Some((if picked.anchor <= picked.end { from } else { to }, if picked.anchor <= picked.end { to } else { from }));
                                actions.push(("transcript.select".into(), json!({"from": from, "to": to})));
                            }
                        }
                        // The run cleared its range (a click off the words, or Escape): Extract and Lift go with it.
                        Some(None) => app.ui.transcript_sel = None,
                        None => {}
                    }
                });
            }
        });
    });
    let toggled = actions.iter().any(|(c, _)| c == "transcript.markCuts");
    super::run(app, ui, actions);
    // A mark changed away from the strip: say what the review now removes.
    if toggled && let Some(r) = filmcraft_engine::transcript::review(&app.session) {
        let (marked, removes) = r.marked();
        announce(ui.ctx(), review_summary(marked, r.items.len(), removes), Politeness::Polite);
    }
}
