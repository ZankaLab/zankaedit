//! Reviewed cuts: pause items, filler lists per language and ambiguous words as suggestions.

use super::*;
use filmcraft_project::{ClipId, ItemId};

const R: FrameRate = FrameRate { num: 25, den: 1 };

fn s(x: f64) -> Tick {
    Tick((x * TICKS_PER_SECOND as f64).round() as i64)
}

/// Words of `text` spoken 0.3 s each with 0.05 s between them; a `|` before a word puts a silence
/// of `pause` seconds there.
fn speak(text: &str, pause: f64) -> Vec<SeqWord> {
    let mut t = 0.5;
    let mut out = Vec::new();
    for (i, raw) in text.split_whitespace().enumerate() {
        let word = match raw.strip_prefix('|') {
            Some(w) => {
                t += pause;
                w
            }
            None => raw,
        };
        out.push(SeqWord {
            text: word.into(),
            start: s(t),
            end: s(t + 0.3),
            clip: ClipId(1),
            item: ItemId(1),
            index: i,
            track: 0,
            speaker: None,
            confidence: 1.0,
        });
        t += 0.35;
    }
    out
}

fn texts(words: &[SeqWord], items: &[CutItem], kind: CutKind) -> Vec<String> {
    items.iter().filter(|c| c.kind == kind).map(|c| words[c.words.clone()].iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ")).collect()
}

fn candidates(words: &[SeqWord], language: &str) -> Vec<CutItem> {
    let list = default_fillers(language);
    filler_items(words, &filler_candidates(words, |_| &list), R)
}

#[test]
fn each_long_pause_is_an_item_whose_cut_keeps_air_inside_the_silence() {
    let w = speak("Hello there |friends how |are you", 2.0);
    let items = pause_items(&w, s(1.0), s(0.15), R);
    assert_eq!(items.len(), 2, "the two long silences, not the short gaps between words");
    for p in &items {
        assert_eq!(p.kind, CutKind::Pause);
        assert!(p.marked, "pauses start marked");
        assert!(p.words.is_empty(), "a pause removes no words");
        assert!(p.cut.start > p.span.start && p.cut.end() < p.span.end(), "air is kept next to both words");
        assert!(p.span.duration >= s(1.0));
    }
    // a higher threshold lists fewer pauses; find_pauses gives the same cuts
    assert!(pause_items(&w, s(3.0), s(0.15), R).is_empty());
    assert_eq!(super::super::find_pauses(&w, s(1.0), s(0.15), R), items.iter().map(|p| p.cut).collect::<Vec<_>>());
}

#[test]
fn unmarked_items_are_not_cut() {
    let w = speak("Hello |there |friends", 2.0);
    let mut items = pause_items(&w, s(1.0), s(0.15), R);
    let all: i64 = marked_cuts(&items).iter().map(|r| r.duration.0).sum();
    items[0].marked = false;
    let some = marked_cuts(&items);
    assert_eq!(some.len(), items.len() - 1);
    assert!(some.iter().map(|r| r.duration.0).sum::<i64>() < all);
}

#[test]
fn portuguese_fillers_are_found_and_the_article_um_is_not_cut() {
    // "um" set off by commas is a filler; the article in "um vídeo" is not
    let w = speak("Olá, hum, hoje eu vou editar um vídeo e no final, um, a gente exporta, né?", 0.0);
    let items = candidates(&w, "pt-BR");
    assert_eq!(texts(&w, &items, CutKind::Filler), vec!["hum,"]);
    let suggested = texts(&w, &items, CutKind::Suggestion);
    assert!(suggested.contains(&"um,".to_string()) && suggested.contains(&"né?".to_string()), "{suggested:?}");
    assert!(!suggested.contains(&"um".to_string()), "the article is not even suggested: {suggested:?}");
    for c in &items {
        assert_eq!(c.marked, c.kind == CutKind::Filler, "only sure fillers start marked");
    }
}

#[test]
fn an_ambiguous_word_set_off_by_silence_or_repeated_is_suggested() {
    let w = speak("eu acho |tipo |que sim e tipo tipo assim", 0.5);
    let items = candidates(&w, "pt");
    let suggested = texts(&w, &items, CutKind::Suggestion);
    // the "tipo" between silences, and the repeated pair (the longer "tipo assim" phrase wins at the end)
    assert!(suggested.len() >= 2, "{suggested:?}");
    assert!(items.iter().all(|c| !c.marked));
}

#[test]
fn the_list_follows_the_transcript_language() {
    let w = speak("hum, tipo, um, so", 0.0);
    let pt = candidates(&w, "Portuguese");
    let en = candidates(&w, "en");
    assert!(texts(&w, &pt, CutKind::Filler).contains(&"hum,".to_string()));
    assert!(texts(&w, &en, CutKind::Suggestion).iter().all(|t| t != "tipo,"), "English does not know tipo");
    assert!(texts(&w, &en, CutKind::Filler).contains(&"um,".to_string()), "in English um is a sure filler");
    assert!(texts(&w, &pt, CutKind::Suggestion).contains(&"um,".to_string()), "in Portuguese um is only suggested");
    assert_eq!(language_code("pt_BR"), "pt");
    // an unknown language still finds hesitation sounds
    assert!(!candidates(&speak("well uh okay", 0.0), "xx").is_empty());
}

#[test]
fn each_word_uses_its_own_language() {
    let w = speak("tipo, then tipo, again", 0.0);
    let pt = default_fillers("pt");
    let en = default_fillers("en");
    let hits = filler_candidates(&w, |i| if i < 2 { &pt } else { &en });
    assert_eq!(hits.len(), 1, "only the word in the Portuguese part");
    assert_eq!(hits[0].words, 0..1);
}

#[test]
fn finding_one_kind_again_keeps_the_other() {
    let w = speak("Olá, hum, |pessoal", 2.0);
    let mut items = candidates(&w, "pt");
    let fillers = items.len();
    replace_items(&mut items, &[CutKind::Pause], pause_items(&w, s(1.0), s(0.15), R));
    assert!(items.len() > fillers);
    assert!(items.windows(2).all(|p| p[0].span.start <= p[1].span.start), "in sequence order");
    replace_items(&mut items, &[CutKind::Filler, CutKind::Suggestion], Vec::new());
    assert!(items.iter().all(|c| c.kind == CutKind::Pause));
}
