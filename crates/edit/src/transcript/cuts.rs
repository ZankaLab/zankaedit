//! Reviewed cuts: pauses and filler words found in the sequence transcript, listed as items the
//! person marks or unmarks before they are removed in one ripple pass.
//!
//! - [`pause_items`] lists each silence between two words that is at least a threshold long, with
//!   its full length (what the transcript shows) and the part that applying removes (it keeps some
//!   air next to both words, snapped inward to frames). Pauses start marked.
//! - [`filler_candidates`] finds filler words and phrases with the default list of each word's
//!   language ([`default_fillers`]). A list has sure fillers ("um", "hum") and ambiguous words that
//!   are also ordinary words (Portuguese "um" is also the article "a"; "tipo" also means "type").
//!   An ambiguous word is only suggested where it is set off from the sentence (by punctuation or a
//!   short silence, or repeated), and a suggestion always starts unmarked: it is never cut unless
//!   the person marks it.
//! - [`marked_cuts`] gives the ranges to hand to [`super::ripple_delete_ranges`].

use std::collections::HashMap;
use std::ops::Range;

use filmcraft_time::{FrameRate, TICKS_PER_SECOND, Tick, TimeRange};

use super::SeqWord;

/// What a reviewed cut removes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CutKind {
    /// Silence between two words.
    Pause,
    /// A filler word or phrase from the sure list.
    Filler,
    /// An ambiguous word that may be a filler; starts unmarked.
    Suggestion,
}

impl CutKind {
    /// The name automation reads (`pause`, `filler`, `suggestion`).
    pub fn name(self) -> &'static str {
        match self {
            CutKind::Pause => "pause",
            CutKind::Filler => "filler",
            CutKind::Suggestion => "suggestion",
        }
    }
}

/// A cut the person reviews before it is applied.
#[derive(Clone, Debug, PartialEq)]
pub struct CutItem {
    pub kind: CutKind,
    /// The words it removes. A pause removes none: its range is empty, at the word after it.
    pub words: Range<usize>,
    /// What it covers in the sequence: the whole silence, or the words.
    pub span: TimeRange,
    /// What applying it removes, snapped to frames (inside `span` for a pause).
    pub cut: TimeRange,
    /// Whether applying removes it.
    pub marked: bool,
}

/// The silence of `gap` that a pause cut removes: `keep` is left next to both words and the rest
/// is snapped inward to frames. `None` when less than a frame would go.
fn pause_cut(gap: TimeRange, keep: Tick, rate: FrameRate) -> Option<TimeRange> {
    let s = gap.start + keep;
    let e = gap.end() - keep;
    let mut s2 = rate.snap(s);
    if s2 < s {
        s2 += rate.frame_duration();
    }
    let e2 = rate.snap(e);
    (e2 > s2).then(|| TimeRange::from_bounds(s2, e2))
}

/// Every pause between consecutive words at least `min` long, marked, with the part removed when
/// applied keeping `keep` of air next to both words (see [`pause_cut`]). Pauses too short to remove
/// a frame are left out.
pub fn pause_items(words: &[SeqWord], min: Tick, keep: Tick, rate: FrameRate) -> Vec<CutItem> {
    let mut out = Vec::new();
    for (i, p) in words.windows(2).enumerate() {
        let (a, b) = (p[0].end, p[1].start);
        if b <= a || b - a < min {
            continue;
        }
        let gap = TimeRange::from_bounds(a, b);
        if let Some(cut) = pause_cut(gap, keep, rate) {
            out.push(CutItem { kind: CutKind::Pause, words: i + 1..i + 1, span: gap, cut, marked: true });
        }
    }
    out
}

/// A language's default filler words and phrases.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FillerList {
    /// Words that are only fillers: found ones start marked.
    pub sure: Vec<String>,
    /// Words that are also ordinary words: suggested where they are set off, never marked.
    pub ambiguous: Vec<String>,
}

impl FillerList {
    fn of(sure: &[&str], ambiguous: &[&str]) -> Self {
        FillerList { sure: sure.iter().map(|s| s.to_string()).collect(), ambiguous: ambiguous.iter().map(|s| s.to_string()).collect() }
    }
}

/// The ISO 639-1 code of a transcript language (`pt-BR`, `pt_BR`, `PT` and `portuguese` read as
/// `pt`); empty when there is none.
pub fn language_code(language: &str) -> String {
    let l = language.trim().to_lowercase();
    let primary = l.split(['-', '_']).next().unwrap_or_default();
    match primary {
        "english" => "en",
        "portuguese" | "português" | "portugues" => "pt",
        "spanish" | "español" | "espanol" => "es",
        "french" | "français" | "francais" => "fr",
        "german" | "deutsch" => "de",
        other => other,
    }
    .to_string()
}

/// The default filler list of a transcript language. Languages without a list of their own use the
/// English sure fillers (hesitation sounds read alike in many languages) and suggest nothing.
pub fn default_fillers(language: &str) -> FillerList {
    match language_code(language).as_str() {
        "pt" => FillerList::of(
            &["hum", "humm", "hmm", "hm", "ahn", "ãh", "ã", "hã", "éé", "ééé", "eh", "ehh", "uhm", "hãa"],
            &["é", "tipo", "né", "um", "uma", "então", "assim", "sabe", "tá", "aí", "ah", "bom", "quer dizer", "tipo assim", "na verdade"],
        ),
        "es" => FillerList::of(&["eh", "ehm", "em", "mmm", "mm", "hmm"], &["este", "o sea", "bueno", "pues", "tipo", "como", "a ver", "vale"]),
        "fr" => FillerList::of(&["euh", "heu", "hum", "bah", "hmm"], &["ben", "genre", "quoi", "bon", "en fait", "du coup", "tu vois"]),
        "de" => FillerList::of(&["äh", "ähm", "öh", "öhm", "hm", "hmm"], &["also", "halt", "quasi", "sozusagen", "naja"]),
        "en" => FillerList::of(super::DEFAULT_FILLERS, &["like", "you know", "i mean", "so", "well", "basically", "actually"]),
        _ => FillerList::of(super::DEFAULT_FILLERS, &[]),
    }
}

/// A filler found in the transcript.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FillerHit {
    pub words: Range<usize>,
    /// From the ambiguous list: a suggestion, not marked.
    pub ambiguous: bool,
}

/// A silence at least this long on either side sets an ambiguous word off from the sentence.
const SET_OFF_PAUSE: Tick = Tick(TICKS_PER_SECOND / 4);

fn phrases(list: &[String], ambiguous: bool) -> impl Iterator<Item = (Vec<String>, bool)> + '_ {
    list.iter()
        .map(|f| f.split_whitespace().map(filmcraft_project::transcript::normalize_word).filter(|s| !s.is_empty()).collect::<Vec<_>>())
        .filter(|p| !p.is_empty())
        .map(move |p| (p, ambiguous))
}

/// Whether the text ends with a mark that pauses the sentence (comma, ellipsis, dash, colon…).
fn ends_with_pause_mark(text: &str) -> bool {
    let t = text.trim_end();
    t.ends_with([',', ';', ':', '…', '-', '–', '—']) || t.ends_with("..")
}

/// Whether words `r` stand apart from the sentence around them: a pause mark after the word before
/// them, a pause mark or the end of a sentence after their last word, a silence of
/// [`SET_OFF_PAUSE`] on either side, or the same words repeated right after or before ("tipo,
/// tipo"). The start of a sentence alone does not set a word off.
fn set_off(words: &[SeqWord], norm: &[String], r: &Range<usize>) -> bool {
    let (a, b) = (r.start, r.end - 1);
    let before = a.checked_sub(1).map(|i| &words[i]);
    let after = words.get(b + 1);
    let last = words[b].text.trim_end();
    let punct = before.is_some_and(|w| ends_with_pause_mark(&w.text)) || ends_with_pause_mark(last) || last.ends_with(['.', '?', '!']);
    let silence = before.is_some_and(|w| words[a].start - w.end >= SET_OFF_PAUSE) || after.is_some_and(|w| w.start - words[b].end >= SET_OFF_PAUSE);
    let n = r.len();
    let repeated = (b + n < norm.len() && norm[a..=b] == norm[b + 1..=b + n]) || (a >= n && norm[a - n..a] == norm[a..=b]);
    punct || silence || repeated
}

/// Filler words and phrases of `words`, matched against the list of each word's language
/// (`list_for` gets the word's index; longest phrases first, case and punctuation ignored).
/// Ambiguous words are kept only where [`set_off`] from the sentence.
pub fn filler_candidates<'a>(words: &[SeqWord], list_for: impl Fn(usize) -> &'a FillerList) -> Vec<FillerHit> {
    let norm: Vec<String> = words.iter().map(SeqWord::normalized).collect();
    let mut compiled: HashMap<*const FillerList, Vec<(Vec<String>, bool)>> = HashMap::new();
    let mut out = Vec::new();
    let mut i = 0;
    while i < norm.len() {
        let list = list_for(i);
        let all = compiled.entry(std::ptr::from_ref(list)).or_insert_with(|| {
            // a sure phrase wins over an ambiguous one of the same length
            let mut v: Vec<(Vec<String>, bool)> = phrases(&list.sure, false).chain(phrases(&list.ambiguous, true)).collect();
            v.sort_by_key(|(p, amb)| (std::cmp::Reverse(p.len()), *amb));
            v
        });
        let hit = all.iter().find(|(p, amb)| {
            i + p.len() <= norm.len() && p.iter().enumerate().all(|(k, w)| norm[i + k] == *w) && (!amb || set_off(words, &norm, &(i..i + p.len())))
        });
        match hit {
            Some((p, amb)) => {
                out.push(FillerHit { words: i..i + p.len(), ambiguous: *amb });
                i += p.len();
            }
            None => i += 1,
        }
    }
    out
}

/// Filler hits as reviewed cuts: sure fillers marked, suggestions unmarked. A hit whose words are
/// too short to remove a frame is left out.
pub fn filler_items(words: &[SeqWord], hits: &[FillerHit], rate: FrameRate) -> Vec<CutItem> {
    hits.iter()
        .filter_map(|h| {
            let cut = *super::filler_ranges(words, std::slice::from_ref(&h.words), rate).first()?;
            let span = TimeRange::from_bounds(words[h.words.start].start, words[h.words.end - 1].end.max(words[h.words.start].start));
            let kind = if h.ambiguous { CutKind::Suggestion } else { CutKind::Filler };
            Some(CutItem { kind, words: h.words.clone(), span, cut, marked: !h.ambiguous })
        })
        .collect()
}

/// The ranges applying `items` removes: the marked ones.
pub fn marked_cuts(items: &[CutItem]) -> Vec<TimeRange> {
    items.iter().filter(|c| c.marked).map(|c| c.cut).collect()
}

/// `items` with those of `kinds` replaced by `new`, in sequence order: finding pauses again keeps
/// the reviewed fillers, and finding fillers again keeps the reviewed pauses.
pub fn replace_items(items: &mut Vec<CutItem>, kinds: &[CutKind], new: Vec<CutItem>) {
    items.retain(|c| !kinds.contains(&c.kind));
    items.extend(new);
    items.sort_by_key(|c| (c.span.start, c.kind != CutKind::Pause));
}

#[cfg(test)]
mod tests;
