# Separate Voice and Music

Right-click an audio clip (or a video clip with linked audio) in the Timeline and choose
**Separate Voice and Music…**. The dialog asks what to keep:

- **Voice and music**: both parts, each on its own audio track;
- **Only the voice (remove the music)**;
- **Only the music (remove the voice)**.

The separation runs in the background (Window ▸ Progress shows it, and it can be stopped). When it
finishes, one undo step imports the parts into the Project panel, next to the clip's media, puts a
clip for each kept part at the original clip's position (same duration, speed, gain and effects) on
the first free audio tracks, adding tracks when none is free, and disables the original audio clip.
Undo puts everything back.

The voice is the model's estimate; the music is the original minus the voice, so the two together
sound like the original. The files are `<clip> Voice <n>.wav` and `<clip> Music <n>.wav` (stereo,
32-bit float, 44.1 kHz), written where voice-over recordings go (Scratch Disks ▸ Captured, else
next to the project).

## The model

The separation runs on this computer; the audio is not sent anywhere. It uses the vocals model of
**Open-Unmix UMX-HQ** (Fabian-Robert Stöter and Antoine Liutkus, MIT licence, Zenodo record
[3370489](https://zenodo.org/records/3370489), version 1.0.1). The 34 MB weights file is never in
the repository or the app: the first separation downloads it into `<data dir>/models/open-unmix-umxhq/`
after the dialog has said so, and checks its SHA-256. `audio.downloadVoiceSeparationModel` downloads
it on its own.

The model was trained on music (the MUSDB18-HQ songs), so it separates singing and speech from
instruments best. Expect some music left in the voice, and some voice left in the music, on
dense mixes. Better-known models were left out because their weights have no licence the project
can use (Demucs: the author says the licence of the weights is unclear) or forbid commercial use
(Open-Unmix UMX-L).

How it works (`crates/separation`): the audio is cut into 30 s windows overlapping by 4 s. Each
window is transformed (4096-point STFT, hop 1024, periodic Hann), the model estimates the voice's
magnitude from the mixture's, every bin gets the soft mask `v² / (v² + r²)` (`v` the voice estimate,
`r` what is left of the mixture), and the masked spectrum is transformed back. Windows are
cross-faded over their overlap. On an ordinary CPU it runs many times faster than real time.

The weights are read by a restricted reader for legacy PyTorch checkpoints (`pth.rs`) that only
rebuilds tensors: any other object, call or opcode in the file is refused, and nothing in the file
is run.

## Automation

| command | does |
|---|---|
| `audio.voiceSeparationModel` | the model: installed, size, licence, source, whether this build can run it |
| `audio.downloadVoiceSeparationModel {wait?}` | download the model as a job |
| `clip.separateVoice {clip?, keep="both"\|"voice"\|"music", download=false, wait=false, dir?}` | separate one clip; `download: true` downloads a missing model first, in the same job; `wait: true` returns the new clips |

With `wait: true` the reply lists the added clips:
`{"added": {"voice": {"item", "clip", "track", "path"}, "music": {…}}, "disabled": <clip>}`.

## Limits

- One clip per run, at most 20 minutes long (memory grows with the length).
- Reversed clips, frame holds, nested sequences and offline media are refused with a message.
- A source with more than two channels is separated from its first two; a mono source is used on
  both sides.
- Builds without the `voice-separation` feature (on by default in the desktop app and the CLI;
  off in the web build) refuse the command and say so.
