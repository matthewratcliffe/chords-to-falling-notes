# chords-to-falling-notes

Turn a **chords-over-lyrics PDF** plus a **recording of the song** into **Synthesia-ready MIDI** files.

For each song it writes five versions (in the original key and any extra keys you ask for, so you can transpose without relying on Synthesia):

| Version | What it is |
|---|---|
| `1_block_chords` | bass + chord triads only |
| `2a_band_fills_light` | chords + a few right-hand fills (meant to be played with a band) |
| `2b_band_fills_medium` | chords + a moderate right-hand line |
| `2c_band_fills_rich` | chords + a busier right-hand line |
| `3_solo_full` | the full piano transcription, split into left/right hand (solo) |

## How it works

1. **Chart** - `chart_parser.py` reads the PDF's text layer (two columns, chord lines above lyric lines) and gives the chart's chord vocabulary and key.
2. **Audio** - download the recording, split it with Demucs (`htdemucs_6s`), and transcribe notes.
3. **Stem check** - `stem_check.py` measures how much of the audio the piano stem is. Below `--min-share` (default 20%) the run **stops with an error**: transcribing a band mix gives mostly bleed from other instruments.
4. **Chords** - `build.py` detects *when* the chart's chords change from the audio (frame-level chroma + Viterbi, with bass evidence), snapped to the detected beats.
5. **Fills / solo** - fills come from the piano transcription, filtered to the song's key and reduced to one line above the chords; the solo version keeps every note. Beat lines in Synthesia follow the recording's real tempo.

## Setup

```
python -m venv .venv
.venv\Scripts\activate
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124   # pick the build for your machine
pip install -r requirements.txt
```

You also need ffmpeg on your PATH. `analyze_piano.py` needs the piano-transcription checkpoint (note_F1=0.9677, from the authors' Zenodo release, ~165 MB) - download it yourself and pass its path.

## Usage

```
# 1. audio
yt-dlp -x --audio-format wav -o work/song.%(ext)s <video-url>
python -m demucs.separate -n htdemucs_6s -o work/stems work/song.wav

# 2. transcribe (solo piano recording)
python analyze_piano.py work/song.wav work/analysis.json models/piano_note.pth
#    (band mix: python analyze.py <piano.wav> <song.wav> work/analysis.json)

# 3. build every version, in the original key plus A and G
python make_all.py --name mysong --pdf input/chart.pdf --analysis work/analysis.json \
    --stems work/stems/htdemucs_6s/song --outdir output --keys A,G
```

Run any script with no arguments to see its help. `make_all.py` logs each step with a timestamp. `verify.py` compares a generated MIDI against the source audio (timing offset and pitch-class agreement).

## Limitations

- Output follows the *recording's* arrangement, not necessarily the structure printed in the chart.
- Transcription is automatic: expect the odd wrong or truncated note, especially around pedalled passages.
- Needs a PDF with a real text layer (no OCR).
- Tested on one song so far; the chord-name parser handles triads, sevenths, suspended and slash chords but not every symbol.

## Legal

No chord charts, recordings, or MIDI output are included. Use your own material and check the licence and terms (including those of the sites you download from) for anything you process.
