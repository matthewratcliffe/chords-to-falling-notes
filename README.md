# chords-to-falling-notes

Turn a **chord chart (PDF)** and a **recording of the song** into **MIDI files for [Synthesia](https://synthesiagame.com)**, the piano-learning app where notes fall onto an on-screen keyboard.

You give it:

1. a PDF of the song with chords written above the lyrics, and
2. an audio recording of the song **where the piano is clearly audible** (a solo piano cover or tutorial works best).

It gives you five `.mid` files per key, from "just the chords" up to "the full piano part", ready to open in Synthesia.

> **Status:** works end to end, but has been tried on one song only. The output has been checked numerically against the source audio (see [Checking the result](#checking-the-result)) but not yet reviewed by ear in Synthesia. Expect to tweak.

---

## What you get

For the song name `mysong` and each key, these files are written to your output folder:

| File | What's in it | Use it when |
|---|---|---|
| `mysong_1_block_chords_<key>.mid` | bass note + chord triads, held for as long as each chord lasts | learning the chord changes; accompanying singing |
| `mysong_2a_band_fills_light_<key>.mid` | chords + a **few** right-hand fills | playing in a band that already has other melodic instruments |
| `mysong_2b_band_fills_medium_<key>.mid` | chords + a **moderate** right-hand line | a band, when you want a bit more going on |
| `mysong_2c_band_fills_rich_<key>.mid` | chords + a **busier** right-hand line | band with fewer instruments, or when light/medium feel empty |
| `mysong_3_solo_full_<key>.mid` | the **entire piano part** transcribed from the recording, left and right hand | playing the song solo, as the pianist plays it |

`<key>` is `orig` for the key of the chart, plus one set for each extra key you ask for (for example `A`). Transposing is done in the file itself, so it doesn't depend on any Synthesia setting.

**Tracks inside each file** (so Synthesia can colour or mute them separately):

- versions 1 and 2: `Backbone L (bass)`, `Backbone R (chords)`, and for version 2 also `Fills (right hand)`
- version 3: `Piano LH` and `Piano RH`

**How the band versions are laid out:** bass in the low octave (about E2-B2), chords in the middle (about E3-F#4), fills above the chords (F#4 and up), and fills are a single note line so they don't clash with the chords. The three levels differ like this:

- *light* - the loudest 35% of eligible fill notes
- *medium* - all eligible notes, after dropping quiet/very short notes and sustained notes that just double the chord
- *rich* - quieter and shorter notes allowed, sustained chord tones kept

---

## Before you start

You need:

- **Python 3.10 or 3.11** (developed on 3.11, Windows 11). Other platforms should work but are untested.
- **ffmpeg** on your PATH (needed to convert downloaded audio).
- **About 8 GB of disk** (PyTorch, models, and audio files).
- **A GPU is optional.** An NVIDIA GPU makes Demucs and the transcription faster; without one they run on the CPU, which is slower. Measured on a 4-minute song with no GPU: Demucs about 1 minute, transcription about 4-5 minutes (timed while another job was running, so likely faster alone). CPU results matched the GPU results note for note within 10 ms. The scripts choose the CPU automatically when no usable GPU is found.
- **A chord chart PDF with a real text layer** - i.e. you can select and copy the chords in a PDF viewer. Scanned images won't work (there is no OCR). Chords must be written **above** the lyric line, with section labels like `Verse 1`, `Chorus`, `Bridge`.
- **A recording where the piano is prominent.** This matters a lot - see the next section.

### Pick the right recording

The tool separates the recording into instruments (vocals, bass, guitar, piano, drums, other) and then transcribes the **piano** part. If the piano is buried in a band mix, the "piano" stem is mostly leakage from other instruments, and the transcription will be wrong.

So the tool **measures how much of the audio is piano and stops with an error if it is below 20%**:

```
ERROR: piano stem is only 2.9% of the audio (minimum 20%). The transcription would be mostly bleed from other instruments. ...
```

Good sources: a solo piano cover, a piano tutorial, a piano-led studio version. Poor sources: a live band performance with a quiet keyboard. You can check a recording on its own with `stem_check.py` (below), and change the threshold with `--min-share` (set `0` to disable the check - not recommended).

The output follows **the recording's arrangement**, which may not match the structure printed in your chart. The chart is used for the key, the chord names, and to filter out notes that don't belong; the recording supplies the notes and timing.

---

## Install

From a terminal in the project folder (Windows PowerShell shown; use `source .venv/bin/activate` on macOS/Linux):

```
python -m venv .venv
.venv\Scripts\activate

# 1. PyTorch first - pick the build for your machine from https://pytorch.org
#    NVIDIA GPU (CUDA 12.4):
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
#    no GPU: pip install torch torchaudio

# 2. everything else
pip install -r requirements.txt
```

**Download the piano-transcription model once** (about 165 MB, from the model authors' Zenodo release) into a `models` folder:

```
mkdir models
curl -L -o models/piano_note.pth "https://zenodo.org/record/4034264/files/CRNN_note_F1%3D0.9677_pedal_F1%3D0.9186.pth?download=1"
```

(The download is slow at times. The file should end up around 172 MB; if it is much smaller, delete it and retry.)

---

## Step by step

Replace `<video-url>` and the file names with your own. Everything below is run from the project folder with the virtual environment active.

### 1. Put your chart in `input/`

```
mkdir input
# copy your chord chart there, e.g. input\mysong.pdf
```

### 2. Get the audio

```
mkdir work
yt-dlp --no-playlist -x --audio-format wav -o "work/song.%(ext)s" <video-url>
```

This writes `work/song.wav`. (You can use any audio file instead of downloading - just make it a `.wav` called `work/song.wav`. Check the terms of the site you download from.)

### 3. Separate the instruments

```
python -m demucs.separate -n htdemucs_6s --device cuda -o work/stems work/song.wav
```

Use `--device cpu` if you have no NVIDIA GPU. The first run downloads the Demucs model. Output goes to `work/stems/htdemucs_6s/song/` as six files: `vocals, drums, bass, guitar, piano, other`.

### 4. Check the piano is loud enough (optional but recommended)

```
python stem_check.py work/stems/htdemucs_6s/song
```

It prints each stem's share of the audio and `OK`, or stops with the error above. (`make_all.py` repeats this check automatically in step 6, so you can skip this and just run step 6 - this step lets you find out sooner.)

### 5. Transcribe the notes

For a **solo piano** recording:

```
python analyze_piano.py work/song.wav work/analysis.json models/piano_note.pth
```

For a **band recording** where the piano is still prominent enough to pass the check, use the piano stem instead:

```
python analyze.py work/stems/htdemucs_6s/song/piano.wav work/song.wav work/analysis.json
```

Either way you get `work/analysis.json`: the transcribed notes (start, end, pitch, loudness) plus detected beats and tempo.

### 6. Build all the MIDI files

```
python make_all.py --name mysong --pdf input/mysong.pdf --analysis work/analysis.json --stems work/stems/htdemucs_6s/song --outdir output --keys A,G
```

This writes the five versions for the **original key** and for each key in `--keys` (here A and G) - 15 files - into `output/`. Leave `--keys` out if you only want the original key. It prints a timestamped log line for each step, for example:

```
12:04:48 INFO  keys: original, A, G; 5 versions each
12:04:48 INFO  building 1_block_chords (key original)
12:04:50 INFO    [build.py]  chart chords: B G#m F# E F#m Em; 1135 transcribed notes, 199 beats
12:04:52 INFO    [build.py]  detected 61 chord segments, transposing +0 semitones
12:04:52 INFO  wrote mysong_1_block_chords_orig.mid (4.3s)
...
12:05:08 INFO  done: 15 files in output
```

Run `python make_all.py` with no arguments to see the full help.

### 7. Open in Synthesia

Copy the `.mid` file(s) you want into your Synthesia music/songs folder (check Synthesia's settings for the folder it scans, then rescan or restart Synthesia) and open the song from its library. The file's tracks appear as separate parts you can assign to left/right hand, colour, or mute in Synthesia's song settings. Menu names differ between Synthesia versions, so consult its own help for those screens.

---

## Transposing

Pass `--keys` to `make_all.py` with the target key names (`A`, `Bb`, `F#`, ...). The tool moves everything by the shortest distance (at most 6 semitones) and keeps notes inside the piano's range. The "original key" is taken to be the **first chord in the chart**, so if your chart doesn't start on the home chord, pass `--source-key` to `build.py` directly, or use `--transpose N` (semitones) instead of `--key`.

---

## Command reference

Every script prints help when run with no arguments (or `-h`).

### `make_all.py` - build everything

| Option | Meaning |
|---|---|
| `--name` | prefix for the output file names |
| `--pdf` | chord chart PDF |
| `--analysis` | the JSON from step 5 |
| `--stems` | the Demucs folder from step 3 |
| `--outdir` | where to write the `.mid` files (created if missing) |
| `--keys` | extra target keys, comma separated, e.g. `A,G` |
| `--min-share` | minimum piano share of the audio, 0-1 (default 0.20; 0 disables) |

### `build.py` - one band/chord file (versions 1 and 2)

Takes the same `--pdf --analysis --stems` plus `--out file.mid`. Extra options: `--key` / `--transpose N` / `--source-key`; `--no-fills` (block chords); `--fill-level light|medium|rich`; `--fill-density 0-1` (override how many eligible fills to keep, loudest first); `--min-amp` (drop quiet fill notes, default 0.35); `--timeline file.json` (save the detected chord timeline).

### `build_piano.py` - the solo file (version 3)

Same required options. Extra: `--min-dur` (drop notes shorter than this many seconds, default 0.06); `--split` (MIDI note number where the left hand ends, default 60 = middle C); `--keep-offkey` (don't drop notes outside the song's key).

### Other scripts

| Script | Purpose |
|---|---|
| `stem_check.py <stems-folder>` | prints each stem's share of the audio; fails if piano < `--min-share` |
| `analyze_piano.py <wav> <out.json> <model.pth>` | transcribe a solo piano recording |
| `analyze.py <piano.wav> <full.wav> <out.json>` | transcribe a piano stem from a band mix |
| `chart_parser.py <pdf>` | print the sections and chords parsed from a chart (JSON) - use it to check your PDF reads correctly |
| `verify.py <mid> <analysis.json> <wav> [tracks]` | compare a MIDI to the audio (see below) |

### Checking the result

Before blaming the music, check your chart parses: `python chart_parser.py input/mysong.pdf` should list each section with its chords in order.

`verify.py` converts a MIDI back to real seconds and reports how well it lines up with the recording. For a solo file:

```
python verify.py output/mysong_3_solo_full_orig.mid work/analysis.json work/song.wav "Piano LH,Piano RH"
```

Look at the line `lag +0.0s`: the similarity score should be highest at zero lag (higher is better; roughly 0.8 or more was typical for clean solo piano). A peak at a non-zero lag means the file is shifted in time. Don't verify a *transposed* file this way - it is meant to differ from the audio.

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ERROR: piano stem is only X% of the audio` | The recording isn't piano-led. Use a piano cover/tutorial. |
| The chart parses with missing or extra chords | Run `chart_parser.py`. Charts must have a text layer and chords above lyrics. Unusual symbols may not be recognised. |
| `ModuleNotFoundError` / import errors | The virtual environment isn't active, or step "Install" wasn't completed. |
| Transcription / Demucs error about CUDA | No NVIDIA GPU or the wrong PyTorch build. Use `--device cpu` for Demucs and reinstall a CPU PyTorch. |
| `Permission denied` writing a `.mid` | The file is open in Synthesia. Close it, or write to a new file name. |
| `FileNotFoundError ... piano_note.pth` | The model download didn't finish. Re-run the `curl` command and check the file is ~172 MB. |
| yt-dlp warns about a JavaScript runtime | Usually harmless; installing Deno removes the warning. |
| Notes in the wrong key | The first chord of the chart isn't the home chord. Use `--source-key` or `--transpose` with `build.py`. |

---

## How it works

1. **Chart** (`chart_parser.py`): reads the PDF's text, separates the two columns, tells chord lines from lyric lines and section headers, and returns the sections and the chart's chord vocabulary.
2. **Stems**: Demucs `htdemucs_6s` splits the audio into six instruments.
3. **Guard** (`stem_check.py`): piano must be at least `--min-share` of the audio energy, or the run stops.
4. **Transcription**: the Kong/ByteDance piano model (solo piano) or Basic Pitch (stem from a band mix) finds notes; librosa finds the beats.
5. **Chord timing** (`build.py`): chroma features at about 90 ms resolution are matched against the chart's chords only, smoothed with a Viterbi decoder, helped by the bass (or the pianist's low notes when there's no bass stem), and snapped to nearby beats.
6. **MIDI**: chords and fills are written with a tempo map built from the detected beats, so Synthesia's beat lines follow the recording's real tempo (including any drift).

---

## Limitations

- The notes follow the **recording's** arrangement, not the chart's printed structure.
- Transcription is automatic: expect occasional wrong, missing or cut-short notes, particularly around pedalled passages.
- The chord vocabulary comes from the chart; chords the pianist plays that aren't in the chart can be mapped to the wrong chart chord.
- Chords are plain triads (major/minor) in the backbone, so 7ths, sus and slash bass notes in the chart are simplified.
- The beat tracker assumes steady beats; free-time or rubato passages may have loose beat lines.
- Tested on one song and one piano recording.

## Legal

No chord charts, recordings, models or MIDI output are included in this repository. Use your own material, respect the copyright of the songs and arrangements you process, and check the terms of any site you download audio from.
