"""Transcribe solo piano with the ByteDance/Kong model; write the same analysis JSON build.py expects."""
import sys, json, numpy as np, librosa, torch
from piano_transcription_inference import PianoTranscription, sample_rate, load_audio
if len(sys.argv) != 4:
    sys.exit('usage: python analyze_piano.py <audio.wav> <out_analysis.json> <piano_note_checkpoint.pth>\n'
             'Transcribes a SOLO PIANO recording with the Kong/ByteDance piano model and detects beats.')
audio, out = sys.argv[1], sys.argv[2]
y, _ = librosa.load(audio, sr=sample_rate, mono=True)
device = 'cuda' if torch.cuda.is_available() and torch.cuda.device_count() > 0 else 'cpu'   # both checks: is_available() alone can be True with 0 devices
print('transcribing on', device)
tr = PianoTranscription(device=device, checkpoint_path=sys.argv[3])
res = tr.transcribe(y, out + '.mid')
notes = [dict(start=float(n['onset_time']), end=float(n['offset_time']), pitch=int(n['midi_note']), amp=float(n['velocity']) / 127.0) for n in res['est_note_events']]
y2, sr = librosa.load(audio, sr=22050)
tempo, beats = librosa.beat.beat_track(y=y2, sr=sr, units='time', start_bpm=60)
json.dump(dict(notes=notes, beats=[float(b) for b in beats], tempo=float(np.atleast_1d(tempo)[0])), open(out, 'w'))
print('notes', len(notes), 'pitch range', min(n['pitch'] for n in notes), max(n['pitch'] for n in notes), 'tempo', tempo, 'beats', len(beats))
