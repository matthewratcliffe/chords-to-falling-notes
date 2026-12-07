import sys, json, numpy as np, librosa
from basic_pitch.inference import predict
from basic_pitch import ICASSP_2022_MODEL_PATH
if len(sys.argv) != 4:
    sys.exit('usage: python analyze.py <piano_stem.wav> <full_mix.wav> <out_analysis.json>\n'
             'Transcribes the piano stem with Basic Pitch and detects beats in the full mix (use for band recordings).')
stem = sys.argv[1]; full = sys.argv[2]; out = sys.argv[3]
model_out, midi, note_events = predict(stem, ICASSP_2022_MODEL_PATH, onset_threshold=0.5, frame_threshold=0.3, minimum_note_length=80)
notes = [dict(start=float(s), end=float(e), pitch=int(p), amp=float(a)) for s,e,p,a,_ in note_events]
y, sr = librosa.load(full, sr=22050)
tempo, beats = librosa.beat.beat_track(y=y, sr=sr, units='time', start_bpm=70)
chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
prof = chroma.mean(axis=1)
names = ['C','C#','D','D#','E','F','F#','G','G#','A','A#','B']
json.dump(dict(notes=notes, beats=[float(b) for b in beats], tempo=float(np.atleast_1d(tempo)[0])), open(out,'w'))
print('notes', len(notes), 'pitch range', min(n['pitch'] for n in notes), max(n['pitch'] for n in notes))
print('tempo', tempo, 'beats', len(beats), 'first beats', [round(float(b),2) for b in beats[:12]])
print('chroma', {names[i]: round(float(prof[i]),2) for i in np.argsort(-prof)[:7]})
