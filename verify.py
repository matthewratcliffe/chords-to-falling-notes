"""Compare a generated MIDI against the source audio: timing offset and pitch-class agreement."""
import sys, json, numpy as np, mido, librosa
if len(sys.argv) < 4:
    sys.exit('usage: python verify.py <file.mid> <analysis.json> <song.wav> [track,names,comma,separated]\n'
             'Checks a generated MIDI against the source audio: timing offset and pitch-class agreement.')
midf, analysis, audio = sys.argv[1], sys.argv[2], sys.argv[3]
A = json.load(open(analysis)); m = mido.MidiFile(midf)
print('midi length %.1fs' % m.length)
# absolute-time note list per track (mido merges tempo map from track 0)
tempo_events = [(0, 500000)]; 
t0 = m.tracks[0]; ab = 0
for msg in t0:
    ab += msg.time
    if msg.type == 'set_tempo': tempo_events.append((ab, msg.tempo))
def ticks_to_sec(tk):
    s = 0.0; prev_t, prev_us = 0, 500000
    for t, us in tempo_events[1:]:
        if t >= tk: break
        s += (t - prev_t) * prev_us / 1e6 / m.ticks_per_beat; prev_t, prev_us = t, us
    return s + (tk - prev_t) * prev_us / 1e6 / m.ticks_per_beat
notes = {}
for tr in m.tracks[1:]:
    ab = 0; on = {}; out = []
    for msg in tr:
        ab += msg.time
        if msg.type == 'note_on' and msg.velocity > 0: on[msg.note] = ab
        elif msg.type in ('note_off', 'note_on') and msg.note in on:
            out.append((ticks_to_sec(on.pop(msg.note)), ticks_to_sec(ab), msg.note))
    notes[tr.name] = out
for k, v in notes.items(): print(k, len(v), 'first start %.2f last end %.2f' % (min(x[0] for x in v), max(x[1] for x in v)))
# fills vs transcribed originals: offset
TR = sys.argv[4].split(',') if len(sys.argv) > 4 else ['Backbone L (bass)', 'Backbone R (chords)']
fills = notes.get('Piano fills (transcribed)', [])
orig = np.array([n['start'] for n in A['notes']]); op = np.array([n['pitch'] for n in A['notes']])
offs = []
for s, e, p in fills[:400]:
    j = np.where(op == p)[0]
    if len(j): offs.append(s - orig[j][np.abs(orig[j] - s).argmin()])
if offs: print('fill start offset vs transcription (s): median %.3f, p10 %.3f, p90 %.3f' % (np.median(offs), np.percentile(offs, 10), np.percentile(offs, 90)))
# pitch-class chroma over time: midi vs audio
y, sr = librosa.load(audio, sr=22050); hop = 2048
ac = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop); fps = sr / hop; n = ac.shape[1]
def midi_chroma(tracks, lag=0.0):
    c = np.zeros((12, n))
    for tn in tracks:
        for s, e, p in notes.get(tn, []):
            a, b = int((s + lag) * fps), int((e + lag) * fps) + 1
            c[p % 12, max(a, 0):min(b, n)] += 1
    return c
def corr(a, b):
    a = a / (np.linalg.norm(a, axis=0) + 1e-9); b = b / (np.linalg.norm(b, axis=0) + 1e-9); return float((a * b).sum(0).mean())
bb = TR
for lag in (-2, -1, -0.5, 0, 0.5, 1, 2):
    print('lag %+.1fs  backbone-vs-audio chroma sim %.3f' % (lag, corr(midi_chroma(bb, lag), ac)))

if len(sys.argv) > 4: sys.exit(0)
# independent check: bass stem's dominant pitch class vs MIDI bass root, per frame where bass is audible
import os
bpath = os.path.join(os.path.dirname(os.path.abspath(audio)), 'stems', 'htdemucs_6s', 'song', 'bass.wav')
yb, _ = librosa.load(bpath, sr=22050)
bc = librosa.feature.chroma_cqt(y=yb, sr=sr, hop_length=hop, fmin=librosa.note_to_hz('C1'), n_octaves=4)
rms = librosa.feature.rms(y=yb, hop_length=hop)[0][:n]
mc = midi_chroma(['Backbone L (bass)'], 0.0)
act = (rms > np.percentile(rms, 40)) & (mc.sum(0) > 0)
ok = (bc.argmax(0)[:n][act] == mc.argmax(0)[act]).mean()
print('bass-root agreement with actual bass stem: %.1f%% over %d frames' % (100 * ok, act.sum()))
for lag in (-1, 0, 1):
    mcl = midi_chroma(['Backbone L (bass)'], lag); act2 = (rms > np.percentile(rms, 40)) & (mcl.sum(0) > 0)
    print('  lag %+d: %.1f%%' % (lag, 100 * (bc.argmax(0)[:n][act2] == mcl.argmax(0)[act2]).mean()))
