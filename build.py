"""chart PDF + audio analysis -> Synthesia-ready MIDI (backbone chords + transcribed piano fills)."""
import argparse, json, logging, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, librosa, mido
from chart_parser import parse, to_sections, is_chord, CHORD_RE
from stem_check import require_stem

NAMES = ['C','C#','D','D#','E','F','F#','G','G#','A','A#','B']
FLAT = {'Db':'C#','Eb':'D#','Gb':'F#','Ab':'G#','Bb':'A#'}

def pc(n): n = FLAT.get(n, n); return NAMES.index(n)

def chord_info(sym):
    m = CHORD_RE.match(sym); root, qual, _ = m.groups(); qual = qual or ''
    minor = qual.startswith('m') and not qual.startswith('maj')
    return pc(root), minor

def chart_vocab(path):
    secs = to_sections(parse(path)); out = []
    for s in secs:
        for l in s['lines']:
            for t in l['chords']:
                if is_chord(t) and t not in out: out.append(t)
    return out

def templates(vocab):
    T = []
    for sym in vocab:
        r, minor = chord_info(sym); v = np.zeros(12)
        for iv, w in ((0, 1.0), (3 if minor else 4, 0.8), (7, 0.9)): v[(r + iv) % 12] = w
        T.append(v / np.linalg.norm(v))
    return np.array(T)

def viterbi(score, stay=0.92):
    n, k = score.shape; lp = np.log(np.full((k, k), (1 - stay) / max(k - 1, 1))); np.fill_diagonal(lp, np.log(stay))
    d = np.zeros((n, k)); b = np.zeros((n, k), int); d[0] = score[0]
    for i in range(1, n):
        c = d[i - 1][:, None] + lp; b[i] = c.argmax(0); d[i] = c.max(0) + score[i]
    p = [int(d[-1].argmax())]
    for i in range(n - 1, 0, -1): p.append(int(b[i][p[-1]]))
    return p[::-1]

def beat_time_map(beats, tpb=480):
    """seconds -> ticks. Tick 0 == audio time 0. Span [0, beats[0]] is one pickup 'beat'; every later beat is tpb ticks."""
    beats = np.asarray(beats, float); iv = np.median(np.diff(beats))
    grid = np.concatenate([[0.0], beats, beats[-1] + iv * np.arange(1, 400)])
    ticks = np.arange(len(grid)) * tpb
    def to_ticks(t): return int(round(float(np.interp(t, grid, ticks))))
    return to_ticks, grid, 0

def voice(sym, low=False):
    r, minor = chord_info(sym)
    bass = 36 + (r % 12)               # C2..B2
    base = 60 + r - (12 if r > 6 else 0)  # chord root around C4 (keeps hands compact)
    tones = [base, base + (3 if minor else 4), base + 7]
    if low:                             # band mode: bass C2-B2, chord C3-B3 (top <= F#4), fills sit above
        base = 48 + r; return [bass], [base, base + (3 if minor else 4), base + 7]
    return [bass, bass + 12], tones

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pdf', required=True); ap.add_argument('--analysis', required=True)
    ap.add_argument('--stems', required=True, help='dir containing bass/other/guitar/piano/vocals wavs')
    ap.add_argument('--out', required=True)
    ap.add_argument('--transpose', type=int, default=0, help='semitones')
    ap.add_argument('--source-key', default=None); ap.add_argument('--key', default=None, help='target key, e.g. A')
    ap.add_argument('--no-fills', action='store_true'); ap.add_argument('--fill-level', choices=['light', 'medium', 'rich'], default='medium', help='how many fills the band version gets')
    ap.add_argument('--fill-density', type=float, default=None, help='override: keep this fraction of eligible fill notes (by loudness)'); ap.add_argument('--min-amp', type=float, default=0.35)
    ap.add_argument('--timeline', default=None)
    ap.add_argument('--min-share', type=float, default=0.20, help='minimum fraction of audio energy the piano stem must have (0 disables)')
    if len(sys.argv) == 1: ap.print_help(); sys.exit(0)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)-5s %(message)s', datefmt='%H:%M:%S'); log = logging.getLogger('build')
    if a.min_share > 0: require_stem(a.stems, 'piano', a.min_share)
    vocab = chart_vocab(a.pdf); A = json.load(open(a.analysis)); beats = np.array(A['beats'])
    log.info('chart chords: %s; %d transcribed notes, %d beats', ' '.join(vocab), len(A['notes']), len(beats))
    shift = a.transpose
    if a.key:
        src = a.source_key or vocab[0]; shift = (pc(a.key) - chord_info(src)[0] + 6) % 12 - 6
    log.info('detecting chord changes from audio (chart chords only)')
    # frame-level chroma (hop 2048 ~ 93 ms) of the non-drum mix, plus the bass stem for root evidence
    HOP = 2048; y = None
    for n in ('bass', 'other', 'guitar', 'piano', 'vocals'):
        w, sr = librosa.load(f'{a.stems}/{n}.wav', sr=22050); y = w if y is None else y[:len(w)] + w[:len(y)]
    ch = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=HOP)
    yb, _ = librosa.load(f'{a.stems}/bass.wav', sr=22050)
    bch = librosa.feature.chroma_cqt(y=yb, sr=sr, hop_length=HOP, fmin=librosa.note_to_hz('C1'), n_octaves=4)
    m = min(ch.shape[1], bch.shape[1]); ch, bch = ch[:, :m], bch[:, :m]
    from scipy.ndimage import uniform_filter1d
    ch = uniform_filter1d(ch, 5, axis=1); bch = uniform_filter1d(bch, 5, axis=1)
    cn = (ch / (np.linalg.norm(ch, axis=0, keepdims=True) + 1e-9)).T
    bn = (bch / (bch.sum(0, keepdims=True) + 1e-9)).T                # bass pitch-class distribution
    if np.sum(yb.astype(np.float64) ** 2) < 0.01 * np.sum(y.astype(np.float64) ** 2):   # no bass stem (solo piano): use low transcribed notes
        bn = np.zeros((m, 12))
        for nt in A['notes']:
            if nt['pitch'] < 55:
                f0, f1 = int(nt['start'] * sr / HOP), int(nt['end'] * sr / HOP) + 1
                bn[max(f0, 0):min(f1, m), nt['pitch'] % 12] += nt['amp']
        bn = uniform_filter1d(bn, 5, axis=0); bn = bn / (bn.sum(1, keepdims=True) + 1e-9)
    T = templates(vocab); roots = [chord_info(s)[0] for s in vocab]
    score = cn @ T.T * 6 + np.stack([bn[:, r] for r in roots], 1) * 3
    path = viterbi(score, stay=0.985)
    ft = np.arange(m + 1) * HOP / sr                                  # frame edges in seconds
    def snap(t):
        j = int(np.abs(beats - t).argmin()); return float(beats[j]) if abs(beats[j] - t) < 0.3 else t
    segs = []
    for i, c in enumerate(path):
        if segs and segs[-1][2] == c: segs[-1][1] = ft[i + 1]
        else: segs.append([ft[i], ft[i + 1], c])
    for k in range(len(segs)):               # snap boundaries to the beat grid, keeping segments contiguous
        if k > 0: segs[k][0] = segs[k - 1][1] = snap(segs[k][0])
    segs = [s for s in segs if s[1] - s[0] > 0.5]
    for k in range(1, len(segs)): segs[k][0] = segs[k - 1][1]        # absorb dropped blips
    scale = {(chord_info(vocab[0])[0] + iv) % 12 for iv in (0, 2, 4, 5, 7, 9, 11)}
    for s in vocab:
        r, mi = chord_info(s); scale |= {(r + iv) % 12 for iv in (0, 3 if mi else 4, 7)}
    to_ticks, grid, npre = beat_time_map(beats)

    mid = mido.MidiFile(type=1, ticks_per_beat=480)
    tempo_tr = mido.MidiTrack(); mid.tracks.append(tempo_tr); tempo_tr.append(mido.MetaMessage('track_name', name='tempo', time=0))
    last = 0; end_tick = to_ticks(beats[-1]) + 480 * 8
    for k in range(len(grid) - 1):
        t = k * 480
        us = int(round((grid[k + 1] - grid[k]) * 1e6)); tempo_tr.append(mido.MetaMessage('set_tempo', tempo=us, time=t - last)); last = t
        if t > end_tick: break
    tempo_tr.append(mido.MetaMessage('time_signature', numerator=4, denominator=4, time=0))

    def track(name, events, prog=0, ch_=0):
        tr = mido.MidiTrack(); mid.tracks.append(tr); tr.append(mido.MetaMessage('track_name', name=name, time=0))
        tr.append(mido.Message('program_change', program=prog, channel=ch_, time=0))
        ev = sorted(events, key=lambda e: (e[0], e[1] == 'on')); t0 = 0
        for t, kind, p, vel in ev:
            tr.append(mido.Message('note_on' if kind == 'on' else 'note_off', note=p, velocity=vel if kind == 'on' else 0, channel=ch_, time=t - t0)); t0 = t
        return tr

    def clamp(p): 
        p += shift
        while p < 21: p += 12
        while p > 108: p -= 12
        return p
    left, right, timeline = [], [], []
    for s, e, c in segs:
        sym = vocab[c]; t_on, t_off = to_ticks(max(s, beats[0] - 0.0)), to_ticks(e) - 10
        if t_off <= t_on: continue
        b, tones = voice(sym, low=not a.no_fills)
        for p in b: left += [(t_on, 'on', clamp(p), 80), (t_off, 'off', clamp(p), 0)]
        for p in tones: right += [(t_on, 'on', clamp(p), 64), (t_off, 'off', clamp(p), 0)]
        timeline.append((round(float(s), 2), round(float(e), 2), sym))
    track('Backbone L (bass)', left, 0, 0); track('Backbone R (chords)', right, 0, 1)

    fills = []
    if not a.no_fills:
        seg_arr = np.array([(s, e) for s, e, _ in segs]); cand = []; dropped = 0
        # level -> (min loudness, min duration, drop sustained chord tones?, fraction kept by loudness)
        L_amp, L_dur, L_drop, L_den = {'light': (a.min_amp, 0.12, True, 0.35), 'medium': (a.min_amp, 0.12, True, 1.0), 'rich': (0.15, 0.08, False, 1.0)}[a.fill_level]
        if a.fill_density is not None: L_den = a.fill_density
        for n in A['notes']:
            dur = n['end'] - n['start']
            if n['amp'] < L_amp or n['pitch'] < 66 or n['pitch'] > 100 or dur < L_dur: dropped += 1; continue
            if n['pitch'] % 12 not in scale: dropped += 1; continue
            i = max(int(np.searchsorted(seg_arr[:, 0], n['start'], side='right') - 1), 0)
            r, minor = chord_info(vocab[segs[i][2]]); ctones = {(r + iv) % 12 for iv in (0, 3 if minor else 4, 7)}
            if L_drop and n['pitch'] % 12 in ctones and dur > 0.45: dropped += 1; continue   # sustained chord tone just doubles the backbone
            cand.append(n)
        cand.sort(key=lambda n: (round(n['start'] / 0.06), -n['pitch']))       # one line only: highest note per onset
        line, seen = [], set()
        for n in cand:
            k = round(n['start'] / 0.06)
            if k in seen: dropped += 1; continue
            seen.add(k); line.append(n)
        if L_den < 1.0:
            line.sort(key=lambda n: -n['amp']); line = sorted(line[:int(len(line) * L_den)], key=lambda n: n['start'])
        for n in line:
            fills += [(to_ticks(n['start']), 'on', clamp(n['pitch']), int(min(120, 50 + n['amp'] * 80))),
                      (max(to_ticks(n['end']), to_ticks(n['start']) + 20), 'off', clamp(n['pitch']), 0)]
        track('Fills (right hand)', fills, 0, 2); print(f'fills[{a.fill_level}] kept {len(line)} of {len(A["notes"])} transcribed notes (dropped {dropped})')
    # sanity: do low transcribed notes agree with the chosen chord roots?
    low = [n for n in A['notes'] if n['pitch'] < 55 and n['end'] - n['start'] > 0.2]
    if low:
        ok = 0
        for n in low:
            i = max(int(np.searchsorted(np.array([s for s, _, _ in segs]), n['start'], side='right') - 1), 0)
            r, minor = chord_info(vocab[segs[i][2]]); ok += n['pitch'] % 12 in {(r + iv) % 12 for iv in (0, 3 if minor else 4, 7)}
        print(f'low notes that are tones of the chosen chord: {100 * ok / len(low):.0f}% of {len(low)}')
    log.info('detected %d chord segments, transposing %+d semitones', len(segs), shift)
    mid.save(a.out)
    if a.timeline: json.dump(timeline, open(a.timeline, 'w'))
    log.debug('chord timeline: %s', ' '.join(f"{s:.0f}s:{c}" for s, e, c in timeline))

if __name__ == '__main__': main()
