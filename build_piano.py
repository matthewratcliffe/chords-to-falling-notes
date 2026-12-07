"""Solo-piano recording -> Synthesia MIDI. Notes come from the piano transcription; the chart supplies the key and filters stray notes."""
import argparse, json, logging, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, mido
from build import beat_time_map, chart_vocab, chord_info, pc
from stem_check import require_stem

ap = argparse.ArgumentParser()
ap.add_argument('--pdf', required=True); ap.add_argument('--analysis', required=True); ap.add_argument('--stems', required=True)
ap.add_argument('--out', required=True); ap.add_argument('--transpose', type=int, default=0); ap.add_argument('--key', default=None)
ap.add_argument('--min-share', type=float, default=0.20); ap.add_argument('--min-dur', type=float, default=0.06)
ap.add_argument('--split', type=int, default=60, help='MIDI note where left hand ends')
ap.add_argument('--keep-offkey', action='store_true')
if len(sys.argv) == 1: ap.print_help(); sys.exit(0)
a = ap.parse_args()
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)-5s %(message)s', datefmt='%H:%M:%S'); log = logging.getLogger('build_piano')
if a.min_share > 0: require_stem(a.stems, 'piano', a.min_share)
vocab = chart_vocab(a.pdf); A = json.load(open(a.analysis)); log.info('chart chords: %s; %d transcribed notes', ' '.join(vocab), len(A['notes'])); beats = np.array(A['beats'])
key_pc = chord_info(vocab[0])[0]
shift = a.transpose if not a.key else (pc(a.key) - key_pc + 6) % 12 - 6
scale = {(key_pc + iv) % 12 for iv in (0, 2, 4, 5, 7, 9, 11)}
for s in vocab:
    r, mi = chord_info(s); scale |= {(r + iv) % 12 for iv in (0, 3 if mi else 4, 7)}
to_ticks, grid, _ = beat_time_map(beats)
mid = mido.MidiFile(type=1, ticks_per_beat=480)
tt = mido.MidiTrack(); mid.tracks.append(tt); last = 0; end_tick = to_ticks(max(n['end'] for n in A['notes'])) + 480 * 4
for k in range(len(grid) - 1):
    t = k * 480; tt.append(mido.MetaMessage('set_tempo', tempo=int(round((grid[k + 1] - grid[k]) * 1e6)), time=t - last)); last = t
    if t > end_tick: break
tt.append(mido.MetaMessage('time_signature', numerator=4, denominator=4, time=0))
hands = {'Piano LH': [], 'Piano RH': []}; kept = off = short = 0
for n in A['notes']:
    d = n['end'] - n['start']
    if d < a.min_dur: short += 1; continue
    if not a.keep_offkey and n['pitch'] % 12 not in scale and not (d > 0.8 and n['amp'] > 0.6): off += 1; continue
    p = n['pitch'] + shift
    while p < 21: p += 12
    while p > 108: p -= 12
    hand = 'Piano LH' if n['pitch'] < a.split else 'Piano RH'
    on = to_ticks(n['start']); offt = max(to_ticks(n['end']), on + 20)
    hands[hand] += [(on, 1, p, max(30, min(127, int(n['amp'] * 127)))), (offt, 0, p, 0)]; kept += 1
for i, (name, ev) in enumerate(hands.items()):
    tr = mido.MidiTrack(); mid.tracks.append(tr); tr.append(mido.MetaMessage('track_name', name=name, time=0)); tr.append(mido.Message('program_change', program=0, channel=i, time=0))
    t0 = 0
    for t, on, p, v in sorted(ev, key=lambda e: (e[0], e[1])):
        tr.append(mido.Message('note_on', note=p, velocity=v, channel=i, time=t - t0)); t0 = t
mid.save(a.out)
log.info('filtering done')
print(f'kept {kept}, dropped {off} off-key, {short} too short; key {sorted(scale)} shift {shift}; wrote {a.out}')
