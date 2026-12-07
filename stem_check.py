"""Refuse to continue unless the target stem (default: piano) is a big enough share of the audio."""
import os, sys, argparse
import numpy as np, librosa

STEMS = ('vocals', 'drums', 'bass', 'guitar', 'piano', 'other')

def stem_shares(stems_dir, sr=22050):
    e = {}
    for n in STEMS:
        y, _ = librosa.load(os.path.join(stems_dir, n + '.wav'), sr=sr)
        e[n] = float(np.sum(y.astype(np.float64) ** 2))
    tot = sum(e.values()) or 1.0
    return {n: v / tot for n, v in e.items()}

def require_stem(stems_dir, target='piano', min_share=0.20):
    """Return shares; raise SystemExit with a clear message if target share < min_share."""
    s = stem_shares(stems_dir)
    table = ', '.join(f'{n} {100 * s[n]:.1f}%' for n in sorted(s, key=s.get, reverse=True))
    print(f'stem energy shares: {table}')
    if s[target] < min_share:
        sys.exit(f'ERROR: {target} stem is only {100 * s[target]:.1f}% of the audio (minimum {100 * min_share:.0f}%). '
                 f'The transcription would be mostly bleed from other instruments. Use a recording where {target} is prominent '
                 f'(e.g. a piano cover/tutorial), or lower --min-share to override.')
    return s

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('stems'); ap.add_argument('--target', default='piano'); ap.add_argument('--min-share', type=float, default=0.20)
    a = ap.parse_args(); require_stem(a.stems, a.target, a.min_share); print('OK')
