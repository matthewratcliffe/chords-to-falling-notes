#!/usr/bin/env python
"""Turn a piano recording + a chords-over-lyrics PDF into Synthesia MIDI files (block chords, band-with-fills x3, solo)."""
import argparse, logging, os, subprocess, sys, time

EPILOG = """
versions written for each key (original key plus any in --keys):
  1_block_chords        bass + chord triads only
  2a_band_fills_light   chords + a few right-hand fills (loudest 35%)
  2b_band_fills_medium  chords + a moderate right-hand line
  2c_band_fills_rich    chords + a busier right-hand line
  3_solo_full           the full piano transcription (left/right hand)

example:
  python make_all.py --name gratitude --pdf input/song.pdf --analysis work/analysis.json \\
      --stems work/stems/htdemucs_6s/song --outdir output --keys A,G

--analysis is the JSON from analyze_piano.py (solo piano) or analyze.py (band mix);
--stems is the Demucs htdemucs_6s output folder. The piano stem must be at least
--min-share of the audio energy, otherwise the run stops with an error.
"""
log = logging.getLogger('make_all')

def build_parser():
    ap = argparse.ArgumentParser(prog='make_all.py', description=__doc__, epilog=EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--name', required=True, help='output file prefix, e.g. gratitude')
    ap.add_argument('--pdf', required=True, help='chords-over-lyrics PDF (needs a text layer)')
    ap.add_argument('--analysis', required=True, help='analysis JSON (notes + beats)')
    ap.add_argument('--stems', required=True, help='folder holding the six Demucs stem wavs')
    ap.add_argument('--outdir', required=True, help='folder for the .mid files (created if missing)')
    ap.add_argument('--keys', default='', help='extra target keys, comma separated, e.g. A,G (original key is always made)')
    ap.add_argument('--min-share', default='0.20', help='minimum piano share of audio energy, 0-1 (default 0.20; 0 disables)')
    return ap

def main():
    ap = build_parser()
    if len(sys.argv) == 1:
        ap.print_help(); return 0
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)-5s %(message)s', datefmt='%H:%M:%S')
    here = os.path.dirname(os.path.abspath(__file__)); py = sys.executable
    os.makedirs(a.outdir, exist_ok=True)
    keys = [None] + [k.strip() for k in a.keys.split(',') if k.strip()]
    runs = [('1_block_chords', 'build.py', ['--no-fills']), ('2a_band_fills_light', 'build.py', ['--fill-level', 'light']),
            ('2b_band_fills_medium', 'build.py', ['--fill-level', 'medium']), ('2c_band_fills_rich', 'build.py', ['--fill-level', 'rich']),
            ('3_solo_full', 'build_piano.py', [])]
    log.info('chart=%s analysis=%s stems=%s -> %s', a.pdf, a.analysis, a.stems, a.outdir)
    log.info('keys: original%s; %d versions each', ''.join(', ' + k for k in keys[1:]), len(runs))
    base = ['--pdf', a.pdf, '--analysis', a.analysis, '--stems', a.stems, '--min-share', a.min_share]
    t_all = time.time(); made = []
    for key in keys:
        tag = key or 'orig'
        for label, script, extra in runs:
            out = os.path.join(a.outdir, f'{a.name}_{label}_{tag}.mid'); t0 = time.time()
            log.info('building %s (key %s)', label, key or 'original')
            cmd = [py, '-I', os.path.join(here, script), *base, *(['--key', key] if key else []), *extra, '--out', out]
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in p.stdout:
                line = line.rstrip()
                if line and 'Warning' not in line: log.info('  [%s] %s', script, line.split(' INFO ', 1)[-1])
            if p.wait():
                log.error('%s failed (exit %d); stopping', os.path.basename(out), p.returncode); return p.returncode
            made.append(out); log.info('wrote %s (%.1fs)', os.path.basename(out), time.time() - t0)
    log.info('done: %d files in %s (%.1fs)', len(made), a.outdir, time.time() - t_all)
    return 0

if __name__ == '__main__':
    sys.exit(main())
