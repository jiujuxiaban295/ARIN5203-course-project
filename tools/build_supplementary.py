"""Build the supplementary-material ZIP for submission.

    python tools/build_supplementary.py      # writes dist/ARIN5203_supplementary.zip

Course rules: code under 10 MB, no model checkpoints. Raw Yahoo Finance prices are left out
(redistribution terms); the ZIP keeps their SHA256 hashes and the download script, and all derived
daily results. final_report/SUPPLEMENTARY_README.md becomes the ZIP's README.md (it explains which
checks run from the ZIP alone), and SUPPLEMENTARY_SHA256.json lists every file in the ZIP.
"""
from pathlib import Path
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'dist/ARIN5203_supplementary.zip'
INCLUDE = ['requirements.txt', 'requirements-supplementary.txt', 'requirements-deepdow.txt', 'requirements-lock.txt',
           'final_experiment.py', 'final_proposal_experiment.py', 'baseline.py', 'transformer_baseline.py',
           'transformer_ablation.py', 'sharpe_inference.py', 'download_final_data.py', 'test_*.py', 'tools/*.py',
           'data/final_proposal/metadata.json', 'data/final_proposal/fred_dtb3.csv',
           'outputs/final/v1_50ep/**/*', 'final_report/*.tex', 'final_report/*.py', 'final_report/*.sty',
           'final_report/figures/*', 'final_report/tables/*', 'docs/FINAL_*.md']
EXCLUDE_SUFFIXES = {'.pt'}
CODE_SUFFIXES = {'.py', '.tex', '.sty', '.txt', '.md'}
LIMIT = 10 * 1024 * 1024


def main():
    files = set()
    for pattern in INCLUDE:
        files |= {p for p in ROOT.glob(pattern) if p.is_file() and p.suffix not in EXCLUDE_SUFFIXES
                  and '__pycache__' not in p.parts}
    files = sorted(files)
    code = sum(p.stat().st_size for p in files if p.suffix in CODE_SUFFIXES)
    if code > LIMIT:
        raise SystemExit(f'code is {code/1e6:.1f} MB, over the 10 MB limit')
    OUT.parent.mkdir(exist_ok=True)
    top = Path('ARIN5203_supplementary')
    entries = [(p, str(p.relative_to(ROOT))) for p in files] + [(ROOT/'final_report/SUPPLEMENTARY_README.md', 'README.md')]
    digests = {name: hashlib.sha256(p.read_bytes()).hexdigest() for p, name in entries}
    with zipfile.ZipFile(OUT, 'w', zipfile.ZIP_DEFLATED) as archive:
        for p, name in entries:
            archive.write(p, top/name)
        archive.writestr(str(top/'SUPPLEMENTARY_SHA256.json'), json.dumps(digests, indent=1) + '\n')
    assert not any(p.suffix == '.pt' for p in files)
    print(f'{OUT.relative_to(ROOT)}: {len(entries) + 1} files, code {code/1e6:.2f} MB, '
          f'zip {OUT.stat().st_size/1e6:.2f} MB, checkpoints excluded, raw Yahoo prices excluded')


if __name__ == '__main__':
    main()
