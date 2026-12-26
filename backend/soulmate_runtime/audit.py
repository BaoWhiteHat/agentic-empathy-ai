"""Inventory source ownership and verify historical frozen source hashes."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FREEZE = ROOT / 'backend/evaluate/benchmark/results/phase5_refinement/cloud_evidence_final_freeze_20261215.json'
SKIP = {'.git', '.venv', '__pycache__', 'node_modules', '.next', 'results', 'models', 'data'}


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def category(path):
    s = path.as_posix()
    if s.startswith('backend/soulmate_runtime/') or s == 'backend/soulmate_voice.py': return 'luna_runtime'
    if '/evaluate/' in s: return 'research'
    if s.startswith('docs/'): return 'documentation'
    if s.startswith('backend/agent/') or s.startswith('backend/core/'): return 'legacy_or_reused'
    return 'application_or_support'


def inventory():
    frozen = json.loads(FREEZE.read_text(encoding='utf8'))['source_hashes']
    frozen = {Path(k).as_posix(): v for k, v in frozen.items()}
    mismatches = [k for k, v in frozen.items() if not (ROOT / k).is_file() or digest(ROOT / k) != v]
    files = []
    for base in ('backend', 'docs'):
        for path in (ROOT / base).rglob('*'):
            rel = path.relative_to(ROOT)
            if set(rel.parts) & SKIP or not path.is_file() or path.suffix.lower() not in {'.py', '.md', '.toml'}:
                continue
            key = rel.as_posix()
            files.append({'path': key, 'category': category(rel), 'frozen': key in frozen, 'sha256': digest(path)})
    return {'freeze_sha256': digest(FREEZE), 'frozen_count': len(frozen), 'mismatches': mismatches,
            'files': sorted(files, key=lambda f: f['path'])}


def main():
    p = argparse.ArgumentParser(); p.add_argument('--output', type=Path); args = p.parse_args()
    report = inventory()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding='utf8')
    print(json.dumps({'frozen_count': report['frozen_count'], 'mismatches': report['mismatches'],
        'source_files': len(report['files'])}, indent=2))
    if report['mismatches']: raise SystemExit(1)


if __name__ == '__main__': main()
