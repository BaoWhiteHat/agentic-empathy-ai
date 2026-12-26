"""Freeze assets and check external data/scoring dependencies without reading payloads."""
import json
from pathlib import Path
from .core import file_hash,write_json

ROOT=Path(__file__).resolve().parents[3]


def assert_editable():
    path=Path(__file__).with_name('freeze.json')
    if path.exists() and json.loads(path.read_text()).get('status')=='authoritative':
        raise PermissionError('Frozen evaluation version: archive it and create a documented new version before changing methodology')


def asset_manifest():
    assert_editable()
    datasets=json.loads((Path(__file__).parent/'registry/dataset_sources.json').read_text())
    historical=json.loads((Path(__file__).parent/'registry/historical_artifacts.json').read_text())
    for row in datasets+historical:
        if file_hash(ROOT/row['path'])!=row['sha256']:
            raise ValueError('Previously inventoried artifact changed: '+row['path'])
    paths={ROOT/r['path'] for r in datasets}
    paths.update((ROOT/'backend/evaluate/benchmark/models'/f'reddit_{d}.pth') for d in ('ER','IP','EX'))
    paths.add(ROOT/'backend/evaluate/benchmark/epitome_scorer.py')
    paths.add(ROOT/'backend/evaluate/benchmark/results/b1_500_research_v3/evaluator.json')
    archive=ROOT/'backend/evaluate/benchmark/results.zip'
    if archive.exists():paths.add(archive)
    paths.update(p for p in (ROOT/'docs/revision/reference_inputs').glob('*') if p.is_file())
    paths.update(p for p in (ROOT/'backend/evaluate/unified_releases').glob('*') if p.is_file())
    for folder in ('backend/evaluate/sealed_b3_400','backend/evaluate/unified_validation/b3_context_overload'):
        paths.update(p for p in (ROOT/folder).glob('*') if p.is_file())
    paths.update(p for p in (ROOT/'backend/evaluate/unified_validation').rglob('*')
                 if p.is_file() and p.name!='acceptance.json' and p.suffix in ('.json','.jsonl','.csv'))
    paths.update(ROOT/r['path'] for r in historical)
    legacy=json.loads((Path(__file__).parent/'registry/legacy_runners.json').read_text())
    for row in legacy:
        if file_hash(ROOT/row['path'])!=row['sha256']:raise ValueError('Pinned legacy dependency changed')
        paths.add(ROOT/row['path'])
    values={p.relative_to(ROOT).as_posix():file_hash(p) for p in sorted(paths)}
    write_json(Path(__file__).parent/'registry/frozen_assets.json',{'root':'repository','files':values})
    return values


def verify_assets():
    path=Path(__file__).parent/'registry/frozen_assets.json'
    if not path.exists():raise ValueError('Frozen external asset manifest missing')
    manifest=json.loads(path.read_text())
    for relative,expected in manifest['files'].items():
        path=(ROOT/relative).resolve()
        if not path.is_relative_to(ROOT) or file_hash(path)!=expected:
            raise ValueError('Frozen external asset changed: '+relative)
    return len(manifest['files'])


def finalize():
    from .__main__ import freeze
    freeze(True)
    acceptance=ROOT/'backend/evaluate/unified_validation/acceptance.json'
    evidence=json.loads(acceptance.read_text())
    if evidence.get('passed') is not True or not all(evidence['gates'].values()):
        raise ValueError('Acceptance has not passed')
    package=Path(__file__).parent
    for relative,expected in evidence['evidence']['evaluation_sources'].items():
        if file_hash(package/relative)!=expected:raise ValueError('Source changed after acceptance')
    path=package/'freeze.json';manifest=json.loads(path.read_text())
    if manifest.get('status')=='authoritative':return manifest
    archive=ROOT/'backend/evaluate/unified_releases'/f'{manifest["version"]}-verified-candidate.json'
    if archive.exists():raise ValueError('Candidate archive already exists')
    archive.parent.mkdir(parents=True,exist_ok=True);archive.write_bytes(path.read_bytes())
    manifest.update(status='authoritative',acceptance_sha256=file_hash(acceptance),
                    validated_candidate_sha256=file_hash(archive),
                    scope='Frozen evaluation engine; no independent holdout runtime evaluation or architectural optimization')
    write_json(path,manifest)
    return manifest


if __name__=='__main__':
    finalize()
    print('Authoritative evaluation version frozen')
