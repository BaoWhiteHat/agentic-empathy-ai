"""Conservative metadata inventory. Protected directories are hashed, not decoded."""
import csv
import re
from collections import defaultdict
from pathlib import Path
from .core import file_hash, write_json

ROOT=Path(__file__).resolve().parents[3]
RESULTS=ROOT/'backend/evaluate/benchmark/results'
PROTECTED=('independent','holdout','sealed','final')


def build():
    from .release import assert_editable
    assert_editable()
    files=[]
    cases=defaultdict(list)
    for path in sorted(RESULTS.rglob('*')):
        if not path.is_file() or path.suffix.lower() not in ('.json','.jsonl','.csv','.sha256','.md'):
            continue
        relative=path.relative_to(ROOT).as_posix()
        protected=any(part in relative.lower() for part in PROTECTED)
        files.append({'path':relative,'sha256':file_hash(path),'bytes':path.stat().st_size,
                      'access':'hash_only' if protected else 'development_metadata',
                      'independence':'unverified'})
        if protected:
            if path.suffix.lower() in ('.json','.jsonl') and any(s in path.name.lower() for s in ('manifest','split','generation','prediction','score','cases')):
                # Metadata extraction only. Do not deserialize independent case/reference objects.
                import json
                for field,encoded in re.findall(r'"(question_id|sp_id|case_id)"\s*:\s*("(?:[^"\\]|\\.)*")',path.read_text(encoding='utf-8-sig')):
                    cases[(field,json.loads(encoded))].append(relative)
            continue
        if path.suffix.lower()=='.csv':
            with path.open(encoding='utf-8-sig',newline='') as stream:
                reader=csv.DictReader(stream)
                columns=set(reader.fieldnames or ())
                field=next((k for k in ('question_id','sp_id','case_id') if k in columns),None)
                if field:
                    for row in reader:
                        if row.get(field): cases[(field,row[field])].append(relative)
        elif path.suffix.lower() in ('.json','.jsonl'):
            # Extract identifier scalars only, without decoding reference payloads.
            import json
            for field,encoded in re.findall(r'"(question_id|sp_id|case_id)"\s*:\s*("(?:[^"\\]|\\.)*")',path.read_text(encoding='utf-8-sig')):
                cases[(field,json.loads(encoded))].append(relative)
    write_json(Path(__file__).parent/'registry'/'historical_artifacts.json',files)
    write_json(Path(__file__).parent/'registry'/'case_exposure.json',[
        {'id_namespace':kind,'case_id':key,'uses':sorted({
            'prior_independent_validation_or_reserved_metadata' if any(s in p.lower() for s in PROTECTED) else
            'evaluator_calibration' if 'calibrat' in p else
            'development_or_tuning' if any(s in p for s in ('phase5','development','luna_runtime','router_v2')) else
            'historical_experiment' for p in paths}),
         'independence':'not_certified','artifacts':sorted(set(paths))}
        for (kind,key),paths in sorted(cases.items())])
    write_json(Path(__file__).parent/'registry'/'dataset_sources.json',[
        {'path':p.relative_to(ROOT).as_posix(),'sha256':file_hash(p),'bytes':p.stat().st_size,
         'access':'hash_only','revision':'see benchmark-specific protocol; hash is authoritative local identity'}
        for p in sorted((ROOT/'backend/data').rglob('*')) if p.is_file() and p.suffix in ('.json','.csv','.jsonl')])


if __name__=='__main__': build()
