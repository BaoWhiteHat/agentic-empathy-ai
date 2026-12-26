"""Import compatible archived responses, retaining source protocol and missing telemetry."""
from pathlib import Path
from . import VERSION
from .core import digest,file_hash,read_jsonl,runtime_input,validate_cases,write_json


def import_responses(cases,configurations,source,out,identity,input_hashes):
    validate_cases(cases)
    expected_inputs={c['case_id']:digest(runtime_input(c)) for c in cases}
    if input_hashes!=expected_inputs:
        raise ValueError('Historical input provenance must match canonical runtime inputs exactly')
    if not identity.get('original_generation_protocol') or not identity.get('generation_model'):
        raise ValueError('Original model and generation protocol are required; do not fabricate missing provenance')
    rows=read_jsonl(source);configs={c['id'] for c in configurations};seen=set()
    for row in rows:
        key=(row['case_id'],row['configuration'])
        if key in seen or key[0] not in expected_inputs or key[1] not in configs:raise ValueError('Invalid historical response keys')
        if not isinstance(row['response'],str):raise ValueError('Historical response must be text')
        seen.add(key)
    identity={**identity,'source_sha256':file_hash(source),'historical_import':True,
              'comparison_scope':'Original generation settings; rescoring does not establish matched Luna generation'}
    signature=digest([cases,configurations,identity,VERSION])
    out=Path(out)
    if (out/'manifest.json').exists():raise ValueError('Import destination must be new')
    manifest={'version':VERSION,'signature':signature,'identity':identity,'split':'development',
              'expected':len(cases)*len(configurations),'case_ids':[c['case_id'] for c in cases],
              'case_hashes':{c['case_id']:digest(c) for c in cases},'input_hashes':expected_inputs,
              'configurations':configurations}
    write_json(out/'manifest.json',manifest)
    for row in rows:
        trace=row.get('trace') or {'historical_trace_unavailable':True}
        saved={**row,'signature':signature,'response_hash':digest(row['response']),'trace':trace,
               'trace_hash':digest(trace),'status':'ok','usage':row.get('usage'),
               'telemetry_missing':not bool(row.get('usage'))}
        write_json(out/'responses'/f'{digest([row["case_id"],row["configuration"],signature])}.json',saved)
    return manifest
