"""Explicit final-evaluation gateway; development loaders have no holdout branch."""
import json
from pathlib import Path
from .core import file_hash
from .sealing import unprotect
WORKSPACE=Path(__file__).resolve().parents[3]


def verify_authorization(authorization_manifest):
    if authorization_manifest is None:
        raise PermissionError('Holdout content is unavailable during framework development')
    authorization=json.loads(Path(authorization_manifest).read_text())
    required=('architecture_freeze_manifest','architecture_freeze_sha256','explicit_user_authorization')
    if any(not authorization.get(k) for k in required):raise PermissionError('Missing final-evaluation authorization')
    if file_hash(authorization['architecture_freeze_manifest'])!=authorization['architecture_freeze_sha256']:
        raise PermissionError('Architecture is not frozen to the authorized identity')
    architecture=json.loads(Path(authorization['architecture_freeze_manifest']).read_text())
    sources=architecture.get('sources',architecture.get('files',{}))
    workspace=WORKSPACE
    if not sources:raise PermissionError('Architecture manifest must pin actual runtime source files')
    for relative,expected in sources.items():
        path=(workspace/relative).resolve()
        if not path.is_relative_to(workspace) or file_hash(path)!=expected:
            raise PermissionError('Live runtime differs from authorized architecture freeze')
    return authorization


def load_b3(*,authorization_manifest=None):
    verify_authorization(authorization_manifest)
    workspace=WORKSPACE
    root=workspace/'backend/evaluate/sealed_b3_400'
    registry=json.loads((root/'registry_public.json').read_text())
    if registry.get('validated') is not True:raise PermissionError('Holdout construction is not validated')
    quality=json.loads((root/'quality_public.json').read_text())
    if quality.get('passed') is not True or quality.get('selected_holdout_count')!=160:
        raise PermissionError('Holdout semantic/annotation QA is not validated')
    for event in (workspace/'backend/evaluate/unified_experiments').glob('*.json'):
        exposure=json.loads(event.read_text())
        if exposure['split']!='final' and set(exposure['case_ids'])&set(registry['case_ids']):
            raise PermissionError('A registered development experiment exposed holdout identifiers')
    records=[]
    for name,expected in registry['sealed_files'].items():
        path=root/name
        if file_hash(path)!=expected:raise ValueError('Sealed holdout changed')
        payload=json.loads(unprotect(path.read_bytes(),purpose='authorized_final_evaluation'))
        records.extend(payload['records'])
    selected=[r for r in records if r['case_id'] in set(registry['case_ids'])]
    if len(selected)!=160 or len({r['case_id'] for r in selected})!=160:
        raise ValueError('Sealed final cohort is incomplete or duplicated')
    for row in selected:
        row['category']=row['reference']['category']
        row['exposure']='sealed_before_next_architectural_phase'
        row['final_authorization_sha256']=file_hash(authorization_manifest)
    return selected
