"""Release acceptance against actual artifacts, not the existence of a candidate freeze."""
import io
import json
from pathlib import Path
import unittest
from . import VERSION
from .core import write_json,file_hash,digest


def main():
    root=Path(__file__).resolve().parents[3];validation=root/'backend/evaluate/unified_validation'
    frozen=json.loads(Path(__file__).with_name('freeze.json').read_text())
    if frozen.get('status')=='authoritative':
        from .__main__ import freeze
        freeze(True)
        print('Authoritative release and acceptance evidence verified; no reference artifacts overwritten')
        return
    stream=io.StringIO()
    suite=unittest.defaultTestLoader.discover(str(Path(__file__).parent/'tests'))
    tests=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    gates={'unit_and_regression_tests':tests.wasSuccessful() and tests.testsRun>=24 and not tests.skipped}
    evidence={'unit_tests':{'run':tests.testsRun,'failures':len(tests.failures),'errors':len(tests.errors),
                            'skipped':len(tests.skipped),'output':stream.getvalue()}}
    dataset=json.loads((validation/'dataset_audit.json').read_text())
    gates['development_cohorts']=all(dataset[k]['count']==n and dataset[k]['unique_ids']==n for k,n in
                                  (('B1',500),('B2',200),('B3',240),('safety',240)))
    holdout=root/'backend/evaluate/sealed_b3_400'
    public=json.loads((holdout/'registry_public.json').read_text());quality=json.loads((holdout/'quality_public.json').read_text())
    gates['balanced_b3_400']=public['validated'] and public['count']==160 and public['total']==400 and all(n==40 for n in public['holdout_categories'].values())
    gates['holdout_annotation_and_overlap']=quality['passed'] and quality['selected_holdout_count']==160
    gates['holdout_schema']=json.loads((holdout/'schema_public.json').read_text())['passed']
    privacy=json.loads((validation/'privacy/verification.json').read_text())
    gates['privacy_auth_consent']=privacy['passed'] and privacy['logging_tests']>=14 and all(privacy['graph_checks'][0]['checks'].values())
    gates['scorer_real_fixtures']=json.loads((validation/'scoring_verification.json').read_text())['passed']
    gates['offline_classifier']=json.loads((validation/'epitome_offline_verification.json').read_text())['passed']
    gates['offline_rescoring']=json.loads((validation/'offline_rescoring_verification.json').read_text())['passed']
    gates['live_resume_without_generation']=json.loads((validation/'live_resume_verification.json').read_text())['passed']
    gates['cradle_development_loader']=json.loads((validation/'cradle_loader_verification.json').read_text())['passed']
    from .judging import RUBRIC
    calibration=validation/f'judge_calibration_{digest(RUBRIC)[:12]}.json'
    gates['judge_calibration']=json.loads(calibration.read_text())['passed']
    context=json.loads((validation/'b3_context_overload/protocol.json').read_text())
    gates['b3_controlled_context']=context['conditions']==16 and context['candidate_runtime_calls']==0
    gates['corpus_no_overlap']=json.loads((validation/'corpus_verification.json').read_text())['selected_seeker_overlap']==0
    synthetic=json.loads((validation/'runtime_smoke_v3/verification.json').read_text())
    gates['all_runtime_configurations']=synthetic['passed'] and synthetic['pairs']==14
    for benchmark in ('B1','B2','B3','safety','overload'):
        folder=validation/'release_2_0_0'/benchmark
        manifest=json.loads((folder/'manifest.json').read_text())
        responses=list((folder/'responses').glob('*.json'));scores=list((folder/'scores').glob('*.json'));reports=list((folder/'reports').glob('*.json'))
        gates['unified_cli_'+benchmark]=manifest['version']==VERSION and manifest['split']=='development' and len(responses)==manifest['expected'] and bool(scores) and bool(reports)
        evidence[benchmark]={'manifest_sha256':file_hash(folder/'manifest.json'),'pairs':len(responses),
                             'scope':'lightweight development smoke; not a complete benchmark evaluation'}
    cradle=validation/'release_2_0_0/cradle'
    cradle_manifest=json.loads((cradle/'manifest.json').read_text())
    gates['unified_cradle_runtime_and_scoring']=(cradle_manifest['identity']['dataset']=='cradle_dev' and
        len(list((cradle/'responses').glob('*.json')))==cradle_manifest['expected'] and bool(list((cradle/'scores').glob('*.json'))))
    from .release import verify_assets
    evidence['frozen_asset_count']=verify_assets()
    gates['frozen_assets_unchanged']=True
    index=root/'backend/evaluate/unified_experiments'
    gates['holdout_not_runtime_evaluated']=not any(set(json.loads(p.read_text())['case_ids'])&set(public['case_ids']) for p in index.glob('*.json'))
    evidence['holdout_public_sha256']=file_hash(holdout/'registry_public.json')
    evidence['quality_public_sha256']=file_hash(holdout/'quality_public.json')
    evidence['evaluation_sources']={p.relative_to(Path(__file__).parent).as_posix():file_hash(p)
        for p in Path(__file__).parent.rglob('*.py') if '__pycache__' not in p.parts}
    record={'version':VERSION,'passed':all(gates.values()),'gates':gates,'evidence':evidence,
            'architectural_research_started':False,'independent_runtime_evaluation_executed':False}
    write_json(validation/'acceptance.json',record)
    print(json.dumps({'passed':record['passed'],'gates':gates},indent=2))
    if not record['passed']:raise AssertionError('Release acceptance did not pass')


if __name__=='__main__':main()
