"""Resume the 150-case cloud B2 development run in a new directory."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import run_v3_memory_controls_b2_additional150 as run

ORIGINAL = run.OUT_DIR
DEST = run.RESULTS / 'cloud_v3_b2_additional150_resume_20261215'


def main():
    old = json.loads((ORIGINAL / 'run_manifest.json').read_text(encoding='utf8'))
    source = ORIGINAL / 'case_results.jsonl'
    prior = run.read_jsonl(source)
    assert len(prior) == len({r['case_id'] for r in prior}) == 135
    assert old['generation_model'] == run.GENERATOR
    assert old['ranker_and_rewriter_model'] == old['quality_judge_model'] == run.RANKER
    assert old['embedding_model'] == run.EMBEDDER and old['methods'] == run.METHODS
    assert old['protocol_sha256'] == run.sha256(run.PROTOCOL_PATH)
    assert old['prompt_hashes'] == {
        'generation': hashlib.sha256(run.controls.SYSTEM_PROMPT.encode()).hexdigest(),
        'query_reformulation': hashlib.sha256(run.REWRITE_PROMPT.encode()).hexdigest(),
        'quality_judge': hashlib.sha256(run.JUDGE_PROMPT.encode()).hexdigest(),
    }
    DEST.mkdir(parents=True, exist_ok=True)
    checkpoint = DEST / 'case_results.jsonl'
    provenance = {
        'source_checkpoint': str(source.relative_to(run.ROOT)),
        'source_checkpoint_sha256': run.sha256(source),
        'source_manifest_sha256': run.sha256(ORIGINAL / 'run_manifest.json'),
        'source_runner_sha256': run.sha256(Path(run.__file__)),
        'reused_complete_cases': len(prior),
        'note': 'Only complete, matched rows reused. Failed attempts remain in the original directory.',
    }
    if not checkpoint.exists():
        shutil.copyfile(source, checkpoint)
    (DEST / 'resume_provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf8')
    run.OUT_DIR = DEST
    run.CASES_PATH = checkpoint
    run.ERRORS_PATH = DEST / 'errors.jsonl'
    run.MANIFEST_PATH = DEST / 'run_manifest.json'
    run.SUMMARY_PATH = DEST / 'analysis.json'
    run.main()


if __name__ == '__main__':
    main()
