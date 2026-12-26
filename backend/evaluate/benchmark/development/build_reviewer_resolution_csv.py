"""Join verbatim reviewer requests to the working response draft and evidence."""
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
P5 = ROOT/'backend/evaluate/benchmark/results/phase5_refinement'
DOCS = ROOT/'docs/revision/phase_5'
EVIDENCE = {
    'R1.1': ['docs/revision/phase_5/architecture_improvement/03_development_validation.md'],
    'R1.2': ['docs/revision/phase_3/07_router_root_cause_and_architecture_improvement.md', 'backend/evaluate/benchmark/development/b3_v3_matched_protocol.md'],
    'R1.3': ['docs/revision/phase_5/architecture_improvement/01_benchmark_failure_root_causes.md'],
    'R1.4': ['docs/revision/phase_4/01_safety_guardrail_evaluation_report.md', 'backend/evaluate/benchmark/development/safety_external_human_validation_106_analysis_note.md', 'backend/evaluate/benchmark/development/safety_cradle_temporal_analysis_note.md'],
    'R1.5': ['docs/revision/phase_5/architecture_improvement/02_architectural_breakthrough_and_implementation.md'],
    'R1.6': ['docs/revision/phase_5/benchmark_1_current_architecture_protocol.md', 'docs/revision/phase_5/reproducibility_runbook.md'],
    'R2.1': ['backend/evaluate/benchmark/development/context_overload_v3_protocol.md', 'docs/revision/phase_5/architecture_improvement/03_development_validation.md'],
    'R2.2': ['docs/revision/phase_5/architecture_improvement/02_architectural_breakthrough_and_implementation.md'],
    'R2.3': ['backend/agent/context_v3.py', 'backend/agent/knowledge.py', 'backend/agent/fixed_full_context_router_v3.py'],
    'R2.4': ['backend/evaluate/benchmark/results/b1_500_research_v3/score_reconciliation_audit.json', 'docs/revision/phase_5/architecture_improvement/03_development_validation.md'],
    'R2.5': ['backend/evaluate/benchmark/development/b1_v3_analysis.py'],
    'R2.6': ['backend/evaluate/benchmark/development/memory_original_controls_comparison_note.md'],
    'R2.7': ['backend/evaluate/benchmark/development/b3_v3_matched_protocol.md', 'docs/revision/phase_3/07_router_root_cause_and_architecture_improvement.md'],
    'R2.8': ['backend/evaluate/benchmark/development/privacy_runtime_hardening_20261215.md', 'docs/revision/phase_4/01_safety_guardrail_evaluation_report.md'],
    'R2.presentation': ['docs/revision/reference_inputs/reviewer_comments_original.txt'],
}


def main():
    with (P5/'reviewer_comments_verbatim.csv').open(encoding='utf-8-sig', newline='') as f:
        requests = list(csv.DictReader(f))
    replies, reviewer = {}, None
    for line in (DOCS/'response_to_reviewers_draft.md').read_text(encoding='utf-8').splitlines():
        if line.startswith('## Reviewer '):
            reviewer = line.split()[-1]
        match = re.match(r'^\*\*(\d+)\. (.*?)\*\* (.+)$', line)
        if match and reviewer:
            replies[f'R{reviewer}.{match[1]}'] = match[3]
        elif line.startswith('**Presentation.**'):
            replies['R2.presentation'] = line.removeprefix('**Presentation.** ')
    if set(replies) != {r['comment_id'] for r in requests} or set(EVIDENCE) != set(replies):
        raise RuntimeError('Reviewer IDs do not match')
    for paths in EVIDENCE.values():
        for path in paths:
            if not (ROOT/path).exists():
                raise FileNotFoundError(path)
    out = DOCS/'reviewer_resolution_matrix.csv'
    with out.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['comment_id', 'exact_request', 'proposed_response', 'evidence_paths', 'status'])
        writer.writeheader()
        for row in requests:
            key = row['comment_id']
            writer.writerow({**row, 'proposed_response': replies[key], 'evidence_paths': '; '.join(EVIDENCE[key]),
                             'status': 'draft; manuscript location and final validation pending'})
    print(f'Wrote {len(requests)} reviewer rows to {out}')


if __name__ == '__main__':
    main()
