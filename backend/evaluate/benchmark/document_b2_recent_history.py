"""Build supplementary handoff from measured local artifacts; no API calls."""
import json
from pathlib import Path
import pandas as pd
from run_benchmark_b2_recent_history import OUT, OLD, LABEL

def markdown(frame):
    def cell(v): return str(v).replace('|','/').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(map(cell,frame.columns))+' |','| '+' | '.join(['---']*len(frame.columns))+' |']+['| '+' | '.join(map(cell,row))+' |' for row in frame.itertuples(index=False,name=None)])

def main():
    d=pd.read_csv(OUT/'scored_answers.csv',dtype={'question_id':str},keep_default_na=False)
    sm=pd.read_csv(OUT/'smoke/scored_answers.csv')
    s=pd.read_csv(OUT/'summary_by_configuration.csv').iloc[0]
    combined=pd.read_csv(OUT/'combined_seven_configurations.csv')
    order=['Baseline','RAG',LABEL,'RAG+Memory','RAG+BM25 History Retrieval','Agentic','Full pipeline']
    combined=combined.set_index('config').loc[order].reset_index()
    combined['accuracy']=combined.accuracy.map(lambda v:f'{v:.3f}')
    for c in ['wilson_95_low','wilson_95_high']: combined[c]=combined[c].map(lambda v:f'{v:.4f}')
    paired=pd.read_csv(OUT/'paired_comparisons.csv')
    evidence=pd.read_csv(OUT/'evidence_retrieval_comparison.csv')
    qt=pd.read_csv(OUT/'question_type_results.csv')
    metrics=pd.read_csv(OUT/'token_latency_cost_summary.csv')
    cost=d.estimated_api_cost_usd.sum(); smokecost=sm.estimated_api_cost_usd.sum()
    text=f'''# Phase 2D — Supplementary Recent History Baseline

This supplementary analysis was motivated after Phase 2B by distinguishing recent conversation access from the implemented relevance selection mechanism. The same frozen 200 LongMemEval-S cases were evaluated under exactly one new condition: RAG+Recent History. No six-condition results or original statistical tests were changed.

## Results

Recent History scored {int(s.correct)}/200, lexical accuracy {s.accuracy:.3f}, with 95% Wilson CI [{s.wilson_95_low:.4f}, {s.wilson_95_high:.4f}]. All seven conditions are shown below. RAG+BM25 History Retrieval is the unchanged Phase 2B configuration previously named Simple History Retrieval.

{markdown(combined)}

## Methods and compatibility

The dataset is the pinned LongMemEval-S cleaned release at revision 98d7416c24c778c2fee6e6f3006e7a073259d48f, SHA-256 d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442. The recovered seed-42 sample exactly matches the frozen 200 IDs, questions, and gold answers. ID reads explicitly preserve leading zeros. Sessions later than question_date are excluded and eligible sessions sorted chronologically using the Phase 2B history preparation code. Within-session roles, session dates and unmatched turns use the same record representation.

Selection takes the last at most ten eligible turn records, in chronological order, without looking at question text, emotion, gold answers, evidence annotations or similarity. The Phase 2B dated-history formatter is reused verbatim, including its 'Relevant history' heading. No exact token cap is imposed; ten records is a nominal maximum. Evidence annotations are intersected with selected session IDs only after selection for diagnostic scoring.

The new runner reuses the existing fixed RAG+Memory pipeline through an internal execution alias and overrides only its process-local memory context function. The saved public condition is RAG+Recent History. Neo4j history initialization remains present with isolated benchmark namespaces. Production GraphMemory, Dialogue, Safety, OCEAN and Router sources were not edited. The baseline makes no Router calls. The RAG corpus is the same 11,774-document Phase 1B corrected operational copy, with text-embedding-3-small and top-k 3. The same production Dialogue prompt templates and Safety handling, including the same available EmptyChair fallback, are reused. Generation requests gpt-4o-mini at temperature zero. Actual returned IDs: {', '.join(sorted(set(d.actual_model_ids)))}.

The existing engine.py diff introduces an optional knowledge_db_path constructor argument; its default remains ./chroma_db. This selects the isolated corpus without changing prompt or memory behavior. Its Phase 2B manifest hash differs from the current file only by the trailing newline. All other recorded production/prompt hashes and existing result hashes were checked exactly before paid calls. Offline checks also verified all six prior configurations have 200 unique rows, the same ID set, date cutoff, absence of evaluation annotation fields from turn records, and corpus fingerprints. The five-case smoke preceded the full run and checked one generation per case, zero Router calls, at most ten retrieved records, and nonempty answers; scores were not used to tune the experiment.

## Scoring and paired comparisons

The exact Phase 2B scorer is reused: Unicode NFKC, casefold, punctuation-to-space and whitespace normalization, then exact normalized match or full gold phrase containment at token boundaries. Empty values are incorrect. No paid judge or special abstention scoring is added. This is lexical answer accuracy, not official LongMemEval semantic accuracy.

The following three contrasts form a separate supplementary family. They use paired question outcomes, 10,000 percentile bootstrap resamples with RNG seed 42, exact two-sided McNemar tests, and Holm correction across these three tests. Differences are A minus B in accuracy units; 0.01 equals one percentage point. Nonsignificance is not equivalence.

Recent History exceeded RAG by 7.0 percentage points (95% paired bootstrap CI 3.5 to 11.0; Holm-adjusted p=0.001038). GraphMemory exceeded Recent History by 4.0 points, but the interval included zero (−1.0 to 9.0; adjusted p=0.1686), so these data do not establish an advantage beyond recent-history access or equivalence between the methods. BM25 exceeded Recent History by 25.0 points (18.5 to 32.0; adjusted p=3.115×10⁻¹¹).

{markdown(paired)}

## Evidence retrieval and context

{markdown(evidence)}

Recent History retrieves evidence in {int((d.retrieved_answer_evidence_count>0).sum())}/200 questions; among the 195 cases with evidence eligible by date, this proportion is {int((d.retrieved_answer_evidence_count>0).sum())}/195. Evidence-session recall counts session-level coverage rather than whether the specific answer-bearing utterance was retrieved. This limits its interpretation.

Recent History uses a mean {d.retrieved_history_record_count.mean():.2f} records, {d.retrieved_history_context_tokens.mean():.2f} history tokens, and {d.context_token_estimate.mean():.2f} combined history-plus-RAG tokens. Phase 2B GraphMemory used 9.02 records and 4,190.95 history tokens; BM25 used 9.96 records and 4,766.75 history tokens. These are measured contexts with the same nominal ten-record budget, not exact token matching.

## Confirmed GraphMemory implementation findings

The production get_context relevance query searches keyword substrings in t.user_input only, not t.ai_response. The separate get_conflict_history method does search both fields, but is not the Benchmark 2 selection path. Replay initializes historical emotions to neutral. The selection always includes three latest records; older records qualify through matching emotion OR keyword in the user input and are ordered newest first before the seven-record limit. Formatting then deduplicates repeated user inputs without backfilling, so fewer than ten records may be supplied.

Consequently, a current neutral emotion allows older neutral replay records regardless of question relevance. Even for other emotions, three latest records are always selected and keyword matching can accept broad or incidental user substrings while ignoring assistant-only evidence. These are confirmed code properties. Whether any individual failure is caused by emotion, incidental keywords, assistant-only evidence, or generation reasoning is a hypothesis requiring case-specific annotation; this study does not establish that attribution or modify GraphMemory.

## Question types

{markdown(qt)}

## Usage, latency and cost

{markdown(metrics.round(6))}

Full-run reported API input tokens: {int(d.total_api_input_tokens.sum()):,}; output tokens: {int(d.total_api_output_tokens.sum()):,}. Mean retrieval latency: {d.retrieval_latency_seconds.mean():.4f} seconds; mean generation latency: {d.generation_latency_seconds.mean():.4f} seconds. Measured response times exclude history replay and shared pre-case perception. The tokenizer and callback measurement semantics are unchanged from Phase 2B; combined context tokens count retrieved text, while API tokens count actual billed request payloads, including RAG embedding input.

Estimated full-run cost is USD {cost:.8f}, smoke USD {smokecost:.8f}, total USD {cost+smokecost:.8f}. Rates reuse the Phase 2B manifest assumptions: GPT-4o-mini input $0.15/M, cached input $0.075/M, output $0.60/M; embedding input $0.02/M. These are usage estimates, not an invoice; no new price comparison is intended. Prompt caching and timing/order differ between separate runs and limit causal cost or latency comparisons.

## Interpretation and manuscript recommendations

RAG versus Recent History measures the effect of providing recent conversational context under the shared production path. Recent History versus GraphMemory assesses the implemented relevance policy beyond chronological access. GraphMemory versus BM25 remains the original comparison with lexical retrieval; it is not a comparison of graph databases in general. Agentic previously selected RAG+Memory for all 200 cases, so those data describe routing behavior without diverse route choices. Assess direction and uncertainty from the paired table above; preserve every condition regardless of which method leads.

Suggested Section 4.4 addition: “As a supplementary analysis after the initial six-condition experiment, we added a deterministic Recent History baseline that selected up to ten latest date-eligible turn records and presented them chronologically. It reused the same frozen sample, production dialogue and safety handling, RAG corpus and generation settings. We compared it with RAG, Neo4j memory selection and BM25 using paired bootstrap intervals and a separate three-comparison Holm family.”

Suggested Section 5.2 addition: “Recent History achieved {s.accuracy*100:.1f}% ({int(s.correct)}/200; Wilson 95% CI {s.wilson_95_low*100:.1f}%–{s.wilson_95_high*100:.1f}%). The supplementary paired contrasts distinguish chronological context access from the tested relevance policies. Differences concern these implemented retrieval rules and resulting contexts; they do not establish the general superiority of a database architecture.” Include the exact differences and adjusted p-values from the table above.

## Limitations and integrity

Five original labels have no supporting evidence session eligible by question date and remain in the denominator. Lexical scoring can miss paraphrases and appropriate abstentions; fifteen abstention IDs are retained. The historical source revision cannot be proven beyond recovering all original questions/golds/IDs from the pinned release. Context budgets are matched by maximum records, not tokens. A supplementary run is not a prespecified original Phase 2B comparison; temporal API variation, prompt caching and local runtime conditions affect comparisons. No additional semantic judge or manual causal error annotation was performed.

The final matrix has 200 unique string IDs with no missing pairs. Old result hashes are unchanged, and production sources were preserved. Credentials and raw replayed histories were not printed or committed. There was no commit, push or manuscript edit. The fixed baseline has zero Router calls; namespaces are cleaned after execution. Machine-readable integrity results are in integrity_checks.json.

## Artifacts and reproduction

All supplemental artifacts are in backend/evaluate/benchmark/results/b2_200_recent_history/: generated_answers.csv, scored_answers.csv, experiment_manifest.json, offline_recent_selection.csv, summary_by_configuration.csv, combined_seven_configurations.csv, paired_comparisons.csv, question_type_results.csv, evidence_retrieval_comparison.csv, token_latency_cost_summary.csv, integrity_checks.json, api_usage_log.jsonl, retrieval_log.jsonl, and smoke/. Original Phase 2B remains under b2_200_revised/. See [04_recent_history_runbook.md](04_recent_history_runbook.md).
'''
    docs=Path(__file__).resolve().parents[3]/'docs/revision/phase_2'
    docs.mkdir(parents=True,exist_ok=True)
    (docs/'03_recent_history_baseline_report.md').write_text(text,encoding='utf-8')
    (docs/'04_recent_history_runbook.md').write_text('''# Phase 2D Recent History Runbook

Run from the repository root in Windows PowerShell using the existing virtual environment and configured backend/.env. Do not print credentials.

Offline validation only (no paid calls):

```powershell
.venv\\Scripts\\python.exe backend/evaluate/benchmark/run_benchmark_b2_recent_history.py --prepare
```

Five smoke generations followed automatically by the full 200-case fixed baseline (paid generation and necessary RAG embedding calls; no Router):

```powershell
.venv\\Scripts\\python.exe backend/evaluate/benchmark/run_benchmark_b2_recent_history.py --all
```

The same command resumes missing string-ID/configuration pairs and skips completed rows. Keep smoke and main checkpoints. It never reruns the six existing configurations. Full history is initialized in isolated Neo4j namespaces; retrieval selects the last ten eligible turn records and uses the Phase 2B formatter and fixed RAG+Memory pipeline. The latter is an internal execution alias only; saved condition labels identify Recent History.

Offline supplementary analysis and report generation:

```powershell
.venv\\Scripts\\python.exe backend/evaluate/benchmark/run_benchmark_b2_recent_history.py --analyze
.venv\\Scripts\\python.exe backend/evaluate/benchmark/document_b2_recent_history.py
```

Results are under backend/evaluate/benchmark/results/b2_200_recent_history/. These local outputs are excluded from Git. The frozen data and Phase 2B outputs must remain present and unchanged. Preflight verifies their hashes and current production prompt sources; a semantic incompatibility stops before paid calls. Existing engine.py differs from its recorded hash only in a trailing newline, which preflight explicitly tolerates.

Scoring uses the unchanged Phase 2B lexical rule. Paired bootstrap (10,000, seed 42), exact McNemar and Holm adjustment are calculated for three supplementary contrasts independently of the original five tests. Do not delete prior artifacts, tune recent-record count, or modify original statistical files.
''',encoding='utf-8')
    print('Report and runbook written.')

if __name__=='__main__': main()
