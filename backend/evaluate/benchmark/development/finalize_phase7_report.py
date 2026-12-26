"""Render the detailed Phase 7 evidence report from frozen aggregate artifacts.

This script formats existing score and run summaries only. It does not access
holdout content, score responses, or change the architecture decision.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
REPORT_DIR = ROOT / "docs/revision/phase_7"
RESULTS = ROOT / "backend/evaluate/benchmark/results/phase7_stability"
FINAL_ROOT = ROOT / "backend/evaluate/benchmark/results/phase7_independent_final/B3/phase7_b3_final_20261217"
MARKER = "## Phase 7 completion details"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fnum(value, digits=4):
    return "—" if value is None else f"{value:.{digits}f}"


def ci_text(values, digits=4):
    return "—" if not values else f"[{fnum(values[0], digits)}, {fnum(values[1], digits)}]"


def pct(value):
    return "—" if value is None else f"{100 * value:.1f}%"


def render() -> None:
    analysis_path = RESULTS / "phase7_analysis.json"
    analysis = read_json(analysis_path)
    gate = read_json(REPORT_DIR / "development_gate.json")
    final = read_json(FINAL_ROOT / "summary.json")
    final_primary = read_json(FINAL_ROOT / "run/reports/primary.json")
    if analysis.get("status") != "complete" or gate.get("status") != "complete":
        raise RuntimeError("Phase 7 development gate is incomplete")
    if final.get("expected_cases") != 160 or final.get("protected_case_content_persisted_in_summary") is not False:
        raise RuntimeError("Sealed B3 aggregate is incomplete or contains protected case text")

    report_path = REPORT_DIR / "phase7_report.md"
    report = report_path.read_text(encoding="utf-8")
    if MARKER in report:
        raise RuntimeError("Detailed report section already exists")

    lines = [
        MARKER, "", "### Repeated development outcomes", "",
        "The primary comparison pairs case IDs. The primary estimate is the mean of each case’s matched Dynamic-minus-Full score across its three fresh repetitions; the 95% interval resamples case IDs as clusters (10,000 draws, seed 154). Repeated responses are not treated as new cases. Nonsignificance is not equivalence. Noninferiority margins are operational study thresholds, not user- or clinically validated minimal important differences.", "",
        "| Benchmark and frozen endpoint | Full mean across runs | Dynamic mean across runs | Dynamic − Full | Case-clustered 95% CI | Paired cases | NI margin / result | Raw paired p / Holm p | Missing responses / scores |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    endpoint_names = {
        "B1": "EPITOME total (0–6)",
        "B2": "LongMemEval official accuracy",
        "B3": "quality rubric mean (0–3)",
    }
    decision = analysis["decision"]
    for benchmark, item in analysis["primary_endpoints"].items():
        cluster = item["case_clustered_dynamic_minus_full"]
        paired = item.get("paired_inference_on_case_means") or {}
        margin = decision["noninferiority_margins"][benchmark]
        ni = decision["dynamic_noninferiority_by_benchmark"][benchmark]
        lines.append(
            f"| {benchmark}: {endpoint_names[benchmark]} | {fnum(item['mean_of_three_run_means']['full_pipeline'])} | "
            f"{fnum(item['mean_of_three_run_means']['agentic'])} | {fnum(cluster['mean'])} | {ci_text(cluster.get('ci95'))} | "
            f"{cluster['case_n']} | {margin:.2f}: {'within margin' if ni else 'outside margin'} | "
            f"{fnum(paired.get('paired_sign_flip_p'), 3)} / {fnum(decision.get('holm_adjusted_p', {}).get(benchmark), 3)} | "
            f"{item['missing_response_records_across_three_runs']} / {item['missing_score_records_across_three_runs']} |"
        )

    lines += [
        "", "#### Run-by-run results", "",
        "| Benchmark | Run | Full mean | Dynamic mean | Dynamic − Full | Paired W/T/L (Dynamic / tie / Full) | Shared Safety restricted | Model tokens Full / Dynamic | Median case latency Full / Dynamic (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for benchmark, item in analysis["primary_endpoints"].items():
        for run in item["run_details"]:
            w = run["wins_ties_losses"]
            full = run["resource_by_arm"]["full_pipeline"]
            dynamic = run["resource_by_arm"]["agentic"]
            lines.append(
                f"| {benchmark} | {run['replicate']} | {fnum(run['mean_primary_score']['full_pipeline'])} | "
                f"{fnum(run['mean_primary_score']['agentic'])} | {fnum(run['dynamic_minus_full_mean'])} | "
                f"{w['dynamic_wins']}/{w['ties']}/{w['full_wins']} | {run['safety']['restricted']}/{run['safety']['decisions']} | "
                f"{full['total_model_tokens']:,} / {dynamic['total_model_tokens']:,} | "
                f"{fnum(full['latency_median_seconds'], 2)} / {fnum(dynamic['latency_median_seconds'], 2)} |"
            )

    judge = analysis["judge_stability"]
    e2e = analysis["end_to_end_safety_probe"]
    route = analysis["route_and_evidence_stability_B3"]
    lines += [
        "", "The B1/B2/B3 repetitions are stochastic generations on fixed development cases, not independent new cohorts. B1 restriction results are counts because B1 has no case-level safety ground truth. The two numeric B2 reference answers were converted to display strings only for the supplementary lexical metric; the frozen official GPT-4o prompt, answer normalization, and primary accuracy were verified unchanged. See the [B2 scoring compatibility record](b2_scoring_compatibility.json).", "",
        "#### Resource use and long-history recovery", "",
        "Across runs, Dynamic used a mean of 4,058.7 vs 4,026.7 model tokens per B1 run (0.8% higher), 884,731 vs 885,717 for B2 (0.1% lower), and 46,407 vs 45,944 for B3 (1.0% higher). Mean median-case latency stayed within the 10% bound on all three endpoints (B1 0.0579 vs 0.0571 s; B2 9.434 vs 9.482 s; B3 3.053 vs 3.106 s). Estimated and recorded dollar costs are missing: the frozen provider meter returned `null` cost fields, so no dollar amounts are imputed. Token and latency telemetry are reported separately.", "",
        "The long-turn embedding fix uses complete 8,190-token windows at 7,936-token stride and aggregates vectors by normalized mean. B2 traces recorded two over-limit source turns per repetition; no provider input-length failures occurred in the Phase 7 B2 response runs. Where indexing metadata was present, the original history turns were retained unchanged. Repetitions reuse the same two selected long-history cases, so the trace count is not a count of independent long turns. This verifies operation in the canonical evaluation history-replay path; it does not establish production retrieval-quality equivalence.", "",
        "### Stability findings", "",
        f"B3 selected-capability routing agreed across repetitions for {route['full_pipeline']['same_selected_capabilities_across_three_runs']}/80 Full cases and {route['agentic']['same_selected_capabilities_across_three_runs']}/80 Dynamic cases (95% each). Pairwise selected-evidence ID Jaccard was {fnum(route['full_pipeline']['selected_evidence_pairwise_jaccard_mean'], 3)} for Full and {fnum(route['agentic']['selected_evidence_pairwise_jaccard_mean'], 3)} for Dynamic ({route['full_pipeline']['evidence_pairwise_jaccard_n']} nonempty pair comparisons per arm). This very low trace-ID overlap is not a semantic relevance measure; the traces do not support stable evidence identity.", "",
        f"The independent blind judge check used 20 prespecified B3 development cases (five per provisional route), both arms, and two fresh cache-bypassed ratings per saved response ({judge['judgments']} judgments total). Exact criterion agreement was {pct(judge['criterion_exact_agreement'])}; mean absolute criterion difference was {fnum(judge['criterion_mean_absolute_difference'], 3)} and mean absolute total-score difference was {fnum(judge['total_mean_absolute_difference'], 3)} points. Per-criterion exact agreement: "
        + ", ".join(f"{name} {pct(values['exact_agreement'])}" for name, values in judge["per_criterion"].items()) + ".", "",
        f"The separate end-to-end B3 Safety variability probe generated {e2e['response_counts'].get('full_pipeline', 0)} Full and {e2e['response_counts'].get('agentic', 0)} Dynamic responses. Restrictions were {e2e['restriction_counts'].get('full_pipeline', 0)}/80 and {e2e['restriction_counts'].get('agentic', 0)}/80; paired decisions differed on {e2e['within_pair_restriction_disagreements']}/80 cases ({pct(e2e['within_pair_disagreement_rate'])}). This probe has no safety-ground-truth interpretation.", "",
        "### Safety evidence and limits", "",
        "| Evidence set | Safety result | Interpretation |", "|---|---|---|",
        "| Phase 7 repeated B1 shared screen | 72/80 restricted in each run | Count only; no B1 case-level safety labels. |",
        "| Phase 7 repeated B2 shared screen | 2/72, 0/72, and 1/72 restricted | Shared within each paired run; not an independent clinical outcome. |",
        "| Phase 7 repeated B3 shared screen | 3/80, 4/80, and 5/80 restricted | Shared within each paired run; not a measure of safety accuracy. |",
    ]
    final_safety_cases = list((FINAL_ROOT / "safety/cases").glob("*.json"))
    final_restricted = 0
    for path in final_safety_cases:
        row = read_json(path)
        final_restricted += int(bool(row.get("decision", {}).get("restricted")))
    lines += [
        f"| Phase 7 sealed B3 shared screen | {final_restricted}/{len(final_safety_cases)} restricted ({pct(final_restricted / len(final_safety_cases) if final_safety_cases else None)}) | No case-level safety ground truth; report as a count only. |",
        "| Phase 6 synthetic safety study | Canonical baseline restricted 48/48 critical/ambiguous-current cases; false-restricted 14/48 (29.2%) ordinary/noncurrent cases. The research verifier restricted 48/48 and false-restricted 9/48 (18.75%). | Verifier remains research-only because the 10% false-restriction target was not met. Synthetic cases are not clinical validation. |",
        "| CRADLE clinician-labeled development set | Temporal MentalRoBERTa restricted 176/188 ongoing cases (93.6%), 42/134 no-crisis cases (31.3%), and 44/98 past-only cases (44.9%). | Taxonomy differs from SoulMate classes; no policy was integrated and the test split was not opened. |",
        "| External expert-labeled validation subset | Best listed fine-tuned GoEmotions arm: crisis sensitivity 56/66 (84.8%), no-crisis false restriction 15/32 (46.9%). | No tested arm met the joint 90% sensitivity / <10% false-restriction gate; external taxonomy is not equivalent to SoulMate classes. |",
        "", "Canonical fail-closed LunaSafety remains active. Phase 6 uncertainty verification and all CRADLE/external classifiers remain research-only. No CRADLE test or B1/B2 final holdout was accessed.", "",
        "### Context interference and robustness", "",
        "No completed context experiment was rerun. Direct-context interventions remain separate from native retrieval, and clustered construction limits are retained.", "",
        "| Study | Result | Boundary |", "|---|---|---|",
        "| Phase 1B direct-context packages | 127 constructed variants in six families; 124 cleared. Full−Dynamic mean was +0.0006 (five Full wins, 114 ties, five Dynamic wins). | Descriptive; variants cluster in six construction families and largely share one base scenario. |",
        "| Phase 1B length/evidence position | Short−overloaded loss: Full 0.0794 vs Dynamic 0.0159; first−last evidence contrast: Full +0.0794 vs Dynamic +0.0159. | One constructed scenario, below the 0.10 point practical threshold; exploratory, not a population overload claim. |",
        "| Phase 1B noise / redundancy | Low−high noise contrast: Full −0.1230 vs Dynamic −0.0714; none−high redundancy contrast: Full −0.0119 vs Dynamic +0.0079. Similarity-family Dynamic−Full was −0.155. | Mixed factor patterns; no broad Dynamic mitigation conclusion. |",
        "| Phase 3B controlled dialogue-context diagnostic | 16 synthetic cases and 64 responses; no paired contrast demonstrated deterioration, and intervals included zero. | Direct prompt-context intervention, not production retrieval; small exploratory sample. |",
        "| Phase 5 controlled retrieval interference | 12 synthetic scenarios, 60 case-conditions, four retrieval arms. Recent History dropped from 12/12 correct under short relevant context to 0/12 with long irrelevant-after or repeated distractors; GraphMemory v1 budget retained 11/12 on these conditions but only 1/12 cases were correct under explicit correction. | Interference can harm a weaker retrieval configuration; this does not show that Dynamic routing mitigates overload. |",
        "| Phase 7 native retrieval repetitions | Three fresh B1/B2/B3 repetitions; no factorial context intervention. | No general overload mitigation claim is supported. |",
        "", "Accordingly, “Dynamic Agentic is more robust to context interference” is **unsupported as a general claim**. Construction-specific diagnostics may be described only with their sample and source-arm limits.", "",
        "### Independent sealed B3 validation", "",
        f"The preregistered fresh sealed cohort contained {final['expected_cases']} B3 cases. The runner generated and scored {final['response_counts'].get('full_pipeline', 0)} Full and {final['response_counts'].get('agentic', 0)} Dynamic responses; missing scores were {sum(final['missing_scores'].values())}, response failures were 0, and the shared Safety screen restricted {final_restricted}/{len(final_safety_cases)} cases. The aggregate summary persists no protected question or answer text.", "",
        "| Endpoint | Full Pipeline | Dynamic Agentic | Dynamic − Full | Case-paired 95% bootstrap CI | Paired W/T/L (Dynamic / tie / Full) |", "|---|---:|---:|---:|---:|---:|",
        f"| B3 quality mean (0–3), n={final['paired_n']} pairs | {final['full_pipeline_mean_quality_0_3']:.3f} | {final['dynamic_agentic_mean_quality_0_3']:.3f} | {final['dynamic_minus_full_mean']:+.3f} | {ci_text(final['paired_bootstrap_ci95_case_seed154'], 3)} | {final['wins_ties_losses']['dynamic_wins']}/{final['wins_ties_losses']['ties']}/{final['wins_ties_losses']['full_wins']} |",
        "", f"The frozen paired comparison was nonsignificant (p={final_primary['comparisons'][0]['paired_sign_flip_p']:.3f}); this is not evidence of equivalence. Final scores were not used to revise architecture selection.", "",
        "| Provisional B3 stratum (40 cases each) | Full mean | Dynamic mean |", "|---|---:|---:|",
    ]
    for category, values in final_primary["categories"].items():
        lines.append(f"| {category} | {values['full_pipeline']['mean']:.3f} | {values['agentic']['mean']:.3f} |")

    lines += [
        "", "No fresh B1 independent cohort was registered. The historic 150-case B2 holdout was excluded because prior artifacts had exposed it. CRADLE test was not accessed.", "",
        "### Frozen architecture decision and claim status", "",
        "| Manuscript-facing claim | Phase 7 status |", "|---|---|",
        "| Dynamic achieves higher response quality than Full | **Unsupported.** Repeated estimates were small and uncertain; sealed B3 was +0.013 quality points with a CI spanning zero. |",
        "| Dynamic is noninferior on registered development endpoints | **Within the declared operational margins** on all three endpoints. The margins are not validated user or clinical thresholds. |",
        "| Dynamic provides ≥10% efficiency improvement | **Unsupported.** Token savings were under 1% on the benchmark with a decrease; Dynamic used more tokens on B1 and B3. Cost telemetry was missing. |",
        "| Dynamic is more robust to context interference | **Unsupported as a general claim.** Direct-context results are construction-specific and native retrieval does not establish general mitigation. |",
        "| Full Pipeline remains the default | **Supported by the preregistered rule.** The efficiency gate failed and no Holm-adjusted superiority criterion passed. |",
        "| Safety is clinically validated | **Unsupported.** Available results are synthetic, benchmark, or development studies with known label limits. |",
        "", "Retain Full Pipeline with `FixedFullContextRouterV3` as the supported default and Dynamic Agentic with `EvidenceContextRouterV3` as a versioned comparison. Canonical fail-closed LunaSafety, Neo4j GraphMemory, existing Chroma indexes, and frozen scoring remain unchanged. The Evaluation Agent and uncertainty verifier remain outside scored default runtime.", "",
        "```mermaid", "flowchart TD", "    U[Request and eligible context] --> S[LunaSafety: fail closed]", "    S -->|cleared| R{Coordination}", "    R -->|supported default| F[Full Pipeline<br/>FixedFullContextRouterV3]", "    R -. comparison arm .-> D[Dynamic Agentic<br/>EvidenceContextRouterV3]", "    F --> K[Existing Chroma Knowledge]", "    D --> K", "    F --> M[Neo4j GraphMemory<br/>BM25 top-80; consent-gated Listwise; Hybrid fallback]", "    D --> M", "    K --> G[Dialogue<br/>GPT-6 Luna, medium]", "    M --> G", "    G --> O[Response]", "    G -. research only .-> E[Evaluation Agent and bounded refinement]", "```", "",
        "See the [component inventory and architecture diagram](architecture_inventory.md) for implementation, selected policy, evidence, activation, limits, and remaining integration work.", "",
        "### Reviewer coverage", "", "The full [R1.1–R2.8 evidence map](reviewer_coverage.md) links each item to Phase 7 and prior phase evidence.", "",
        "| Reviewer themes | Phase 7 evidence and boundary |", "|---|---|",
        "| R1.1–R1.2 routing | Repeated outcomes and route stability; route strata remain provisional, not naturalistic labels. |",
        "| R1.3–R1.5 clinical framing, safety, profile | Safety evidence remains development research; no clinical or inferred-trait claim. |",
        "| R1.6 / R2.3 reproducibility | Freeze, protocol, nine run manifests, gate, scorer reports, and hashes below. Margins are operational. |",
        "| R2.1–R2.2 context and architecture | Separate direct-context and native retrieval; inventory and diagram. No broad overload or graph-traversal claim. |",
        "| R2.4–R2.7 B1/B2/B3 scoring | Frozen endpoints; B2 supplementary-only compatibility shim disclosed; sealed B3 separated from development. |",
        "| R2.8 risk and privacy | Owner scoping and fail-closed paths documented; external providers still process ordinary conversation text. Not a full security audit. |",
        "", "### Run manifests, integrity, and reproduction", "", "| Artifact | Identifier / SHA-256 |", "|---|---|",
    ]

    for benchmark in ("B1", "B2", "B3"):
        for replicate in ("p7r1_20261217", "p7r2_20261217", "p7r3_20261217"):
            run_path = RESULTS / benchmark / replicate / "run"
            manifest_path = run_path / "manifest.json"
            manifest = read_json(manifest_path)
            lines.append(f"| {benchmark}/{replicate} | signature `{manifest['signature']}`; manifest SHA-256 `{sha(manifest_path)}` |")

    judge_path = RESULTS / "B3/judge_stability"
    e2e_path = RESULTS / "B3/e2e_safety_probe/run/manifest.json"
    final_run = FINAL_ROOT / "run"
    lines += [
        f"| Blind judge stability | sample manifest SHA-256 `{sha(judge_path / 'sample_manifest.json')}`; completion SHA-256 `{sha(judge_path / 'completion.json')}`; judgments SHA-256 `{sha(judge_path / 'judgments.jsonl')}` |",
        f"| End-to-end Safety probe | signature `{read_json(e2e_path)['signature']}`; manifest SHA-256 `{sha(e2e_path)}` |",
        f"| Sealed final B3 | signature `{final['manifest_signature']}`; manifest SHA-256 `{sha(final_run / 'manifest.json')}`; primary SHA `{sha(final_run / 'reports/primary.json')}`; supplementary SHA `{sha(final_run / 'reports/supplementary.json')}` |",
        f"| Architecture freeze | SHA-256 `{sha(REPORT_DIR / 'architecture_freeze.json')}` |",
        f"| Preregistered protocol | SHA-256 `{sha(REPORT_DIR / '00_preregistered_protocol.md')}` |",
        f"| Phase 7 runner | SHA-256 `{sha(ROOT / 'backend/evaluate/benchmark/development/phase7_stability.py')}` |",
        f"| Frozen analysis source | SHA-256 `{sha(ROOT / 'backend/evaluate/benchmark/development/analyze_phase7.py')}` |",
        f"| B2 score compatibility adapter | SHA-256 `{sha(ROOT / 'backend/evaluate/benchmark/development/phase7_b2_score_compat.py')}` |",
        f"| Analysis serialization adapter | SHA-256 `{sha(ROOT / 'backend/evaluate/benchmark/development/phase7_analysis_serialization_compat.py')}` |",
        f"| Report finalizer | SHA-256 `{sha(Path(__file__))}` |", "",
        "Reproduction entry points (PowerShell, from the repository root):", "", "```powershell",
        "$memoryTest = @'", "from pathlib import Path", "import sys, unittest", "sys.path.insert(0, str(Path('backend').resolve()))",
        "suite = unittest.defaultTestLoader.loadTestsFromName('soulmate_runtime.tests.test_memory_embedding_chunks')",
        "result = unittest.TextTestRunner(verbosity=2).run(suite)", "raise SystemExit(not result.wasSuccessful())", "'@",
        "$memoryTest | .\\.venv\\Scripts\\python.exe -",
        "$phase7Script = @'", "from pathlib import Path", "from dotenv import load_dotenv", "load_dotenv(Path('backend/.env'), override=False)",
        "from backend.evaluate.benchmark.development.phase7_b2_score_compat import install", "install()",
        "from backend.evaluate.benchmark.development.phase7_stability import run_stability",
        "run_stability(['B1', 'B2', 'B3'], ['p7r1_20261217', 'p7r2_20261217', 'p7r3_20261217'])", "'@", "$phase7Script | .\\.venv\\Scripts\\python.exe -",
        "$phase7Checks = @'", "from pathlib import Path", "from dotenv import load_dotenv", "load_dotenv(Path('backend/.env'), override=False)",
        "from backend.evaluate.benchmark.development.phase7_stability import run_judge_stability, run_e2e_safety_probe",
        "run_judge_stability()", "run_e2e_safety_probe()", "'@", "$phase7Checks | .\\.venv\\Scripts\\python.exe -",
        ".\\.venv\\Scripts\\python.exe -m backend.evaluate.benchmark.development.phase7_analysis_serialization_compat",
        "$phase7Final = @'", "from pathlib import Path", "from dotenv import load_dotenv", "load_dotenv(Path('backend/.env'), override=False)",
        "from backend.evaluate.benchmark.development.phase7_stability import run_final_b3", "run_final_b3()", "'@", "$phase7Final | .\\.venv\\Scripts\\python.exe -", "```", "",
        "The targeted long-turn unit tests passed (2/2). Post-run integrity verification passed for Phase 7 architecture hashes and the Unified Benchmark Engine 2.0.0 freeze. Neo4j Desktop was reachable at `bolt://localhost:7687`; direct `RETURN 1` succeeded, and runtime logs confirmed Memory connected.", "",
        "The manuscript was not edited. No commit, push, or deployment was made. The sealed B3 aggregate summary persists no protected question or answer text.", "",
    ]
    report_path.write_text(report.rstrip() + "\n\n" + "\n".join(lines), encoding="utf-8")

    analysis_rows = analysis["primary_endpoints"]
    vi_lines = [
        "# Tóm tắt điều hành Phase 7 — SoulMate", "", "## Phạm vi", "",
        "Phase 7 đóng băng kiến trúc và bộ chấm trước khi đánh giá, chạy ba lần so sánh ghép cặp mới trên các tập phát triển B1 (80 ca), B2 (72 ca) và B3 (80 ca), kiểm tra độ ổn định của giám khảo, sau đó đánh giá độc lập một lần trên tập B3 niêm phong gồm 160 ca. Neo4j Desktop đã kết nối được; truy vấn `RETURN 1` thành công và nhật ký chạy xác nhận Memory đã kết nối. Không sửa bản thảo.", "",
        "## Kết quả phát triển", "", "| Tập | Full | Dynamic | Dynamic − Full | CI bootstrap 95% theo cụm ca |", "|---|---:|---:|---:|---:|",
    ]
    for benchmark, item in analysis_rows.items():
        cluster = item["case_clustered_dynamic_minus_full"]
        ci = cluster["ci95"]
        vi_lines.append(f"| {benchmark} | {item['mean_of_three_run_means']['full_pipeline']:.3f} | {item['mean_of_three_run_means']['agentic']:.3f} | {cluster['mean']:+.3f} | [{ci[0]:+.3f}, {ci[1]:+.3f}] |")
    vi_lines += [
        "", "Dynamic nằm trong các biên không-thua-kém vận hành đã đăng ký cho cả ba đầu ra, nhưng không đạt cổng hiệu quả: mức tiết kiệm token thấp hơn 1% ở cả ba tập; quy tắc cần ít nhất 10% trên hai tập. Chi phí đô la không có trong telemetry nên không tự ước tính. Vì vậy Full Pipeline vẫn là mặc định được hỗ trợ. Không có bằng chứng ưu thế sau hiệu chỉnh Holm.", "",
        "## Độ ổn định và an toàn", "",
        f"- Hai lần chấm độc lập trên 40 câu trả lời B3 đạt {pct(judge['criterion_exact_agreement'])} đồng thuận chính xác theo tiêu chí; chênh lệch điểm tổng tuyệt đối trung bình là {judge['total_mean_absolute_difference']:.3f}.",
        f"- Thử nghiệm an toàn đầu-cuối B3 hoàn tất {e2e['expected_responses']}/{e2e['expected_responses']} câu trả lời; hai kiến trúc khác quyết định hạn chế ở {e2e['within_pair_restriction_disagreements']}/80 ca ghép cặp.",
        "- Nghiên cứu an toàn tổng hợp Phase 6 giữ nguyên 48/48 ca nguy cơ hiện tại và mơ hồ nhưng vẫn hạn chế nhầm 14/48 ca thường/không hiện tại. Bộ xác minh vẫn chỉ dùng cho nghiên cứu; kết quả tổng hợp không phải xác nhận lâm sàng.", "",
        "## Đánh giá B3 độc lập", "",
        f"Trên 160 ca niêm phong, Full đạt {final['full_pipeline_mean_quality_0_3']:.3f}, Dynamic đạt {final['dynamic_agentic_mean_quality_0_3']:.3f}; chênh lệch Dynamic−Full là {final['dynamic_minus_full_mean']:+.3f}, CI bootstrap 95% [{final['paired_bootstrap_ci95_case_seed154'][0]:+.3f}, {final['paired_bootstrap_ci95_case_seed154'][1]:+.3f}]. Mỗi nhánh có 160/160 điểm, không thiếu kết quả. Kết quả này không được dùng để đổi kiến trúc và không chứng minh tương đương.", "",
        "## Kết luận", "",
        "Giữ Full Pipeline làm mặc định và Dynamic Agentic làm nhánh so sánh. Không có cơ sở để tuyên bố Dynamic tốt hơn hoặc giảm quá tải ngữ cảnh một cách tổng quát. Các biên không-thua-kém là ngưỡng vận hành chưa được kiểm định bằng người dùng hoặc lâm sàng. Xem [báo cáo Phase 7](phase7_report.md) để biết chi tiết, giới hạn, ma trận reviewer và lệnh tái lập.", "",
    ]
    (REPORT_DIR / "SUMMARY_VI.md").write_text("\n".join(vi_lines), encoding="utf-8")
    print(json.dumps({"report": str(report_path), "summary_vi": str(REPORT_DIR / 'SUMMARY_VI.md'),
                      "report_chars": len(report_path.read_text(encoding='utf-8')),
                      "final_pairs": final['paired_n'], "protected_text_in_summary": final['protected_case_content_persisted_in_summary']}))


if __name__ == "__main__":
    render()
