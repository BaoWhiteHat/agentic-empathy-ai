# BME11 manuscript 154

Enhanced Agentic B (`AGENTIC_B_CONTEXT_REVISED`) is the final proposed configuration. It was evaluated on 500 B1 cases, 200 B2 cases and 270 B3 cases. Of 970 outputs, 446 were newly generated, 60 reused same-design pilot results and 464 replayed an archived Safety response. The comparison reuses earlier control outputs. B3 includes 240 synthetic mixed-need cases and 30 fictional Persona cases.

| Manuscript item | Source |
| --- | --- |
| Five-arm benchmark means | [RESULTS_VERIFIED.csv](results/RESULTS_VERIFIED.csv) |
| Matched contrasts and 95% intervals | [STATISTICAL_ANALYSIS.json](results/STATISTICAL_ANALYSIS.json) |
| Measured token, timing and priced runtime fields | [RESOURCE_USAGE.csv](results/RESOURCE_USAGE.csv) |
| Source identity | [checksums.json](checksums.json), [artifact manifest](../artifacts.json) |
| Case-level and provenance audit | Restricted `docs/revision/final_extension/context_full/PER_CASE_RESULTS.csv` and `COMPLETION_AUDIT.json` |
| Exact selector and discovery code and Dialogue guidance | [methods and original source paths](methods/source.json) |
| Full prompt appendix and reviewer evidence | Restricted `APPENDIX_REPRODUCIBILITY.md` |

The external evaluator uses frozen EPITOME classifiers for B1, the official binary LongMemEval prompt with `gpt-4o-2024-08-06` for B2, and the quality-2.0.0 rubric with the Luna judge for B3. B3 is a single benchmark with cohort subanalyses. Current runtime results and historical route-label comparisons answer different questions.

Run `python scripts/verify_results.py` for a fresh-checkout integrity check. Restore the [restricted snapshot](../README.md) to verify saved per-case results or recover the exact runner, configurations and dependency versions. The original full manifest identifies `context_pilot.py` as the shared generation binding. It pins the parent campaign, pilot outputs and corrected Memory preparation. The style-only and economy variants use different manifests. No deterministic regeneration guarantee is available for the historical provider responses.

The source excerpts in methods are preserved as reference files. The original runner expects the paths and lockfile in the restricted snapshot. Use that restored workspace for historical generation.
