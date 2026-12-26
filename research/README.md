# Research artifacts

The public checkout contains source and aggregate BME11 results. The restricted snapshot contains the historical and final datasets, filled prompts where originally recorded, saved responses, checkpoints, indexes, configuration and evaluation artifacts. Request access through the repository maintainer. Preserve original relative paths because runners and manifests refer to those paths. Restore the full snapshot into a separate workspace for historical reproduction.

[artifacts.json](artifacts.json) lists the primary external assets with expected sizes and SHA-256 checksums. The restricted `inventory.jsonl` covers the entire snapshot by original path, byte count and checksum. Its `COMPLETE.json` records completion counts. Historical files already committed to Git remain reachable from existing commits. Avoid redistributing that history as a fresh dataset release.

```sh
python scripts/artifacts.py restore --inventory /private/backup/inventory.jsonl --snapshot /private/backup/snapshot --root /research/restored
python scripts/artifacts.py verify --inventory /private/backup/inventory.jsonl --root /research/restored
python scripts/verify_results.py --per-case /research/restored/docs/revision/final_extension/context_full/PER_CASE_RESULTS.csv
```

Use `--path <repository-relative-path>` to target individual files. The restore command rejects existing files that differ and verifies the source bytes before installing them. For the pinned downloadable LongMemEval source, omit the private inventory and use the public manifest with `--path backend/data/LongMemEval/longmemeval_s_cleaned.json`. Private mirrors can be used with `--snapshot`.
