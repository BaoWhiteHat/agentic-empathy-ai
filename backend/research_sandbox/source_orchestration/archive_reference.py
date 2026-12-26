"""Snapshot the frozen reference without touching its implementation."""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "docs/revision/source_orchestration"
OUT.mkdir(parents=True, exist_ok=True)
archive = OUT / "frozen_memory_first_reference.zip"
if archive.exists() and "--refresh-incomplete" not in sys.argv:
    raise SystemExit("Reference already archived")
manifest = json.loads((ROOT / "docs/revision/router_memory_repair/candidate_source_manifest.json").read_text(encoding="utf8"))
files = {ROOT / p for p in manifest["sources"]}
for directory in ("backend/agent", "backend/soulmate_runtime", "backend/core",
                  "backend/research_sandbox/router_memory_repair"):
    files.update(p for p in (ROOT / directory).rglob("*.py") if "__pycache__" not in p.parts)
for directory in ("docs/revision/router_memory_repair",):
    files.update(p for p in (ROOT / directory).rglob("*") if p.is_file())
files.add(ROOT / "backend/research_sandbox/router_memory_repair/cases.json")
files.add(ROOT / "backend/agent/dialogue_prompt_evidence_v3.py")
files.add(ROOT / "backend/evaluate/benchmark/development/phase9_adaptive_ranker.py")
for directory in ("backend/evaluate/unified",):
    files.update(p for p in (ROOT / directory).rglob("*.py") if "__pycache__" not in p.parts)
for p, expected in manifest["sources"].items():
    assert hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == expected, p
hashes = {str(p.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
          for p in sorted(files)}
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(files):
        z.write(p, str(p.relative_to(ROOT)).replace("\\", "/"))
    z.writestr("REFERENCE_SHA256.json", json.dumps(hashes, indent=2))
with zipfile.ZipFile(archive) as z:
    for name, digest in hashes.items():
        assert hashlib.sha256(z.read(name)).hexdigest() == digest, name
(OUT / "REFERENCE.md").write_text("""# Frozen Memory-first reference

Snapshot contains the isolated Memory-first implementation, shared correction
fix, prompts and model policy sources, original cases, scores, traces, protocol
and source manifest. REFERENCE_SHA256.json verifies every archived file.
Secrets, installed packages and external services are not included.

To reproduce, extract into a separate workspace with the original Python
environment, configured provider, Neo4j and Chroma corpus. Restore the corpus
at backend/chroma_db_b2_revised and set TIKTOKEN_CACHE_DIR to the local tokenizer
cache. From the extracted root set PYTHONPATH to backend and
backend/research_sandbox/router_memory_repair. Run run_pilot.py freeze and
python -m unittest discover -s backend/research_sandbox/router_memory_repair
-p test_memory_fix.py. The saved checkpoints prevent regeneration. For a new
provider run use a separate output directory and explicit authorization.
Provider outputs may vary. No new provider run was used for verification.
""", encoding="utf8")
print("Verified", len(hashes), "files", archive.stat().st_size)
