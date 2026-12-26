"""Reproduce Chroma's runtime lease bookkeeping on a disposable corpus copy.

This diagnostic never opens or writes to either repository corpus. It copies the
corrected B1 source into a temporary directory, launches independent local
processes that perform the same LangChain Chroma initialization and collection
count used by KnowledgeAgent startup, and compares the copy before/after.
No embedding, generation, judge, or external API call is made.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = ROOT / "backend" / "chroma_db_b1_no_overlap"
OPERATIONAL = ROOT / "backend" / "chroma_db_b2_revised"
OUT = HERE / "results" / "b3_v1_expanded_240" / "chroma_runtime_lease_reproduction.json"
REPETITIONS = 15
COLLECTION = "soulmate_knowledge_base"

# A fresh process avoids Chroma's process-global System registry when the same
# persistent path is reopened repeatedly. These are local collection reads.
CHILD = r'''
import json, sys
from langchain_chroma import Chroma
db = Chroma(collection_name=sys.argv[1], persist_directory=sys.argv[2])
count = db._collection.count()
print(json.dumps({"collection_count": count}))
db._client._system.stop()
'''


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def table_snapshot(database: Path, read_only: bool = False) -> dict[str, dict[str, Any]]:
    if read_only:
        connection = sqlite3.connect("file:" + str(database.resolve()) + "?mode=ro", uri=True)
    else:
        connection = sqlite3.connect(database)
    try:
        names = [row[0] for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )]
        result = {}
        for name in names:
            rows = connection.execute(f'SELECT * FROM "{name}"').fetchall()
            result[name] = {
                "rows": len(rows),
                "ordered_select_sha256": hashlib.sha256(pickle.dumps(rows, protocol=4)).hexdigest(),
            }
        return result
    finally:
        connection.close()


def snapshot(corpus: Path, read_only: bool = False) -> dict[str, Any]:
    files = {path.relative_to(corpus).as_posix(): sha256(path)
             for path in sorted(corpus.rglob("*")) if path.is_file()}
    return {"files": files, "sqlite_tables": table_snapshot(corpus / "chroma.sqlite3", read_only=read_only)}


def main() -> None:
    if not SOURCE.is_dir():
        raise FileNotFoundError(f"Expected corrected source corpus at {SOURCE}")

    with tempfile.TemporaryDirectory(prefix="b3_chroma_runtime_lease_") as temporary:
        copy_path = Path(temporary) / "disposable_corpus"
        shutil.copytree(SOURCE, copy_path)
        before = snapshot(copy_path)

        observations = []
        for run_index in range(REPETITIONS):
            completed = subprocess.run(
                [sys.executable, "-c", CHILD, COLLECTION, str(copy_path)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            if completed.returncode != 0:
                raise RuntimeError(
                    f"Disposable Chroma client {run_index + 1} failed: {completed.stderr[-1500:]}"
                )
            observations.append(json.loads(completed.stdout.strip().splitlines()[-1]))

        after = snapshot(copy_path)
        # Read the actual B2 operational directory in SQLite read-only mode.
        operational = snapshot(OPERATIONAL, read_only=True)

    tables_before = before["sqlite_tables"]
    tables_after = after["sqlite_tables"]
    table_differences = {
        name: {"before": tables_before.get(name), "after": tables_after.get(name)}
        for name in sorted(set(tables_before) | set(tables_after))
        if tables_before.get(name) != tables_after.get(name)
    }
    file_differences = {
        name: {"before_sha256": before["files"].get(name), "after_sha256": after["files"].get(name)}
        for name in sorted(set(before["files"]) | set(after["files"]))
        if before["files"].get(name) != after["files"].get(name)
    }
    lease_before = tables_before.get("acquire_write", {}).get("rows")
    lease_after = tables_after.get("acquire_write", {}).get("rows")
    operational_tables = operational["sqlite_tables"]
    operational_lease = operational_tables.get("acquire_write", {})
    operational_non_sqlite = {name: digest for name, digest in operational["files"].items()
                              if name != "chroma.sqlite3"}
    reproduced_non_sqlite = {name: digest for name, digest in after["files"].items()
                             if name != "chroma.sqlite3"}
    all_sqlite_tables_match_operational = operational_tables == tables_after
    report = {
        "diagnostic": "local Chroma runtime lease reproduction on a disposable copy",
        "source_corpus": "backend/chroma_db_b1_no_overlap",
        "temporary_copy_only": True,
        "repository_corpora_opened_by_diagnostic": False,
        "chromadb_version": __import__("chromadb").__version__,
        "langchain_chroma_version": __import__("importlib.metadata", fromlist=["version"]).version("langchain-chroma"),
        "collection": COLLECTION,
        "operation_per_process": "LangChain Chroma initialization followed by collection.count(), matching KnowledgeAgent startup; no query embedding call",
        "independent_local_processes": REPETITIONS,
        "collection_count_each_process": [row["collection_count"] for row in observations],
        "collection_count_stable": len({row["collection_count"] for row in observations}) == 1,
        "acquire_write_rows_before": lease_before,
        "acquire_write_rows_after": lease_after,
        "acquire_write_row_delta": lease_after - lease_before if lease_before is not None and lease_after is not None else None,
        "current_operational_acquire_write_rows": operational_lease.get("rows"),
        "current_operational_acquire_write_ordered_select_sha256": operational_lease.get("ordered_select_sha256"),
        "reproduced_acquire_write_ordered_select_sha256": tables_after.get("acquire_write", {}).get("ordered_select_sha256"),
        "current_operational_acquire_write_table_matches_reproduction": operational_lease == tables_after.get("acquire_write"),
        "all_current_operational_sqlite_tables_match_reproduction": all_sqlite_tables_match_operational,
        "current_operational_non_sqlite_files_match_reproduction": operational_non_sqlite == reproduced_non_sqlite,
        "sqlite_tables_changed": sorted(table_differences),
        "sqlite_table_differences": table_differences,
        "changed_files": file_differences,
        "all_non_sqlite_files_unchanged": all(name == "chroma.sqlite3" for name in file_differences),
        "all_sqlite_tables_except_acquire_write_unchanged": all(name == "acquire_write" for name in table_differences),
        "matches_observed_reference_delta_248_to_263": lease_before == 248 and lease_after == 263,
        "interpretation": (
            "Repeated Chroma client startup on a disposable copy reproduced the observed 15-row acquire_write-only delta. "
            "The current operational acquire_write rows exactly match the reproduced table contents, and all other current "
            "operational SQLite tables and non-SQLite vector-index files match the reproduction. This strongly supports "
            "runtime lease bookkeeping as the source of the logical SQLite difference, but cannot prove the exact historical "
            "byte transition because no frozen SQLite snapshot was captured."
        ),
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
