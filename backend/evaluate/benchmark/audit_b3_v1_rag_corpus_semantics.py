"""Read-only comparison of the expanded B3 operational Chroma corpus to its frozen source."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / "results" / "b3_v1_expanded_240"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def tree_hash(path: Path) -> tuple[int, str]:
    files = {file.relative_to(path).as_posix(): sha256(file)
             for file in sorted(path.rglob("*")) if file.is_file()}
    encoded = json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return len(files), hashlib.sha256(encoded).hexdigest()


def db_read(path: Path) -> sqlite3.Connection:
    return sqlite3.connect("file:" + str(path.resolve()) + "?mode=ro", uri=True)


def ordered_rows(path: Path, table: str) -> list[tuple[Any, ...]]:
    connection = db_read(path)
    try:
        return connection.execute(f'SELECT * FROM "{table}"').fetchall()
    finally:
        connection.close()


def table_names(path: Path) -> list[str]:
    connection = db_read(path)
    try:
        return [str(x[0]) for x in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
    finally:
        connection.close()


def sqlite_schema(path: Path) -> list[tuple[Any, ...]]:
    connection = db_read(path)
    try:
        return connection.execute(
            "SELECT type,name,tbl_name,sql FROM sqlite_master ORDER BY type,name,tbl_name").fetchall()
    finally:
        connection.close()


def main() -> None:
    freeze = json.loads((OUT / "evaluation_protocol_freeze.json").read_text(encoding="utf-8"))
    ref = ROOT / "backend" / "chroma_db_b1_no_overlap"
    operational = ROOT / "backend" / "chroma_db_b2_revised"
    ref_db = ref / "chroma.sqlite3"
    op_db = operational / "chroma.sqlite3"
    ref_files = {x.relative_to(ref).as_posix(): sha256(x) for x in ref.rglob("*") if x.is_file()}
    op_files = {x.relative_to(operational).as_posix(): sha256(x) for x in operational.rglob("*") if x.is_file()}
    vector_file_equal = {k: ref_files.get(k) == op_files.get(k)
                         for k in sorted(set(ref_files) | set(op_files)) if k != "chroma.sqlite3"}
    ref_tables, op_tables = table_names(ref_db), table_names(op_db)
    all_tables = sorted(set(ref_tables) | set(op_tables))
    per_table = {}
    for table in all_tables:
        if table not in ref_tables or table not in op_tables:
            per_table[table] = {"present_in_both": False, "rows_equal": False}
        else:
            rr, ro = ordered_rows(ref_db, table), ordered_rows(op_db, table)
            per_table[table] = {"present_in_both": True, "reference_rows": len(rr),
                                "operational_rows": len(ro), "rows_equal": rr == ro,
                                "volatile_runtime_table": table == "acquire_write"}
    frozen = freeze["operational_rag_corpus"]
    ref_count, ref_tree = tree_hash(ref)
    op_count, op_tree = tree_hash(operational)
    report = {
        "audit_type": "read-only semantic comparison; no corpus writes performed by this audit",
        "frozen_operational_corpus": {"path": frozen["path"], "file_count": frozen["file_count"],
                                      "tree_sha256": frozen["tree_sha256"]},
        "current_operational_corpus": {"path": "backend/chroma_db_b2_revised", "file_count": op_count,
                                       "tree_sha256": op_tree},
        "raw_frozen_tree_hash_matches": op_count == frozen["file_count"] and op_tree == frozen["tree_sha256"],
        "source_reference": {"path": "backend/chroma_db_b1_no_overlap", "file_count": ref_count,
                             "tree_sha256": ref_tree},
        "hnsw_and_other_non_sqlite_files_equal_to_reference": all(vector_file_equal.values()),
        "non_sqlite_file_sha256_matches": vector_file_equal,
        "sqlite_schema_equal_to_reference": sqlite_schema(ref_db) == sqlite_schema(op_db),
        "sqlite_table_comparisons": per_table,
        "only_sqlite_table_differing_from_reference": [k for k, v in per_table.items()
                                                       if not v.get("rows_equal", False)],
        "acquire_write_reference_rows": len(ordered_rows(ref_db, "acquire_write")),
        "acquire_write_operational_rows": len(ordered_rows(op_db, "acquire_write")),
        "persisted_corpus_tables_equal_except_runtime_acquire_write": all(
            v.get("rows_equal", False) for k, v in per_table.items() if k != "acquire_write"),
        "attribution_limit": "The frozen protocol captured the aggregate corpus hash but no frozen SQLite backup/per-table snapshot. The current B2 store differs bytewise from its frozen hash. Its current vector files and every persisted SQL table except acquire_write match the corrected source copy; the changed acquire_write table is operational lease state. This supports a runtime-metadata explanation but does not prove the exact byte-level transition from the frozen database snapshot.",
    }
    (OUT / "operational_rag_semantic_integrity_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
