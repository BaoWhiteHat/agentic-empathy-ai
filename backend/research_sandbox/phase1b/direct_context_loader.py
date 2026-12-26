"""Load one unscored direct-context diagnostic package, without its annotations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent


def load(request_id: str) -> dict:
    path = BASE / "data" / "direct_context" / "packages.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("request_id") == request_id:
            return row
    raise KeyError(f"Unknown Phase 1B direct-context diagnostic: {request_id}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("request_id")
    args = parser.parse_args()
    print(json.dumps(load(args.request_id), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
