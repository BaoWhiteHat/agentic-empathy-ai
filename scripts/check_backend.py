"""Run offline backend checks in the current Python environment."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUITES = ("backend/soulmate_runtime/tests", "backend/evaluate/unified/tests")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-research-data", action="store_true",
                        help="Require private data fixtures for artifact-backed checks")
    args = parser.parse_args()
    environment = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(map(str, (ROOT / "backend", ROOT))),
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "SOULMATE_REQUIRE_TEST_ASSETS": "1" if args.include_research_data else "0",
    }
    for suite in SUITES:
        result = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", suite],
                                cwd=ROOT, env=environment, check=False)
        if result.returncode:
            return result.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
