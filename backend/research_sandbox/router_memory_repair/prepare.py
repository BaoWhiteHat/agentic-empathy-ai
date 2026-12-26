"""Create isolated study copies. The runtime and historical study stay untouched."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = ROOT / "backend/research_sandbox/router_quality_followup"

def write(name, text):
    (HERE / name).write_text(text, encoding="utf8")

for name in ("candidate_graph.py", "forced_graph.py", "coordinator.py",
             "forced_acquisition.py", "cases.json"):
    write(name, (OLD / name).read_text(encoding="utf8"))

for name, source in (
    ("full_graph.py", ROOT / "backend/soulmate_runtime/graph.py"),
    ("candidate_graph.py", OLD / "candidate_graph.py"),
    ("forced_graph.py", OLD / "forced_graph.py"),
):
    text = source.read_text(encoding="utf8")
    for module in ("harnesses.ocean", "harnesses.perception", "config",
                   "preactivation", "contracts", "safety"):
        text = text.replace("from ." + module + " import", "from soulmate_runtime." + module + " import")
    marker = "            memory_text = format_memory(selected)"
    assert text.count(marker) == 1
    text = text.replace(marker,
        "            selected = preserve_updates(records, selected, limit=selected_limit,\n"
        "                token_budget=selected_token_budget)\n" + marker)
    text = text.replace("from agent.context_evidence_v3 import (",
                        "from memory_fix import preserve_updates\nfrom agent.context_evidence_v3 import (")
    write(name, text)

runner = (OLD / "run_pilot.py").read_text(encoding="utf8")
runner = runner.replace("from candidate_graph import DiscoveryGraph",
    "from full_graph import SoulMateGraph as FullGraph\nfrom candidate_graph import DiscoveryGraph")
runner = runner.replace("docs/revision/router_quality_followup", "docs/revision/router_memory_repair")
runner = runner.replace("lunaexp_qualityfollowup_", "lunaexp_memoryrepair_")
runner = runner.replace("if arm in ('B','C'):runtime.graph=(DiscoveryGraph if arm=='B' else ForcedGraph)",
    "runtime.graph=(FullGraph if arm=='A' else DiscoveryGraph if arm=='B' else ForcedGraph)")
runner = runner.replace("'forced_acquisition.py','prepare.py')",
    "'forced_acquisition.py','prepare.py','full_graph.py','memory_fix.py','test_memory_fix.py','analyze.py')")
runner = runner.replace("'split':'synthetic_development'", "'split':'synthetic_development_regression_after_debugging'")
write("run_pilot.py", runner)
analysis = (OLD / "analyze.py").read_text(encoding="utf8").replace(
    "docs/revision/router_quality_followup", "docs/revision/router_memory_repair")
write("analyze.py", analysis)
