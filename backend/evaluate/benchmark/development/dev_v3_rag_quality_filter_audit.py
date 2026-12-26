"""Targeted retrieval-only regression audit on observed low-quality B1 examples."""
import json
from pathlib import Path

from dotenv import load_dotenv
from agent.knowledge import KnowledgeAgent
from agent.utility_router_v3 import UtilityRouterV3

load_dotenv("backend/.env")
knowledge = KnowledgeAgent(
    db_path=str(Path("backend/chroma_db_b1_no_overlap").resolve()),
    reset_db=False,
)
if knowledge._is_db_empty():
    raise RuntimeError(f"Expected B1 corpus at {knowledge.db_path}; aborting")

cases = [
    {
        "id": "RAG-03",
        "emotion": "angry",
        "message": "A friend shared something private after I asked them not to, and I feel betrayed.",
        "observed_bad_patterns": ["sterotype", "women do this quite often", "personally relate"],
    },
    {
        "id": "RAG-04",
        "emotion": "sad",
        "message": "Since my dog died, the house feels so quiet and I miss our routines.",
        "observed_bad_patterns": ["know exactly how you are feeling", "I have had a dog"],
    },
]
router = UtilityRouterV3()
results = []
for case in cases:
    context, _vector, similarity = knowledge.retrieve_examples_with_embedding(
        case["message"], case["emotion"], 2
    )
    lowered = context.casefold()
    results.append(
        {
            "case_id": case["id"],
            "message": case["message"],
            "observed_bad_patterns": case["observed_bad_patterns"],
            "any_observed_pattern_injected": any(
                p.casefold() in lowered for p in case["observed_bad_patterns"]
            ),
            "selected_examples": context,
            "nearest_usable_cosine_similarity": round(similarity, 5),
            "filter_stats": knowledge.last_retrieval_filter_stats,
            "injected": router.decide(
                case["message"],
                "",
                emotion=case["emotion"],
                rag_available=bool(context),
                rag_relevance=similarity,
            ).rag,
        }
    )

out = Path(
    "backend/evaluate/benchmark/results/phase5_refinement/"
    "v3_rag_quality_filter_live_audit.json"
)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(
    json.dumps(
        {
            "description": "Two-case retrieval-only regression audit against previously observed B1 corpus failures. No response generation or judge; not quality validation.",
            "database_path": str(knowledge.db_path),
            "collection_count": knowledge.vector_db._collection.count(),
            "results": results,
        },
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)
print(
    json.dumps(
        [
            {
                "case_id": r["case_id"],
                "filtered_count": r["filter_stats"]["filtered_count"],
                "bad_pattern_injected": r["any_observed_pattern_injected"],
                "nearest_usable_cosine": r["nearest_usable_cosine_similarity"],
                "injected": r["injected"],
            }
            for r in results
        ]
    )
)
