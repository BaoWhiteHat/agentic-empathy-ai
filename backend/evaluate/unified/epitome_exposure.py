"""Find future evaluation candidates by IDs and corpus membership, without publishing posts."""
import csv
import json
from pathlib import Path
from collections import defaultdict
from .core import write_json
from .provenance import normalized


def main():
    from .release import assert_editable
    from .adapters import BACKEND
    from dotenv import load_dotenv
    import chromadb
    assert_editable();load_dotenv(BACKEND/'.env',override=False)
    root=BACKEND.parent;registry=Path(__file__).parent/'registry'
    sources=defaultdict(set)
    for path in (BACKEND/'data/epitome').glob('*reddit.csv'):
        with path.open(encoding='utf-8-sig',newline='') as stream:
            for row in csv.DictReader(stream):sources[normalized(row['seeker_post'])].add(row['sp_id'])
    observed=json.loads((registry/'case_exposure.json').read_text())
    evaluated={str(r['case_id']) for r in observed}
    client=chromadb.PersistentClient(path=str(BACKEND/'chroma_db_b1_no_overlap'),
        settings=chromadb.Settings(anonymized_telemetry=False))
    collection=client.get_collection('soulmate_knowledge_base',embedding_function=None)
    in_corpus=set()
    for offset in range(0,collection.count(),500):
        for metadata in collection.get(offset=offset,limit=500,include=['metadatas'])['metadatas']:
            in_corpus.update(sources.get(normalized((metadata or {}).get('original_transcript','')),()))
    all_ids=set().union(*sources.values())
    candidates=sorted(all_ids-evaluated-in_corpus)
    write_json(registry/'epitome_future_candidates.json',{'source_unique_seekers':len(all_ids),
        'recorded_evaluation_ids':len(all_ids&evaluated),'rag_exposed_ids':len(in_corpus),
        'candidate_count':len(candidates),'candidate_ids':candidates,
        'status':'No recorded benchmark use or exact seeker match in filtered RAG corpus; not certified untouched.',
        'limitations':['Incomplete historical inspection logs preclude proof of untouched status.',
                      'Public-dataset pretraining exposure is unknown.','No candidate posts or labels are published here.']})
    print('Potential future EPITOME evaluation IDs identified:',len(candidates),'(independence uncertified)')


if __name__=='__main__':main()
