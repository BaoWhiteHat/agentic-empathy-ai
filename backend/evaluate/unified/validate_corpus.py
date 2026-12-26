"""Read-only logical fingerprint and B1 overlap regression."""
from pathlib import Path
from .adapters import production_adapter
from .suites import load
from .provenance import corpus_fingerprint
from .core import write_json


def main():
    from .release import assert_editable
    assert_editable()
    root=Path(__file__).resolve().parents[3]
    cases,_=load('B1')
    adapter=production_adapter(root/'backend/chroma_db_b1_no_overlap')
    result=corpus_fingerprint(adapter.system.knowledge,cases)
    write_json(root/'backend/evaluate/unified_validation/corpus_verification.json',{'passed':True,**result})
    adapter.system.memory.close()
    adapter.gateway.client.close()
    print('B1 corpus fingerprint and overlap verified')


if __name__=='__main__':main()
