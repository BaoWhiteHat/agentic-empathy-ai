"""Small deterministic development-only sample through the shared adapter interface."""
from pathlib import Path
from .adapters import CONFIGURATIONS,production_adapter
from .suites import load
from .runner import collect
from .core import file_hash,write_json


def main():
    from .release import assert_editable
    assert_editable()
    root=Path(__file__).resolve().parents[3]
    adapter=production_adapter(root/'backend/chroma_db_b1_no_overlap')
    runs=[]
    for benchmark in ('B1','B2','B3'):
        cases,sources=load(benchmark)
        # Smallest history is a deterministic smoke selection, not a research sample.
        selected=min(cases,key=lambda c:(len(str(c['input'].get('history',[]))),c['case_id']))
        configs=[c for c in CONFIGURATIONS if c['id'] in
                 (('recent_history','original_graphmemory','bm25','hybrid_retrieval','adaptive_listwise')
                  if benchmark=='B2' else ('baseline','rag_only','rag_memory','rag_ocean','agentic','full_pipeline'))]
        out=root/'backend/evaluate/unified_validation/development_smoke'/benchmark
        identity={'model':'gpt-6-luna','effort':'low','scope':'previously used development smoke',
                  'source_hashes':sources,'adapter_sha256':file_hash(Path(__file__).with_name('adapters.py')),
                  'provider_sha256':file_hash(Path(__file__).with_name('provider.py'))}
        manifest=collect([selected],configs,adapter,out,identity)
        runs.append({'benchmark':benchmark,'case_id':selected['case_id'],'expected':manifest['expected'],
                     'signature':manifest['signature'],'selection':'minimum history size then string ID; smoke only'})
        print(benchmark,'development smoke complete',flush=True)
    write_json(root/'backend/evaluate/unified_validation/development_smoke/verification.json',{'passed':True,'runs':runs})


if __name__=='__main__':main()
