"""Preregistered procedures; practical effect estimates are not clinical thresholds."""
STATISTICS={
    'version':'paired-1','confidence':.95,'bootstrap_seed':154,'bootstrap_iterations':10000,
    'random_generator':'NumPy PCG64, bounded 256-draw chunks; sorted-draw interval endpoints at indices floor(.025*N) and floor(.975*N)',
    'binary_test':'two-sided exact McNemar','continuous_test':'paired mean sign-flip Monte Carlo; add-one p correction',
    'multiple_comparisons':'Holm adjustment over all pairwise contrasts within one endpoint and cohort',
    'missing':'Report expected/scored/missing; complete-pair analyses disclose unmatched cases; failures never silently excluded',
    'effect_size':'raw paired mean difference in endpoint units with bootstrap CI',
    'primary_comparisons':{'B1':[['agentic','rag_only']],
                           'B2':[['adaptive_listwise','bm25'],['original_graphmemory','bm25'],['agentic','rag_only']],
                           'B3':[['agentic','full_pipeline'],['agentic','rag_memory']]},
    'interpretation':'Statistical significance is separate from practical importance; nonsignificance does not prove equivalence',
}
