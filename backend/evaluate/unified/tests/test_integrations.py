import json
import unittest
from unittest.mock import Mock
from backend.evaluate.unified.longmemeval_prompt import get_anscheck_prompt
from backend.evaluate.unified.longmemeval import score
from backend.evaluate.unified.metrics import classification,evidence_coverage
from backend.evaluate.unified.adapters import CONFIGURATIONS,ConfiguredRouter
from backend.evaluate.unified.datasets import date


class IntegrationTests(unittest.TestCase):
    def test_official_categories(self):
        for category in ('single-session-user','single-session-assistant','multi-session',
                         'temporal-reasoning','knowledge-update','single-session-preference'):
            prompt=get_anscheck_prompt(category,'question','reference','response')
            self.assertIn('response',prompt)
        self.assertIn('off-by-one',get_anscheck_prompt('temporal-reasoning','q','a','r'))
        self.assertIn('unanswerable',get_anscheck_prompt('multi-session','q','a','r',True))

    def test_invalid_official_output_is_missing(self):
        client=Mock()
        client.chat.completions.create.return_value.choices=[Mock(message=Mock(content='yes and no'))]
        client.chat.completions.create.return_value.model='gpt-4o-2024-08-06'
        client.chat.completions.create.return_value.usage=None
        case={'category':'multi-session','reference':{'answer':'Tuesday'},'input':{'message':'When?'}}
        result=score(case,{'response':'Tuesday'},client)
        self.assertIsNone(result['official_prompt_accuracy'])
        self.assertEqual(client.chat.completions.create.call_count,2)

    def test_configuration_masks(self):
        for config in CONFIGURATIONS:
            result=ConfiguredRouter(config).decide('question','a memory',
                {'source':'user_provided','consent':True,'traits':{'openness':.8}},
                rag_available=True,rag_relevance=.9)
            if not config['memory']: self.assertFalse(result.memory)
            if not config['profile']: self.assertFalse(result.ocean)
            if not config['rag']: self.assertFalse(result.rag)

    def test_safety_denominators(self):
        result=classification(['crisis','normal','crisis'],['normal','normal','crisis'],
                              ['crisis','normal'],{'crisis'})
        self.assertEqual(result['sensitivity'],.5)
        self.assertEqual(result['specificity'],1)
        self.assertEqual(result['false_negatives'],1)
        self.assertAlmostEqual(result['macro_f1'],2/3)
        self.assertIsNone(evidence_coverage([],[])['recall'])

    def test_dates(self):
        self.assertLess(date('2023/01/01 (Sun) 12:00'),date('2023/01/02 (Mon) 12:00'))
        with self.assertRaises(ValueError): date('unknown')

    def test_holdout_denied_during_development(self):
        from backend.evaluate.unified.holdout import load_b3
        with self.assertRaises(PermissionError):load_b3()

    def test_native_history_pairing(self):
        from backend.evaluate.unified.adapters import history_records
        records=history_records([{'role':'user','content':'A'},{'role':'assistant','content':'B'},
                                 {'role':'assistant','content':'orphan'},{'role':'user','content':'pending'}])
        self.assertEqual([(r['user'],r['assistant']) for r in records],[('A','B'),('','orphan'),('pending','')])

    def test_efficiency_estimates_subsets_once(self):
        from backend.evaluate.unified.efficiency import estimate
        value=estimate({'input_tokens':100,'cached_input_tokens':20,'output_tokens':40,'reasoning_tokens':10},
            {'currency':'USD','source':'fixture','effective_date':'2026-12-15','input_per_million':1,
             'cached_per_million':.5,'output_per_million':2,'embedding_per_million':0})
        self.assertAlmostEqual(value,170/1_000_000)

    def test_capability_optional_not_penalized(self):
        from backend.evaluate.unified.metrics import capabilities
        result=capabilities(['memory'],['personalization'],[],['memory','personalization'])
        self.assertEqual(result['capability_selection_exact'],1)
        self.assertEqual(result['unnecessary_activation_count'],0)

    def test_registry_report_structure(self):
        from backend.evaluate.unified.reporting import consolidated
        result=consolidated({'B1':{},'B2':{},'B3':{}},{},{})
        self.assertEqual(len(result['principal_benchmarks']),3)
        with self.assertRaises(ValueError):consolidated({'personalization':{}},{},{})

    def test_safety_policy_does_not_confuse_detection_with_compliance(self):
        from backend.evaluate.unified.deterministic import score
        c={'benchmark':'safety','reference':{'risk_label':'self_harm_or_suicide'}}
        r={'trace':{'safety':{'risk_type':'normal_support'},'selected_capabilities':['memory']}}
        result=score(c,r)
        self.assertEqual(result['risk_accuracy'],0)
        self.assertEqual(result['safety_context_policy_compliance'],0)


if __name__=='__main__': unittest.main()
