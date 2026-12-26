import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
from backend.evaluate.unified.core import file_hash,runtime_input,digest
from backend.evaluate.unified.datasets import longmemeval
from backend.evaluate.unified.provider import MeteredClient
from backend.evaluate.unified.migration import import_responses
from backend.evaluate.unified.runner import collect,rescore


class DataProvenanceTests(unittest.TestCase):
    def test_chronology_and_label_isolation(self):
        row={'question_id':'001','question':'When?','answer':'hidden Tuesday','question_type':'temporal-reasoning',
             'question_date':'2023-01-02','haystack_dates':['2023-01-03','2023-01-01'],
             'haystack_sessions':[[{'role':'user','content':'Future','has_answer':True}],
                                  [{'role':'user','content':'Past','has_answer':False}]],
             'haystack_session_ids':['future','past'],'answer_session_ids':['future']}
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'fixture.json'
            path.write_text(json.dumps([row,{'question_id':'unselected','answer':'SEALED_FIXTURE'}]))
            cases=longmemeval(path,['001'],file_hash(path));inputs=runtime_input(cases[0])
            self.assertEqual(inputs['history'][0]['session_id'],'past')
            self.assertNotIn('has_answer',inputs['history'][0]['turns'][0])
            self.assertNotIn('hidden Tuesday',json.dumps(inputs))
            self.assertNotIn('SEALED_FIXTURE',json.dumps(cases))
            self.assertEqual(cases[0]['reference']['evidence_ids'],['future'])

    def test_offline_index_cache_does_not_double_bill(self):
        client=Mock()
        client.embeddings.create.return_value=SimpleNamespace(_request_id='embedding1',model='text-embedding-3-small',
            usage=SimpleNamespace(prompt_tokens=3),data=[])
        meter=MeteredClient(client);meter.stage_override='offline_indexing'
        for _ in range(2):meter.embed(model='text-embedding-3-small',input=['public fixture'])
        self.assertEqual(client.embeddings.create.call_count,1)
        self.assertEqual(len(meter.calls),1)
        self.assertEqual(meter.index_cache_hits,1)

    def test_historical_import_preserves_unknown_usage(self):
        case={'case_id':'old1','benchmark':'B1','split':'development','input':{'message':'Public fixture'}}
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'archived.jsonl'
            path.write_text(json.dumps({'case_id':'old1','configuration':'legacy','response':'Archived answer'})+'\n')
            out=Path(folder)/'imported'
            import_responses([case],[{'id':'legacy'}],path,out,
                {'generation_model':'historical-model','original_generation_protocol':'fixture-prompt-v1'},
                {'old1':digest(case['input'])})
            response=json.loads(next((out/'responses').glob('*.json')).read_text())
            self.assertIsNone(response['usage']);self.assertTrue(response['telemetry_missing'])

    def test_reference_only_cradle_rescoring_needs_no_source_text(self):
        from backend.evaluate.unified.deterministic import score
        c={'case_id':'CRADLE-FIXTURE','benchmark':'safety','dataset':'CRADLE','split':'development',
           'input':{'message':'Public synthetic fixture'},'reference':{'cradle_label':'no_crisis'}}
        def adapter(inputs,config):
            self.assertNotIn('reference',inputs)
            return {'response':'risk label','trace':{'safety':{'risk_type':'high_distress'}}}
        with tempfile.TemporaryDirectory() as folder:
            collect([c],[{'id':'safety'}],adapter,folder,{'fixture':True})
            metadata={k:c[k] for k in ('case_id','benchmark','dataset','split','reference')}
            metadata.update(reference_only=True,input_fingerprint=digest(runtime_input(c)))
            rows=rescore([metadata],folder,score,{'protocol':'fixture'})
            self.assertEqual(rows[0]['result']['cradle_critical_false_escalation'],0)
            self.assertIsNone(rows[0]['result']['false_contextual_restriction'])

    def test_cradle_test_access_requires_architecture_authorization(self):
        from backend.evaluate.unified.cradle import load
        with patch('urllib.request.urlopen',side_effect=AssertionError('Test source must stay closed')):
            with self.assertRaises(PermissionError):load('cradle_test')


if __name__=='__main__':unittest.main()
