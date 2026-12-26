import json
from pathlib import Path
import tempfile
import unittest
from backend.evaluate.unified.core import *
from backend.evaluate.unified.runner import collect, rescore
from backend.evaluate.unified.judging import judge


def case():
    return {'case_id':'001','benchmark':'B2','split':'development',
            'input':{'message':'What color?','history':[]},'reference':{'answer':'blue'}}


class FrameworkTests(unittest.TestCase):
    def test_scales(self):
        self.assertEqual(epitome(dict(ER=2,IP=2,EX=2))['epitome_total_0_6'],6)
        with self.assertRaises(ValueError): epitome(dict(ER=True,IP=1,EX=2))
        self.assertFalse(lexical('cat','concatenate'))
        self.assertTrue(lexical('Blue!','It is blue.'))
        self.assertFalse(lexical('','anything'))

    def test_isolation(self):
        c = case()
        self.assertNotIn('reference', runtime_input(c))
        with self.assertRaises(ValueError): validate_cases([c,c])
        c['input']['answer']='secret'
        with self.assertRaises(ValueError): validate_cases([c])
        c=case(); c['split']='final'
        with self.assertRaises(ValueError): validate_cases([c], 'final')

    def test_usage(self):
        call={'request_id':'a','input_tokens':10,'cached_input_tokens':4,'output_tokens':8,'reasoning_tokens':6}
        self.assertEqual(usage([call],1)['output_tokens'],8)
        self.assertIsNone(usage([call],1)['estimated_cost'])
        with self.assertRaises(ValueError): usage([call,call],1)

    def test_statistics(self):
        self.assertEqual(summary([1,None],2)['missing'],1)
        self.assertLess(wilson(5,10)[0],.5)
        result=paired({'a':1,'b':1},{'a':0,'b':0},iterations=100)
        self.assertEqual(result['mcnemar_exact_p'],.5)
        self.assertEqual(result['bootstrap_ci95'],[1,1])
        self.assertEqual(holm([.01,.04,.03]),[.03,.06,.06])
        continuous=paired({'a':.5,'b':1.5},{'a':0,'b':0})
        self.assertEqual(continuous['bootstrap_ci95'],[.5,1.5])
        self.assertAlmostEqual(continuous['paired_sign_flip_p'],.5,delta=.03)

    def test_judge_retry(self):
        result=judge(case(),'blue',lambda _: 'not json')
        self.assertEqual(result['status'],'invalid')
        self.assertEqual(len(result['attempts']),2)

    def test_resume_and_rescore(self):
        calls=[]
        def adapter(inputs, config):
            calls.append(inputs)
            self.assertNotIn('reference',inputs)
            return {'response':'blue','calls':[]}
        with tempfile.TemporaryDirectory() as folder:
            for _ in range(2): collect([case()],[{'id':'baseline'}],adapter,folder,{'source':'fixture'})
            self.assertEqual(len(calls),1)
            scoring_calls=[]
            def scorer(c,r):
                scoring_calls.append(1)
                return lexical(c['reference']['answer'],r['response'])
            rows=rescore([case()],folder,scorer,{'metric':'fixture-v1'})
            rescore([case()],folder,scorer,{'metric':'fixture-v1'})
            self.assertEqual(len(scoring_calls),1)
            self.assertTrue(rows[0]['result'])
            changed=case();changed['reference']['answer']='red'
            revised=rescore([changed],folder,scorer,{'metric':'fixture-v1'})
            self.assertFalse(revised[0]['result'])
            self.assertEqual(len(list((Path(folder)/'scores').glob('*.json'))),2)
            with self.assertRaises(ValueError):
                collect([case()],[{'id':'baseline'}],adapter,folder,{'source':'changed'})

    def test_interruption(self):
        count=[]
        def adapter(i,c):
            count.append(c['id'])
            if c['id']=='bad': raise RuntimeError('interrupted')
            return {'response':'ok'}
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(RuntimeError):
                collect([case()],[{'id':'ok'},{'id':'bad'}],adapter,folder,{'execution_order':'provided'})
            self.assertEqual(len(list((Path(folder)/'responses').glob('*.json'))),1)
            self.assertEqual(len(list((Path(folder)/'failures').glob('*.json'))),1)


if __name__=='__main__': unittest.main()
