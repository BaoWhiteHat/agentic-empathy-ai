import json
import sys
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from backend.evaluate.unified.core import write_json,file_hash,validate_cases
from backend.evaluate.unified.holdout import load_b3


@unittest.skipUnless(sys.platform=='win32','DPAPI gateway is Windows user-bound')
class SealedGatewayTests(unittest.TestCase):
    def test_authorized_synthetic_vault_roundtrip_and_source_guard(self):
        from backend.evaluate.unified.sealing import protect
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);vault=root/'backend/evaluate/sealed_b3_400';vault.mkdir(parents=True)
            source=root/'backend/core/fixture.py';source.parent.mkdir(parents=True)
            source.write_text('synthetic architecture fixture')
            architecture=root/'architecture.json'
            write_json(architecture,{'sources':{'backend/core/fixture.py':file_hash(source)}})
            authorization=root/'authorization.json'
            write_json(authorization,{'architecture_freeze_manifest':str(architecture),
                'architecture_freeze_sha256':file_hash(architecture),'explicit_user_authorization':'Synthetic test only'})
            records=[{'case_id':f'SYNTHETIC-FINAL-{i}','benchmark':'B3','split':'final','input':{'message':'Fixture'},
                      'reference':{'category':'self_contained'}} for i in range(160)]
            sealed=vault/'fixture.dpapi';sealed.write_bytes(protect(json.dumps({'records':records}).encode()))
            write_json(vault/'registry_public.json',{'validated':True,'case_ids':[r['case_id'] for r in records],
                       'sealed_files':{'fixture.dpapi':file_hash(sealed)}})
            write_json(vault/'quality_public.json',{'passed':True,'selected_holdout_count':160})
            with patch('backend.evaluate.unified.holdout.WORKSPACE',root):
                cases=load_b3(authorization_manifest=authorization)
                validate_cases(cases,'final');self.assertEqual(len(cases),160)
                source.write_text('changed architecture')
                with self.assertRaises(PermissionError):load_b3(authorization_manifest=authorization)


if __name__=='__main__':unittest.main()
