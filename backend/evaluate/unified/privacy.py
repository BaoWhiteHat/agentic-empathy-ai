"""Run existing regression implementations with outputs redirected away from history."""
import importlib.util
import sys
import unittest
from pathlib import Path
from .core import write_json,file_hash


def main():
    from .release import assert_editable
    assert_editable()
    root=Path(__file__).resolve().parents[3]
    backend=root/'backend';development=backend/'evaluate/benchmark/development'
    for path in (backend,development):
        if str(path) not in sys.path:sys.path.insert(0,str(path))
    out=backend/'evaluate/unified_validation/privacy'
    source=development/'verify_cloud_evidence_privacy.py'
    spec=importlib.util.spec_from_file_location('unified_privacy_regression',source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    captured=[]
    module.write_json=lambda path,value:captured.append(value)
    module.main()
    suite=unittest.TestSuite([
        unittest.defaultTestLoader.discover(str(development),pattern='test_phase5_privacy_logging.py'),
        unittest.defaultTestLoader.discover(str(development),pattern='test_phase5_auth_integration.py')])
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    write_json(out/'verification.json',{'passed':result.wasSuccessful(),'logging_tests':result.testsRun,
        'graph_checks':captured,'source_sha256':file_hash(source),
        'historical_outputs_modified':False})
    if not result.wasSuccessful():raise AssertionError('Privacy regression failure')


if __name__=='__main__':main()
