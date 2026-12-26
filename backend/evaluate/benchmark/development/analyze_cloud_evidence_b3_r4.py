"""Analyze the repaired B3 comparison with the unchanged scoring rules."""
import runpy
import sys
from pathlib import Path

import run_cloud_evidence_b3_r3 as run
from run_cloud_evidence_b3_r4 import OUT

run.OUT = OUT
sys.argv = ['analyze_cloud_b3.py', '--evidence']
runpy.run_path(str(Path(__file__).with_name('analyze_cloud_b3.py')), run_name='__main__')
