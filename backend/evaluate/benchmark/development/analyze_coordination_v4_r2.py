"""Analyze the corrected coordination pilot without changing the original results."""
import analyze_coordination_v4 as analysis
from run_cloud_coordination_v4_b3_r2 import OUT

if __name__ == '__main__':
    analysis.B3 = OUT
    analysis.b3()
