"""Apply the unchanged B1 scoring procedure to the safety-candidate pass."""
import score_local_v3_b1 as scoring
from run_local_v3_b1_r2 import OUT
from run_local_v3_b1 import OUT as PREVIOUS

scoring.OUT = OUT
scoring.main(reuse_from=PREVIOUS)
