import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]   # the repository root (vitaldb_risk, train.py) and tests/

import matplotlib  # noqa: E402

matplotlib.use("Agg")
