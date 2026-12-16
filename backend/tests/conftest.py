import sys
from pathlib import Path

# make `nifty_engine`, `main` and `analysis` importable when pytest runs from the repo root or backend/
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
