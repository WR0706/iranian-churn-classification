import sys
from pathlib import Path

# Make `config`, `data_loader`, `preprocess` and `methods` importable when
# tests are run from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
