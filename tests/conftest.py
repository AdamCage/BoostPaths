"""Make namespace-package experiment runners importable with pytest.exe too."""
from pathlib import Path
import sys


_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.append(_ROOT)
