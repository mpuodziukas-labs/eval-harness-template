"""Ensure the repo root is importable so `import eval_harness` works from tests/."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
