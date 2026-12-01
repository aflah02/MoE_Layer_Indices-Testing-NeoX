"""Compare separately trained interval and equivalent explicit models."""

import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
interval = json.loads((root / "interval-rank0.json").read_text())
explicit = json.loads((root / "equivalent-rank0.json").read_text())
for key in ("layout", "losses", "model_digest"):
    assert interval[key] == explicit[key], (key, interval[key], explicit[key])
    print(f"{key} matches: {interval[key]}")
