"""Regenerate and verify the complete scientific report from validated data."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
from qwen_access_statistics import report

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, help="Optionally save the complete regenerated report.")
args = parser.parse_args()
manifest = json.loads((root / "manifest.json").read_text())
if np.__version__ != manifest["numpy"]:
    raise RuntimeError("Install the pinned requirements.txt before reproducing the report.")
for name, expected in manifest["files"].items():
    if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
        raise RuntimeError("Input/source checksum differs: " + name)
cases = json.loads((root / "cases.json").read_text())
with gzip.open(root / "observations.jsonl.gz", "rt") as stream:
    observations = [json.loads(line) for line in stream]
if len(observations) != manifest["observations"]:
    raise RuntimeError("Observation count differs.")
result = report(cases, observations, draws=manifest["draws"])
encoded = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
digest = hashlib.sha256(encoded).hexdigest()
if digest != manifest["scientific_report_sha256"]:
    raise RuntimeError("Regenerated scientific report differs: " + digest)
if args.output:
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
print(json.dumps({
    "status": "exact_scientific_report_match",
    "observations": len(observations),
    "draws": manifest["draws"],
    "scientific_report_sha256": digest,
}, indent=2))
