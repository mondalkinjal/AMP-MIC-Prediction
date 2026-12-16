#!/usr/bin/env python3
"""Entry point for the multi-encoder RnC sweep.

Same trick as mic_sweeps/sweep_entry.py: the training module keeps its dataset
path in a module-level global read at call time, so rebinding the name before
main() redirects the dataset without touching the file. The difference is that
this imports the *generated* train_rnc_multi (see make_rnc_multi.py) rather than
the original, so the encoder is chosen by RNC_INIT and the probe selects on
validation.

Environment:
  RNC_INIT       encoder directory to start from       (required, read by the
                 generated modules themselves)
  MIC_CSV        absolute path to the dataset CSV      (required)
  MIC_LOGS_DIR   where the loader writes audit logs    (optional)

All other CLI arguments pass through to main().
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# First on the path so `from models_rnc_multi import CL` resolves to the
# generated copies and never to the originals' cse/ package.
sys.path.insert(0, HERE)

for var in ("RNC_INIT", "MIC_CSV"):
    if not os.environ.get(var):
        sys.exit(f"rnc_sweep_entry.py: {var} environment variable is required")
if not os.path.isdir(os.environ["RNC_INIT"]):
    sys.exit(f"rnc_sweep_entry.py: RNC_INIT is not a directory: {os.environ['RNC_INIT']}")
if not os.path.isfile(os.environ["MIC_CSV"]):
    sys.exit(f"rnc_sweep_entry.py: MIC_CSV does not exist: {os.environ['MIC_CSV']}")

import train_rnc_multi as T  # noqa: E402

T.MIC_CSV_PATH = os.path.abspath(os.environ["MIC_CSV"])
T.MIC_LOGS_DIR = os.environ.get("MIC_LOGS_DIR", T.MIC_LOGS_DIR)

print(f"[rnc_sweep_entry] encoder  : {os.environ['RNC_INIT']}", flush=True)
print(f"[rnc_sweep_entry] dataset  : {T.MIC_CSV_PATH}", flush=True)
print(f"[rnc_sweep_entry] logs dir : {T.MIC_LOGS_DIR}", flush=True)
print("[rnc_sweep_entry] probe    : scores VALIDATION; test is never touched", flush=True)

if __name__ == "__main__":
    T.main()
