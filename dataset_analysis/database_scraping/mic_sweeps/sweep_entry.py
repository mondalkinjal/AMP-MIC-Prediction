#!/usr/bin/env python3
"""
Thin wrapper that runs the existing RnC training script against a different
MIC dataset, without modifying that script.

train_rank_n_contrast.py hardcodes

    MIC_CSV_PATH = "Ecoli_all_sources_partition3.csv"

as a module-level constant, and main() reads it as a global at call time. So
importing the module and rebinding the name before calling main() redirects
the dataset cleanly. The original file is never touched.

MIC_SCALER_PATH is defined in that module but never referenced anywhere, so
it needs no handling.

Environment:
  MIC_CSV        absolute path to the dataset CSV        (required)
  MIC_LOGS_DIR   where the loader writes its audit logs  (optional)

All other CLI arguments pass straight through to the original main().
"""

import os
import sys

ESMC_DIR = ('/home/kinjal14/scratch.energybio/AMP_Discovery/regression_gdl/'
            'esm-AxP-GDL/models/esmc_contrastive')

# The training module imports `cse.*` relative to the project dir.
sys.path.insert(0, ESMC_DIR)
os.chdir(ESMC_DIR)

import train_rank_n_contrast as T   # noqa: E402

csv_path = os.environ.get('MIC_CSV')
if not csv_path:
    sys.exit('sweep_entry.py: MIC_CSV environment variable is required')
if not os.path.isfile(csv_path):
    sys.exit(f'sweep_entry.py: MIC_CSV does not exist: {csv_path}')

T.MIC_CSV_PATH = os.path.abspath(csv_path)
T.MIC_LOGS_DIR = os.environ.get('MIC_LOGS_DIR', T.MIC_LOGS_DIR)

print(f'[sweep_entry] dataset  : {T.MIC_CSV_PATH}', flush=True)
print(f'[sweep_entry] logs dir : {T.MIC_LOGS_DIR}', flush=True)

if __name__ == '__main__':
    T.main()
