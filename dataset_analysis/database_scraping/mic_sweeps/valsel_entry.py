#!/usr/bin/env python3
"""
Re-run one contrastive config and keep the VAL-SELECTED encoder checkpoint.

Why this exists
---------------
The stock pipeline overwrites best_checkpoint/ whenever the probe's *test* R2
improves:

    cse/trainers_rank_n_contrast.py:275
        if r2 > self.best_probe_r2:          # r2 is the TEST R2
            ... save_pretrained(best_dir)

So the surviving weights are selected using the test set. That is acceptable for
ranking sweep configs against each other, but it makes the checkpoint unusable as
the starting point of an ablation: any downstream arm initialised from it
inherits a test-set-selected encoder, while its baseline arm does not.

The fix
-------
The probe only runs at all when contrastive *validation* loss improves:

    cse/trainers_rank_n_contrast.py:372
        if avg_val_loss < best_val_loss:
            ... self.run_domain_evaluation(epoch)

Therefore, if the save condition is forced true on every probe trigger, the
checkpoint left on disk at the end is the one from the LAST val-loss improvement
— the val-selected epoch — and the test R2 never participates in the choice.
We reset best_probe_r2 to -inf before each probe so the existing save branch
always fires. The original file is never modified.

Environment:
  MIC_CSV        absolute path to the dataset CSV        (required)
  MIC_LOGS_DIR   where the loader writes its audit logs  (optional)

All other CLI arguments pass straight through to the original main().
"""

import os
import sys

ESMC_DIR = ('/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/'
            'regression_gdl/esm-AxP-GDL/models/esmc_contrastive')

sys.path.insert(0, ESMC_DIR)
os.chdir(ESMC_DIR)

import train_rank_n_contrast as T            # noqa: E402
import cse.trainers_rank_n_contrast as TR    # noqa: E402

csv_path = os.environ.get('MIC_CSV')
if not csv_path:
    sys.exit('valsel_entry.py: MIC_CSV environment variable is required')
if not os.path.isfile(csv_path):
    sys.exit(f'valsel_entry.py: MIC_CSV does not exist: {csv_path}')

T.MIC_CSV_PATH = os.path.abspath(csv_path)
T.MIC_LOGS_DIR = os.environ.get('MIC_LOGS_DIR', T.MIC_LOGS_DIR)

_orig_run_domain_evaluation = TR.CLTrainer.run_domain_evaluation


def _valsel_run_domain_evaluation(self, epoch):
    # Force the save branch to fire on every probe trigger. Probes only trigger
    # on val-loss improvement, so the final checkpoint is the val-selected one.
    self.best_probe_r2 = float('-inf')
    return _orig_run_domain_evaluation(self, epoch)


TR.CLTrainer.run_domain_evaluation = _valsel_run_domain_evaluation

print(f'[valsel_entry] dataset  : {T.MIC_CSV_PATH}', flush=True)
print(f'[valsel_entry] logs dir : {T.MIC_LOGS_DIR}', flush=True)
print('[valsel_entry] checkpoint selection: VAL loss (test R2 not used)', flush=True)

if __name__ == '__main__':
    T.main()
