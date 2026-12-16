#!/usr/bin/env python3
"""Generate multi-encoder, val-selected copies of the Rank-n-Contrast trainer.

The originals under esmc_contrastive/ are NEVER modified — the published sweep,
the e2e ablation and the SAE arms all depend on them byte-for-byte. This script
reads them, applies an explicit list of replacements, asserts every one matched
exactly once, and writes copies here. Run it with --diff to audit what changed.

    python3 make_rnc_multi.py            # write the copies
    python3 make_rnc_multi.py --diff     # write and print a unified diff

Three kinds of change, and nothing else:

1. ENCODER PATH. The originals hardcode ESMplusplus_large in two places
   (train_rank_n_contrast.py and cse/models_rank_n_contrast.py). Both become
   os.environ["RNC_INIT"], which is what makes a sweep over 8 encoders possible.

2. PROBE SELECTS ON VALIDATION, NOT TEST. The original probe fits the head on
   train, early-stops it on val, then scores TEST — and overwrites
   best_checkpoint/ on best test R2. That is the selection leak measured at
   +0.0224 R2 earlier in this study. Here the probe scores VAL, best_checkpoint/
   tracks best val-probe R2, and the test split is never embedded at all during
   training (X_test/y_test are set to None so a regression cannot silently
   reintroduce it). Test is scored exactly once, later, by the downstream probe.

3. PROBE HEAD IS THE CORRECTED ONE. The original probe head uses plain Adam with
   weight_decay=5e-4 for 499 epochs, which underfits badly — it is the head that
   produced the spurious 0.4156 stock baseline, and it depresses arms unequally.
   Selecting a winning config with a broken probe would defeat the point, so the
   head is AdamW wd 0.01 / 300 epochs, matching frozen_probe.py.

Consequence of (2) and (3): results from this sweep are NOT directly comparable
to the numbers in mic_sweeps/censored/. Different selection split and a
different probe head. That is intended.

Note on (2): the head is early-stopped on val loss and then scored on val, so the
probe R2 is mildly optimistic in absolute terms. The bias is common to every
config and every arm, so it does not distort the ranking, which is all this
number is used for.
"""
import argparse
import difflib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = ("/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/regression_gdl/"
       "esm-AxP-GDL/models/esmc_contrastive")

ENV_READ = 'os.environ["RNC_INIT"]'

JOBS = [
    # (source file, dest file, [(old, new, expected_count), ...])

    # Copied verbatim. rnc_sweep_entry.py puts only this directory on sys.path,
    # so the `cse.` package prefix does not resolve here — the copies import it
    # flat, the same way they import models_rnc_multi/trainers_rnc_multi.
    (os.path.join(SRC, "cse", "mic_label_scale.py"),
     os.path.join(HERE, "mic_label_scale.py"),
     []),

    (os.path.join(SRC, "train_rank_n_contrast.py"),
     os.path.join(HERE, "train_rnc_multi.py"),
     [
         ("from cse.models_rank_n_contrast import CL",
          "from models_rnc_multi import CL", 1),
         ("from cse.trainers_rank_n_contrast import CLTrainer",
          "from trainers_rnc_multi import CLTrainer", 1),
         ("from cse.trainers_rank_n_contrast import load_mic_data",
          "from trainers_rnc_multi import load_mic_data", 1),
         ('    model_name="/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/'
          'regression_gdl/esm-AxP-GDL/models/esmc_contrastive/ESMplusplus_large"',
          f'    model_name = {ENV_READ}  # PATCH: was hardcoded ESMplusplus_large', 1),
     ]),

    (os.path.join(SRC, "cse", "models_rank_n_contrast.py"),
     os.path.join(HERE, "models_rnc_multi.py"),
     [
         ('        self.model_name="/home/kinjal14/scratch.energybio/AMP_Discovery/'
          'regression_gdl/esm-AxP-GDL/models/esmc_contrastive/ESMplusplus_large"',
          f'        self.model_name = {ENV_READ}  # PATCH: was hardcoded ESMplusplus_large', 1),
         # ESM2's EsmForMaskedLM returns MaskedLMOutput, which carries logits and
         # hidden_states but no last_hidden_state. ESM++ and ESM-C both expose
         # last_hidden_state, which is why the original never needed this.
         # cl_forward already calls the encoder with output_hidden_states=True.
         ("        last_hidden = outputs.last_hidden_state",
          "        last_hidden = getattr(outputs, 'last_hidden_state', None)  # PATCH: ESM2\n"
          "        if last_hidden is None:\n"
          "            last_hidden = outputs.hidden_states[-1]", 1),
     ]),

    (os.path.join(SRC, "cse", "trainers_rank_n_contrast.py"),
     os.path.join(HERE, "trainers_rnc_multi.py"),
     [
         ("from cse.mic_label_scale import (",
          "from mic_label_scale import (  # PATCH: vendored flat, no cse package here", 1),
         # --- probe embeddings must work for ESM2 too (see Pooler patch) ---
         ("            outputs = self.model.mlm_ESM(**inputs)",
          "            outputs = self.model.mlm_ESM(**inputs, output_hidden_states=True)"
          "  # PATCH: ESM2 needs hidden_states", 1),
         ("            emb     = outputs.last_hidden_state[:, 0]",
          "            _h = getattr(outputs, 'last_hidden_state', None)  # PATCH: ESM2\n"
          "            if _h is None:\n"
          "                _h = outputs.hidden_states[-1]\n"
          "            emb     = _h[:, 0]", 1),
         # --- test split is never touched during training ---
         ("        X_test  = self._get_cls_embs(test_df['sequence'].tolist())",
          "        X_test  = None  # PATCH: test is never embedded during training", 1),
         ("        y_test  = test_df['activity'].values.astype(np.float32)",
          "        y_test  = None  # PATCH: test labels are never read during training", 1),
         # --- probe scores VAL ---
         ("            test_preds = regressor(torch.FloatTensor(X_test).to(device))"
          ".squeeze().cpu().numpy()",
          "            val_preds = regressor(torch.FloatTensor(X_val).to(device))"
          ".squeeze().cpu().numpy()  # PATCH: was X_test", 1),
         # One call now computes the whole metric dict, in -log10(MIC/uM), so
         # only the split it is handed needs redirecting.
         ("        m = regression_metrics(y_test, test_preds, self.mic_scaler)",
          "        m = regression_metrics(y_val, val_preds, self.mic_scaler)"
          "  # PATCH: was y_test", 1),
         # --- corrected probe head ---
         ("        optimizer = torch.optim.Adam(regressor.parameters(), lr=0.001, "
          "weight_decay=5e-4)",
          "        optimizer = torch.optim.AdamW(regressor.parameters(), lr=0.001, "
          "weight_decay=0.01)  # PATCH: was Adam wd 5e-4 (underfits)", 1),
         ("            for reg_epoch in range(1, 500):",
          "            for reg_epoch in range(1, 301):  # PATCH: was 500", 1),
         # --- probe ONCE, on the best-val-loss weights ---
         # The original probes on every val-loss improvement (9-20 times per
         # config, ~1.4 min each) and relies on the LAST entry being the
         # best-val-loss epoch. Selecting the max over those calls — which an
         # earlier version of this patch did — inflates R2 by ~+0.024 on average
         # and up to +0.057, larger than the 0.036 spread between configs, so the
         # inflation dominates the ranking. Cache the weights instead and probe
         # once at the end: same answer the original intended, ~64% cheaper, and
         # no max-over-draws bias.
         ('                    f"Running regression probe...",\n'
          '                    flush=True,\n'
          '                )\n'
          '                best_val_loss = avg_val_loss\n'
          '                self.run_domain_evaluation(epoch)',
          '                    f"Caching weights; probe runs once after training.",\n'
          '                    flush=True,\n'
          '                )\n'
          '                best_val_loss = avg_val_loss\n'
          '                self._best_val_epoch = epoch  # PATCH: probe deferred\n'
          '                self._best_val_state = {k: v.detach().cpu().clone()\n'
          '                                        for k, v in '
          'self.model.mlm_ESM.state_dict().items()}', 1),
         ("        # R² history summary",
          "        # PATCH: the single probe, on the restored best-val-loss weights.\n"
          "        if getattr(self, '_best_val_state', None) is not None:\n"
          "            print(f\"\\n[*] Restoring best-val-loss weights (epoch \"\n"
          "                  f\"{self._best_val_epoch}) and probing once.\", flush=True)\n"
          "            _dev = next(self.model.mlm_ESM.parameters()).device\n"
          "            self.model.mlm_ESM.load_state_dict(\n"
          "                {k: v.to(_dev) for k, v in self._best_val_state.items()})\n"
          "            # Force the save: this checkpoint is the selected model for this\n"
          "            # config even if contrastive training scored below the stock\n"
          "            # pre-training baseline, which would otherwise win the max.\n"
          "            self.best_probe_r2 = float('-inf')\n"
          "            self.run_domain_evaluation(self._best_val_epoch)\n"
          "\n"
          "        # R² history summary", 1),
         # --- labels ---
         ("  Regression Probe [-log10 MIC] — R²=",
          "  Regression Probe (VAL) [-log10 MIC] — R²=", 1),
         ("  [*] New best test R²=", "  [*] New best VAL probe R²=", 1),
         ("            'best_by_test_r2': best_by_r2,",
          "            'best_by_val_probe_r2': best_by_r2,  # PATCH: val, not test", 1),
     ]),
]

# models_rnc_multi.py reads os.environ but the original never imported os.
PREPEND = {os.path.join(HERE, "models_rnc_multi.py"): "import os  # PATCH: for RNC_INIT\n"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diff", action="store_true", help="print a unified diff")
    args = ap.parse_args()

    os.makedirs(HERE, exist_ok=True)
    ok = True
    for src_path, dst_path, repls in JOBS:
        if not os.path.isfile(src_path):
            print(f"FAIL  missing source: {src_path}")
            ok = False
            continue
        original = open(src_path).read()
        patched = original
        for old, new, n_expected in repls:
            n = patched.count(old)
            if n != n_expected:
                print(f"FAIL  {os.path.basename(src_path)}: expected {n_expected} "
                      f"occurrence(s), found {n}, of:\n      {old[:100]!r}")
                ok = False
                continue
            patched = patched.replace(old, new)
        if dst_path in PREPEND:
            patched = PREPEND[dst_path] + patched
        if not ok:
            continue
        with open(dst_path, "w") as f:
            f.write(patched)
        n_changed = sum(1 for a, b in zip(original.splitlines(), patched.splitlines()) if a != b)
        print(f"PASS  {os.path.basename(src_path)} -> {os.path.basename(dst_path)} "
              f"({len(repls)} replacement(s))")
        if args.diff:
            for line in difflib.unified_diff(
                    original.splitlines(), patched.splitlines(),
                    fromfile=f"orig/{os.path.basename(src_path)}",
                    tofile=f"rnc_multi/{os.path.basename(dst_path)}", lineterm="", n=1):
                print("    " + line)

    # The originals must be untouched. Cheap to assert, catastrophic to get wrong.
    print("\n--- originals unchanged check ---")
    for src_path, _, _ in JOBS:
        print(f"  {os.path.basename(src_path)}: mtime {os.path.getmtime(src_path):.0f} "
              f"size {os.path.getsize(src_path)}")

    print("\n" + ("GENERATED OK" if ok else "GENERATION FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
