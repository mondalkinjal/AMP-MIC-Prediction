#!/usr/bin/env python3
"""Supplementary Table S1: the 208 MIC-gated SAE features with their explanations.

Selects, from the 7,680 latents of the chosen SAE, those with a fitted surrogate
model (6,004 of them) whose activation correlates with log10(MIC) at |r| >= 0.30.
That is exactly the 208 features the paper's biology rests on.

  OPENBLAS_NUM_THREADS=1 python3 14_make_si_gated_table.py
"""
import csv
import os

SRC = ("/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/dataset_analysis/"
       "database_scraping/mic_sweeps/biohub300_sae/minimal_feature_tables")
OUT = ("/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/"
       "6a5cbb1a977a50630fb2f2f0/SI_Table_S1_gated_features.csv")
GATE = 0.30

rows = []
for name in ("main_top15.csv", "supplement_remaining.csv"):
    with open(os.path.join(SRC, name)) as fh:
        rows += list(csv.DictReader(fh))


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


gated = [r for r in rows
         if num(r["r_log10_mic"]) is not None
         and abs(num(r["r_log10_mic"])) >= GATE
         and num(r["ensemble_corr"]) is not None]
gated.sort(key=lambda r: -abs(num(r["r_log10_mic"])))

cols = ["feature_id", "test_active_percentage", "r_log10_mic",
        "motifs", "physicochemical_descriptors", "ensemble_corr"]
with open(OUT, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["rank", "feature_id", "active_pct_test", "r_vs_log10_MIC",
                "motifs_k3_k4_k5", "leading_physicochemical_descriptors",
                "ensemble_surrogate_r"])
    for i, r in enumerate(gated, 1):
        w.writerow([i] + [r[c] for c in cols[1:]] if False else
                   [i, r["feature_id"], f'{num(r["test_active_percentage"]):.2f}',
                    f'{num(r["r_log10_mic"]):.4f}', r["motifs"],
                    r["physicochemical_descriptors"],
                    f'{num(r["ensemble_corr"]):.4f}'])

print(f"{len(rows)} latents read; {len(gated)} pass |r| >= {GATE} with a fitted surrogate")
print(f"wrote {OUT}")
