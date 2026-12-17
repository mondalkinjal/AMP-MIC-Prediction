# AMP MIC prediction

Code for dataset preparation, MIC prediction, and SAE interpretation. Run each step from its script directory under `dataset_analysis/database_scraping`. Adapt Zaratan paths, SLURM settings, and Conda environments (`regression_updated` and `ESMC_BioHub`) to your system. SAE training uses SAE Lens 6.39.0.

1. **Data** (`mic_pipeline`). Install `requirements-data.txt`, then run `fetch_sources.py`, `build_dataset.py`, and `validate.py`. The historical `Ecoli_MIC_censored.csv` retains all observations and is called **Uncensored** in the paper.
2. **MIC models** (`mic_sweeps`). In `encoder_baselines`, run `download_encoders.py`, then submit `run_baselines_v2.sh` and `run_e2e_all.sh`. In `rnc_multi`, submit `run_rnc_sweep.sh`. The selected encoder is BioHub ESM-C 300M (MLM weight 0.1, temperature 1.0, learning rate 0.0001).
3. **SAEs and surrogates** (`mic_sweeps/biohub300_sae`). Run these commands from this directory in order. The surrogate jobs read the cached embeddings and trained SAE checkpoints from disk. Each job sources `env.sh`, which sets `ESMC_DIR` to the bundled [shared code](regression_gdl/esm-AxP-GDL/models/esmc_contrastive). Set `CONDA_SH` if Conda is not initialized.

```bash
a=archive_superseded_code
mkdir -p logs
sbatch --wait "$a/00_cache_activations.sh"
n=$(python3 "$a/make_hp_grid.py" --stage 3)
sbatch --wait --array="1-${n}%6" \
  --export=ALL,GRID=hp_sweep/configs_stage3.tsv,STAGE=stage3,STEPS=300000 \
  "$a/run_hp_sweep.sh"
python3 hp_report.py --stages stage3 --out-prefix hp_sweep/hp_sweep_results_stage3
python3 make_surrogate_grid.py
sbatch --wait --array=1-104 run_stage3_surrogate.sh
sbatch --wait --array=105-144 --mem=340000 -t 24:00:00 run_stage3_surrogate.sh
python3 stage3_score_report.py
bash submit_post_sweep.sh
```

After the SAE jobs finish, run `cluster_gated_features.sh`, `make_table4_groups.sh`, and `make_feature_tables_minimal.py` for the feature tables. Use `paper_analysis` for the PCA figure and supplementary table, and `plot_parity_review.py --xerr` for the parity figure.
