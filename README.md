# Antimicrobial peptide MIC prediction

Research code for *Interpretable Antimicrobial Peptide Activity Prediction for E. Coli Using Contrastive Regression and Sparse Autoencoders*. The workflow builds an experimental MIC dataset, fits and evaluates protein language model regressors, trains JumpReLU sparse autoencoders on refined embeddings, and fits motif and physicochemical surrogate regressors for the learned features.

## Workflow

| Step | Code and entry points |
| --- | --- |
| Acquire and prepare the MIC data | [mic_pipeline](dataset_analysis/database_scraping/mic_pipeline): `fetch_sources.py`, `build_dataset.py`, `validate.py` |
| Fit frozen and fully fine-tuned baselines | [encoder_baselines](dataset_analysis/database_scraping/mic_sweeps/encoder_baselines): `download_encoders.py`, `run_baselines_v2.sh`, `run_e2e_all.sh` |
| Refine encoders with Rank-N-Contrast and masked language modeling | [rnc_multi](dataset_analysis/database_scraping/mic_sweeps/rnc_multi): `run_rnc_sweep.sh`, `train_rnc_multi.py`, `run_test_scores.sh`, `dump_test_predictions.py` |
| Cache embeddings and train the SAE grid | [SAE reproduction notes](dataset_analysis/database_scraping/mic_sweeps/biohub300_sae/REPRODUCE_STAGE3.md): `00_cache_activations.sh`, `make_hp_grid.py --stage 3`, `run_hp_sweep.sh` |
| Fit surrogates and select the SAE | [SAE and surrogate workflows](dataset_analysis/database_scraping/mic_sweeps/biohub300_sae): `make_surrogate_grid.py`, `run_stage3_surrogate.sh`, `stage3_surrogate_report.py`, `submit_post_sweep.sh` |
| Inspect and summarize results | [paper_analysis](dataset_analysis/database_scraping/mic_sweeps/paper_analysis) and the [Figure 2 plot script](dataset_analysis/database_scraping/mic_sweeps/manuscript_ac_revision/review_all_20261030/plot_parity_review.py) |

The shared [model and surrogate implementations](regression_gdl/esm-AxP-GDL/models/esmc_contrastive) include feature preparation, motif enrichment, physicochemical ridge regression, and the pooled analyses. The SAE workflow still calls several training utilities in `archive_superseded_code/`. The required utilities are included at their original relative paths.

## Running the code

Start with Python and the input pipeline dependencies:

```bash
python -m pip install -r requirements-data.txt
cd dataset_analysis/database_scraping/mic_pipeline
python fetch_sources.py
python build_dataset.py
python validate.py
```

Source databases can change. The fetch script obtains the files available at run time, so a new download may differ from the manuscript snapshot. The dataset filenames retain the historical pipeline convention. `Ecoli_MIC_uncensored.csv` contains 7,222 sequences with exact measurements only and corresponds to **Censored** in the manuscript. `Ecoli_MIC_censored.csv` contains 10,415 sequences including bounds or ranges and corresponds to **Uncensored** in the manuscript.

The training launchers are the original SLURM jobs and include Zaratan paths, resource requests, module names, and Conda environment names. Review these settings for your cluster before submitting. The encoder jobs require PyTorch, Transformers, NumPy, pandas, scikit-learn, SciPy, and the encoder snapshots identified by `arms.tsv`. Follow the encoder README for the separate Transformers setups. The SAE jobs use SAE Lens 6.39.0, and the analysis code also uses Biopython, Matplotlib, Seaborn and SHAP. Checkpoints, source database downloads, experiment outputs and manuscript drafts are not included.

The Rank-N-Contrast launcher includes two additional ESM++ controls. The manuscript comparison uses the four ESM-2 arms and two BioHub ESM-C arms. The selected ESM-C 300M checkpoint uses MLM weight 0.1, temperature 1.0, and learning rate 0.0001.

The archived stage 3 run metadata record **300,000 steps** for all 144 SAE runs, including the selected model. The manuscript currently says **30,000**. The bundled run instructions retain the recorded 300,000 step setting.
