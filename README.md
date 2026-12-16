# Antimicrobial peptide MIC prediction

1. **Build the dataset.** Install `requirements-data.txt`, then run `fetch_sources.py`, `build_dataset.py`, and `validate.py` in order. The filenames `Ecoli_MIC_uncensored.csv` and `Ecoli_MIC_censored.csv` correspond to **Censored** and **Uncensored** in the paper, respectively. [Data pipeline](dataset_analysis/database_scraping/mic_pipeline)
2. **Train MIC predictors.** Download the encoders, run the frozen and fine-tuned baselines, then run the Rank-N-Contrast sweep. [Baselines](dataset_analysis/database_scraping/mic_sweeps/encoder_baselines) · [Contrastive training](dataset_analysis/database_scraping/mic_sweeps/rnc_multi)
3. **Train sparse autoencoders and fit surrogates.** Cache the selected ESM-C 300M embeddings, train the JumpReLU SAE grid, then fit the motif and physicochemical surrogates. [Run instructions](dataset_analysis/database_scraping/mic_sweeps/biohub300_sae/REPRODUCE_STAGE3.md)
4. **Generate tables and figures.** [Analysis scripts](dataset_analysis/database_scraping/mic_sweeps/paper_analysis)

Adjust the SLURM paths and Conda environments for your cluster before submitting training jobs.
