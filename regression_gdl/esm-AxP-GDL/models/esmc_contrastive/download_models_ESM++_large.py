from huggingface_hub import snapshot_download
import os
CACHE_DIR = "/scratch/zt1/project/energybio/user/kinjal14/hf_cache"
os.makedirs(CACHE_DIR, exist_ok=True)
os.chmod(CACHE_DIR, 0o755)

os.environ['HF_HOME'] = CACHE_DIR
os.environ['TRANSFORMERS_CACHE'] = CACHE_DIR

snapshot_download(repo_id="Synthyra/ESMplusplus_large", local_dir="/scratch/zt1/project/energybio/user/kinjal14/AMP_Discovery/regression_gdl/esm-AxP-GDL/models/esmc_contrastive/ESMplusplus_large")
