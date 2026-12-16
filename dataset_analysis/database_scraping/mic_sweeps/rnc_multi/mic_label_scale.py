"""The MIC label space, and every metric computed in it.

Single source of truth for both trees that score MIC regression — the contrastive
trainers here and the baseline/e2e harnesses under
dataset_analysis/database_scraping/mic_sweeps/encoder_baselines. Kept in its own
module, free of torch/transformers, so tooling that only needs to reason about
units (rescore_neglog10.py) can import it without loading a deep-learning stack.

The `activity` column of the MIC CSVs is NOT -log10 MIC. build_dataset.py
(mic_pipeline/build_dataset.py:252) min-max squashes it onto [0, 1]:

    activity = (-log10(MIC_uM) - lo) / (hi - lo)

and pickles {min: lo, max: hi} beside the CSV. Errors reported in that space are
in units of "fraction of this dataset's dynamic range" — not interpretable, and
not comparable between the censored and uncensored builds, whose spans differ
(7.408 vs 6.837 log units). So metrics are computed after mapping both sides
back to -log10(MIC/uM).

That map is affine with positive scale, which fixes exactly what moves:

    R2, PCC     invariant
    MSE         x span**2
    RMSE, MAE   x span

Two consequences worth stating, because they are what make the change cheap.
Every previously reported R2 and PCC still stands unchanged. And any selection
rule built on val MSE or test R2 picks the same epoch as before, so switching
units re-describes existing runs rather than invalidating them.
"""
import pickle
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error, r2_score

NEG_LOG10_UNITS = 'neg_log10_mic_uM'


def resolve_mic_scaler(csv_file_path: str, scaler_path: Optional[str] = None) -> Dict:
    """Load the min-max scaler build_dataset.py wrote next to a MIC CSV.

    Convention is `scaler_<csv stem>.pkl` in the CSV's own directory, e.g.
    Ecoli_MIC_censored.csv -> scaler_Ecoli_MIC_censored.pkl.

    This raises rather than falling back to span=1.0 on a missing or unexpected
    file. A silent fallback would emit numbers that look like log units but are
    still the squashed ones, which is the exact failure this module exists to
    remove.
    """
    csv_path = Path(csv_file_path)
    path = Path(scaler_path) if scaler_path else csv_path.with_name(f'scaler_{csv_path.stem}.pkl')
    if not path.is_file():
        raise FileNotFoundError(
            f"no MIC scaler for {csv_path.name}: expected {path}. Metrics cannot be "
            f"put in -log10 units without the (min, max) used to squash the labels."
        )
    with open(path, 'rb') as fh:
        sc = pickle.load(fh)

    if isinstance(sc, dict):
        if sc.get('kind') != 'minmax_on_neg_log10_uM':
            raise ValueError(
                f"{path} is not a minmax_on_neg_log10_uM scaler: kind={sc.get('kind')!r}")
        lo, hi = float(sc['min']), float(sc['max'])
    elif hasattr(sc, 'data_min_') and hasattr(sc, 'data_max_'):
        # Legacy form: a bare sklearn MinMaxScaler fitted on -log10(MIC/uM),
        # as pickled for the Ecoli_all_sources_partition3 build. Only the default
        # feature_range gives activity = (x - lo) / (hi - lo); anything else means
        # a different squash and the arithmetic below would be wrong.
        if tuple(getattr(sc, 'feature_range', (0, 1))) != (0, 1):
            raise ValueError(f"{path}: MinMaxScaler feature_range is "
                             f"{sc.feature_range}, expected (0, 1)")
        lo, hi = float(np.ravel(sc.data_min_)[0]), float(np.ravel(sc.data_max_)[0])
    else:
        raise ValueError(f"{path}: unrecognised scaler object of type {type(sc).__name__}")

    span = hi - lo
    if not span > 0:
        raise ValueError(f"{path} has non-positive span {span}")
    return {'min': lo, 'max': hi, 'span': span, 'path': str(path), 'units': NEG_LOG10_UNITS}


def to_neg_log10(activity, scaler: Dict) -> np.ndarray:
    """Undo the min-max squash: scaled activity -> -log10(MIC / uM)."""
    return np.asarray(activity, dtype=np.float64) * scaler['span'] + scaler['min']


def regression_metrics(y_true, y_pred, scaler: Dict) -> Dict:
    """Regression metrics in -log10(MIC/uM).

    R2/PCC are computed on the mapped values purely so the whole dict comes from
    one code path; being affine-invariant they equal the squashed-space values.
    `scaled` keeps those squashed-space numbers so a run can still be checked
    against the tables produced before this change.

    Values are cast to native Python float — numpy float32 is not
    JSON-serializable and these dicts go straight to results.json.
    """
    t = to_neg_log10(y_true, scaler)
    p = to_neg_log10(y_pred, scaler)
    abs_err = np.abs(t - p)
    mse = float(mean_squared_error(t, p))
    mse_scaled = float(mean_squared_error(np.asarray(y_true, dtype=np.float64),
                                          np.asarray(y_pred, dtype=np.float64)))
    return {
        'R2': float(r2_score(t, p)),
        'PCC': float(pearsonr(t, p)[0]),
        'MSE': mse,
        'RMSE': float(np.sqrt(mse)),
        'MAE': float(abs_err.mean()),
        # An error of e log units is a 10**e fold error in uM. The median is the
        # honest summary here: fold errors are heavy-tailed, so the mean is
        # dragged around by a handful of badly-missed peptides.
        'median_fold_error': float(10.0 ** float(np.median(abs_err))),
        'units': NEG_LOG10_UNITS,
        'label_span_log10': scaler['span'],
        'scaled': {'MSE': mse_scaled, 'RMSE': float(np.sqrt(mse_scaled))},
    }
