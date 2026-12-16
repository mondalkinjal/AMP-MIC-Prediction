#!/usr/bin/env python3
"""The SAE selection rule, in one place and importable without torch.

sae_train_cached.py (which writes the metrics), make_hp_grid.py (which anchors
the stage-2 grid on the stage-1 winner) and hp_report.py (which reports and
installs) all rank configs, and all three must rank them the same way -- so the
rule lives here rather than being restated three times. Kept free of heavy
imports so the grid builder and the report can run on a login node without
loading torch.

The rule, fixed before the sweep ran:

  primary     val ridge-probe R2 from the SAE codes to activity. This is the
              SAE's job -- keep what the encoder knew about MIC, in a sparse
              basis -- so it is what selection optimises.
  constraint  val explained variance >= EV_FLOOR. A code that does not
              reconstruct the activation is not a decomposition of it, and
              stages 4-7 would be fitting surrogates to an artefact. Configs
              under the floor sort below every config over it, however well
              they probe.
  tie-break   probe R2 differences below R2_TIE_WIDTH are noise, so ties go to
              the config with the smaller dead fraction -- more surviving
              features means more of the dictionary is available to the
              downstream motif and physicochemical surrogates.

Test-split numbers are computed for reporting and never enter this function.
"""

EV_FLOOR = 0.99
R2_TIE_WIDTH = 0.005


def selection_key(m):
    """Sort key over a metrics.json dict; `max(rows, key=selection_key)` wins."""
    faithful = m["val"]["explained_variance"] >= EV_FLOOR
    return (faithful,
            round(m["probe"]["val_r2"] / R2_TIE_WIDTH),
            -m["dictionary"]["dead_frac"])
