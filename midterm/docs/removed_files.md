# Removed files

Files deleted on 2026-11-29 to keep the tree to what the project still uses.
All of them remain in the git history; the last commit that contains them is `1a87efc`
(`git show 1a87efc:<path>` prints a file as it was).
Older records such as `docs/HANDOFF.md` still mention some of these paths.

## Abandoned TensorFlow route

The first attempt ran the TensorFlow 2 reference implementation on Kaggle and was stopped when the isolated TensorFlow process could not see the GPUs.
The project then switched to the PyTorch port.

| Path | What it was |
|---|---|
| `notebooks/kaggle_dreamer_v1_midterm_pilot.ipynb` | First TensorFlow pilot notebook |
| `notebooks/kaggle_dreamer_v1_tf215_recovery_pilot.ipynb` | TensorFlow 2.15 recovery notebook |
| `scripts/kaggle_pilot.py` | Runner used by both TensorFlow notebooks |
| `scripts/build_tf215_notebook.py` | Generator of the recovery notebook |
| `docs/kaggle_tf215_recovery_2026-10-23.md` | Record of the recovery attempt |
| `docs/kaggle_legacy_session_2026-10-23.md` | Record of the earlier Python 3.13 / Keras 3 failure |

## Superseded copies

| Path | Replaced by |
|---|---|
| `notebooks/kaggle_dreamer_v1_pytorch_cartpole_pilot_e8b9486.ipynb` | `notebooks/kaggle_dreamer_v1_pytorch_cartpole_pilot.ipynb`, which is byte-identical |
| `notebooks/kaggle_dreamer_v1_seed0_long_500k_20261024.ipynb` | `notebooks/kaggle_dreamer_v1_seed0_long_500k_20261024_retry1.ipynb`, the corrected retry |
| `notebooks/kaggle_persistence_probe_20261024.ipynb` | Nothing; a one-off storage check before the overnight run, whose outcome is recorded in `OVERNIGHT_RESULT.md` |
| `output/pdf/dreamer_pixels_midterm_report_100k_baseline.pdf` | `output/pdf/dreamer_pixels_midterm_report.pdf`, the later version of the midterm report |
