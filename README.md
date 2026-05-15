# Sleep Stage Classification with XGBoost

Automated sleep stage classification (Wake / N1 / N2 / N3 / REM) from wearable sensor data using XGBoost. The project compares a wearable-only **baseline** model against a **combined** model that additionally incorporates static participant characteristics (age, BMI, AHI, comorbidities, etc.).

## Dataset

- **100 participants**, ~80,190 30-second epochs, 45 temporal sensor features
- Static participant table: age, gender, BMI, AHI, oxygen saturation, arousal index, and binary medical history flags (OSA, snoring, hypertension, diabetes, etc.)
- Class distribution is imbalanced: N2 dominates (~51%), N3 and N1 are rare (~4% and ~10%)

## Pipeline

1. **Preprocessing** (`src/prep_sleep_stage.py`) — loads and inspects temporal (`.parquet`) and static (`.csv`) data
2. **Stratification** — participants are grouped by age band, gender, and sleep disorder category to ensure balanced train/val/test splits
3. **Sliding-window feature engineering** — a 5-epoch (150-second) window is built around each epoch; static features are optionally appended
4. **Sample weighting** — combines per-class balanced weights (with N3 and REM boosted 2.8× and 1.7×) with per-participant fairness weights (2× for underrepresented groups like no-disorder / snoring-only)
5. **Training** — two XGBoost classifiers (multi:softprob):
   - **Baseline**: 1 500 estimators, wearable features only (205 dims)
   - **Combined**: 2 000 estimators, wearable + static features (227 dims)
6. **Evaluation** — macro-F1, accuracy, precision, recall, Cohen's κ, Time-in-Sleep-Stage (TiS), and subgroup breakdowns by age, gender, BMI, AHI, and disorder category

## Key Results (test set, baseline model)

| Stage | Precision | Recall | F1   |
|-------|-----------|--------|------|
| Wake  | 0.56      | 0.52   | 0.54 |
| N1    | 0.22      | 0.21   | 0.21 |
| N2    | 0.63      | 0.53   | 0.57 |
| N3    | 0.18      | 0.25   | 0.21 |
| REM   | 0.16      | 0.31   | 0.21 |

Subgroup analysis shows the model performs better on overweight/normal-AHI participants and drops on younger participants and severe OSA cases.

## Project Layout

| Path | Purpose |
|------|---------|
| `src/` | Python source code and modules |
| `notebooks/sleepXG_classifier.ipynb` | Main XGBoost training + evaluation notebook |
| `notebooks/train_sleep_stage_classifier.ipynb` | Earlier/prototype training notebook |
| `RF/` | Random Forest comparison model and outputs |
| `configs/` | Training/eval configuration files |
| `experiments/` | Experiment metadata and notes |
| `models/` | Saved checkpoints — `baseline_xgb.json`, `combined_xgb.json` (git-ignored) |
| `data/` | Raw/processed data — parquet + CSV (git-ignored) |
| `outputs/` | Per-window-size results: confusion matrices, feature importance, TiS plots, training curves (git-ignored) |
| `scripts/` | CLI scripts for preprocessing/training/eval |
| `logs/` | Run logs (git-ignored) |

## Environment Setup

```bash
conda env create -f environment.yml
conda activate sleep-stage-xg
python -m ipykernel install --user --name sleep-stage-xg --display-name "Python (sleep-stage-xg)"
pre-commit install
```

To add packages and re-export:
```bash
conda env export --from-history > environment.yml
```

## Next Steps

- Tune the combined model hyperparameters to improve N3/REM F1
- Experiment with larger window sizes (currently 5 epochs = 2.5 min)
- Add SHAP explainability for the combined model
- Evaluate inter-participant generalization with leave-one-out CV
