# Snakemake Rules Reference

This document provides a concise reference for the most important rules in the Snakefile (out of 179 total). Rules follow the 7-stage pipeline outlined in the README.

---

## Pipeline Overview

| Stage | Key Rules | Purpose |
|-------|-----------|---------|
| 1️⃣ **Data Preparation** | `clean_and_select_events`, `add_window_id`, `pivot_file`, `concat_files_users`, `split_groups_and_dates_scenarios`, `create_pairs_*` | Segment and preprocess PPG signals; generate train/test pairs |
| 2️⃣ **CNN Path** | `create_training`, `create_test` | Build datasets for CNN on raw signals |
| 3️⃣ **XGBoost Path** | `extract_features_training`, `extract_features_test` | Extract time/frequency features for XGBoost |
| 4️⃣ **Model Training** | `training_CNN`, `training_ML` | Train the respective model |
| 5️⃣ **Test Evaluation** | `test_CNN`, `test_ML`, `test_per_session_*`, `compute_evaluation_metrics_*` | Generate predictions and compute metrics |
| 6️⃣ **Aggregate Metrics** | `concat_evaluation_metrics_*`, `evaluation_metrics_per_session_*` | Merge results across folds/seeds |
| 7️⃣ **Final Output** | `evaluation_metrics_*`, `plot_*` | Export CSV/LaTeX tables and plots |

---

## LAUREATE Dataset Rules

**Stage 1: Data Preparation**
- `clean_and_select_events` — Filter event data and align with E4 sensor readings
- `add_window_id` — Segment signals into fixed windows
- `pivot_file` / `standardize_pivot_file` — Reshape and normalize data
- `concat_files_users` — Create unified dataset
- `split_groups_and_dates_scenarios` — Generate train/test splits
- `create_pairs_training` / `create_pairs_test` — Generate genuine/impostor pairs

**Stage 2-3: Model Preparation**
- `create_training` / `create_test` — Build datasets from pairs and signals
- `extract_features_training` / `extract_features_test` — Extract features for XGBoost

**Stage 4: Model Training**
- `training_CNN` — Train CNN on raw PPG signals
- `training_ML` — Train XGBoost on features

**Stage 5: Evaluation**
- `test_CNN` / `test_ML` — Generate predictions on test set
- `test_per_session_CNN` / `test_per_session_ML` — Predict on all session samples
- `compute_evaluation_metrics_per_session_CNN_all_pairs` / `...ML` — Compute session-level metrics
- `compute_evaluation_metrics_per_window_CNN` / `...ML` — Compute window-level metrics
- `compute_confusion_matrix_CNN_all_pairs` — Build confusion matrices
- `plot_aggregated_confusion_matrix_all_pairs` — Visualize results

**Stage 6-7: Aggregation & Output**
- `concat_evaluation_metrics_*` — Merge results across seeds/folds
- `evaluation_metrics_per_session_*` → LaTeX/CSV tables
- `evaluation_metrics_per_window_*` → Per-window tables
- `evaluation_metrics_per_pairs_*` → Per-pair tables

**Static Attributes**
- `compute_tops_static_attributes_LAUREATE_CNN` / `..._ML` — Reduce the set of candidate identities by leveraging demographic attributes
- `evaluation_metrics_tops_static_attributes_*` → Generate evaluation metric tables

**Scenario Variants**
- `*_overlap` → Vary participant overlap between datasets
- `*_near` → Datasets A and B kept temporally close
- `*_far` → Datasets A and B kept temporally far apart
- `plot_performance_with_percentage_data` → Compare performance across near and far scenarios under varying data retention percentages
- `*_scenario` → Top-k accuracy (SNN and XGBoost, with and without static attributes) in the near and far scenarios; with 100% of the data the base predictions are reused
- `concat_evaluation_metrics_tops_near_far` / `plot_tops_with_percentage_data` → Compare Top-k accuracy across near and far scenarios under varying data retention percentages

**Participant-level Analysis**
- `participant_level_tops_LAUREATE` / `participant_level_tops_Dryad` — Top-k accuracy per participant, with bootstrap confidence intervals resampling participants and runs

---

## Dryad Dataset Rules

Equivalent structure to LAUREATE with `_Dryad` suffix:

**Stages 1-7:**
- Data preparation: `create_attendance_file_Dryad` → `clean_data_Dryad` → `add_window_id_Dryad` → etc.
- CNN path: `training_CNN_Dryad` → `test_per_session_CNN_Dryad` → `evaluation_metrics_*_Dryad`
- ML path: `training_ML_Dryad` → `test_per_session_ML_Dryad` → `evaluation_metrics_*_Dryad`

---

## Rule Naming Patterns

| Pattern | Meaning |
|---------|---------|
| `...LAUREATE` | LAUREATE dataset |
| `..._Dryad` | Dryad dataset |
| `...CNN` | CNN model |
| `...ML` | XGBoost model |
| `create_...` | Data creation |
| `training_...` | Model training |
| `test_...` | Model inference |
| `compute_...` | Metric computation |
| `evaluation_...` | Final table generation |
| `plot_...` | Visualization |
| `concat_...` | Aggregation across folds/seeds |

---

## Visualization

For detailed DAG visualization:
```bash
snakemake --rulegraph | dot -Tpng > simplified_dag.png
snakemake --dag | dot -Tsvg > pipeline_dag.svg
```

For complete rule syntax and parameters, see the [Snakefile](Snakefile).
