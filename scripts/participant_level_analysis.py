"""
Participant-level Top-k accuracy with bootstrap confidence intervals.

Recomputes, for every shared user of every run, the Top-k outcome of each model with the same 
ranking used for Table 3:
  - PPG (SNN / XGB):  as in test_per_session_evaluation.py
  - Attributes:       min(k / N_ai, 1), Equation (2), as in static_attributes_assessment_top_*.py
  - Attr. + PPG:      as in static_attributes_assessment_top_w_model.py (Algorithm 1)

Each participant is a target in several runs, and all targets of a run share the same group
assignment, trained model and candidate pool. Uncertainty is therefore estimated with a two-way
(pigeonhole) bootstrap that resamples participants and runs independently (Owen, 2007).
"""

import re
from typing import Dict, List

import numpy as np
import pandas as pd

smk = snakemake
tops: List[int] = smk.params.tops
attributes: List[str] = smk.params.attributes
n_boot: int = smk.params.n_boot
demographics_path: str = smk.input.demographics
rng = np.random.default_rng(smk.params.seed)


def run_id(path: str) -> tuple:
    m = re.search(r'seed_(\d+)_fold_(\d+)_', path)
    return int(m.group(1)), int(m.group(2))


preds = {label: {run_id(p): p for p in smk.input[key]} for key, label in [('snn', 'SNN'), ('xgb', 'XGB')]}
assert preds['SNN'].keys() == preds['XGB'].keys()

df_demographics = pd.read_csv(demographics_path)
df_demographics['participant_id'] = df_demographics['participant_id'].astype(str)
attr_key: Dict[str, tuple] = {row['participant_id']: tuple(row[a] for a in attributes)
                              for _, row in df_demographics.iterrows()}


def load_user_pairs(path: str) -> pd.DataFrame:
    """Aggregate window-level predictions per user pair, as in the pipeline scripts."""
    # Read in chunks to keep memory low: the mean per user pair is accumulated as sum / count
    cols = ['distance', 'predicted', 'label']
    sums, counts = [], []
    for chunk in pd.read_csv(path, usecols=['user_1', 'user_2'] + cols,
                             dtype={'user_1': str, 'user_2': str}, chunksize=5_000_000):
        g = chunk.groupby(['user_1', 'user_2'])[cols]
        sums.append(g.sum())
        counts.append(g.size())
    total = pd.concat(sums).groupby(level=[0, 1]).sum()
    n = pd.concat(counts).groupby(level=[0, 1]).sum()
    return total.div(n, axis=0).reset_index()


# ---- Per-run, per-participant outcomes ------------------------------------------------------
rows = []
for seed_n, fold_n in sorted(preds['SNN']):
    attr_done = False
    for label in ['SNN', 'XGB']:
        path = preds[label][(seed_n, fold_n)]
        df = load_user_pairs(path)
        users_B = df['user_2'].unique()
        for user in df[df['label'] == 1]['user_1'].unique():
            ranking = df[df['user_1'] == user].sort_values(
                by=['predicted', 'distance'], ascending=[False, True])['user_2'].tolist()
            filtered = [u for u in ranking if attr_key[u] == attr_key[user]]
            # n_B: candidate-pool size (users of dataset B with data in this run)
            base = {'participant': user, 'Seed_n': seed_n, 'Fold_n': fold_n, 'n_B': len(users_B)}
            rows.append({**base, 'Model': f'PPG ({label})',
                         **{f'Top_{k}': int(user in ranking[:k]) for k in tops}})
            rows.append({**base, 'Model': f'Attr. + PPG ({label})',
                         **{f'Top_{k}': int(user in filtered[:k]) for k in tops}})
            if not attr_done:
                n_same = sum(attr_key[u] == attr_key[user] for u in users_B)
                rows.append({**base, 'Model': 'Attributes',
                             **{f'Top_{k}': min(k / n_same, 1) for k in tops}})
        attr_done = True
df_runs = pd.DataFrame(rows)
top_cols = [f'Top_{k}' for k in tops]
model_order = ['PPG (SNN)', 'PPG (XGB)', 'Attributes', 'Attr. + PPG (SNN)', 'Attr. + PPG (XGB)']
df_runs.to_csv(smk.output.per_run, index=False)

# ---- Per-participant outcomes (averaged over the runs in which each participant is a target) --
grouped = df_runs.groupby(['Model', 'participant'])
df_part = grouped[top_cols].mean()
df_part['n_runs'] = grouped.size()
df_part = df_part.reset_index()
df_part.to_csv(smk.output.per_participant, index=False)

# ---- Two-way (participant x run) bootstrap -------------------------------------------------
df_runs['run'] = df_runs['Seed_n'].astype(str) + '_' + df_runs['Fold_n'].astype(str)
participants = sorted(df_runs['participant'].unique())
runs = sorted(df_runs['run'].unique())
n_p, n_r = len(participants), len(runs)
# Same resampled rows and columns for every model and comparison
boot_rows = rng.integers(0, n_p, size=(n_boot, n_p))
boot_cols = rng.integers(0, n_r, size=(n_boot, n_r))


def cells(model: str, col: str) -> np.ndarray:
    """Participant x run matrix of outcomes (NaN where the participant is not a target)."""
    m = df_runs[df_runs['Model'] == model].pivot(index='participant', columns='run', values=col)
    return m.reindex(index=participants, columns=runs).to_numpy(dtype=float)


def estimate_ci(matrix: np.ndarray) -> tuple:
    """Mean over non-empty cells and 95% two-way bootstrap CI."""
    boot = matrix[boot_rows[:, :, None], boot_cols[:, None, :]]  # n_boot x n_p x n_r
    filled = np.isfinite(boot).sum(axis=(1, 2))
    means = np.nansum(boot, axis=(1, 2))[filled > 0] / filled[filled > 0]
    lo, hi = np.percentile(means, [2.5, 97.5])
    return np.nanmean(matrix), lo, hi


# ---- Per-model summary ----------------------------------------------------------------------
rows = []
for model in model_order:
    for col in top_cols:
        mean, lo, hi = estimate_ci(cells(model, col))
        rows.append({'Model': model, 'Top': col, 'Mean': mean, 'CI_low': lo, 'CI_high': hi,
                     'n_participants': n_p, 'n_runs': n_r})
df_summary = pd.DataFrame(rows)
df_summary.to_csv(smk.output.summary, index=False)

# ---- Paired comparisons ---------------------------------------------------------------------
comparisons = [('Attr. + PPG (SNN)', 'Attributes'), ('Attr. + PPG (XGB)', 'Attributes'),
               ('Attr. + PPG (SNN)', 'PPG (SNN)'), ('Attr. + PPG (XGB)', 'PPG (XGB)')]
rows = []
for model, reference in comparisons:
    for col in top_cols:
        mean, lo, hi = estimate_ci(cells(model, col) - cells(reference, col))
        # Participants whose average outcome improves / worsens (descriptive)
        d_part = (df_part[df_part['Model'] == model].set_index('participant')[col] -
                  df_part[df_part['Model'] == reference].set_index('participant')[col])
        rows.append({'Model': model, 'Reference': reference, 'Top': col,
                     'Diff_pp': 100 * mean, 'CI_low_pp': 100 * lo, 'CI_high_pp': 100 * hi,
                     'n_better': int((d_part > 0).sum()), 'n_worse': int((d_part < 0).sum()),
                     'n_participants': n_p, 'n_runs': n_r})
df_paired = pd.DataFrame(rows)
df_paired.to_csv(smk.output.paired, index=False)

# ---- LaTeX tables ---------------------------------------------------------------------------
fmt = df_summary.assign(Value=lambda x: x['Mean'].map('{:.2f}'.format) + ' [' +
                        x['CI_low'].map('{:.2f}'.format) + ', ' + x['CI_high'].map('{:.2f}'.format) + ']')
fmt.pivot(index='Model', columns='Top', values='Value').loc[model_order, top_cols].to_latex(
    smk.output.summary_latex, escape=False)

fmt = df_paired.assign(Value=lambda x: x['Diff_pp'].map('{:.0f}'.format) + ' [' +
                       x['CI_low_pp'].map('{:.0f}'.format) + ', ' + x['CI_high_pp'].map('{:.0f}'.format) + ']',
                       Comparison=lambda x: x['Model'] + ' vs ' + x['Reference'])
fmt.pivot(index='Comparison', columns='Top', values='Value')[top_cols].to_latex(
    smk.output.paired_latex, escape=False)

print(f'\nParticipants: {n_p}, runs: {n_r}')
print(df_paired[df_paired['Top'] == 'Top_1'][['Model', 'Reference', 'Diff_pp', 'CI_low_pp', 'CI_high_pp',
                                              'n_better', 'n_worse']].round(1).to_string(index=False))
