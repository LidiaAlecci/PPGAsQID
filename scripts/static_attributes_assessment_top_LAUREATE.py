"""
Top-k accuracy of the attribute-only model (Equation 2) for one run (seed, fold) of LAUREATE.

Targets and candidate pool are taken from the test predictions, so that the attribute-only model
is evaluated on exactly the same targets and candidates as the PPG and combined models:
  - targets: the shared users (Group 1) with data in both dataset A and dataset B;
  - candidate pool (n_B): the users of dataset B with data in this run.
Some users assigned to a group have no data in their partition, so n_B and n_AB can be smaller than
the size of the groups. The SNN and XGB predictions of a run contain the same users, so the SNN
predictions are used.
"""

import pandas as pd
from typing import List, Dict, Set, Tuple
from statistics import mean

# Snakemake parameters and inputs
smk = snakemake
demographics_path: str = smk.input.demographics  # Path to participant demographics data
predictions_path: str = smk.input.predictions  # Path to the test predictions of the run
attributes: List[str] = smk.params.attributes  # List of attributes to use
seed_n: int = int(smk.wildcards.seed_n)  # Seed number
fold_n: int = int(smk.wildcards.fold_n)  # Fold number
tops: List[int] = smk.params.tops  # List of top-k thresholds
window_size_sec: int = smk.wildcards.window_size_sec  # Window size in seconds
percentage_data = smk.params.percentage_data  # Percentage of data used
standardization: str = smk.wildcards.standardization  # Standardization status
sensor: str = smk.params.sensor  # Sensor type used for data collection
tops_path: str = smk.output.tops_per_user  # Path to save the output


def users_in_predictions(path: str) -> Tuple[Set[str], Set[str]]:
    """Return (targets, candidate pool) of a prediction file, read in chunks to keep memory low."""
    pairs = []
    for chunk in pd.read_csv(path, usecols=['user_1', 'user_2', 'label'],
                             dtype={'user_1': str, 'user_2': str}, chunksize=5_000_000):
        pairs.append(chunk.drop_duplicates())
    df = pd.concat(pairs).drop_duplicates()
    return set(df[df['label'] == 1]['user_1']), set(df['user_2'])


targets, users_B = users_in_predictions(predictions_path)

df_demographics = pd.read_csv(demographics_path)
attr_key: Dict[str, tuple] = {str(row['participant_id']): tuple(row[a] for a in attributes)
                              for _, row in df_demographics.iterrows()}

top_acc: Dict[str, List[float]] = {}
for top in tops:
    values = []
    for user in sorted(targets):
        # N_ai: users of dataset B with the same attribute values as the target (the target included)
        n_same = sum(attr_key[u] == attr_key[user] for u in users_B)
        assert n_same >= 1
        values.append(min(top / n_same, 1))
    top_acc[f'Top_{top}'] = [mean(values)]

# Save top-k accuracy results
df_top: pd.DataFrame = pd.DataFrame.from_dict(top_acc)
df_top['Window_size_sec'] = window_size_sec
df_top['Percentage_data'] = percentage_data
df_top['Standardization'] = standardization
df_top['Model'] = 'Static'
df_top['Sensor'] = sensor
df_top['Fold_n'] = fold_n
df_top['Seed_n'] = seed_n
df_top['n_B'] = len(users_B)
df_top['n_AB'] = len(targets)
df_top.to_csv(tops_path, index=False)
