import pandas as pd
from typing import List, Dict
from statistics import mean
import random
import numpy as np
from utilities import set_seed

# Snakemake parameters and inputs
smk = snakemake
# Path to CSV file with attendance data
attendance_path: str = smk.input.attendance
demographics_path: str = smk.input.demographics  # Path to participant demographics data
attributes: List[str] = smk.params.attributes  # List of attributes to use
seed: int = (smk.params.seed)  # Seed value
seed_n: str = int(smk.wildcards.seed_n)  # Seed number
fold_n: str = int(smk.wildcards.fold_n)  # Fold number
# List of top-k thresholds for accuracy calculations
tops: List[int] = smk.params.tops
window_size_sec: int = smk.wildcards.window_size_sec  # Window size in seconds
percentage_data: int = smk.params.percentage_data  # Percentage of data used
standardization: str = smk.wildcards.standardization  # Standardization status
sensor: str = smk.params.sensor  # Sensor type used for data collection
# List of top-k thresholds for accuracy calculations
tops_path: str = smk.output.tops_per_user  # Path to save the output

# Set random seeds
set_seed(seed)

# Load attendance data
df_attendance: pd.DataFrame = pd.read_csv(attendance_path)

# Initialize lists for storing pair data
users_1, users_2, dates_1, dates_2, windows_id_1, windows_id_2 = [], [], [], [], [], []

# Split participants into groups based on fold number
participant_ids = df_attendance['participant_id'].unique()
random.shuffle(participant_ids)
if fold_n == 0:
    g0, g1, g2 = np.array_split(participant_ids, 3)
elif fold_n == 1:
    g1, g0, g2 = np.array_split(participant_ids, 3)
else:
    g2, g0, g1 = np.array_split(participant_ids, 3)

# Load demographics data
df_demographics = pd.read_csv(demographics_path)

df_demographics_dataset_A = df_demographics[((df_demographics['participant_id'].isin(g0)) |
                                             (df_demographics['participant_id'].isin(g1)))]
df_demographics_dataset_B = df_demographics[((df_demographics['participant_id'].isin(g1)) |
                                             (df_demographics['participant_id'].isin(g2)))]

top_acc: Dict[str, List[float]] = {}
for top in tops:
    values = []
    # g1 holds the users shared by datasets A and B, as in create_pairs_Dryad.py
    for user in g1:
        attributes_user = df_demographics_dataset_A[df_demographics_dataset_A['participant_id'] == user]
        reduced_dataset_B = df_demographics_dataset_B.copy()
        assert len(attributes_user) == 1
        for attribute in attributes:
            reduced_dataset_B = reduced_dataset_B[reduced_dataset_B[attribute]
                                                  == attributes_user[attribute].values[0]]
        values.append(min([top/len(reduced_dataset_B), 1]))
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
df_top.to_csv(tops_path, index=False)
