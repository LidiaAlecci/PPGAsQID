"""
This script generates a lookup table for positive and negative pairs of participants' data.
Positive pairs consist of windows from the same participant, while negative pairs are from different participants.
The table is created based on intra-dataset matching for training pairs and inter-dataset matching for test pairs.
The output is saved to a specified path, with logs recording the results and it uses a random seed for reproducibility.
"""

import pandas as pd
import random
import os
import logging
import numpy as np
from tqdm import tqdm
from typing import List
from utilities import set_seed

# Snakemake parameters and inputs
smk = snakemake
attendance_path: str = smk.input.attendance  # Path to attendance data
splits_path: str = smk.input.splits  # Path to participant splits data
seed: int = smk.params.seed  # Random seed for reproducibility
# n_pairs is used only for training pairs to avoid overfitting and save
# computational and memory resources, issues that primarily arise during the training phase.
n_pairs: int = int(int(smk.params.n_pairs) * (int(smk.wildcards.window_size_sec) / 60)
                   * (2 - float(smk.wildcards.percentage_data)))
seed_n: int = int(smk.wildcards.seed_n)  # Seed number
fold_n: int = int(smk.wildcards.fold_n)  # Fold number
test_balance: bool = smk.params.test_balance  # Whether to balance test set
# Boolean to indicate training or test phase
training: bool = smk.params.training
# Chunk size for pairing process
size_chunk_pairs: int = smk.params.size_chunk_pairs
output_path: str = smk.output.table  # Output path for the generated lookup table
log_path: str = smk.log.log  # Path for the log file

# Check window size
if int(smk.wildcards.window_size_sec) < 60:
    raise ValueError('window_size_sec must be at least 60')

# Set random seeds
set_seed(seed)

# Configure logging
logging.basicConfig(filename=log_path,
                    filemode='a',
                    format='%(asctime)s,%(msecs)d - %(name)s - %(levelname)s - %(message)s',
                    datefmt='%H:%M:%S',
                    level=logging.INFO)

x_set = 'training' if training else 'test'

# Load split data and filter by the specified seed and fold
df_split = pd.read_csv(splits_path)
df_split = df_split[(df_split['seed'] == seed_n) &
                    (df_split['fold'] == fold_n)]
assert df_split.shape[0] == 1

# Extract group and date information
g0, g1, g2, dates_g0_g1_0, dates_g2_g1_1 = (
    eval(df_split['g0'].values[0]),
    eval(df_split['g1'].values[0]),
    eval(df_split['g2'].values[0]),
    eval(df_split['dates_g0_g1_0'].values[0]),
    eval(df_split['dates_g2_g1_1'].values[0])
)

log = logging.getLogger(os.path.splitext(
    os.path.basename(__file__))[0] + f'_{x_set}')
del df_split
df = pd.read_csv(attendance_path)

# Define lists to store pair information
users_1, users_2, dates_1, dates_2 = [], [], [], []
windows_1, windows_2 = [], []

intra: bool = True if training else False

# Filter datasets by groups and dates
df_dataset_A = df[((df['participant_id'].isin(g0)) |
                  ((df['participant_id'].isin(g1)))) & (df['date'].isin(dates_g0_g1_0))]
df_dataset_B = df[((df['participant_id'].isin(g2)) |
                  ((df['participant_id'].isin(g1)))) & (df['date'].isin(dates_g2_g1_1))]

del df

# Counters for positive and negative pairs
positive_rows: int = 0
negative_rows: int = 0

# Initialize lists for final data storage
users_1, users_2, dates_1, dates_2 = [], [], [], []
windows_id_1, windows_id_2 = [], []

# Columns and data types for the output table
columns: List[str] = ['user_1', 'date_1',
                      'window_id_1', 'user_2', 'date_2', 'window_id_2']
dtypes: dict = {'user_1': 'str', 'date_1': 'str', 'window_id_1': 'int',
                'user_2': 'str', 'date_2': 'str', 'window_id_2': 'int'}

# Prepare initial empty parquet file
pd.DataFrame([], columns=columns).astype(dtype=dtypes).to_parquet(
    output_path, engine='fastparquet', index=False)

# Generate pairs for training or testing
if intra:
    for i in tqdm(range(2)):
        df_dataset = df_dataset_A if i == 0 else df_dataset_B
        for user_1 in df_dataset['participant_id'].unique():
            positive_dates = df_dataset.loc[df_dataset['participant_id'] == user_1, 'date'].unique(
            )
            for date_1 in positive_dates:
                assert len(df_dataset.loc[(df_dataset['participant_id'] == user_1) &
                                          (df_dataset['date'] == date_1), 'n_windows'].unique()) == 1
                for window_id_1 in range(df_dataset.loc[(df_dataset['participant_id'] == user_1)
                                                        & (df_dataset['date'] == date_1), 'n_windows'].values[0]):
                    for _ in range(n_pairs):
                        # Positive pair creation
                        users_1.append(user_1)
                        dates_1.append(date_1)
                        windows_id_1.append(window_id_1)
                        users_2.append(user_1)
                        date_2 = positive_dates[random.randint(
                            0, len(positive_dates) - 1)]
                        dates_2.append(date_2)
                        windows_id_2.append(random.randint(0, df_dataset.loc[
                            (df_dataset['participant_id'] == user_1) & (
                                df_dataset['date'] == date_2),
                            'n_windows'].values[0]-1))
                        positive_rows += 1

                        # Negative pair creation
                        users_1.append(user_1)
                        dates_1.append(date_1)
                        windows_id_1.append(window_id_1)
                        user_2 = df_dataset[df_dataset['participant_id'] != user_1][
                            'participant_id'].sample(n=1).values[0]
                        users_2.append(user_2)
                        date_2 = df_dataset[(df_dataset['participant_id'] == user_2)][
                            'date'].sample(n=1).values[0]
                        dates_2.append(date_2)
                        windows_id_2.append(random.randint(0, df_dataset.loc[
                            (df_dataset['participant_id'] == user_2) & (
                                df_dataset['date'] == date_2),
                            'n_windows'].values[0]-1))
                        negative_rows += 1

    pd.DataFrame({'user_1': users_1, 'date_1': dates_1, 'window_id_1': windows_id_1,
                  'user_2': users_2, 'date_2': dates_2, 'window_id_2': windows_id_2}).to_parquet(
        output_path, engine='fastparquet', index=False, append=True)
else:
    # Generate pairs for testing based on inter-dataset criteria
    if test_balance:
        # Balanced test set creation
        common_users = np.intersect1d(
            df_dataset_A['participant_id'].unique(), df_dataset_B['participant_id'].unique())
        for i in tqdm(range(2)):
            df_dataset = df_dataset_A if i == 0 else df_dataset_B
            other_df_dataset = df_dataset_B if i == 0 else df_dataset_A
            for user_1 in common_users:
                other_df_dataset_users = np.setdiff1d(
                    other_df_dataset['participant_id'].unique(), np.array([user_1]))
                for date_1 in df_dataset.loc[df_dataset['participant_id'] == user_1, 'date'].unique():
                    assert len(df_dataset.loc[(df_dataset['participant_id'] == user_1) &
                                              (df_dataset['date'] == date_1), 'n_windows'].unique()) == 1
                    for window_id_1 in range(df_dataset.loc[(df_dataset['participant_id'] == user_1)
                                                            & (df_dataset['date'] == date_1), 'n_windows'].values[0]):
                        # Positive pair
                        users_1.append(user_1)
                        dates_1.append(date_1)
                        windows_id_1.append(window_id_1)
                        users_2.append(user_1)
                        date_2 = other_df_dataset[other_df_dataset['participant_id'] == user_1][
                            'date'].sample(n=1).values[0]
                        dates_2.append(date_2)
                        windows_id_2.append(random.randint(0, other_df_dataset.loc[
                            (other_df_dataset['participant_id'] == user_1) & (
                                other_df_dataset['date'] == date_2),
                            'n_windows'].values[0] - 1))
                        positive_rows += 1

                        # Negative pair
                        user_1_neg = df_dataset[df_dataset['participant_id'] != user_1][
                            'participant_id'].sample(n=1).values[0]
                        users_1.append(user_1_neg)
                        date_1_neg = df_dataset[df_dataset['participant_id'] == user_1_neg][
                            'date'].sample(n=1).values[0]
                        dates_1.append(date_1_neg)
                        windows_id_1.append(random.randint(0, df_dataset.loc[
                            (df_dataset['participant_id'] == user_1_neg) & (
                                df_dataset['date'] == date_1_neg),
                            'n_windows'].values[0] - 1))
                        user_2 = np.random.choice(other_df_dataset_users)
                        users_2.append(user_2)
                        date_2 = other_df_dataset[(other_df_dataset['participant_id'] == user_2)][
                            'date'].sample(n=1).values[0]
                        dates_2.append(date_2)
                        windows_id_2.append(random.randint(0, other_df_dataset.loc[
                            (other_df_dataset['participant_id'] == user_2) & (
                                other_df_dataset['date'] == date_2),
                            'n_windows'].values[0] - 1))
                        negative_rows += 1
    else:
        # Unbalanced dataset creation
        df_dataset = df_dataset_A
        other_df_dataset = df_dataset_B
        for user_1 in df_dataset['participant_id'].unique():
            for date_1 in df_dataset.loc[df_dataset['participant_id'] == user_1, 'date'].unique():
                assert len(df_dataset.loc[(df_dataset['participant_id'] == user_1) & (
                    df_dataset['date'] == date_1), 'n_windows'].unique()) == 1
                for user_2 in other_df_dataset['participant_id'].unique():
                    for date_2 in other_df_dataset.loc[other_df_dataset['participant_id'] == user_2, 'date'].unique():
                        assert len(other_df_dataset.loc[(other_df_dataset['participant_id'] == user_2) & (
                            other_df_dataset['date'] == date_2), 'n_windows'].unique()) == 1
                        users_1.append(user_1)
                        dates_1.append(date_1)
                        windows_id_1.append(np.random.randint(0, df_dataset.loc[
                            (df_dataset['participant_id'] == user_1) & (
                                df_dataset['date'] == date_1),
                            'n_windows'].values[0])
                        )
                        users_2.append(user_2)
                        dates_2.append(date_2)
                        windows_id_2.append(np.random.randint(0, other_df_dataset.loc[
                            (other_df_dataset['participant_id'] == user_2) & (
                                other_df_dataset['date'] == date_2),
                            'n_windows'].values[0])
                        )
                        if user_1 == user_2:
                            positive_rows += 1
                        else:
                            negative_rows += 1

    # Save the final dataframe to parquet with positive and negative pairs
    pd.DataFrame({'user_1': users_1, 'date_1': dates_1, 'window_id_1': windows_id_1,
                  'user_2': users_2, 'date_2': dates_2, 'window_id_2': windows_id_2}).to_parquet(
        output_path, engine='fastparquet', index=False, append=True)

# Clean up and log the results
del df_dataset_A, df_dataset_B

total_rows = positive_rows + negative_rows
if total_rows == 0:
    raise ValueError('No pairs created')
log.info('Created file - Total rows in file pair %s set: %s',
         x_set, str(total_rows))
log.info('Created file - Total positive pairs %s', str(positive_rows))
log.info('Created file - Total negative pairs %s', str(negative_rows))
