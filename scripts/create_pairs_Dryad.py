"""
This script generates a lookup table for positive and negative pairs of data windows for
each participant. It supports both training and testing modes, with balanced or unbalanced
pair creation. The resulting lookup table is saved as a Parquet file, and logs are created
to track the number of positive and negative pairs generated.
"""

import pandas as pd
import random
import os
import logging
import numpy as np
from tqdm import tqdm
from utilities import set_seed
from typing import List

# Snakemake parameters
smk = snakemake  # Snakemake object
# Path to CSV file with attendance data
attendance_path: str = smk.input.attendance
seed: int = smk.params.seed  # Seed for random number generation
n_pairs: int = int(int(smk.params.n_pairs) *
                   (int(smk.wildcards.window_size_sec) / 60))
seed_n: int = int(smk.wildcards.seed_n)  # Seed number for experiment
fold_n: int = int(smk.wildcards.fold_n)  # Fold number for cross-validation
# Indicates if test set should be balanced
test_balance: bool = smk.params.test_balance
# Flag indicating if generating training or test pairs
training: bool = smk.params.training
# Size of data chunk for processing
size_chunk_pairs: int = smk.params.size_chunk_pairs
# Output path for the pair table in Parquet format
output_path: str = smk.output.table
log_path: str = smk.log.log  # Path for log file

# Validate window size requirement
if int(smk.wildcards.window_size_sec) < 60:
    raise ValueError('window_size_sec must be at least 60')

# Set seed for reproducibility
set_seed(seed)

# Configure logging
logging.basicConfig(filename=log_path,
                    filemode='a',
                    format='%(asctime)s,%(msecs)d - %(name)s - %(levelname)s - %(message)s',
                    datefmt='%H:%M:%S',
                    level=logging.INFO)

# Determine set type (training or test) for logging
x_set = 'training' if training else 'test'
log = logging.getLogger(os.path.splitext(
    os.path.basename(__file__))[0] + f'_{x_set}')

# Load attendance data
df: pd.DataFrame = pd.read_csv(attendance_path)

# Initialize lists for storing pair data
users_1, users_2, dates_1, dates_2, windows_id_1, windows_id_2 = [], [], [], [], [], []

# Split participants into groups based on fold number
participant_ids = df['participant_id'].unique()
random.shuffle(participant_ids)
if fold_n == 0:
    users_g0, users_g1, users_g2 = np.array_split(participant_ids, 3)
elif fold_n == 1:
    users_g1, users_g0, users_g2 = np.array_split(participant_ids, 3)
else:
    users_g2, users_g0, users_g1 = np.array_split(participant_ids, 3)

# Filter data based on participant groups
df_users_g0 = df[df['participant_id'].isin(users_g0)].sort_values(by=[
    'participant_id', 'date'])
df_users_g1 = df[df['participant_id'].isin(users_g1)].sort_values(by=[
    'participant_id', 'date'])
df_users_g2 = df[df['participant_id'].isin(users_g2)].sort_values(by=[
    'participant_id', 'date'])

# Create datasets A and B from participants' data
df_dataset_A = pd.concat([df_users_g0.groupby('participant_id').apply(lambda x: x.iloc[:len(x) // 2],
                                                                      include_groups=False)
                          .reset_index(),
                          df_users_g1.groupby('participant_id').apply(lambda x: x.iloc[:len(x) // 2],
                                                                      include_groups=False)
                          .reset_index()])
df_dataset_B = pd.concat([df_users_g1.groupby('participant_id').apply(lambda x: x.iloc[len(x) // 2:],
                                                                      include_groups=False)
                          .reset_index(),
                          df_users_g2.groupby('participant_id').apply(lambda x: x.iloc[len(x) // 2:],
                                                                      include_groups=False)
                          .reset_index()])

assert len(df_dataset_A.merge(df_dataset_B, on=[
           'participant_id', 'date'])) == 0, 'Common elements found between datasets A and B'

intra: bool = True if training else False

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
    # Unbalanced test set creation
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
