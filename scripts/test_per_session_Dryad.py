"""
This script performs pairwise comparisons between participants based on their sensor data,
using a trained Siamese neural network model to calculate similarity scores. The script
compares user pairs across different dates and saves the results, including distances
and prediction labels, to a CSV file.
"""

import numpy as np
import pandas as pd
import random
import logging
import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from utilities_model import SiameseNetwork, IterableSiameseNetDataset
from itertools import product
from tqdm import tqdm
from utilities import set_seed_torch, set_seed
import pyarrow.parquet as pq

# Snakemake parameters
smk = snakemake  # Snakemake object
folder_path: str = smk.input.folder  # Folder path containing sensor data
attendance_path: str = smk.input.attendance  # Path to attendance data CSV
seed: int = smk.params.seed  # Seed for reproducibility
model_path: str = smk.input.model  # Path to trained model file
seed_n: int = int(smk.wildcards.seed_n)  # Seed number for experiment
fold_n: int = int(smk.wildcards.fold_n)  # Fold number for cross-validation
info_model_path: str = smk.input.info_model  # Path to model info CSV
device: torch.device = torch.device(
    smk.params.device)  # Device for computation
sensor: str = smk.params.sensor  # Sensor type (e.g., 'ACC', 'BVP')
log_path: str = smk.log.log  # Path for logging
output_path: str = smk.output.preds  # Output path for CSV with results

# Set random seed for reproducibility
set_seed(seed)

# Configure logging
logging.basicConfig(filename=log_path,
                    filemode='a',
                    format='%(asctime)s,%(msecs)d - %(name)s - %(levelname)s - %(message)s',
                    datefmt='%H:%M:%S',
                    level=logging.INFO)
log = logging.getLogger(os.path.splitext(os.path.basename(__file__))[0])

# Load attendance data
df: pd.DataFrame = pd.read_csv(attendance_path)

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

# Dataset A and B are subsets of participants and dates to compare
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

set_seed_torch(seed)

# Compute number of comparisons
n_comparisons = 0
for user_1 in df_dataset_A['participant_id'].unique():
    for user_2 in df_dataset_B['participant_id'].unique():
        for date_1 in df_dataset_A[df_dataset_A['participant_id'] == user_1]['date'].unique():
            for date_2 in df_dataset_B[df_dataset_B['participant_id'] == user_2]['date'].unique():
                n_comparisons +=\
                    pq.read_metadata(os.path.join(folder_path, user_1, date_1, sensor + '.parquet')).num_rows \
                    * pq.read_metadata(os.path.join(folder_path, user_2, date_2, sensor + '.parquet')).num_rows

log.info(f'Number of comparisons: {n_comparisons}')
# Initialize result lists
predicted = np.zeros(n_comparisons)
labels = np.zeros(n_comparisons)
distances = np.zeros(n_comparisons)
users_1, users_2, dates_1, dates_2 = np.empty(n_comparisons, dtype='S5'), np.empty(n_comparisons, dtype='S5'), \
    np.empty(n_comparisons, dtype='S15'), np.empty(n_comparisons, dtype='S15')

# Load model info and initialize Siamese Network
info_model_df: pd.DataFrame = pd.read_csv(info_model_path)
assert len(info_model_df) == 1
best_model = SiameseNetwork(eval(
    info_model_df['input_size'].iloc[0]), info_model_df['embedding_dim'].iloc[0])
best_model.load_state_dict(torch.load(model_path, weights_only=True))
best_model.eval()
best_model.to(device)
best_threshold: float = info_model_df['best_threshold'].iloc[0]
batch_size: int = int(info_model_df['batch_size'].iloc[0])


start_index = 0
end_index = 0
# Iterate over users in datasets A and B to compute distances
for i, user_1 in tqdm(enumerate(df_dataset_A['participant_id'].unique()),
                      total=len(df_dataset_A['participant_id'].unique())):
    for user_2 in df_dataset_B['participant_id'].unique():
        for date_1 in df_dataset_A[df_dataset_A['participant_id'] == user_1]['date'].unique():
            for date_2 in list(df_dataset_B[df_dataset_B['participant_id'] == user_2]['date'].unique()):
                # Load sensor data
                df_1 = pd.read_parquet(os.path.join(
                    folder_path, user_1, date_1, sensor + '.parquet'), engine='fastparquet')
                df_2 = pd.read_parquet(os.path.join(
                    folder_path, user_2, date_2, sensor + '.parquet'), engine='fastparquet')
                df_1 = df_1.drop(columns=['window_id', 'user', 'date'])
                df_2 = df_2.drop(columns=['window_id', 'user', 'date'])

                len_signal = df_1.shape[1]
                pairs = product(df_1.values, df_2.values)
                dataset = IterableSiameseNetDataset(pairs)
                dataloader = DataLoader(
                    dataset=dataset, num_workers=1, batch_size=batch_size)

                for data in dataloader:
                    data1 = data[0].reshape(-1, 1,
                                            len_signal).float().to(device)
                    data2 = data[1].reshape(-1, 1,
                                            len_signal).float().to(device)
                    label = torch.tensor(
                        np.repeat(int(user_1 == user_2), data1.shape[0])).to(device)
                    output1, output2 = best_model(data1, data2)
                    end_index += len(output1)
                    distance = F.pairwise_distance(
                        output1, output2, keepdim=True).cpu().detach().numpy().ravel()

                    # Store results
                    distances[start_index:end_index] = distance
                    labels[start_index:end_index] = label.cpu(
                    ).detach().numpy().ravel()
                    predicted[start_index:end_index] = (
                        distance < best_threshold).astype(int).ravel()
                    users_1[start_index:end_index] = user_1
                    users_2[start_index:end_index] = user_2
                    dates_1[start_index:end_index] = date_1
                    dates_2[start_index:end_index] = date_2

                    start_index = end_index

    log.info(f'User: {i}/{len(df_dataset_A["participant_id"].unique())} done')

# Save results to DataFrame and log accuracy
df_results = pd.DataFrame({
    'user_1': users_1.astype(str), 'user_2': users_2.astype(str),
    'date_1': dates_1.astype(str), 'date_2': dates_2.astype(str),
    'distance': distances, 'predicted': predicted, 'label': labels
})
log.info('Correct predicted: %s', str(
    len(df_results[df_results['predicted'] == df_results['label']])))
log.info('Accuracy: %s', str(len(
    df_results[df_results['predicted'] == df_results['label']]) / len(df_results)))

# Save the results to a CSV file
df_results.to_csv(output_path, index=False)
