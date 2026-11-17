"""
This script performs feature extraction on time-series data from a Parquet file, applying statistical,
frequency-based, and wavelet-based transformations. The extracted features are stored in a DataFrame and
saved as a Parquet file. The feature extraction is customizable, allowing statistical, frequency, and
wavelet transformations to be enabled or disabled individually.
"""

import pandas as pd
from utilities import set_seed
import pywt
from math import ceil
from torch.utils.data import DataLoader
from utilities_model import SiameseNetDatasetDask
from tqdm import tqdm
from features import (
    p_25, p_75, diff_min_max, cross_mean, mean_1_st_derivative, std_1_st_derivative,
    mean_2_nd_derivative, std_2_nd_derivative, max_abs, variance, abs_energy,
    compute_RFFT_entropy, compute_spectral_energy_RFFT, extract_1st_peak_RFFT, extract_2nd_peak_RFFT,
    extract_3rd_peak_RFFT, extract_1st_peak_RFFT_val, extract_2nd_peak_RFFT_val, extract_3rd_peak_RFFT_val,
    compute_abs_RFFT, compute_Welch_entropy, compute_spectral_energy_Welch, extract_1st_peak_Welch,
    extract_2nd_peak_Welch, extract_3rd_peak_Welch, extract_1st_peak_Welch_val, extract_2nd_peak_Welch_val,
    extract_3rd_peak_Welch_val, compute_abs_Welch, extract_cA, extract_cD
)

# Define the list of statistical features to be extracted
feature_list = [
    'mean', 'std', 'min', 'max', 'median', p_25, p_75, diff_min_max, cross_mean,
    mean_1_st_derivative, std_1_st_derivative, mean_2_nd_derivative, std_2_nd_derivative,
    max_abs, variance, abs_energy
]

# Snakemake parameters and inputs
smk = snakemake  # Snakemake object
data_path: str = smk.input.data  # Path to input data
output_path: str = smk.output.table  # Output path for processed data
# Dict specifying feature types to extract
type_of_features: dict = smk.params.type_of_features
seed: int = smk.params.seed  # Random seed for reproducibility
# Window size in seconds
window_size_sec: int = int(smk.wildcards.window_size_sec)
size_chunk_dataset: int = ceil(
    # Dataset chunk size
    int(smk.params.size_chunk_dataset) / (window_size_sec / 10))
# Sampling rate of the data
sampling_rate: int = int(smk.params.sampling_rate)

# Set random seed for reproducibility
set_seed(seed)

# Initialize data loader
dataset = SiameseNetDatasetDask(data_path, size_chunk_dataset, 1, False)
dataloader = DataLoader(dataset=dataset, batch_size=size_chunk_dataset)
list_new_dfs = []

# Iterate through batches
for i, (data1, data2, label) in tqdm(enumerate(dataloader), total=len(dataloader)):
    # Convert tensor data to pandas DataFrame format for processing
    data1 = pd.DataFrame(data1.numpy().reshape(-1, data1.shape[-1]),
                         columns=[f'{i}' for i in range(data1.shape[-1])])
    data2 = pd.DataFrame(data2.numpy().reshape(-1, data2.shape[-1]),
                         columns=[f'{i}' for i in range(data2.shape[-1])])

    # Reshape data for feature extraction
    data1 = data1.stack().reset_index().rename(
        columns={'level_0': 'window_id', 'level_1': 'timestamp', 0: 'value'})
    data2 = data2.stack().reset_index().rename(
        columns={'level_0': 'window_id', 'level_1': 'timestamp', 0: 'value'})
    data1 = data1.sort_values(
        ['window_id', 'timestamp']).drop(columns=['timestamp'])
    data2 = data2.sort_values(
        ['window_id', 'timestamp']).drop(columns=['timestamp'])
    data1['window_id'] = data1['window_id'].astype(int)
    data2['window_id'] = data2['window_id'].astype(int)

    label = label.numpy()
    list_dfs = []

    # Extract statistical features
    if type_of_features['statistical']:
        df_statisticals = []
        for j, sub_df in enumerate([data1, data2]):
            df_statistical = sub_df.groupby('window_id').agg(feature_list)
            prefix = 'user_1_' if j == 0 else 'user_2_'
            df_statistical.columns = df_statistical.columns.map(
                '_'.join).str.replace(' ', '')
            df_statistical = df_statistical.add_prefix(prefix)
            df_statisticals.append(df_statistical)
        list_dfs.append(pd.concat(df_statisticals, axis=1))

    # Extract frequency features
    if type_of_features['frequency']:
        dfs_frequency_RFFT, dfs_frequency_RFFT_peak, dfs_frequency_Welch, dfs_frequency_Welch_peak = [], [], [], []
        for j, sub_df in enumerate([data1, data2]):
            prefix = 'user_1_' if j == 0 else 'user_2_'

            # RFFT features
            df_frequency_RFFT = sub_df.groupby(
                'window_id').agg([compute_abs_RFFT]).agg(pd.Series.explode).agg(pd.Series.explode)
            df_frequency_RFFT = df_frequency_RFFT.groupby(
                'window_id').agg(feature_list)
            df_frequency_RFFT.columns = df_frequency_RFFT.columns.map(
                '_'.join).str.replace(' ', '')
            df_frequency_RFFT = df_frequency_RFFT.add_prefix(prefix)
            dfs_frequency_RFFT.append(df_frequency_RFFT)

            # RFFT peak features
            df_frequency_RFFT_peak = sub_df.groupby('window_id').agg(
                [compute_RFFT_entropy, compute_spectral_energy_RFFT,
                 extract_1st_peak_RFFT, extract_2nd_peak_RFFT, extract_3rd_peak_RFFT,
                 extract_1st_peak_RFFT_val, extract_2nd_peak_RFFT_val, extract_3rd_peak_RFFT_val],
                sampling_rate=sampling_rate
            )
            df_frequency_RFFT_peak.columns = df_frequency_RFFT_peak.columns.map(
                '_'.join).str.replace(' ', '')
            df_frequency_RFFT_peak = df_frequency_RFFT_peak.add_prefix(prefix)
            dfs_frequency_RFFT_peak.append(df_frequency_RFFT_peak)

            # Welch features
            df_frequency_Welch = sub_df.groupby('window_id').agg(
                [compute_abs_Welch], sampling_rate=sampling_rate).agg(pd.Series.explode).agg(pd.Series.explode)
            df_frequency_Welch = df_frequency_Welch.groupby(
                'window_id').agg(feature_list)
            df_frequency_Welch.columns = df_frequency_Welch.columns.map(
                '_'.join).str.replace(' ', '')
            df_frequency_Welch = df_frequency_Welch.add_prefix(prefix)
            dfs_frequency_Welch.append(df_frequency_Welch)

            # Welch peak features
            df_frequency_Welch_peak = sub_df.groupby('window_id').agg(
                [compute_Welch_entropy, compute_spectral_energy_Welch,
                 extract_1st_peak_Welch, extract_2nd_peak_Welch, extract_3rd_peak_Welch,
                 extract_1st_peak_Welch_val, extract_2nd_peak_Welch_val, extract_3rd_peak_Welch_val],
                sampling_rate=sampling_rate
            )
            df_frequency_Welch_peak.columns = df_frequency_Welch_peak.columns.map(
                '_'.join).str.replace(' ', '')
            df_frequency_Welch_peak = df_frequency_Welch_peak.add_prefix(
                prefix)
            dfs_frequency_Welch_peak.append(df_frequency_Welch_peak)

        list_dfs.extend([pd.concat(dfs_frequency_RFFT, axis=1), pd.concat(dfs_frequency_RFFT_peak, axis=1),
                         pd.concat(dfs_frequency_Welch, axis=1), pd.concat(dfs_frequency_Welch_peak, axis=1)])

    # Extract wavelet features
    if type_of_features['wavelet']:
        dfs_wavelet_db1, dfs_wavelet_db4, dfs_wavelet_sym4 = [], [], []
        for j, sub_df in enumerate([data1, data2]):
            prefix = 'user_1_' if j == 0 else 'user_2_'

            # db1 wavelet features
            df_wavelet_db1 = sub_df.groupby('window_id').agg(
                lambda y: pywt.dwt(y, 'db1')).transform([extract_cA, extract_cD])
            df_wavelet_db1 = df_wavelet_db1.agg(
                pd.Series.explode).groupby(
                'window_id').agg(feature_list)
            df_wavelet_db1.columns = df_wavelet_db1.columns.map(
                '_db1_'.join).str.replace(' ', '')
            df_wavelet_db1 = df_wavelet_db1.add_prefix(prefix)
            dfs_wavelet_db1.append(df_wavelet_db1)

            # db4 wavelet features
            df_wavelet_db4 = sub_df.groupby('window_id').agg(
                lambda y: pywt.dwt(y, 'db4')).transform([extract_cA, extract_cD])
            df_wavelet_db4 = df_wavelet_db4.agg(
                pd.Series.explode).groupby(
                'window_id').agg(feature_list)
            df_wavelet_db4.columns = df_wavelet_db4.columns.map(
                '_db4_'.join).str.replace(' ', '')
            df_wavelet_db4 = df_wavelet_db4.add_prefix(prefix)
            dfs_wavelet_db4.append(df_wavelet_db4)

            # sym4 wavelet features
            df_wavelet_sym4 = sub_df.groupby('window_id').agg(
                lambda y: pywt.dwt(y, 'sym4')).transform([extract_cA, extract_cD])
            df_wavelet_sym4 = df_wavelet_sym4.agg(
                pd.Series.explode).groupby(
                'window_id').agg(feature_list)
            df_wavelet_sym4.columns = df_wavelet_sym4.columns.map(
                '_sym4_'.join).str.replace(' ', '')
            df_wavelet_sym4 = df_wavelet_sym4.add_prefix(prefix)
            dfs_wavelet_sym4.append(df_wavelet_sym4)

        list_dfs.extend([pd.concat(dfs_wavelet_db1, axis=1), pd.concat(
            dfs_wavelet_db4, axis=1), pd.concat(dfs_wavelet_sym4, axis=1)])

    # Append label and combine all feature DataFrames
    list_dfs.append(pd.DataFrame(label.astype(int), columns=['label']))
    new_df = pd.concat(list_dfs, axis=1)
    list_new_dfs.append(new_df)

    # Save the extracted features in Parquet format
    if i == 0:
        pd.concat(list_new_dfs).reset_index(
            drop=True).to_parquet(output_path, index=False, engine='fastparquet')
    else:
        pd.concat(list_new_dfs).reset_index(drop=True).to_parquet(
            output_path, index=False, append=True, engine='fastparquet')
