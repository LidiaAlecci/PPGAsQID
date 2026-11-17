"""
This script performs feature extraction on time-series data from all the Parquet files in the folder, applying statistical,
frequency-based, and wavelet-based transformations. For each file, the extracted features are stored in DataFrame and
saved as a Parquet file. The feature extraction is customizable, allowing statistical, frequency, and
wavelet transformations to be enabled or disabled individually.
"""

import pandas as pd
from utilities import set_seed
import pywt
import os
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
folder_path: str = smk.input.folder  # Path to input folder
attendance_path: str = smk.input.attendance  # Path to attendance data CSV
# Output folder path for processed data
folder_output_path: str = smk.output.folder
# Dict specifying feature types to extract
type_of_features: dict = smk.params.type_of_features
seed: int = smk.params.seed  # Random seed for reproducibility
sensor: str = smk.params.sensor  # Sensor type (e.g., 'ACC', 'BVP')
# Window size in seconds
window_size_sec: int = int(smk.wildcards.window_size_sec)
# Sampling rate of the data
sampling_rate: int = int(smk.params.sampling_rate)

# Set random seed for reproducibility
set_seed(seed)

# Read attendance data
df_attendance = pd.read_csv(attendance_path)

for user in df_attendance['participant_id'].unique():
    for date in df_attendance[df_attendance['participant_id'] == user]['date'].unique():
        df = pd.read_parquet(os.path.join(
            folder_path, user, date, sensor + '.parquet'), engine='fastparquet')
        # select only columns that satrs with val_
        data = df.loc[:, df.columns.str.startswith('val_')]
        data = pd.DataFrame(data.to_numpy().reshape(-1, data.shape[-1]),
                            columns=[f'{i}' for i in range(data.shape[-1])])

        # Reshape data for feature extraction
        data = data.stack().reset_index().rename(
            columns={'level_0': 'window_id', 'level_1': 'timestamp', 0: 'value'})
        data = data.sort_values(
            ['window_id', 'timestamp']).drop(columns=['timestamp'])
        data['window_id'] = data['window_id'].astype(int)
        list_dfs = []

        # Extract statistical features
        if type_of_features['statistical']:
            df_statistical = data.groupby('window_id').agg(feature_list)
            df_statistical.columns = df_statistical.columns.map(
                '_'.join).str.replace(' ', '')
            list_dfs.append(df_statistical)

        # Extract frequency features
        if type_of_features['frequency']:
            # RFFT features
            df_frequency_RFFT = data.groupby(
                'window_id').agg([compute_abs_RFFT]).agg(pd.Series.explode).agg(pd.Series.explode)
            df_frequency_RFFT = df_frequency_RFFT.groupby(
                'window_id').agg(feature_list)
            df_frequency_RFFT.columns = df_frequency_RFFT.columns.map(
                '_'.join).str.replace(' ', '')

            # RFFT peak features
            df_frequency_RFFT_peak = data.groupby('window_id').agg(
                [compute_RFFT_entropy, compute_spectral_energy_RFFT,
                 extract_1st_peak_RFFT, extract_2nd_peak_RFFT, extract_3rd_peak_RFFT,
                 extract_1st_peak_RFFT_val, extract_2nd_peak_RFFT_val, extract_3rd_peak_RFFT_val],
                sampling_rate=sampling_rate
            )
            df_frequency_RFFT_peak.columns = df_frequency_RFFT_peak.columns.map(
                '_'.join).str.replace(' ', '')

            # Welch features
            df_frequency_Welch = data.groupby('window_id').agg(
                [compute_abs_Welch], sampling_rate=sampling_rate).agg(pd.Series.explode).agg(pd.Series.explode)
            df_frequency_Welch = df_frequency_Welch.groupby(
                'window_id').agg(feature_list)
            df_frequency_Welch.columns = df_frequency_Welch.columns.map(
                '_'.join).str.replace(' ', '')

            # Welch peak features
            df_frequency_Welch_peak = data.groupby('window_id').agg(
                [compute_Welch_entropy, compute_spectral_energy_Welch,
                 extract_1st_peak_Welch, extract_2nd_peak_Welch, extract_3rd_peak_Welch,
                 extract_1st_peak_Welch_val, extract_2nd_peak_Welch_val, extract_3rd_peak_Welch_val],
                sampling_rate=sampling_rate
            )
            df_frequency_Welch_peak.columns = df_frequency_Welch_peak.columns.map(
                '_'.join).str.replace(' ', '')

        list_dfs.extend([df_frequency_RFFT, df_frequency_RFFT_peak,
                        df_frequency_Welch, df_frequency_Welch_peak])

        # Extract wavelet features
        if type_of_features['wavelet']:
            # db1 wavelet features
            df_wavelet_db1 = data.groupby('window_id').agg(
                lambda y: pywt.dwt(y, 'db1')).transform([extract_cA, extract_cD])
            df_wavelet_db1 = df_wavelet_db1.agg(
                pd.Series.explode).groupby(
                'window_id').agg(feature_list)
            df_wavelet_db1.columns = df_wavelet_db1.columns.map(
                '_db1_'.join).str.replace(' ', '')

            # db4 wavelet features
            df_wavelet_db4 = data.groupby('window_id').agg(
                lambda y: pywt.dwt(y, 'db4')).transform([extract_cA, extract_cD])
            df_wavelet_db4 = df_wavelet_db4.agg(
                pd.Series.explode).groupby(
                'window_id').agg(feature_list)
            df_wavelet_db4.columns = df_wavelet_db4.columns.map(
                '_db4_'.join).str.replace(' ', '')

            # sym4 wavelet features
            df_wavelet_sym4 = data.groupby('window_id').agg(
                lambda y: pywt.dwt(y, 'sym4')).transform([extract_cA, extract_cD])
            df_wavelet_sym4 = df_wavelet_sym4.agg(
                pd.Series.explode).groupby(
                'window_id').agg(feature_list)
            df_wavelet_sym4.columns = df_wavelet_sym4.columns.map(
                '_sym4_'.join).str.replace(' ', '')

        list_dfs.extend([df_wavelet_db1, df_wavelet_db4, df_wavelet_sym4])

        # Combine all feature DataFrames
        new_df = pd.concat(list_dfs, axis=1)
        # Add previous metadata columns to the transformed data
        assert len(new_df) == len(
            df), 'Length of new DataFrame does not match original DataFrame'
        new_df['window_id'] = df['window_id']
        new_df['user'] = df['user']
        new_df['date'] = df['date']
        os.makedirs(os.path.join(folder_output_path,
                                 user, date), exist_ok=True)
        new_df.to_parquet(os.path.join(folder_output_path,
                          user, date, sensor + '.parquet'), index=False)
