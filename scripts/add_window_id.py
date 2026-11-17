"""
This script processes sensor data by adding a 'window_id' column to each sensor file, representing
window segments based on a specified duration (in seconds). Incomplete windows (those that do not
contain enough samples to meet the window size) are removed from the data. The processed data is saved
in a new directory structure that mirrors the original structure.
"""

import os
import shutil
import pandas as pd
from typing import List
from utilities import assign_window_id

# Snakemake parameters and inputs
smk = snakemake  # Snakemake object
# Base path containing participant data folders
folder_path: str = smk.input.folder
# Window size in seconds for segmenting data
window_size_sec: int = int(smk.wildcards.window_size_sec)
sensor: str = smk.params.sensor  # Sensor type (e.g., 'BVP')
# Number of minutes to remove from start and end
n_minutes_to_remove = smk.params.n_minutes_to_remove
sampling_rate: int = smk.params.sampling_rate  # Sampling rate of the sensor data
output_folder_path = smk.output.folder  # Path to save the processed data

# Setup output directory, removing any existing content
new_folder: str = output_folder_path
if os.path.exists(new_folder):
    shutil.rmtree(new_folder)
os.makedirs(new_folder)

# Get list of participant IDs based on directories in the folder_path
participant_ids: List[str] = [
    participant_id for participant_id in os.listdir(folder_path)
    if os.path.isdir(os.path.join(folder_path, participant_id))
]

# Process each participant's data
for participant_id in participant_ids:
    # Retrieve dates for which data is available
    dates: List[str] = [
        date for date in os.listdir(os.path.join(folder_path, participant_id))
        if os.path.isdir(os.path.join(folder_path, participant_id, date))
    ]

    for date in dates:
        # Retrieve sensor file names for the given date and participant
        sensors: List[str] = [
            os.path.splitext(sensor_file)[0] for sensor_file
            in os.listdir(os.path.join(folder_path, participant_id, date))
            if os.path.isfile(os.path.join(folder_path, participant_id, date, sensor_file))
        ]

        # Create directory structure in the output path
        os.makedirs(os.path.join(new_folder, participant_id, date))

        for sensor in sensors:
            # Load sensor data from parquet file
            df: pd.DataFrame = pd.read_parquet(
                os.path.join(folder_path, participant_id,
                             date, f'{sensor}.parquet'),
                engine='fastparquet'
            )
            # Ensure time is in float format
            df['time_s'] = df['time_s'].astype(float)

            # Remove first n_minutes_to_remove of data from start and end
            n_samples_to_remove = n_minutes_to_remove * 60 * sampling_rate
            df = df.iloc[n_samples_to_remove:-n_samples_to_remove]
            df = df.reset_index(drop=True)

            # Add 'window_id' column to segment data into windows
            df = assign_window_id(df, sampling_rate, window_size_sec)

            # Identify incomplete windows based on size
            size_windows = df.groupby('window_id').size()
            window_ids_to_remove = size_windows[size_windows < (
                window_size_sec * sampling_rate)].index.tolist()

            # Remove rows with incomplete windows
            df = df.loc[~df['window_id'].isin(window_ids_to_remove)]

            # Reassign window IDs sequentially to avoid gaps after removal
            df['window_id'] = df['window_id'].map(
                dict(zip(df['window_id'].unique(), range(
                    len(df['window_id'].unique()))))
            )

            if not df.empty:
                # Save the processed data back to a new parquet file
                df.to_parquet(
                    os.path.join(new_folder, participant_id,
                                 date, f'{sensor}.parquet'),
                    index=False
                )
