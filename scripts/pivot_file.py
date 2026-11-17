"""
This script processes sensor data by transforming each file into a specific format necessary
for further analysis.For each participant and date, it pivots the sensor data to create a
table with values from each time window (e.g., 1-second windows at a given sampling rate).
This table is then saved with additional columns, including 'user', 'date, and 'window_id'.
The final data files are saved in a new folder structure, with existing content in the
output folder removed before processing.
"""

import os
import shutil
import pandas as pd
from typing import List

# Snakemake parameters and inputs
smk = snakemake
folder_path: str = smk.input.folder  # Path to folder containing input data
sensor: str = smk.params.sensor  # Sensor type to process
sampling_rate: int = smk.params.sampling_rate  # Sensor data sampling rate
# Window size in seconds
window_size_sec: int = int(smk.wildcards.window_size_sec)
output_folder_path = smk.output.folder  # Path to save the processed data

# Set up the new output directory by clearing any existing content
new_folder: str = output_folder_path
if os.path.exists(new_folder):
    shutil.rmtree(new_folder)
os.makedirs(new_folder)

# Get list of participant IDs (each represented as a directory)
participant_ids: List[str] = [
    participant_id for participant_id in os.listdir(folder_path)
    if os.path.isdir(os.path.join(folder_path, participant_id))
]

# Process each participant's data by date
for participant_id in participant_ids:
    # Retrieve available dates for the participant
    dates: List[str] = [
        date for date in os.listdir(os.path.join(folder_path, participant_id))
        if os.path.isdir(os.path.join(folder_path, participant_id, date))
    ]

    for date in dates:
        # Retrieve sensor files for the specified date and participant
        sensors: List[str] = [
            os.path.splitext(sensor_file)[0] for sensor_file
            in os.listdir(os.path.join(folder_path, participant_id, date))
            if os.path.isfile(os.path.join(folder_path, participant_id, date, sensor_file))
        ]

        # Skip if the sensor file does not exist for the specified sensor
        if not os.path.exists(os.path.join(folder_path, participant_id, date, f'{sensor}.parquet')):
            continue

        # Prepare the output directory structure for the participant and date
        os.makedirs(os.path.join(new_folder, participant_id, date))

        # Load the sensor data file for the specified sensor
        df: pd.DataFrame = pd.read_parquet(
            os.path.join(folder_path, participant_id,
                         date, f'{sensor}.parquet'),
            engine='fastparquet'
        )

        # Add an index column within each window to prepare for pivoting
        df['index'] = df.groupby(['window_id']).cumcount()

        # Pivot the data to create a row for each window with columns for each time step
        df_temp: pd.DataFrame = df.pivot(
            index='window_id', columns='index', values=sensor)

        # Create a DataFrame with named columns (e.g., 'val_0', 'val_1', etc.)
        new_df: pd.DataFrame = pd.DataFrame(
            df_temp.values,
            columns=[f'val_{i}' for i in range(
                sampling_rate * window_size_sec)]
        )

        # Add metadata columns to the transformed data
        new_df['window_id'] = new_df.index.values  # Preserve window IDs
        new_df['user'] = participant_id
        new_df['date'] = date

        # Save the transformed data to a new parquet file
        new_df.to_parquet(
            os.path.join(new_folder, participant_id,
                         date, f'{sensor}.parquet'),
            index=False
        )
