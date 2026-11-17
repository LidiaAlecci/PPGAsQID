"""
This script aggregates sensor data from multiple participants and dates into a single
parquet file. Each individual parquet file is identified by the participant's ID,
date, and sensor type. The script appends participant ID and date columns to the data,
then concatenates all data into a single DataFrame and saves it as a parquet file.
"""

import os
import pandas as pd
from typing import List

# Snakemake parameters and inputs
smk = snakemake  # Snakemake object to access parameters and inputs
sensor: str = smk.params.sensor  # Sensor type to aggregate data for
folder_path: str = smk.input.folder  # Base directory with participant folders
# Output path for the aggregated parquet file
output_path: str = smk.output.table

# Initialize an empty list to hold DataFrames from each file
dfs: List[pd.DataFrame] = []

# Loop through each participant folder
for participant_id in os.listdir(folder_path):
    participant_path: str = os.path.join(folder_path, participant_id)

    # Skip if not a directory (e.g., files in the folder)
    if not os.path.isdir(participant_path):
        continue

    # Loop through each date folder for the participant
    for date in os.listdir(participant_path):
        date_path: str = os.path.join(participant_path, date)

        # Skip if not a directory
        if not os.path.isdir(date_path):
            continue

        # Define the file path for the sensor data
        file_path: str = os.path.join(date_path, f'{sensor}.parquet')

        # Continue to next iteration if the sensor file does not exist
        if not os.path.exists(file_path):
            continue

        # Load the sensor data from the parquet file
        df: pd.DataFrame = pd.read_parquet(file_path, engine='fastparquet')

        # Add participant ID and date columns
        df['user'] = participant_id
        df['date'] = date

        # Append the DataFrame to the list
        dfs.append(df)

# Concatenate all individual DataFrames into a single DataFrame
df: pd.DataFrame = pd.concat(dfs, ignore_index=True)

# Save the aggregated DataFrame as a parquet file
df.to_parquet(output_path, index=False, engine='fastparquet')
