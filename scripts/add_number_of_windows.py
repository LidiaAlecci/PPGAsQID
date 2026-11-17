"""
This script processes sensor data, checks the availability of sensor-specific parquet
files for each participant, and adds a new column in the attendance file representing
the number of windows for each entry in the data.
The script then removes entries without available parquet files and saves the result
as a CSV file at the specified output path.
"""

import os
import pandas as pd
from typing import List

# Snakemake parameters and inputs
smk = snakemake  # Snakemake object
data_path: str = smk.input.folder  # Directory containing data files
file_path: str = smk.input.file  # Path to the main CSV file with attendance data
sensor: str = smk.params.sensor  # Sensor name to look for in parquet files
output_path: str = smk.output.table  # Path to save the processed CSV output

# Load main CSV data, removing columns with 'Unnamed' in their names
df: pd.DataFrame = pd.read_csv(file_path)
df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

# Initialize lists for window counts and rows to remove
n_windows: List[int] = []  # List to store window counts for each row
remove_rows: List[int] = []  # List to store indices of rows to remove

# Iterate over each row to process participant sensor data
for i, row in df.iterrows():
    # Construct the file path for each participant's sensor data
    sensor_file_path: str = os.path.join(
        data_path, row['participant_id'], row['date'], f'{sensor}.parquet'
    )

    # Check if the sensor data file exists
    if os.path.exists(sensor_file_path):
        # Load parquet data
        data_df: pd.DataFrame = pd.read_parquet(
            sensor_file_path, engine='fastparquet')

        # Ensure 'window_id' values are sequential and add the count to n_windows
        assert data_df['window_id'].max() == len(
            data_df['window_id'].unique()) - 1
        n_windows.append(data_df['window_id'].max() + 1)
    else:
        # If sensor file is missing, add row index to remove_rows
        remove_rows.append(i)

# Remove rows without corresponding sensor files and add n_windows column to the DataFrame
df = df.drop(remove_rows)
df['n_windows'] = n_windows

# Save the updated DataFrame to the specified CSV output path
df.to_csv(output_path, index=False)
