"""
This script processes raw sensor data by adjusting timestamps according to the specified sampling rate
and organizes the data by participant and date. The processed data is saved in a structured folder
as Parquet files, with logs generated for any missing data.
"""

import pandas as pd
import os
import shutil
import logging
from typing import List

# Snakemake parameters
smk = snakemake  # Snakemake object
sampling_rate: int = smk.params.sampling_rate  # Sampling rate of the sensor data
attendance_path: str = smk.input.attendance  # Path to CSV with attendance data
folder_path: str = smk.input.folder  # Input folder path for raw data
sensor: str = smk.params.sensor  # Sensor type (e.g., 'BVP')
# Output folder path for processed data
folder_output_path: str = smk.output.folder
log_path: str = smk.log.log  # Path for log file

# Configure logging
logging.basicConfig(filename=log_path,
                    filemode='a',
                    format='%(asctime)s,%(msecs)d - %(name)s - %(levelname)s - %(message)s',
                    datefmt='%H:%M:%S',
                    level=logging.INFO)
log = logging.getLogger(os.path.splitext(os.path.basename(__file__))[0])

# Load attendance data
attendance: pd.DataFrame = pd.read_csv(attendance_path)

# Prepare the output folder by removing any existing data and recreating the structure
if os.path.exists(folder_output_path):
    shutil.rmtree(folder_output_path)
os.makedirs(folder_output_path)

# Unique participant IDs in attendance data
participants: List[str] = list(attendance['participant_id'].unique())

# Process data for each participant and date
for participant_id in participants:
    subset_attendance: pd.DataFrame = attendance[attendance['participant_id']
                                                 == participant_id]
    participant_folder: str = os.path.join(folder_output_path, participant_id)

    # Create folder structure for each date
    for date in subset_attendance['date'].unique():
        date_folder = os.path.join(participant_folder, date)
        os.makedirs(date_folder, exist_ok=True)

        # Load the raw sensor data
        raw_data_path = os.path.join(
            folder_path, participant_id, date, sensor + '.csv')
        df: pd.DataFrame = pd.read_csv(raw_data_path, header=None)

        # Adjust data by removing unnecessary rows and resetting index
        df = df.iloc[2:].reset_index(drop=True)
        df.columns = [sensor]  # Set column name based on sensor type
        df['time_s'] = (df.index.astype(float)) / \
            sampling_rate  # Create time column

        # Log and save processed data as Parquet file
        if df.empty:
            log.warning('No data for %s, %s, %s.',
                        participant_id, date, sensor)
        else:
            output_parquet_path = os.path.join(
                date_folder, sensor + '.parquet')
            df.to_parquet(output_parquet_path, index=False)
