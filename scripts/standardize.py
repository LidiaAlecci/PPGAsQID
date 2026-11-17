"""
This script standardizes sensor data for each participant and saves the standardized
data in a structured folder format. Each participant's data is processed by reading
parquet files for various dates and sensors, applying a standardization function
across each row of sensor data, and saving the results back to parquet files.

The output folder is created if it does not exist or is cleared if already present.
"""

import pandas as pd
import os
import shutil

# Snakemake parameters
smk = snakemake  # Snakemake object
folder_path: str = smk.input.folder  # Path to folder with raw data
output_path: str = smk.output.folder  # Path to output folder


def standardize_signals(row: pd.Series, user_prefix: str) -> pd.Series:
    """
    Standardizes sensor signals in a DataFrame row by applying z-score normalization.

    Args:
        row (pd.Series): A row of data containing sensor signals.
        user_prefix (str): Prefix used to identify the specific columns for standardization.

    Returns:
        pd.Series: The updated row with standardized sensor signals.
    """
    user_signals = row.filter(like=user_prefix)
    mean = user_signals.mean()
    std = user_signals.std() + 1e-6  # avoid division by zero
    standardized_signals = (user_signals - mean) / std
    row.update(standardized_signals)
    return row


# Prepare the output directory
new_folder = output_path
if os.path.exists(new_folder):
    shutil.rmtree(new_folder)
os.makedirs(new_folder)

# Process each participant's data
participant_ids = [participant_id for participant_id in os.listdir(folder_path)
                   if os.path.isdir(os.path.join(folder_path, participant_id))]
for participant_id in participant_ids:
    dates = [date for date in os.listdir(os.path.join(folder_path, participant_id))
             if os.path.isdir(os.path.join(folder_path, participant_id, date))]
    for date in dates:
        sensors = [os.path.splitext(sensor_file)[0] for sensor_file
                   in os.listdir(os.path.join(folder_path, participant_id, date))
                   if os.path.isfile(os.path.join(folder_path, participant_id, date, sensor_file))]
        os.makedirs(os.path.join(new_folder, participant_id, date))

        # Standardize signals for each sensor
        for sensor in sensors:
            df = pd.read_parquet(os.path.join(folder_path, participant_id, date, sensor + '.parquet'),
                                 engine='fastparquet')
            new_df = df.apply(standardize_signals, axis=1, args=('val_',))
            new_df.to_parquet(os.path.join(new_folder, participant_id, date, sensor + '.parquet'),
                              index=False)
