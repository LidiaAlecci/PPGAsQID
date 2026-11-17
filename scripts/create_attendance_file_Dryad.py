"""
This script scans a directory structure to collect participant IDs and associated dates
from a nested folder structure. It generates a CSV table listing each participant and
their corresponding dates based on the directory structure.
"""

import pandas as pd
import os
from typing import List

# Snakemake parameters
smk = snakemake  # Snakemake object
# Directory path containing participant folders
data_path: str = smk.input.folder
output_path: str = smk.output.table  # Output path for the CSV file

# Lists to store participant IDs and dates
participant_ids_list: List[str] = []
dates_list: List[str] = []

# Iterate through participant folders and subdirectories (dates)
participant_ids = [participant_id for participant_id in os.listdir(data_path)
                   if os.path.isdir(os.path.join(data_path, participant_id))]
for participant in participant_ids:
    participant_path = os.path.join(data_path, participant)
    for root, dirs, files in os.walk(participant_path):
        for date in dirs:
            dates_list.append(date)
            participant_ids_list.append(participant)

# Create a DataFrame from collected participant IDs and dates
df = pd.DataFrame({'participant_id': participant_ids_list, 'date': dates_list})

# Save the DataFrame to CSV
df.to_csv(output_path, index=False)
