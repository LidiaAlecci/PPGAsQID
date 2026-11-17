"""
This script creates randomized splits of participants and dates for the experiment,
dividing participants into three groups and the dates into two halves.
The participants in the middle group are overlapped between the other two groups.
The number of overlapping participants is specified as a percentage of the total number of participants.
It saves these splits, into a CSV file for future use.

Each function in the script manages a different method for removing elements from a list, 
either from the middle or edges, to achieve a specified percentage of remaining dates.
"""

import os
import numpy as np
import random
import pandas as pd
from utilities import delete_from_extremity, delete_from_middle, set_seed

# Snakemake parameters and inputs
smk = snakemake  # Snakemake object
attendance_path = smk.input.attendance  # Path to attendance data
folder_path = smk.input.folder  # Folder path containing participant data
seed = smk.params.seed  # Random seed for reproducibility
n_seeds = smk.params.n_seeds  # Number of seeds for different splits
# Percentage of overlap users between groups
overlap = float(smk.wildcards.overlap)
# Percentage of data to retain
percentage_data = float(smk.wildcards.percentage_data)
# Type of data reduction ('near' or 'middle')
type_reduced_data = smk.params.type_reduced_data
splits_path = smk.output.splits  # Output path for saving splits

# Set random seed for reproducibility
set_seed(seed)

# Retrieve participant IDs from the directory, excluding any non-directory entries
participant_ids = [participant_id for participant_id in os.listdir(folder_path)
                   if os.path.isdir(os.path.join(folder_path, participant_id))]


seeds, folds, g0, g1, g2 = [], [], [], [], []
dates_g0_g1_0_list, dates_g2_g1_1_list = [], []

# Load attendance data and sort dates
df_attendance = pd.read_csv(attendance_path)
dates = df_attendance['date'].sort_values().unique().tolist()

# Adjust the list of dates based on the specified data percentage
if percentage_data < 1:
    if type_reduced_data == 'near':
        dates = delete_from_extremity(
            dates, int(len(dates) * (1 - percentage_data)))
    else:
        dates = delete_from_middle(dates, int(
            len(dates) * (1 - percentage_data)))

dates_g0_g1_0 = dates[:len(dates) // 2]
dates_g2_g1_1 = dates[len(dates) // 2:]

users_overlap = int(len(participant_ids) * overlap)

# Generate multiple random splits
for i in range(n_seeds):
    # Randomly shuffle participants and split into three equal groups
    random.shuffle(participant_ids)

    # If overlap is 0, then g1 is empty
    if users_overlap == 0:
        users_g1 = []
        remaining_participant_ids = participant_ids
    else:
        users_g1 = participant_ids[:users_overlap]
        remaining_participant_ids = participant_ids[users_overlap:]
    users_g0 = remaining_participant_ids[:len(remaining_participant_ids)//2]
    users_g2 = remaining_participant_ids[len(remaining_participant_ids)//2:]

    seeds.append(i)
    folds.append(0)
    g0.append(str(users_g0))
    g1.append(str(users_g1))
    g2.append(str(users_g2))

    dates_g0_g1_0_list.append(str(dates_g0_g1_0))
    dates_g2_g1_1_list.append(str(dates_g2_g1_1))


# Save the generated splits to CSV
pd.DataFrame({
    'seed': seeds,
    'fold': folds,
    'g0': g0,
    'g1': g1,
    'g2': g2,
    'dates_g0_g1_0': dates_g0_g1_0_list,
    'dates_g2_g1_1': dates_g2_g1_1_list
}).to_csv(splits_path, index=False)