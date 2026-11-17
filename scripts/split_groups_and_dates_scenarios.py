"""
This script creates randomized splits of participants and dates for the experiment,
dividing participants into three groups and the dates into two halves.
It saves these splits, generated with different seeds and folds, into a CSV file for future use.

Each function in the script manages a different method for removing elements from a list,
either from the middle or edges, to achieve a specified percentage of remaining dates.
"""

import os
import random
import pandas as pd
from utilities import set_seed, delete_from_extremity, delete_from_middle

# Snakemake parameters and inputs
smk = snakemake  # Snakemake object
attendance_path = smk.input.attendance  # Path to attendance data
folder_path = smk.input.folder  # Folder path containing participant data
seed = smk.params.seed  # Random seed for reproducibility
n_seeds = smk.params.n_seeds  # Number of seeds for different splits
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

# Generate multiple folds and random splits
for i in range(n_seeds):
    # Randomly shuffle participants and split into three equal groups
    random.shuffle(participant_ids)
    users_g0 = participant_ids[:len(participant_ids) // 3]
    users_g2 = participant_ids[len(
        participant_ids) // 3:2 * len(participant_ids) // 3]
    users_g1 = participant_ids[2 * len(participant_ids) // 3:]

    # Record split details for each fold and save dates for each group
    for fold in range(3):
        if fold == 0:
            g0.append(str(users_g0))
            g1.append(str(users_g1))
            g2.append(str(users_g2))
        elif fold == 1:
            g0.append(str(users_g1))
            g1.append(str(users_g0))
            g2.append(str(users_g2))
        else:
            g0.append(str(users_g0))
            g1.append(str(users_g2))
            g2.append(str(users_g1))

        dates_g0_g1_0_list.append(str(dates_g0_g1_0))
        dates_g2_g1_1_list.append(str(dates_g2_g1_1))

        seeds.append(i)
        folds.append(fold)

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
