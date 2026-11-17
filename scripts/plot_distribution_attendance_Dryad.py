"""
This script creates a heatmap visualization to represent data from two time-based datasets
(A and B) for each participant. Each participant's data is split into two halves:
the first half is labeled as 'Dataset A' and the second half as 'Dataset B'.
The resulting heatmap is saved as a high-resolution PDF.
"""

import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from typing import Dict
import numpy as np

# Snakemake parameters
smk = snakemake  # Snakemake object
data_path: str = smk.input.data  # Path to input CSV file with participant data
output_plot: str = smk.output.plot  # Output path for the heatmap plot

# Set plot configurations
plt.rcParams['figure.dpi'] = 600
plt.rcParams['savefig.dpi'] = 600
sns.set_theme()

# Load and preprocess data
df: pd.DataFrame = pd.read_csv(data_path)
df = df.sample(frac=1).reset_index(drop=True).sort_values(by=['date'])
df['date'] = df['date'].apply(
    lambda x: '-'.join(x.split('-')[1:]))  # Format date

# Split participants into three groups
users_g0, users_g1, users_g2 = np.array_split(df['participant_id'].unique(), 3)
df['user_group'] = np.where(df['participant_id'].isin(users_g0), 0,
                            np.where(df['participant_id'].isin(users_g1), 1, 2))

# Split each participant's data into two halves, labeled as 'Dataset A' and 'Dataset B'
df_first_half = df.groupby('participant_id').apply(lambda x: x.iloc[:x.date.size // 2],
                                                   include_groups=False).reset_index()
df_second_half = df.groupby('participant_id').apply(lambda x: x.iloc[x.date.size // 2:],
                                                    include_groups=False).reset_index()
df_first_half['value'] = 1  # Assign label '1' to Dataset A
df_second_half['value'] = 2  # Assign label '2' to Dataset B

# Group 1 participants are present in both datasets
# Group 0 participants are only present in Dataset A
# Group 2 participants are only present in Dataset B
df_second_half.loc[df_second_half['participant_id'].isin(
    users_g0), 'value'] = 0
df_first_half.loc[df_first_half['participant_id'].isin(users_g2), 'value'] = 0

# Combine halves into a single DataFrame
df = pd.concat([df_first_half, df_second_half], ignore_index=True)

# Add the group number to the participant ID
df['participant_id'] = 'Group ' + \
    df['user_group'].astype(str) + ' - ' + df['participant_id'].astype(str)

# Create a pivot table for heatmap representation
heat_map: pd.DataFrame = df.pivot(
    index='participant_id', columns='date', values='value')

# Define color mapping for the heatmap
cmap_dict: Dict[int, str] = {0: 'grey', 1: '#fdce00', 2: '#e69138'}
cmap = ListedColormap([cmap_dict[i] for i in range(len(cmap_dict.keys()))])

# Generate heatmap
ax = sns.heatmap(heat_map, cmap=cmap, cbar=False)
plt.yticks(rotation=0)
plt.xlabel('Date')
plt.ylabel('Participant ID')

# Custom legend to represent Dataset A and Dataset B
custom_lines = [Line2D([0], [0], color=cmap(1), marker='|', linestyle='None',
                       markersize=10, markeredgewidth=3, lw=4),
                Line2D([0], [0], color=cmap(2), marker='|', linestyle='None',
                       markersize=10, markeredgewidth=3, lw=4),
                Line2D([0], [0], color=cmap(0), marker='|', linestyle='None',
                       markersize=10, markeredgewidth=3, lw=4)]
ax.legend(custom_lines, ['Dataset A', 'Dataset B', 'Unassigned'])

for val, label in enumerate(ax.get_yticklabels()):
    if label.get_text().startswith('Group 1'):
        label.set_color('black')
    elif label.get_text().startswith('Group 2'):
        label.set_color('darkgreen')
    else:
        label.set_color('red')

# Save the plot to file
plt.savefig(output_plot, format='pdf', bbox_inches='tight')
