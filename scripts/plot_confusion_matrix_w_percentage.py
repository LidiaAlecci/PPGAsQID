"""
This script generates a heatmap from a confusion matrix CSV file, displaying both the
counts and corresponding percentages for each cell. The resulting plot is saved as a
high-resolution PDF.
"""

import pandas as pd
import seaborn as sns
import numpy as np
from matplotlib import pyplot as plt
from typing import List

# Snakemake parameters
smk = snakemake  # Snakemake object
data_path: str = smk.input.data  # Path to input CSV containing the confusion matrix
output_plot: str = smk.output.plot  # Output path for saving the heatmap plot

# Set colormap and plot resolution
cmap: str = 'Blues'
plt.rcParams['figure.dpi'] = 600
plt.rcParams['savefig.dpi'] = 600
sns.set_theme()
sns.set_theme(font_scale=2)

# Load confusion matrix data
df_cm: pd.DataFrame = pd.read_csv(data_path, index_col=0)

# Calculate cell labels with counts and percentages
percentages: List[str] = ['{0:.2%}'.format(
    value) for value in df_cm.values.flatten() / np.sum(df_cm.values)]
counts: List[str] = ['{0:}'.format(value) for value in df_cm.values.flatten()]
labels: np.ndarray = np.asarray([f'{count}\n{percent}' for count, percent in zip(
    counts, percentages)]).reshape(df_cm.shape)

# Plot heatmap
ax = sns.heatmap(df_cm, annot=labels, fmt='', cmap=cmap, cbar=False)
ax.set(xlabel="Predicted", ylabel="True")

# Save the plot to file
plt.savefig(output_plot, format="pdf", bbox_inches="tight")
