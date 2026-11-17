"""
This script visualizes the relationship between the percentage of data used and a specified evaluation metric,
plotting a line graph. The output is saved as a high-resolution PDF.
"""

import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from typing import Any
import math

# Snakemake parameters
smk = snakemake  # Snakemake object
# Path to input CSV data containing the evaluation metric and percentage of data used
data_path: str = smk.input.data
# Evaluation metric to be plotted on the y-axis
n_max_session = smk.params.n_max_session  # Maximum number of sessions
# Evaluation metric to be plotted on the y-axis
eval_metric: str = smk.wildcards.metric
output_plot: str = smk.output.plot  # Output path for saving the plot

# Set colormap and plot resolution
cmap: str = 'Blues'
plt.rcParams['figure.dpi'] = 600
plt.rcParams['savefig.dpi'] = 600
sns.set_theme()

# Load data from CSV file
df: pd.DataFrame = pd.read_csv(data_path).rename(columns={'type': 'Type'})

# Create line plot showing the relationship between data percentage and evaluation metric
# (line style distinguishes the models when more than one is present, e.g. SNN and XGBoost tops)
style: str = 'Model' if df['Model'].nunique() > 1 else 'Type'
ax: Any = sns.lineplot(data=df, x="Percentage_data", y=eval_metric, hue="Type", style=style,
                       markers=True, dashes=style == 'Model')
ax.set(xlabel='Percentage of data used', ylabel=eval_metric)
ax.invert_xaxis()
ax.set_xticks([p for p in df['Percentage_data'].unique()])
ax.set_xticklabels(['{:,.0%}'.format(x)
                   for x in ax.get_xaxis().get_majorticklocs()])

# Save the plot to file
plt.savefig(output_plot, format='pdf', bbox_inches='tight')
