"""
This script processes model evaluation results by aggregating scores for each model
based on specified metrics, and exports the results as both CSV and LaTeX tables.
The scores are grouped by model type, window size, and standardization technique,
and for each metric, the mean and its spread are calculated and displayed: the standard error
of the runs in the group (default), or the standard deviation if `params.error` is 'std'.
"""

import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, \
    f1_score, roc_auc_score, cohen_kappa_score, roc_curve, matthews_corrcoef
from scipy.optimize import brentq
from scipy.interpolate import interp1d
from utilities import calculate_eer
import numpy as np
from typing import Dict

# Snakemake parameters
smk = snakemake  # Snakemake object
# Path to input CSV data with model evaluation scores
data_path: str = smk.input.data
dict_scoring: Dict[str, callable] = eval(
    smk.params.dict_scoring)  # Dictionary of scoring metrics
output_table_path: str = smk.output.table  # Output path for CSV results table
aggregated_by: list = eval(smk.params.aggregated_by)  # List of columns to aggregate by
# Output path for LaTeX formatted table
latex_table_path: str = smk.output.latex
# Spread reported after ±: 'sem' (standard error, default) or 'std' (standard deviation)
error: str = getattr(smk.params, 'error', 'sem')
assert error in ('sem', 'std')

# Load data from CSV file
df: pd.DataFrame = pd.read_csv(data_path)

# Aggregate metrics by model, window size, and standardization method
aggregated: pd.DataFrame = df.groupby(aggregated_by)[
    list(dict_scoring.keys())].agg(['mean', error])
# Format mean ± spread for each metric (sem = std / sqrt(n runs in the group))
aggregated = pd.concat([pd.Series(aggregated[metric]['mean'].round(2).astype(str) + ' ± ' +
                        aggregated[metric][error].round(2).astype(str), name=metric)
                        for metric in dict_scoring.keys()],
                       axis=1)

# Save the aggregated results as a CSV file
aggregated.reset_index().to_csv(output_table_path, index=False)

# Generate LaTeX table from the aggregated data
latex_table: str = aggregated.to_latex(index=True, escape=False)
with open(latex_table_path, 'w') as f:
    f.write(latex_table)
