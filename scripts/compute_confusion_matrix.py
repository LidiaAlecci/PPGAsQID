"""
This script calculates and processes a confusion matrix from classification results.
It reads input data, computes a confusion matrix, normalizes it, and saves both the raw
and normalized confusion matrices to separate CSV files. The script ensures proper formatting
of labels as 'Different' and 'Same' for easier interpretability.
"""

import pandas as pd
from sklearn.metrics import confusion_matrix
import numpy as np

# Snakemake parameters and inputs
smk = snakemake  # Snakemake object
data_path: str = smk.input.data  # Path to the input CSV data file
output_table: str = smk.output.table  # Path for saving the normalized confusion matrix
output_raw_table: str = smk.output.raw  # Path for saving the raw confusion matrix

# Load the data
df: pd.DataFrame = pd.read_csv(data_path)

# Sort the data by true labels and predictions for better organization
df = df.sort_values(by=['label', 'predicted'])

# Compute the raw confusion matrix
cm: np.ndarray = confusion_matrix(df['label'], df['predicted'], labels=[0, 1])

# Define index names for the confusion matrix
cm_indexes = ['Different', 'Same']

# Save the raw confusion matrix to CSV
pd.DataFrame(cm, index=cm_indexes, columns=cm_indexes).to_csv(output_raw_table)

# Normalize the confusion matrix
cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
cm = np.round(cm, 2)

# Create a DataFrame for the normalized confusion matrix
df_cm: pd.DataFrame = pd.DataFrame(cm, index=cm_indexes, columns=cm_indexes)

# Save the normalized confusion matrix to CSV
df_cm.to_csv(output_table)
