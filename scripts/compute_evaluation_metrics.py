"""
This script evaluates model performance on a specified dataset using various scoring metrics.
Metrics are calculated based on true labels and predicted values from the dataset and include
accuracy, precision, recall, F1-score, AUC, and others as defined in 'dict_scoring'. The script
uses Snakemake parameters to configure model name, fold, seed, window size, data percentage, and 
output paths. Results are saved in CSV format.

Each metric in 'dict_scoring' is applied, and scores are stored in 'dict_scores' for output.
"""

import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, \
    f1_score, roc_auc_score, cohen_kappa_score, roc_curve, matthews_corrcoef
from utilities import calculate_eer

# Snakemake parameters and inputs
smk = snakemake
data_path: str = smk.input.data  # Path to the dataset for evaluation
model_name: str = smk.params.model_name  # Name of the model being evaluated
fold_n: str = smk.wildcards.fold_n  # Fold number for cross-validation
seed_n: str = smk.wildcards.seed_n  # Seed index used in the experiment
# Window size in seconds for the dataset
window_size_sec: int = smk.wildcards.window_size_sec
# Percentage of data used for training
percentage_data: float = smk.params.percentage_data
# Standardization indicator
standardization: str = 'Yes' if smk.wildcards.standardization == 'standardized' else 'No'
# Dictionary of scoring metric names and corresponding functions
dict_scoring: dict = eval(smk.params.dict_scoring)
output_table: str = smk.output.table  # Output path for saving the score table

# Load dataset
df = pd.read_csv(data_path)

# Initialize dictionary to store evaluation results
dict_scores = {
    'Model': model_name,
    'Fold': fold_n,
    'Seed': seed_n,
    'Window_size_sec': window_size_sec,
    'Standardization': standardization,
    'Percentage_data': percentage_data
}

# Compute and store each scoring metric
for score_name, score_func in dict_scoring.items():
    if score_name == 'F1':
        # F1-score calculation with weighted averaging for multi-class problems
        dict_scores[score_name] = [
            f1_score(df['label'], df['predicted'], average='weighted')]
    else:
        # General scoring metric calculation
        dict_scores[score_name] = [score_func(df['label'], df['predicted'])]

# Save scores to CSV
pd.DataFrame(dict_scores).to_csv(output_table, index=False)
