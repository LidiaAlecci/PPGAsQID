import pandas as pd
from typing import List, Dict
from statistics import mean

# Snakemake parameters and inputs
smk = snakemake
demographics_path: str = smk.input.demographics  # Path to participant demographics data
predictions_path: str = smk.input.predictions  # Path to predictions data
attributes: List[str] = smk.params.attributes  # List of attributes to use
seed_n: str = int(smk.wildcards.seed_n)  # Seed number
fold_n: str = int(smk.wildcards.fold_n)  # Fold number
# List of top-k thresholds for accuracy calculations
tops: List[int] = smk.params.tops
window_size_sec: int = smk.wildcards.window_size_sec  # Window size in seconds
percentage_data: int = smk.params.percentage_data  # Percentage of data used
standardization: str = smk.wildcards.standardization  # Standardization status
sensor: str = smk.params.sensor  # Sensor type used for data collection
# List of top-k thresholds for accuracy calculations
tops_path: str = smk.output.tops_per_user  # Path to save the output

df_predictions = pd.read_csv(predictions_path)
df_predictions['user_1'] = df_predictions['user_1'].astype(str)
df_predictions['user_2'] = df_predictions['user_2'].astype(str)
df_predictions['date_1'] = df_predictions['date_1'].astype(str)
df_predictions['date_2'] = df_predictions['date_2'].astype(str)

# Process predictions per user pairs by calculating mean values
df_predictions['comparisons_per_user_pair'] = df_predictions.groupby(['user_1', 'user_2'])[
    'distance'].transform('count')
df_predictions = df_predictions.groupby(['user_1', 'user_2', 'comparisons_per_user_pair'])[
    ['distance', 'predicted', 'label']].mean().reset_index()

# Identify positive users
positive_users: List[str] = df_predictions[df_predictions['label'] == 1]['user_1'].unique()

# Load demographics data
df_demographics = pd.read_csv(demographics_path)

top_acc: Dict[str, List[float]] = {}
for top in tops:
    correct: int = 0
    for user in positive_users:
        df_user = df_predictions[df_predictions['user_1'] == user].sort_values(
            by=['predicted', 'distance'], ascending=[False, True])
        attributes_user = df_demographics[df_demographics['participant_id'] == user]
        reduced_dataset_B = df_demographics.copy()
        assert len(attributes_user) == 1
        for attribute in attributes:
            reduced_dataset_B = reduced_dataset_B[reduced_dataset_B[attribute]
                                                  == attributes_user[attribute].values[0]]
        df_user = df_user[df_user['user_2'].isin(reduced_dataset_B['participant_id'].tolist())].head(top)
        most_similar_users: List[str] = df_user['user_2'].tolist()
        if user in most_similar_users:
            correct += 1
    top_acc[f'Top_{top}'] = [correct / len(positive_users)]

# Save top-k accuracy results
df_top: pd.DataFrame = pd.DataFrame.from_dict(top_acc)
df_top['Window_size_sec'] = window_size_sec
df_top['Percentage_data'] = percentage_data
df_top['Standardization'] = standardization
df_top['Model'] = 'Static'
df_top['Sensor'] = sensor
df_top['Fold_n'] = fold_n
df_top['Seed_n'] = seed_n
df_top.to_csv(tops_path, index=False)
