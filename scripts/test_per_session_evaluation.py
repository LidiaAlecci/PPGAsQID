"""
This script processes model predictions to compute accuracy metrics for identifying similar users.
The script saves prediction results per session and per user pairs, and calculates top-k accuracy
metrics based on predefined top thresholds and top percentages. The results are saved as CSV files
for further analysis.
"""

import pandas as pd
import os
import logging
from typing import List, Dict

# Snakemake parameters
smk = snakemake  # Snakemake object
# Path to input CSV data with predictions and labels
data_path: str = smk.input.data
log_path: str = smk.log.log  # Path for logging information
# List of top-k thresholds for accuracy calculations
tops: List[int] = smk.params.tops
fold_n: int = smk.wildcards.fold_n  # Fold number in cross-validation
seed_n: int = smk.wildcards.seed_n  # Seed number for reproducibility
# Window size in seconds for data segmentation
window_size_sec: int = smk.wildcards.window_size_sec
percentage_data: int = smk.params.percentage_data  # Percentage of data used
# Standardization status
standardization: str = 'Yes' if smk.wildcards.standardization == 'standardized' else 'No'
sensor: str = smk.params.sensor  # Sensor type used for data collection
# Model label written in the tops outputs (CNN rules do not set it)
model_name: str = getattr(smk.params, 'model_name', 'CNN')
# List of top percentages for accuracy calculations
# tops_percentage: List[int] = smk.params.tops_percentage
# Output path for session-level predictions
predictions_per_session_path: str = smk.output.per_session
# Output path for pair-level predictions
predictions_per_pairs_path: str = smk.output.per_pairs
tops_path: str = smk.output.tops  # Output path for top-k accuracy results
# Output path for top-percentage accuracy results
# tops_percentage_path: str = smk.output.tops_percentage
# Output path for per-user top-ranking positions
tops_per_user_path: str = smk.output.tops_per_user

# Configure logging
logging.basicConfig(filename=log_path,
                    filemode='a',
                    format='%(asctime)s,%(msecs)d - %(name)s - %(levelname)s - %(message)s',
                    datefmt='%H:%M:%S',
                    level=logging.INFO)
log = logging.getLogger(os.path.splitext(os.path.basename(__file__))[0])

# Load data from CSV file
df: pd.DataFrame = pd.read_csv(data_path)
df['user_1'] = df['user_1'].astype(str)
df['user_2'] = df['user_2'].astype(str)
df['date_1'] = df['date_1'].astype(str)
df['date_2'] = df['date_2'].astype(str)

# Process predictions per session
df['comparisons_per_session'] = df.groupby(['user_1', 'user_2', 'date_1', 'date_2'])[
    'distance'].transform('count')
predictions_per_session: pd.DataFrame = df.groupby(['user_1', 'user_2', 'date_1', 'date_2', 'comparisons_per_session'])[
    ['distance', 'predicted', 'label']].mean().reset_index().copy()
predictions_per_session['predicted'] = (
    predictions_per_session['predicted'] >= 0.5).astype(int)
predictions_per_session.to_csv(predictions_per_session_path, index=False)

# Process predictions per user pairs by calculating mean values
df['comparisons_per_user_pair'] = df.groupby(['user_1', 'user_2'])[
    'distance'].transform('count')
df = df.groupby(['user_1', 'user_2', 'comparisons_per_user_pair'])[
    ['distance', 'predicted', 'label']].mean().reset_index()
predictions_per_pairs: pd.DataFrame = df.copy()
predictions_per_pairs['predicted'] = (
    predictions_per_pairs['predicted'] >= 0.5).astype(int)
predictions_per_pairs.to_csv(predictions_per_pairs_path, index=False)

# Identify positive users
positive_users: List[str] = df[df['label'] == 1]['user_1'].unique()

# Calculate top-k accuracy
top_acc: Dict[str, List[float]] = {}
for top in tops:
    correct: int = 0
    for user in positive_users:
        df_user = df[df['user_1'] == user].sort_values(
            by=['predicted', 'distance'], ascending=[False, True]).head(top)
        most_similar_users: List[str] = df_user['user_2'].tolist()
        if user in most_similar_users:
            correct += 1
    # top_acc[f'Top_{top} ({(top*100)//len(df["user_2"].unique())}\\%)'] = [correct / len(positive_users)]
    top_acc[f'Top_{top}'] = [correct / len(positive_users)]

# Save top-k accuracy results
df_top: pd.DataFrame = pd.DataFrame.from_dict(top_acc)
df_top['Window_size_sec'] = window_size_sec
df_top['Percentage_data'] = percentage_data
df_top['Standardization'] = standardization
df_top['Model'] = model_name
df_top['Sensor'] = sensor
df_top['Fold_n'] = fold_n
df_top['Seed_n'] = seed_n
df_top.to_csv(tops_path, index=False)



# Calculate top-percentage accuracy
# top_percentage_acc: Dict[str, List[float]] = {}
# for top_percentage in tops_percentage:
#     correct = 0
#     for user in positive_users:
#         df_user = df[df['user_1'] == user]
#         top = round(len(df_user) * top_percentage / 100)
#         df_user = df_user.sort_values(
#             by=['predicted', 'distance'], ascending=[False, True]).head(top)
#         most_similar_users = df_user['user_2'].tolist()
#         if user in most_similar_users:
#             correct += 1
#     top_percentage_acc[f'Top_{top_percentage}%'] = [
#         correct / len(positive_users)]

# # Save top-percentage accuracy results
# df_top_percentage: pd.DataFrame = pd.DataFrame.from_dict(top_percentage_acc)
# df_top_percentage['Window_size_sec'] = window_size_sec
# df_top_percentage['Percentage_data'] = percentage_data
# df_top_percentage['Standardization'] = standardization
# df_top_percentage['Model'] = 'CNN'
# df_top_percentage['Sensor'] = sensor
# df_top_percentage['Fold_n'] = fold_n
# df_top_percentage['Seed_n'] = seed_n
# df_top_percentage.to_csv(tops_percentage_path, index=False)

# Calculate per-user top ranking positions
dict_user: Dict[str, List[int]] = {}
for user in positive_users:
    df_user = df[df['user_1'] == user].sort_values(
        by=['distance']).reset_index(drop=True)
    index = df_user.index[df_user['user_2'] == user].tolist()
    assert len(index) == 1  # Ensure a unique ranking position for each user
    dict_user[user] = [index[0] + 1]  # Store 1-based ranking position

# Save per-user top ranking positions
df_top_per_user: pd.DataFrame = pd.DataFrame.from_dict(
    dict_user, orient='index', columns=['Top_Rank'])
df_top_per_user['Window_size_sec'] = window_size_sec
df_top_per_user['Percentage_data'] = percentage_data
df_top_per_user['Standardization'] = standardization
df_top_per_user['Model'] = model_name
df_top_per_user['Sensor'] = sensor
df_top_per_user['Fold_n'] = fold_n
df_top_per_user['Seed_n'] = seed_n
df_top_per_user.to_csv(tops_per_user_path, index=False)
