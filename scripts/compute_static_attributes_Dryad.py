import pandas as pd
import logging
import os
from typing import List

# Snakemake parameters and inputs
smk = snakemake  # Snakemake object
data_path: str = smk.input.data  # Path to the input CSV data file
# List of static attributes to compute
static_attributes: List[str] = smk.params.static_attributes
log_path: str = smk.log.log  # Path for logging information
# Path for saving the static attributes table
output_table: str = smk.output.table
# static_attributes = ['Stress level', 'Increased Workload']

# Configure logging
logging.basicConfig(filename=log_path,
                    filemode='a',
                    format='%(asctime)s,%(msecs)d - %(name)s - %(levelname)s - %(message)s',
                    datefmt='%H:%M:%S',
                    level=logging.INFO)
log = logging.getLogger(os.path.splitext(os.path.basename(__file__))[0])

# Load the data
df: pd.DataFrame = pd.read_excel(data_path)
df = df.drop(columns=['Start time', 'End time',
             'duration', 'date', 'Description'])
df = df.replace(to_replace='na', value=pd.NA)
for column in df.columns:
    if column == 'ID':
        continue
    log.info(column.capitalize())
    log.info('Variance of %s is %s', column, df[column].var())
    log.info('Distribution values per ID')
    log.info('%s', df.groupby('ID')[column].mean())
    log.info('=========================')
    log.info('=========================')

df = df[['ID'] + static_attributes]
df = df.groupby('ID').mean()
df['Stress level'] = df['Stress level'].astype(float).round()
df['Increased Workload'] = df['Increased Workload'].astype(float).apply(
    lambda x: 0 if x <= 0.25 else 0.5 if x <= 0.5 else 0.75 if x <= 0.75 else 1)

df.reset_index().rename(columns={'ID': 'participant_id'}).to_csv(
    output_table, index=False)
