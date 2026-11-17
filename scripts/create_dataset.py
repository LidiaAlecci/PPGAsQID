"""
This script processes user data pairs, matching them with entries in the lookup table.
Data is processed in chunks to manage memory and computation load, and the script tracks
the total positive and negative samples generated. Results are saved as Parquet files
in a specified output path.
"""

import dask.dataframe as dd
from tqdm import tqdm
from math import ceil
import pyarrow.parquet as pq
import fastparquet
import logging
import os
import pandas as pd

# Snakemake parameters and inputs
smk = snakemake
data_path: str = smk.input.data  # Path to input data
pairs_path: str = smk.input.pairs  # Path to pairs data for matching
# Sampling rate for the E4 BVP sensor
sampling_rate: int = int(smk.params.sampling_rate)
# Window size in seconds
window_size_sec: int = int(smk.wildcards.window_size_sec)
# Chunk size for dataset processing
size_chunk_dataset: int = ceil(
    int(smk.params.size_chunk_dataset) / (window_size_sec / 10))
output_path: str = smk.output.table  # Path for saving output data
log_path: str = smk.log.log  # Path for logging file

# Set up logging
logging.basicConfig(filename=log_path,
                    filemode='a',
                    format='%(asctime)s,%(msecs)d - %(name)s - %(levelname)s - %(message)s',
                    datefmt='%H:%M:%S',
                    level=logging.INFO)
log = logging.getLogger(os.path.splitext(os.path.basename(__file__))[0])

# Define data types for the output columns
dtypes = {**{f'user_{j}_{i}': 'float' for i in range(sampling_rate * int(window_size_sec)) for j in ['1', '2']},
          **{'label': 'int', 'partition': 'int'}}

# Initialize empty output file with specified schema
dd.from_pandas(pd.DataFrame([], columns=dtypes.keys()).astype(dtype=dtypes), npartitions=1).to_parquet(
    output_path, write_index=False, write_metadata_file=True, partition_on='partition', compression='snappy', compute=True)

# Load input data
data = pd.read_parquet(data_path, engine='fastparquet')

# Initialize counters for sample statistics
total_samples: int = 0
positive_samples: int = 0
negative_samples: int = 0

# Read pairs data
df = pq.ParquetFile(pairs_path)
total_iter = ceil(df.metadata.num_rows / size_chunk_dataset)
print('Total iterations/partitions:', total_iter)

# Process each chunk of pairs data
for i, df_it in tqdm(enumerate(df.iter_batches(batch_size=size_chunk_dataset)), total=total_iter):
    chunk_df = df_it.to_pandas()

    # Match data from first user and merge with data
    chunk_df = chunk_df.merge(data, how='left', left_on=['user_1', 'date_1', 'window_id_1'],
                              right_on=['user', 'date', 'window_id'])\
        .rename(columns={f'val_{i}': f'user_1_{i}' for i in range(sampling_rate * window_size_sec)})\
        .drop(['user', 'date', 'window_id'], axis=1)

    # Match data from second user and merge with data
    chunk_df = chunk_df.merge(data, how='left', left_on=['user_2', 'date_2', 'window_id_2'],
                              right_on=['user', 'date', 'window_id'])\
        .rename(columns={f'val_{i}': f'user_2_{i}' for i in range(sampling_rate * window_size_sec)})\
        .drop(['user', 'date', 'window_id'], axis=1)

    # Label the data based on whether users match
    chunk_df['label'] = chunk_df['user_1'] == chunk_df['user_2']
    total_samples += len(chunk_df)
    positive_samples += chunk_df['label'].sum()
    negative_samples += (chunk_df['user_1'] != chunk_df['user_2']).sum()

    # Drop non-essential columns
    chunk_df = chunk_df.drop(
        ['user_1', 'date_1', 'window_id_1', 'user_2', 'date_2', 'window_id_2'], axis=1)

    # Check for NaN values and add partition column
    assert chunk_df.isnull().sum().values.any() == 0, 'There are ' + \
        f'{chunk_df.isnull().sum().sum()} NaN values in the dataframe,' + \
        f'{len(chunk_df.isnull().any(axis=1))}'
    chunk_df['partition'] = i

    # Append chunk to output parquet file
    dd.from_pandas(chunk_df, npartitions=1).to_parquet(output_path, engine='fastparquet',
                                                       write_index=False, append=True, partition_on='partition',
                                                       compression='snappy', compute=True)

# Log final statistics
log.info('Total samples: %s', total_samples)
log.info('Total positives: %s', positive_samples)
log.info('Total negatives: %s', negative_samples)
log.info('Percentage positive: %s', positive_samples / total_samples)
log.info('Percentage negative: %s', negative_samples / total_samples)
