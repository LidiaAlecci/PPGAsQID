"""
This script loads a trained Siamese neural network model and evaluates it on a test dataset.
The model computes pairwise distances between input pairs, and predictions are made based on
a threshold distance value previously determined to be optimal on the validation set.
The true labels, predicted labels, and Euclidean distances are saved in a CSV file.
"""

import numpy as np
import pandas as pd
import time
import random
from math import ceil
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from utilities_model import SiameseNetwork, SiameseNetDatasetDask

# Snakemake parameters and inputs
smk = snakemake
test_path: str = smk.input.test  # Path to test dataset
# Path to model info (for best threshold and input size)
info_model_path: str = smk.input.info_model
model_path: str = smk.input.model  # Path to the trained model
device: torch.device = torch.device(smk.params.device)  # Device (CPU/GPU)
# Window size in seconds
window_size_sec: int = int(smk.wildcards.window_size_sec)
size_chunk_dataset: int = ceil(
    int(smk.params.size_chunk_dataset) / (window_size_sec / 10))  # Chunk size
output_path: str = smk.output.preds  # Path to save predictions

# Load model information and instantiate model
info_model_df = pd.read_csv(info_model_path)
assert len(info_model_df) == 1, 'Model info should contain exactly one entry.'
input_size = eval(info_model_df['input_size'].iloc[0])
embedding_dim = int(info_model_df['embedding_dim'].iloc[0])
best_threshold = float(info_model_df['best_threshold'].iloc[0])
batch_size = int(info_model_df['batch_size'].iloc[0])

best_model = SiameseNetwork(input_size, embedding_dim)
best_model.load_state_dict(torch.load(model_path, weights_only=True))
best_model.to(device)
best_model.eval()

# Load test dataset
dataset = SiameseNetDatasetDask(
    test_path, size_chunk_dataset, 1, validation=False)
dataloader = DataLoader(dataset=dataset, batch_size=batch_size)

# Initialize arrays for storing predictions, labels, and distances
predicted = np.zeros(len(dataloader) * batch_size)
labels = np.zeros(len(dataloader) * batch_size)
euclidean_distances = np.zeros(len(dataloader) * batch_size)

# Evaluate the model on the test dataset
for i, (data1, data2, label) in enumerate(dataloader):
    data1, data2, label = data1.float().to(
        device), data2.float().to(device), label.float().to(device)
    output1, output2 = best_model(data1, data2)
    distances = F.pairwise_distance(
        output1, output2, keepdim=True).cpu().detach().numpy().ravel()

    # Store the computed distances, true labels, and predicted values
    start_index = batch_size * i
    end_index = start_index + len(distances)
    euclidean_distances[start_index:end_index] = distances.ravel()
    labels[start_index:end_index] = label.cpu().detach().numpy().ravel()
    predicted[start_index:end_index] = (
        distances < best_threshold).astype(int).ravel()

# Save predictions, true labels, and distances to CSV
df_output = pd.DataFrame({
    'predicted': predicted[:len(labels)],
    'label': labels,
    'euclidean_distances': euclidean_distances
})
df_output.to_csv(output_path, index=False)
