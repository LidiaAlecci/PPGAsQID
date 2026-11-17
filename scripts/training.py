"""
This script trains a Siamese neural network using contrastive loss on a time-series dataset.
The model is optimized to embed similar instances closer together while separating dissimilar ones.
Training and validation losses are saved for analysis, and the best-performing model is saved based on validation performance.
After training, the optimal threshold for similarity is determined based on Euclidean distance, and key model details are saved.
"""

import time
import numpy as np
import pandas as pd
import random
import logging
import os
from math import ceil
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.utils.data import DataLoader
from utilities import set_seed_torch
from utilities_model import (
    ContrastiveLoss, SiameseNetDatasetDask, init_weights, compute_accuracy, SiameseNetwork, compute_acc_thresholds
)
from torch.optim.lr_scheduler import ReduceLROnPlateau

# Snakemake parameters and inputs
smk = snakemake
training_path: str = smk.input.training  # Path to training data
seed: int = smk.params.seed  # Random seed
device: torch.device = torch.device(smk.params.device)  # Device (CPU/GPU)
# Dimensionality of the embedding layer
embedding_dim: int = smk.params.embedding_dim
learning_rate: float = smk.params.learning_rate  # Learning rate for optimizer
epochs: int = smk.params.epochs  # Number of training epochs
# Percentage of data for training
percentage_training: float = smk.params.percentage_training
# Window size in seconds
window_size_sec: int = int(smk.wildcards.window_size_sec)
size_chunk_dataset: int = ceil(int(
    # Chunk size for dataset
    smk.params.size_chunk_dataset) / (window_size_sec / 10))
batch_size: int = smk.params.batch_size  # Batch size for training
standardize: bool = smk.params.standardize  # Standardization flag
model_path: str = smk.output.model  # Output path for the trained model
info_model_path: str = smk.output.info_model  # Output path for model information
log_path: str = smk.log.log  # Path to the logging file
weight_decay: float = smk.params.weight_decay  # Weight decay for optimizer
training_loss_path: str = smk.output.training_loss  # Output path for training loss
# Output path for validation loss
validation_loss_path: str = smk.output.validation_loss

# Initialize logging
logging.basicConfig(filename=log_path, filemode='a',
                    format='%(asctime)s - %(levelname)s - %(message)s', level=logging.INFO)
log = logging.getLogger(os.path.splitext(os.path.basename(__file__))[0])

# Set random seed for reproducibility
set_seed_torch(seed)

# Load training and validation datasets
training_dataset = SiameseNetDatasetDask(
    training_path, size_chunk_dataset, percentage_training, validation=False)
validation_dataset = SiameseNetDatasetDask(
    training_path, size_chunk_dataset, percentage_training, validation=True)

# Create data loaders
training_dataloader = DataLoader(
    dataset=training_dataset, batch_size=batch_size)
validation_dataloader = DataLoader(
    dataset=validation_dataset, batch_size=batch_size)

# Initialize Siamese model
sample_data = next(iter(training_dataloader))
input_size = sample_data[0].size()[1:]  # Exclude batch size
siamese_net = SiameseNetwork(input_size, embedding_dim)
siamese_net.apply(init_weights)
siamese_net.to(device)
log.info(f'Model created with '
         f'{sum(p.numel() for p in siamese_net.parameters())} parameters.')

# Set up training components
criterion = ContrastiveLoss()
optimizer = optim.Adam(siamese_net.parameters(
), lr=learning_rate, weight_decay=weight_decay, betas=(0.9, 0.99))
scheduler = ReduceLROnPlateau(optimizer, 'min')

# Tracking variables for training and validation
counter, loss_history, val_loss_history = [], [], []
best_model_state = None

# Training loop
log.info('Start training...')
for epoch in range(epochs):
    siamese_net.train()
    training_loss, training_acc = 0.0, 0.0

    # Training over batches
    for data1, data2, label in training_dataloader:
        data1, data2, label = data1.float().to(
            device), data2.float().to(device), label.float().to(device)
        optimizer.zero_grad()
        output1, output2 = siamese_net(data1, data2)
        distances = F.pairwise_distance(output1, output2, keepdim=True)
        loss_contrastive = criterion(distances, label)
        loss_contrastive.backward()
        nn.utils.clip_grad_norm_(
            siamese_net.parameters(), 1.0)  # Gradient clipping
        optimizer.step()
        training_loss += loss_contrastive.item()
        training_acc += compute_accuracy(label, distances)

    training_loss /= len(training_dataloader)
    training_acc /= len(training_dataloader)
    scheduler.step(training_loss)
    counter.append(epoch)
    loss_history.append(training_loss)

    # Validation phase
    siamese_net.eval()
    val_loss, val_acc = 0.0, 0.0
    with torch.no_grad():
        for data1, data2, label in validation_dataloader:
            data1, data2, label = data1.float().to(
                device), data2.float().to(device), label.float().to(device)
            output1, output2 = siamese_net(data1, data2)
            distances = F.pairwise_distance(output1, output2, keepdim=True)
            val_loss += criterion(distances, label).item()
            val_acc += compute_accuracy(label, distances)

    val_loss /= len(validation_dataloader)
    val_acc /= len(validation_dataloader)
    val_loss_history.append(val_loss)

    # Save the best model based on validation loss
    if val_loss == min(val_loss_history) or epoch == 0:
        best_model_state = copy.deepcopy(siamese_net.cpu().state_dict())
        siamese_net.to(device)
    
    # Log training and validation metrics
    log.info(f'Epoch {epoch + 1}/{epochs}')
    log.info(f'Training loss: {training_loss:.4f}, Training accuracy: {training_acc:.4f}')
    log.info(f'Validation loss: {val_loss:.4f}, Validation accuracy: {val_acc:.4f}')

# Save the best model
torch.save(best_model_state, model_path)

# Save training and validation losses
pd.DataFrame({'iteration': counter, 'loss': loss_history}
             ).to_csv(training_loss_path, index=False)
pd.DataFrame({'iteration': counter, 'loss': val_loss_history}
             ).to_csv(validation_loss_path, index=False)

# Evaluate the best model for optimal threshold determination
with torch.no_grad():
    best_model = SiameseNetwork(input_size, embedding_dim)
    best_model.load_state_dict(torch.load(model_path, weights_only=True))
    best_model.to(device)
    best_model.eval()

    euclidean_distances, labels = [], []
    for data1, data2, label in validation_dataloader:
        data1, data2, label = data1.float().to(
            device), data2.float().to(device), label.float().to(device)
        output1, output2 = best_model(data1, data2)
        distances = F.pairwise_distance(
            output1, output2, keepdim=True).cpu().numpy().ravel()
        euclidean_distances.extend(distances)
        labels.extend(label.cpu().numpy().ravel())

# Compute optimal threshold and accuracy
acc, thresholds = compute_acc_thresholds(
    np.array(euclidean_distances), np.array(labels))
best_threshold_distance = thresholds[np.nanargmax(acc)]
best_accuracy = np.nanmax(acc)
log.info('Best threshold distance: %s', str(best_threshold_distance))
log.info('Best accuracy: %s', str(best_accuracy))
# Save model information
df_info = pd.DataFrame({
    'input_size': [str(input_size)], 'embedding_dim': [embedding_dim],
    'best_threshold': [best_threshold_distance], 'best_accuracy': [best_accuracy],
    'standardize': [int(standardize)], 'learning_rate': [learning_rate],
    'batch_size': [batch_size], 'epochs': [epochs], 'seed': [seed]
})
df_info.to_csv(info_model_path, index=False)
