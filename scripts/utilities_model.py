"""
This script defines the components of a Siamese neural network for similarity learning, including:
1. Metric calculation utilities for evaluating model performance.
2. The 'ContrastiveLoss' function to calculate loss for pairs of inputs.
3. The 'SiameseNetwork' model architecture for embedding pairs into a lower-dimensional space.
4. The 'SiameseNetDatasetDask' class for efficiently loading data using Dask, suitable for large datasets.
5. The 'IterableSiameseNetDataset' class for creating an iterable dataset for PyTorch.
"""

import torch
import torch.nn as nn
import numpy as np
import math
from torch.utils.data import Dataset
import dask.dataframe as dd
from typing import Tuple, List, Iterable, Iterator
from torch.utils.data import IterableDataset


def calculate_metrics(pred: np.ndarray, labels: np.ndarray, thresholds: np.ndarray) -> Tuple[np.ndarray, ...]:
    """
    Calculate true positives, true negatives, false positives, and false negatives at different thresholds.

    Args:
        pred (np.ndarray): Array of predicted distances.
        labels (np.ndarray): Array of true labels (binary).
        thresholds (np.ndarray): Array of threshold values.

    Returns:
        Tuple containing arrays of T, F, TP, TN, FP, and FN at each threshold.
    """
    labels_nonzero = labels != 0
    T = np.array([np.sum(np.logical_xor(labels_nonzero, pred > i))
                 for i in thresholds])
    F = np.array([np.sum(np.logical_xor(labels_nonzero, pred <= i))
                 for i in thresholds])
    TP = np.array([np.sum(np.logical_and(np.logical_xor(
        labels_nonzero, pred > i), labels_nonzero)) for i in thresholds])
    TN = T - TP
    FP = np.array([np.sum(np.logical_and(np.logical_xor(
        labels_nonzero, pred <= i), labels_nonzero)) for i in thresholds])
    FN = np.array([np.sum(np.logical_and(np.logical_xor(
        labels_nonzero, pred <= i), ~labels_nonzero)) for i in thresholds])

    return T, F, TP, TN, FP, FN


def compute_acc_thresholds(test_pred: np.ndarray, test_label: np.ndarray, n_thresholds: int = 100) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute accuracy across a range of thresholds.

    Args:
        test_pred (np.ndarray): Array of predicted distances.
        test_label (np.ndarray): Array of true labels.
        n_thresholds (int): Number of thresholds to test.

    Returns:
        acc (np.ndarray): Accuracy values for each threshold.
        thresholds (np.ndarray): Threshold values.
    """
    thresholds = np.linspace(0, np.percentile(test_pred, 80), n_thresholds)
    T, F, TP, TN, FP, FN = calculate_metrics(test_pred, test_label, thresholds)
    acc = (TP + TN) / (T + F)
    return acc, thresholds


def compute_accuracy(y_true: torch.Tensor, dist: torch.Tensor, threshold: float = 0.5) -> float:
    """
    Compute accuracy based on a distance threshold.

    Args:
        y_true (torch.Tensor): True labels.
        dist (torch.Tensor): Computed distances.
        threshold (float): Distance threshold.

    Returns:
        float: Accuracy as a scalar.
    """
    binary_predictions = (dist < threshold).to(torch.float32)
    correct_predictions = torch.sum(binary_predictions == y_true)
    accuracy = correct_predictions / y_true.size(0)
    return accuracy.item()


class ContrastiveLoss(nn.Module):
    """
    Contrastive Loss for Siamese networks, aiming to minimize the distance between similar pairs 
    and maximize the distance between dissimilar pairs up to a margin.
    """

    def __init__(self, margin: float = 1.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin

    def forward(self, distances: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        if label.shape != distances.shape:
            label = label.reshape(distances.shape)
        loss_contrastive = torch.mean(
            label * torch.pow(distances, 2) +
            (1 - label) * torch.pow(torch.clamp(self.margin - distances, min=0.0), 2)
        )
        return loss_contrastive


def init_weights(m: nn.Module):
    """
    Initialize weights for linear and convolutional layers.

    Args:
        m (nn.Module): Layer in the network.
    """
    if isinstance(m, nn.Linear):
        nn.init.kaiming_uniform_(m.weight)
    if isinstance(m, nn.Conv1d):
        nn.init.kaiming_uniform_(m.weight)


class SiameseNetwork(nn.Module):
    """
    Siamese neural network that embeds inputs into a lower-dimensional space for similarity measurement.

    Args:
        input_size (Tuple[int, ...]): Input dimensions for the network.
        embedding_dim (int): Dimensionality of the output embedding.
        dropout (float): Dropout rate for regularization.
    """

    def __init__(self, input_size: Tuple[int, ...], embedding_dim: int = 128, dropout: float = 0.27):
        super(SiameseNetwork, self).__init__()
        self.att = nn.MultiheadAttention(
            embed_dim=input_size[-1], num_heads=10)

        self.cnn1 = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=64, kernel_size=10),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(p=dropout),
            nn.Conv1d(in_channels=64, out_channels=128, kernel_size=7),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(p=dropout)
        )

        self.cnn2 = nn.Sequential(
            nn.Conv1d(in_channels=128, out_channels=128, kernel_size=4),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(p=dropout),
            nn.Conv1d(in_channels=128, out_channels=256, kernel_size=4),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(p=dropout)
        )

        cnn_output_size_2 = self._get_cnn_output_size(
            input_size, [self.cnn1, self.cnn2])

        self.fc1 = nn.Sequential(nn.Linear(
            in_features=cnn_output_size_2, out_features=1024), nn.ReLU(inplace=True))
        self.fc2 = nn.Sequential(
            nn.Linear(in_features=1024, out_features=embedding_dim), nn.Sigmoid())

    def _get_cnn_output_size(self, input_size: Tuple[int, ...], cnn_layers: List[nn.Module]) -> int:
        with torch.no_grad():
            x = torch.zeros(1, *input_size)
            for cnn_layer in cnn_layers:
                x = cnn_layer(x)
            cnn_output_size = x.view(x.size(0), -1).shape[1]
        return cnn_output_size

    def forward_once(self, x: torch.Tensor) -> torch.Tensor:
        output = self.cnn1(x)
        output = self.cnn2(output)
        output = output.view(output.size(0), -1)
        output = self.fc1(output.clone())
        return self.fc2(output)

    def forward(self, input1: torch.Tensor, input2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        output1 = self.forward_once(input1)
        output2 = self.forward_once(input2)
        return output1, output2


class SiameseNetDatasetDask(Dataset):
    """
    Dataset class for Dask-based Siamese networks, loading data in chunks to manage large datasets.

    Args:
        file_path (str): Path to the data file.
        chunk_size (int): Number of samples in each chunk.
        percentage_training (float): Proportion of data used for training.
        validation (bool): Whether the dataset is for validation.
    """

    def __init__(self, file_path: str, chunk_size: int, percentage_training: float, validation: bool):
        self.validation = validation
        self.percentage_training = percentage_training
        self.chunk_size = chunk_size
        self.len_datasample = (dd.read_parquet(
            file_path, engine='pyarrow').shape[-1] - 2) // 2
        len_dataset = len(dd.read_parquet(file_path, engine='pyarrow'))
        self.max_index = len_dataset - 1
        self.len = math.floor(len_dataset * (1 - percentage_training)
                              ) if validation else math.ceil(len_dataset * percentage_training)
        self.current_partition = self.get_partition_from_index(0)
        self.file_path = file_path
        self.data1, self.data2, self.labels = None, None, None
        self.load_partition(self.current_partition)

    def __len__(self) -> int:
        return self.len

    def get_partition_from_index(self, index: int) -> int:
        return (self.max_index - index) // self.chunk_size if self.validation else index // self.chunk_size

    def load_partition(self, partition: int):
        self.current_partition = partition
        columns_data1 = [f'user_1_{i}' for i in range(self.len_datasample)]
        columns_data2 = [f'user_2_{i}' for i in range(self.len_datasample)]
        columns_labels = ['label']

        del self.data1, self.data2, self.labels

        self.data1 = dd.read_parquet(self.file_path, engine='pyarrow', columns=columns_data1, filters=[
                                     ('partition', '=', partition)]).to_dask_array(lengths=True).compute()
        self.data2 = dd.read_parquet(self.file_path, engine='pyarrow', columns=columns_data2, filters=[
                                     ('partition', '=', partition)]).to_dask_array(lengths=True).compute()
        self.labels = dd.read_parquet(self.file_path, engine='pyarrow', columns=columns_labels, filters=[
                                      ('partition', '=', partition)]).to_dask_array(lengths=True).compute()

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        partition = self.get_partition_from_index(index)
        if partition != self.current_partition:
            self.load_partition(partition)

        local_index = ((self.max_index - index) %
                       self.chunk_size) if self.validation else (index % self.chunk_size)
        data1 = self.data1[local_index].reshape(1, -1)
        data2 = self.data2[local_index].reshape(1, -1)
        label = self.labels[local_index]

        return torch.tensor(data1), torch.tensor(data2), torch.tensor(label)


class IterableSiameseNetDataset(IterableDataset):
    """
    An iterable dataset that yields pairs of samples for a Siamese network. 
    This dataset is designed to process an iterable of pairs without loading all data into memory at once.

    Attributes:
        iterable (Iterable[Tuple]): An iterable of paired samples, where each sample is a tuple of inputs.
    """

    def __init__(self, iterable: Iterable[Tuple]):
        self.iterable = iterable

    def __iter__(self) -> Iterator[Tuple]:
        return iter(self.iterable)
