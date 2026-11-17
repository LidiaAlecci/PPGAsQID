"""
This module provides utility functions for data processing, including:
- Seed setting for reproducibility in Python, NumPy, and PyTorch.
- Timestamp adjustment for E4 sensor data based on timezone.
- Consecutive segment and window ID assignment in time-series data.
- Equal Error Rate (EER) calculation for binary classifiers.
- Middle and extremity element removal from lists.
"""

import numpy as np
import random
import torch
import os
import pandas as pd
from datetime import datetime
from pytz import timezone as pytz_timezone
from typing import Union
from scipy.optimize import brentq
from scipy.interpolate import interp1d
from sklearn.metrics import roc_curve


def set_seed(seed: int = 42) -> None:
    """
    Set the random seed for reproducibility in Python and NumPy.

    Args:
        seed (int): The seed to set (default is 42).
    """
    random.seed(seed)
    np.random.seed(seed)


def set_seed_torch(seed: int = 42) -> None:
    """
    Set the random seed for reproducibility in PyTorch and CUDA.

    Sets the seed for Python's random module, NumPy, and PyTorch (including CUDA).
    Configures CuDNN settings for deterministic behavior, ensuring reproducibility
    across multiple runs.

    Args:
        seed (int): The seed to set (default is 42).

    Notes:
        - For CUDA, CuDNN's deterministic and benchmark options are set.
        - Sets 'PYTHONHASHSEED' to ensure consistent hash-based operations.
    """
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)


def add_timestamp_to_e4(df: pd.DataFrame, sensor: str, timezone_offset: int = 0) -> pd.DataFrame:
    """
    Add a timestamp column to an E4 sensor DataFrame, adjusting for timezone.

    Args:
        df (pd.DataFrame): The DataFrame to modify.
        sensor (str): The name of the sensor (e.g., 'IBI', 'ACC').
        timezone_offset (int): Timezone offset in hours for timestamp adjustment (default is 0).

    Returns:
        pd.DataFrame: The modified DataFrame with an added 'time_s' column.

    Notes:
        - For the 'IBI' sensor, timestamps are calculated from the initial time.
        - For other sensors, timestamps are created based on sampling rate.
    """
    timestamp_start: float = df.iloc[0, 0]
    if sensor == 'IBI':
        df.columns = ['time_s', sensor]
        df['time_s'] = df['time_s'].astype(float)
        df = df.iloc[1:].reset_index(drop=True)
        df['time_s'] += timestamp_start + timezone_offset * 3600
        return df

    sampling_rate: float = df.iloc[1, 0]
    df = df.iloc[2:].reset_index(drop=True)
    df.columns = ['X', 'Y', 'Z'] if sensor == 'ACC' else [sensor]
    df['time_s'] = (df.index / sampling_rate) + \
        timestamp_start + timezone_offset * 3600
    return df


def get_timezone_offset(datetime_obj: datetime, tz: Union[str, pytz_timezone]) -> int:
    """
    Calculate timezone offset in hours for a given datetime and timezone.

    Args:
        datetime_obj (datetime): The datetime to convert.
        tz (Union[str, pytz_timezone]): The timezone for conversion.

    Returns:
        int: The timezone offset in hours.
    """
    timezone_obj = pytz_timezone(tz) if isinstance(tz, str) else tz
    return int(datetime_obj.astimezone(timezone_obj).utcoffset().total_seconds() / 3600)


def get_values_middle(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """
    Retrieve the middle n rows of a DataFrame if possible.

    Args:
        df (pd.DataFrame): The input DataFrame.
        n (int): The number of middle rows to retrieve.

    Returns:
        pd.DataFrame: The middle portion of the DataFrame with n rows, or the entire DataFrame if it's too short.
    """
    if len(df) < n:
        return df
    start = (len(df) - n) // 2
    end = start + n if start + n < len(df) else len(df)
    return df.iloc[start:end]


def compute_consecutive_groups(df: pd.DataFrame, threshold: str, tolerance: float = 0.01) -> pd.DataFrame:
    """
    Create a new column 'consecutive_window' with unique identifiers for consecutive segments.

    Args:
        df (pd.DataFrame): The DataFrame to process.
        threshold (str): Threshold time between segments in pandas.Timedelta format.
        tolerance (float): Tolerance in seconds for gap detection (default is 0.01).

    Returns:
        pd.DataFrame: The DataFrame with the 'consecutive_window' column added.
    """
    df = df.sort_values(by=['time_s'])
    df['UNIXTIME'] = pd.to_datetime(df['time_s'], unit='s')
    df['consecutive_window'] = (df['UNIXTIME'].diff() > pd.Timedelta(
        threshold) + pd.Timedelta(seconds=tolerance)).cumsum()
    df = df.drop(columns=['UNIXTIME'])
    return df


def assign_window_id(df: pd.DataFrame, sampling_rate: int, window_size_sec: int) -> pd.DataFrame:
    """
    Assign a unique window ID to each segment based on window size and sampling rate.

    Args:
        df (pd.DataFrame): The DataFrame to assign window IDs to.
        sampling_rate (int): The data's sampling rate in Hz.
        window_size_sec (int): The window size in seconds.

    Returns:
        pd.DataFrame: The DataFrame with a 'window_id' column.
    """
    df = compute_consecutive_groups(df, f'{1/sampling_rate}s')
    df['index_inside_window'] = df.groupby(['consecutive_window']).cumcount()
    df['sub_window'] = df.groupby('consecutive_window')['index_inside_window'].transform(
        lambda x: x // (window_size_sec * sampling_rate))
    df['window_id'] = (df['consecutive_window'].astype(
        str) + '_' + df['sub_window'].astype(str))
    df['window_id'] = df['window_id'].map(
        {old_val: i for i, old_val in enumerate(df['window_id'].unique())})
    df = df.drop(columns=['consecutive_window',
                 'index_inside_window', 'sub_window'])
    return df


def calculate_eer(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """
    Calculate the Equal Error Rate (EER) for a binary classifier's output.

    Args:
        y_true (np.ndarray): Array of true binary labels.
        y_score (np.ndarray): Array of scores or probabilities for the positive class.

    Returns:
        float: The calculated EER value, or NaN if EER calculation encounters NaN values.
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=1)
    if np.isnan(fpr).any() or np.isnan(tpr).any():
        return np.nan
    eer = brentq(lambda x: 1. - x - interp1d(fpr, tpr)(x), 0., 1.)
    return eer


def delete_from_middle(lst: list, n: int) -> list:
    """
    Removes 'n' elements from the middle of a list.

    Args:
        lst (list): The original list from which elements will be removed.
        n (int): Number of elements to remove from the middle.

    Returns:
        list: A new list with the specified number of elements removed from the middle.
    """
    start_index = (len(lst) // 2) - (n // 2)
    end_index = start_index + n
    new_lst = list(lst[:start_index]) + list(lst[end_index:])
    if n < len(lst):
        assert len(new_lst) == len(lst) - \
            n, f'Expected {len(lst) - n} elements, got {len(new_lst)}'
    else:
        new_lst = []
    return new_lst


def delete_from_extremity(lst: list, n: int) -> list:
    """
    Removes 'n' elements from both ends of a list, centered to keep the middle portion.

    Args:
        lst (list): The original list from which elements will be removed.
        n (int): Number of elements to remove from the extremities.

    Returns:
        list: A new list with the specified number of elements removed from both ends.
    """
    start_index = n // 2
    end_index = len(lst) - (n - (n // 2))
    new_lst = lst[start_index:end_index]
    if n < len(lst):
        assert len(new_lst) == len(lst) - \
            n, f'Expected {len(lst) - n} elements, got {len(new_lst)}'
    else:
        assert len(new_lst) == 0, f'Expected 0 elements, got {len(new_lst)}'
    return new_lst
