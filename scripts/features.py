"""
This module contains various feature extraction functions designed to analyze
time-series data. These functions include statistical, frequency-domain, and
wavelet-based feature extraction methods, each of which returns a specific characteristic
of the input data. The functions are designed to be used with the 'apply' or 'agg'
method in Pandas DataFrames to extract features from each sample in a dataset.
"""

import numpy as np
from scipy.stats import entropy
from scipy.signal import welch
from typing import Tuple, Any, List


def mean_1_st_derivative(x: np.ndarray, **kwargs: Any) -> float:
    """
    Computes the mean of the first derivative of the input array.

    Parameters:
        x (np.ndarray): The input array.
        **kwargs (Any): Additional keyword arguments.

    Returns:
        float: The mean of the first derivative, or NaN if the input has fewer than 2 elements.
    """
    if len(x) < 2:
        return np.nan
    return np.mean(np.diff(x))


mean_1_st_derivative.__name__ = 'mean_1_st_derivative'


def std_1_st_derivative(x: np.ndarray, **kwargs: Any) -> float:
    """
    Computes the standard deviation of the first derivative of the input array.

    Parameters:
        x (np.ndarray): The input array.
        **kwargs (Any): Additional keyword arguments.

    Returns:
        float: The standard deviation of the first derivative, or NaN if the input has fewer than 2 elements.
    """
    if len(x) < 2:
        return np.nan
    return np.std(np.diff(x))


std_1_st_derivative.__name__ = 'std_1_st_derivative'


def mean_2_nd_derivative(x: np.ndarray, **kwargs: Any) -> float:
    """
    Computes the mean of the second derivative of the input array.

    Parameters:
        x (np.ndarray): The input array.
        **kwargs (Any): Additional keyword arguments.

    Returns:
        float: The mean of the second derivative, or NaN if the input has fewer than 2 elements.
    """
    if len(x) < 2:
        return np.nan
    return np.mean(np.diff(x))


mean_2_nd_derivative.__name__ = 'mean_2_nd_derivative'


def std_2_nd_derivative(x: np.ndarray, **kwargs: Any) -> float:
    """
    Computes the standard deviation of the second derivative of the input array.

    Parameters:
        x (np.ndarray): The input array.
        **kwargs (Any): Additional keyword arguments.

    Returns:
        float: The standard deviation of the second derivative, or NaN if the input has fewer than 2 elements.
    """
    if len(x) < 2:
        return np.nan
    return np.std(np.diff(x))


std_2_nd_derivative.__name__ = 'std_2_nd_derivative'


def max_abs(x: np.ndarray, **kwargs: Any) -> float:
    """
    Computes the maximum absolute value of the input array.

    Parameters:
        x (np.ndarray): The input array.
        **kwargs (Any): Additional keyword arguments.

    Returns:
        float: The maximum absolute value, or NaN if the input is empty.
    """
    if len(x) == 0:
        return np.nan
    return np.max(np.abs(x))


max_abs.__name__ = 'max_abs'


def variance(x: np.ndarray, **kwargs: Any) -> float:
    """
    Computes the variance of the input array.

    Parameters:
        x (np.ndarray): The input array.
        **kwargs (Any): Additional keyword arguments.

    Returns:
        float: The variance, or NaN if the input is empty.
    """
    if len(x) == 0:
        return np.nan
    return np.var(x)


variance.__name__ = 'variance'


def abs_energy(x: np.ndarray, **kwargs: Any) -> float:
    """
    Computes the absolute energy of the input array.

    Parameters:
        x (np.ndarray): The input array.
        **kwargs (Any): Additional keyword arguments.

    Returns:
        float: The absolute energy, or NaN if the input is empty.
    """
    if len(x) == 0:
        return np.nan
    return np.dot(x, x)


abs_energy.__name__ = 'abs_energy'


def extract_pos_max_peak_Welch(data: np.ndarray, sampling_rate: int, pos_max: int = 1, **kwargs: Any) -> Tuple[float, float]:
    """
    Extracts the frequency and amplitude of the nth peak from Welch's method on the input data.

    Parameters:
        data (np.ndarray): The input data.
        sampling_rate (int): The sampling rate.
        pos_max (int, optional): The position of the peak to extract.
        **kwargs (Any): Additional keyword arguments.

    Returns:
        Tuple[float, float]: The frequency and amplitude of the peak, or (NaN, NaN) if insufficient data.
    """
    f, Pxx = welch(data, sampling_rate, nperseg=len(data))
    if len(Pxx) <= (pos_max - 1):
        return (np.nan, np.nan)
    peak_coefficient = sorted(Pxx)[-pos_max:][::-1][pos_max - 1]
    peak_freq = f[Pxx.argsort()[-pos_max:][::-1][pos_max - 1]]
    return (peak_freq, peak_coefficient)


def extract_1st_peak_Welch(data: np.ndarray, sampling_rate: int, **kwargs: Any) -> float:
    """
    Extracts the frequency of the first peak from Welch's method on the input data.

    Parameters:
        data (np.ndarray): The input data.
        sampling_rate (int): The sampling rate.
        **kwargs (Any): Additional keyword arguments.

    Returns:
        float: The frequency of the first peak, or NaN if insufficient data.
    """
    return extract_pos_max_peak_Welch(data, sampling_rate, pos_max=1, **kwargs)[0]


extract_1st_peak_Welch.__name__ = '1st_peak_Welch'


def extract_2nd_peak_Welch(data: np.ndarray, sampling_rate: int, **kwargs: Any) -> float:
    """
    Extracts the frequency of the second peak from Welch's method on the input data.

    Parameters:
        data (np.ndarray): The input data.
        sampling_rate (int): The sampling rate.
        **kwargs (Any): Additional keyword arguments.

    Returns:
        float: The frequency of the second peak, or NaN if insufficient data.
    """
    return extract_pos_max_peak_Welch(data, sampling_rate, pos_max=2, **kwargs)[0]


extract_2nd_peak_Welch.__name__ = '2nd_peak_Welch'


def extract_3rd_peak_Welch(data: np.ndarray, sampling_rate: int, **kwargs: Any) -> float:
    """
    Extracts the frequency of the third peak from Welch's method on the input data.

    Parameters:
        data (np.ndarray): The input data.
        sampling_rate (int): The sampling rate.
        **kwargs (Any): Additional keyword arguments.

    Returns:
        float: The frequency of the third peak, or NaN if insufficient data.
    """
    return extract_pos_max_peak_Welch(data, sampling_rate, pos_max=3, **kwargs)[0]


extract_3rd_peak_Welch.__name__ = '3rd_peak_Welch'


def extract_1st_peak_Welch_val(data: np.ndarray, sampling_rate: int, **kwargs: Any) -> float:
    """
    Extracts the amplitude of the first peak from Welch's method on the input data.

    Parameters:
        data (np.ndarray): The input data.
        sampling_rate (int): The sampling rate.
        **kwargs (Any): Additional keyword arguments.

    Returns:
        float: The amplitude of the first peak, or NaN if insufficient data.
    """
    return extract_pos_max_peak_Welch(data, sampling_rate, pos_max=1, **kwargs)[1]


extract_1st_peak_Welch_val.__name__ = '1st_peak_Welch_val'


def extract_2nd_peak_Welch_val(data: np.ndarray, sampling_rate: int, **kwargs: Any) -> float:
    """
    Extracts the amplitude of the second peak from Welch's method on the input data.

    Parameters:
        data (np.ndarray): The input data.
        sampling_rate (int): The sampling rate.
        **kwargs (Any): Additional keyword arguments.

    Returns:
        float: The amplitude of the second peak, or NaN if insufficient data.
    """
    return extract_pos_max_peak_Welch(data, sampling_rate, pos_max=2, **kwargs)[1]


extract_2nd_peak_Welch_val.__name__ = '2nd_peak_Welch_val'


def extract_3rd_peak_Welch_val(data: np.ndarray, sampling_rate: int, **kwargs: Any) -> float:
    """
    Extracts the amplitude of the third peak from Welch's method on the input data.

    Parameters:
        data (np.ndarray): The input data.
        sampling_rate (int): The sampling rate.
        **kwargs (Any): Additional keyword arguments.

    Returns:
        float: The amplitude of the third peak, or NaN if insufficient data.
    """
    return extract_pos_max_peak_Welch(data, sampling_rate, pos_max=3, **kwargs)[1]


extract_3rd_peak_Welch_val.__name__ = '3rd_peak_Welch_val'


def compute_spectral_energy_Welch(x: np.ndarray, sampling_rate: int, normalization: bool = False, **kwargs: Any) -> float:
    """
    Computes the spectral energy of the input array using Welch's method.

    Parameters:
        x (np.ndarray): The input data.
        sampling_rate (int): The sampling rate.
        normalization (bool, optional): If True, normalizes the spectral energy by the length of the input.
        **kwargs (Any): Additional keyword arguments.

    Returns:
        float: The spectral energy.
    """
    _, Pxx = welch(x, sampling_rate, nperseg=len(x))
    spectral_energy = np.sum(np.square(np.abs(Pxx)))
    if normalization:
        spectral_energy /= len(x)
    return spectral_energy


compute_spectral_energy_Welch.__name__ = 'Welch_spectral_energy'


def compute_Welch_entropy(x: np.ndarray, sampling_rate: int, **kwargs: Any) -> float:
    """
    Computes the entropy of the input array's power spectral density using Welch's method.

    Parameters:
        x (np.ndarray): The input data.
        sampling_rate (int): The sampling rate.
        **kwargs (Any): Additional keyword arguments.

    Returns:
        float: The entropy of the power spectral density.
    """
    _, Pxx = welch(x, sampling_rate, nperseg=len(x))
    return entropy(np.abs(Pxx))


compute_Welch_entropy.__name__ = 'Welch_entropy'


def compute_abs_Welch(x: np.ndarray, sampling_rate: int, **kwargs: Any) -> List[float]:
    """
    Computes the absolute values of the power spectral density using Welch's method.

    Parameters:
        x (np.ndarray): The input data.
        sampling_rate (int): The sampling rate.
        **kwargs (Any): Additional keyword arguments.

    Returns:
        List[float]: The absolute values of the power spectral density.
    """
    _, Pxx = welch(x, sampling_rate, nperseg=len(x))
    return np.abs(Pxx).flatten().tolist()


compute_abs_Welch.__name__ = 'Welch'


def extract_pos_max_peak_RFFT(data: np.ndarray, sampling_rate: int, pos_max: int = 1, **kwargs: Any) -> Tuple[float, float]:
    """
    Extracts the frequency and amplitude of the nth peak from the RFFT of the input data.

    Parameters:
        data (np.ndarray): The input data.
        sampling_rate (int): The sampling rate.
        pos_max (int, optional): The position of the peak to extract.
        **kwargs (Any): Additional keyword arguments.

    Returns:
        Tuple[float, float]: The frequency and amplitude of the nth peak, or (NaN, NaN) if insufficient data.
    """
    fft_data = np.abs(np.fft.rfft(data))
    freqs = np.fft.rfftfreq(len(data), d=1/sampling_rate)
    if len(fft_data) <= (pos_max - 1):
        return (np.nan, np.nan)
    peak_coefficient = np.sort(fft_data)[-pos_max:][::-1][pos_max - 1]
    peak_freq = freqs[np.argsort(fft_data)[-pos_max:][::-1][pos_max - 1]]
    return (peak_freq, peak_coefficient)


def extract_1st_peak_RFFT(data: np.ndarray, sampling_rate: int, **kwargs: Any) -> float:
    """
    Extracts the frequency of the first peak from the RFFT of the input data.

    Parameters:
        data (np.ndarray): The input data.
        sampling_rate (int): The sampling rate.
        **kwargs (Any): Additional keyword arguments.

    Returns:
        float: The frequency of the first peak, or NaN if insufficient data.
    """
    return extract_pos_max_peak_RFFT(data, sampling_rate, pos_max=1, **kwargs)[0]


extract_1st_peak_RFFT.__name__ = '1st_peak_RFFT'


def extract_2nd_peak_RFFT(data: np.ndarray, sampling_rate: int, **kwargs: Any) -> float:
    """
    Extracts the frequency of the second peak from the RFFT of the input data.

    Parameters:
        data (np.ndarray): The input data.
        sampling_rate (int): The sampling rate.
        **kwargs (Any): Additional keyword arguments.

    Returns:
        float: The frequency of the second peak, or NaN if insufficient data.
    """
    return extract_pos_max_peak_RFFT(data, sampling_rate, pos_max=2, **kwargs)[0]


extract_2nd_peak_RFFT.__name__ = '2nd_peak_RFFT'


def extract_3rd_peak_RFFT(data: np.ndarray, sampling_rate: int, **kwargs: Any) -> float:
    """
    Extracts the frequency of the third peak from the RFFT of the input data.

    Parameters:
        data (np.ndarray): The input data.
        sampling_rate (int): The sampling rate.
        **kwargs (Any): Additional keyword arguments.

    Returns:
        float: The frequency of the third peak, or NaN if insufficient data.
    """
    return extract_pos_max_peak_RFFT(data, sampling_rate, pos_max=3, **kwargs)[0]


extract_3rd_peak_RFFT.__name__ = '3rd_peak_RFFT'


def extract_1st_peak_RFFT_val(data: np.ndarray, sampling_rate: int, **kwargs: Any) -> float:
    """
    Extracts the amplitude of the first peak from the RFFT of the input data.

    Parameters:
        data (np.ndarray): The input data.
        sampling_rate (int): The sampling rate.
        **kwargs (Any): Additional keyword arguments.

    Returns:
        float: The amplitude of the first peak, or NaN if insufficient data.
    """
    return extract_pos_max_peak_RFFT(data, sampling_rate, pos_max=1, **kwargs)[1]


extract_1st_peak_RFFT_val.__name__ = '1st_peak_RFFT_val'


def extract_2nd_peak_RFFT_val(data: np.ndarray, sampling_rate: int, **kwargs: Any) -> float:
    """
    Extracts the amplitude of the second peak from the RFFT of the input data.

    Parameters:
        data (np.ndarray): The input data.
        sampling_rate (int): The sampling rate.
        **kwargs (Any): Additional keyword arguments.

    Returns:
        float: The amplitude of the second peak, or NaN if insufficient data.
    """
    return extract_pos_max_peak_RFFT(data, sampling_rate, pos_max=2, **kwargs)[1]


extract_2nd_peak_RFFT_val.__name__ = '2nd_peak_RFFT_val'


def extract_3rd_peak_RFFT_val(data: np.ndarray, sampling_rate: int, **kwargs: Any) -> float:
    """
    Extracts the amplitude of the third peak from the RFFT of the input data.

    Parameters:
        data (np.ndarray): The input data.
        sampling_rate (int): The sampling rate.
        **kwargs (Any): Additional keyword arguments.

    Returns:
        float: The amplitude of the third peak, or NaN if insufficient data.
    """
    return extract_pos_max_peak_RFFT(data, sampling_rate, pos_max=3, **kwargs)[1]


extract_3rd_peak_RFFT_val.__name__ = '3rd_peak_RFFT_val'


def compute_spectral_energy_RFFT(x: np.ndarray, normalization: bool = False, **kwargs: Any) -> float:
    """
    Computes the spectral energy of the input array using RFFT.

    Parameters:
        x (np.ndarray): The input data.
        normalization (bool, optional): If True, normalizes the spectral energy by the length of the input.
        **kwargs (Any): Additional keyword arguments.

    Returns:
        float: The spectral energy.
    """
    spectral_energy = np.sum(np.square(np.abs(np.fft.rfft(x))))
    if normalization:
        spectral_energy /= len(x)
    return spectral_energy


compute_spectral_energy_RFFT.__name__ = 'RFFT_spectral_energy'


def compute_RFFT_entropy(x: np.ndarray, **kwargs: Any) -> float:
    """
    Computes the entropy of the absolute values of the RFFT of the input array.

    Parameters:
        x (np.ndarray): The input array.
        **kwargs (Any): Additional keyword arguments.

    Returns:
        float: The entropy of the RFFT absolute values.
    """
    return entropy(np.abs(np.fft.rfft(x)))


compute_RFFT_entropy.__name__ = 'RFFT_entropy'


def compute_abs_RFFT(x: np.ndarray, **kwargs: Any) -> List[float]:
    """
    Computes the absolute values of the RFFT of the input array.

    Parameters:
        x (np.ndarray): The input array.
        **kwargs (Any): Additional keyword arguments.

    Returns:
        List[float]: The absolute values of the RFFT.
    """
    return np.abs(np.fft.rfft(x)).flatten().tolist()


compute_abs_RFFT.__name__ = 'RFFT'


def extract_cA(x: List[np.ndarray], **kwargs: Any) -> List[float]:
    """
    Extracts the approximation coefficients from a wavelet transform result.

    Parameters:
        x (List[np.ndarray]): A list containing wavelet transform coefficients.
        **kwargs (Any): Additional keyword arguments.

    Returns:
        List[float]: The approximation coefficients.
    """
    return x[0]


extract_cA.__name__ = 'cA'


def extract_cD(x: List[np.ndarray], **kwargs: Any) -> List[float]:
    """
    Extracts the detail coefficients from a wavelet transform result.

    Parameters:
        x (List[np.ndarray]): A list containing wavelet transform coefficients.
        **kwargs (Any): Additional keyword arguments.

    Returns:
        List[float]: The detail coefficients.
    """
    return x[1]


extract_cD.__name__ = 'cD'


def p_25(x: np.ndarray, **kwargs: Any) -> float:
    """
    Computes the 25th percentile of the input array.

    Parameters:
        x (np.ndarray): The input array.
        **kwargs (Any): Additional keyword arguments.

    Returns:
        float: The 25th percentile, or NaN if the input is empty.
    """
    x = np.array(x).astype(float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan
    return np.percentile(x, 25)


p_25.__name__ = '25p'


def p_75(x: np.ndarray, **kwargs: Any) -> float:
    """
    Computes the 75th percentile of the input array.

    Parameters:
        x (np.ndarray): The input array.
        **kwargs (Any): Additional keyword arguments.

    Returns:
        float: The 75th percentile, or NaN if the input is empty.
    """
    x = np.array(x).astype(float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan
    return np.percentile(x, 75)


p_75.__name__ = '75p'


def diff_min_max(x: np.ndarray, **kwargs: Any) -> float:
    """
    Computes the difference between the maximum and minimum values of the input array.

    Parameters:
        x (np.ndarray): The input array.
        **kwargs (Any): Additional keyword arguments.

    Returns:
        float: The difference between max and min, or NaN if the input is empty.
    """
    x = np.array(x).astype(float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan
    return np.max(x) - np.min(x)


diff_min_max.__name__ = 'diff_min_max'


def cross_mean(x: np.ndarray, **kwargs: Any) -> int:
    """
    Counts the number of times the input array crosses its mean.

    Parameters:
        x (np.ndarray): The input array.
        **kwargs (Any): Additional keyword arguments.

    Returns:
        int: The count of mean crossings, or NaN if the input is empty.
    """
    x = np.array(x).astype(float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan
    mean = np.min(x)
    cross_count = np.sum((x[:-1] > mean) != (x[1:] > mean))
    return cross_count


cross_mean.__name__ = 'cross_mean'
