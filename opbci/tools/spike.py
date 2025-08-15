"""Basic functions to deal with ephys data"""


import numpy as np
import scipy

from scipy.ndimage import convolve1d
from scipy.signal.windows import gaussian
from sklearn.decomposition import PCA

def get_fr(
    spike_train: np.ndarray,
    sampling_rate: float,
    sigma_s: float = 0.03,
    win_duration_s: float = 0.1,
) -> np.ndarray:
    """
    Calculates the instantaneous firing rate by smoothing a 2D spike train
    (time x channels/neurons) with a Gaussian kernel.

    Parameters:
    - spike_train (numpy.ndarray): A 2D array (time_samples x num_channels)
                                where each column is a spike train (e.g., 1s for spikes, 0s otherwise).
    - sampling_rate (float): The sampling rate of the spike train in Hz (samples per second).
                            Must be positive.
    - sigma_s (float): Standard deviation of the Gaussian kernel in seconds.
                    Controls the amount of smoothing. Must be non-negative. Defaults to 0.03s (30ms).
    - win_duration_s (float, optional): Explicit duration of the Gaussian kernel in seconds.
                                    If None, the duration is determined automatically
                                    based on `sigma_s` and `kernel_duration_factor`.
                                    Must be non-negative if provided.
    Returns:
    - instantaneous_rate (numpy.ndarray): A 2D array with the same shape as `spike_train`,
                                        containing the smoothed instantaneous firing rate (Hz)
                                        for each channel/neuron.
    """
    # 1. Input Validation
    if not isinstance(spike_train, np.ndarray):
        raise TypeError("spike_train must be a numpy array.")
    if spike_train.ndim != 2:
        raise ValueError(
            f"spike_train must be a 2D array (time x channels), but got shape {spike_train.shape}."
        )

    # 2. Calculate Kernel Parameters in Samples
    sigma_samples = sigma_s * sampling_rate

    # Ensure odd length for symmetry: total_duration = 2*half_duration + 1 sample
    half_win_duration_samples = int(
        np.ceil((win_duration_s * sampling_rate - 1) / 2)
    )

    # Total kernel length M (must be odd)
    kernel_len_samples = 2 * half_win_duration_samples + 1

    # Check if kernel length is sensible compared to data length
    assert kernel_len_samples <= spike_train.shape[0], \
            f"Calculated kernel length ({kernel_len_samples}) is > data length ({spike_train.shape[0]}). "

    # 3. Generate and Normalize Gaussian Kernel
    kernel = gaussian(M=kernel_len_samples, std=sigma_samples)

    # Normalize the kernel to sum to 1 - crucial for convolution
    kernel_sum = np.sum(kernel)
    kernel = kernel / kernel_sum

    # 4. Perform Convolution using scipy.ndimage.convolve1d
    # convolve1d applies the 1D kernel along the specified axis (axis=0 for time)
    # mode='constant', cval=0.0 pads with zeros, common for spike trains
    smoothed_spike_train = convolve1d(
        spike_train.astype(float),  # Ensure float input
        weights=kernel,
        axis=0,  # Apply along the time axis
        mode="constant",
        cval=0.0,
    )

    # 5. Calculate Instantaneous Rate
    # Multiply by sampling rate to convert smoothed spike counts/probability to Hz
    instantaneous_rate = smoothed_spike_train * sampling_rate

    return instantaneous_rate

def resample(
    data: np.ndarray,
    original_bin: float,
    new_bin: float,
) -> np.ndarray:
    """
    Resamples the input data to a new sampling rate using linear interpolation.

    Parameters:
    - data (numpy.ndarray): The input data to be resampled: time x channels.
    - original_bin (float): The original bin size of the data.
    - new_bin (float): The desired new bin size. Same unit as `original_bin`.

    Returns:
    - numpy.ndarray: The resampled data.
    """
    if original_bin <= 0 or new_bin <= 0:
        raise ValueError("Sampling rates must be positive.")
    
    original_num_samples = len(data)
    resampling_ratio = original_bin / new_bin
    new_num_samples = int(original_num_samples * resampling_ratio)
    new_data = scipy.signal.resample(data, new_num_samples)
    
    return new_data


def pca_pr(arr: np.ndarray | PCA) -> float:
    """
    Estimate the data's dimensionality using PCA and participation ratio
    from: https://github.com/BeNeuroLab/pysubspaces/blob/304df23edf8bb1cf56f9313f116eb55ef15acacb/pysubspaces/dimensionality.py#L14

    Parameters
    ----------
    arr : 2D array or PCA model that has been fitted
        n_samples x n_features data

    Returns
    -------
    estimated dimensionality
    """
    if isinstance(arr, np.ndarray):
        pca = PCA().fit(arr)
    else:
        assert hasattr(arr, "explained_variance_"), f"bad input of type: {type(arr)}"
        pca = arr

    return np.sum(pca.explained_variance_) ** 2 / np.sum(pca.explained_variance_**2)
