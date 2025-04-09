"Basic functions to deal with ephys data"

import numpy as np
from scipy.signal import convolve
from scipy.signal.windows import gaussian


def get_fr(
    spike_train: np.ndarray,
    sampling_rate: float,
    window_size: float=0.1,
    sigma: float =0.05
) -> np.ndarray:
    """
    Smooth the spike train and calculate the instantaneous firing rate using a Gaussian kernel for a 2D spike train.
    
    Parameters:
    - spike_train (numpy array): A 2D array where each column is a separate spike train.
    - sampling_rate (float): The sampling rate (Hz).
    - window_size (float): The window size for the Gaussian kernel in seconds.
    - sigma (float): Standard deviation of the Gaussian kernel in seconds.
    
    Returns:
    - instantaneous_rate (numpy array): A 2D array with the smoothed instantaneous spiking rate for each spike train.
    """
    # Convert window size from seconds to samples
    window_samples = int(window_size * sampling_rate)
    
    # Generate the Gaussian window using scipy's gaussian function
    kernel = gaussian(2 * window_samples + 1, sigma * sampling_rate)
    kernel = kernel / np.sum(kernel)  # Normalize the kernel
    
    # Ensure the spike_train is 2D
    if spike_train.ndim != 2:
        raise ValueError("The spike train should be a 2D array.")
    
    # Convolve each column (spike train) with the Gaussian kernel
    smoothed_spike_train = np.apply_along_axis(lambda x: convolve(x, kernel, mode='same'), axis=0, arr=spike_train)
    
    # The instantaneous rate is the smoothed spike train
    instantaneous_rate = smoothed_spike_train * sampling_rate
    
    return instantaneous_rate
