import pathlib, pickle
import numpy as np
import pandas as pd
import pyaldata as pyal
from sklearn.decomposition import PCA
from typing import Callable
import params
import os
import numpy as np
import pyaldata as pyal
import pandas as pd
from sklearn.decomposition import PCA
import pickle
from collections import Counter
from tools import utilityTools as utility
mouse_defs = params.mouse_defs
monkey_defs = params.monkey_defs
random_walk_defs = params.random_walk_defs

rng = np.random.default_rng(12345)

def summary(df):
    "prints a summary of monkey task datasets"
    print(df.monkey[0], df.date[0], '  ')
    time_sig = pyal.get_time_varying_fields(df)
    print(f'time signals:{time_sig}  ')
    for sig in time_sig:
        print(f'{sig} units: {df[sig][0].shape[1]}  ') if 'spike' in sig else 0
    try:
        print(f'tasks in file: {np.unique(df.task)}, epochs: {np.unique(df.epoch)}  ')
    except:
        print(f'tasks in file: {np.unique(df.task)}  ')
    try:
        print(f'Baseline trials: {np.sum(df.epoch=="BL")}  ')
    except:
        pass
    
    print('\n---\n')

def load_pyal_data(path: pathlib.Path) -> pd.DataFrame:
    """
    Loads pyal_data files. If it's a *.mat file, it is loaded, gets pickled and returned.
    If the pickle already exists, the pickle gets loaded instead of the *.mat file.
    
    Parameters
    ----------
    `path`: path to a *.mat file (or a *.p file).
    
    Returns
    -------
    `out`: a pyaldata pd.DataFrame
    """
    def load_pickle(pickle_path):
        with pickle_path.open('rb') as f:
            out = pickle.load(f)
            assert isinstance(out, pd.DataFrame), f'wrong data in pickle {pickle_path}'
        return out

    if isinstance(path, str):
        path = pathlib.Path(path)
    
    assert path.is_file(), f'path is not to a file: {path}'
    
    if path.suffix == '.p':
        return load_pickle(path)
    elif path.suffix == '.mat':
        pickle_path = path.with_suffix('.p')
        if pickle_path.exists():
            return load_pickle(pickle_path)
        else:
            df = pyal.mat2dataframe(path, shift_idx_fields=True)
            with open(pickle_path, 'wb') as f:
                pickle.dump(df, f)
            return df
    else:
        raise NameError(f'wrong file suffix: {path}')



def get_data_array(data_list: list[pd.DataFrame], epoch: Callable =None , area: str ='M1', model: Callable =None, n_components:int = 10) -> np.ndarray:
    """
    Applies the `model` to the `data_list` and return a data matrix of the shape: sessions x targets x trials x time x modes
    with the minimum number of trials and timepoints shared across all the datasets/targets.
    
    Parameters
    ----------
    `data_list`: list of pd.dataFrame datasets from pyalData (could also be a single dataset)
    `epoch`: an epoch function of the type `pyal.generate_epoch_fun()`
    `area`: area, either: 'M1', or 'S1', or 'PMd', ...
    `model`: a model that implements `.fit()`, `.transform()` and `n_components`. By default: `PCA(10)`. If it's an integer: `PCA(integer)`.
    `n_components`: use `model`, this is for backward compatibility
    
    Returns
    -------
    `AllData`: np.ndarray

    Signature
    -------
    AllData = get_data_array(data_list, execution_epoch, area='M1', model=10)
    all_data = np.reshape(AllData, (-1,10))
    """
    if isinstance(data_list, pd.DataFrame):
        data_list = [data_list]
    if model is None:
        model = PCA(n_components=n_components, svd_solver='full')
    elif isinstance(model, int):
        model = PCA(n_components=model, svd_solver='full')
    
    field = f'{area}_rates'
    n_shared_trial = np.inf
    target_ids = np.unique(data_list[0].target_id)
    for df in data_list:
        for target in target_ids:
            df_ = pyal.select_trials(df, df.target_id== target)
            n_shared_trial = np.min((df_.shape[0], n_shared_trial))

    n_shared_trial = int(n_shared_trial)

    # finding the number of timepoints
    if epoch is not None:
        df_ = pyal.restrict_to_interval(data_list[0],epoch_fun=epoch)
    n_timepoints = int(df_[field][0].shape[0])

    # pre-allocating the data matrix
    AllData = np.empty((len(data_list), len(target_ids), n_shared_trial, n_timepoints, model.n_components))

    rng = np.random.default_rng(12345)
    for session, df in enumerate(data_list):
        df_ = pyal.restrict_to_interval(df, epoch_fun=epoch) if epoch is not None else df
        rates = np.concatenate(df_[field].values, axis=0)
        rates_model = model.fit(rates)
        df_ = pyal.apply_dim_reduce_model(df_, rates_model, field, '_pca');

        for targetIdx,target in enumerate(target_ids):
            df__ = pyal.select_trials(df_, df_.target_id==target)
            all_id = df__.trial_id.to_numpy()
            # to guarantee shuffled ids
            while ((all_id_sh := rng.permutation(all_id)) == all_id).all():
                continue
            all_id = all_id_sh
            # select the right number of trials to each target
            df__ = pyal.select_trials(df__, lambda trial: trial.trial_id in all_id[:n_shared_trial])
            for trial, trial_rates in enumerate(df__._pca):
                AllData[session,targetIdx,trial, :, :] = trial_rates

    return AllData

def add_history(data:np.ndarray, n_hist:int) -> np.ndarray:
    """
    Adds history to the columns of `data`, by stacking `n_hist` previous time bins

    Parameters
    ----------
    `data`: the data matrix, T x n with _T_ time points and _n_ neurons/components/features.
    
    `n_hist` : number of time rows to be added.
    
    Returns
    -------
    An array of _T_  x _(n x n_hist+1)_

    """
    out = np.hstack([np.roll(data, shift, axis=0) for shift in range(n_hist+1)])
    out[:n_hist,data.shape[1]:] = 0
    return out

def add_history_to_data_array(allData, n_hist):
    """
    applies `add_history` to each trial

    Parameters
    ----------
    `allData`: the data matrix coming from `dt.add_history`
    
    `n_hist` : number of time rows to be added.
    
    Returns
    -------
    Similar to the output of `dt.get_data_array`, with extra PC columns.
    """
    assert allData.ndim == 5, 'Wrong input size'
    newShape = list(allData.shape)
    newShape[-1] *= (n_hist+1)
    
    out = np.empty(newShape)
    for session,sessionData in enumerate(allData):
        for target,targetData in enumerate(sessionData):
            for trial,trialData in enumerate(targetData):
                out[session,target,trial,:,:] = add_history(trialData, n_hist)
    return out

def get_signif_annot(value):
    assert(value >=0)

    if value >0.05:
        return 'n.s.'
    elif value > 0.01:
        return '*'
    elif value > 0.001:
        return '**'
    else:
        return '***'

def sliding_window_view(arr: np.ndarray,
                        window_size: int,
                        overlap: float = 0.9) -> np.ndarray:
    """
    Generate overlapping windows along the first dimension of a 2D NumPy array.
    [WARNING] This function uses `np.lib.stride_tricks.as_strided`, which creates views of the input array.
    DO NOT modify the output, as it may affect the original array.
    
    Parameters:
    - arr (numpy.ndarray): Input 2D array of shape (L, N), where L is the long dimension.
    - window_size (int): The size of each window along the long dimension.
    - overlap (float): Overlap fraction (default: 90%).

    Returns:
    - windows (numpy.ndarray): A 3D view of the overlapping windows: (num_windows, window_size, N).
    """
    assert arr.ndim == 2, "Input array must be 2D"
    assert arr.shape[0] >= window_size, "Window size must be less than or equal to the array length"
    assert arr.shape[0] > arr.shape[1], "Array must have more rows than columns"
    assert 0 <= overlap < 1, "Overlap must be a fraction between 0 and 1"
    
    from numpy.lib.stride_tricks import as_strided

    step = int(window_size * (1 - overlap))  # Compute step size
    L, N = arr.shape  # Get dimensions
    
    num_windows = (L - window_size) // step + 1  # Compute number of windows

    # Define new shape and strides
    new_shape = (num_windows, window_size, N)
    new_strides = (step * arr.strides[0], arr.strides[0], arr.strides[1])

    return as_strided(arr, shape=new_shape, strides=new_strides, writeable=False)
