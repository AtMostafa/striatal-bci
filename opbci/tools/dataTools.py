import pathlib
import pickle
from pathlib import Path
import datetime
import numpy as np
import pandas as pd
import pyaldata as pyal
from sklearn.decomposition import PCA
from typing import Callable
from . import logTools, fileTools, read_npx
from .. import params


class bci_session:
    """
    This class is meant to represent a session of opBCI data acquisition.
    
    Example: session = bci_session('M000_2025_03_14_18_30')
    """
    def __init__(self, session_path_or_name: Path | str):
        """
        Parameters
        ----------
        `session_path_or_name`: path to the session directory or the name of the session.
        """
        session_path = Path(session_path_or_name)
        if (not session_path.exists()) or (not session_path.is_dir()):
            # if the session_path is not a directory, we assume it's a name
            session_path = params.root / 'raw' / session_path.name[:4] / session_path_or_name
            if not session_path.exists() or not session_path.is_dir():
                raise ValueError(f"Session {session_path_or_name} not found")
            
        # Public attributes
        self.session_path = session_path
        self.session = session_path.name
        self.animal = self.session[:4]
        self.datetime = datetime.datetime.strptime(self.session[5:],'%Y_%m_%d_%H_%M')
        self._add_raw_paths()
        # Private attributes
        self._df = None  # the log dataframe
        self._pyal = None  # the pyaldata object
        self._chmap = None  # the channel map
        self._hold_times = None  # the hold times

    def __repr__(self):
        return f"bci_session({self.session_path})"

    def _add_raw_paths(self):
        "find paths to raw files and add to `self`"
        bin_files = fileTools.find_file(self.session_path, (".ap.bin",))
        meta_files = fileTools.find_file(self.session_path, (".ap.meta",))
        self.raw_paths = {
            'bin':bin_files,
            'meta':meta_files
        }

    @property
    def df(self):
        "log dataframe of the session"
        if self._df is None:
            self.load_logs()
        return self._df
    
    @property
    def pyal(self):
        "pyaldata object of the session"
        if self._pyal is None:
            self.load_pyal()
        return self._pyal
    
    @property
    def hold_times(self):
        "hold times of the session"
        if self._hold_times is None:
            self._hold_times,_ = self.get_hold_times()
        return self._hold_times

    def load_logs(self):
        "load the logs from the session and add the `self.df` to the object"
        self._df = logTools.get_bci_logs(self.session_path)
        if len(self.raw_paths["bin"]) > 1:  # data file exists
            self.rezero_log_df()
        else:
            print("\nLOGS ARE NOT SYNCED WITH EPHYS \n")
        return self._df
    
    def load_pyal(self):
        "load the pyaldata object from the session and add the `self._pyal` to the object"
        self._pyal = pyal.load_pyaldata(self.session_path)
        return self._pyal

    def get_log_data(self, var: str):
        """
        get the data `var` from the logs
        The output is the same as the output of `logTools.load_log_data`.
        The `self` also stores the results in `self.var_data` and `self.var_time`.        
        """
        # functions that will try to load the data in order of priority
        worker_functions = (logTools.load_2d_array_from_log_df,
                            logTools.load_1d_array_from_log_df,
                            logTools.load_single_value_from_log_df)
        finished = False
        clean_var = var.replace(' ', '_')
        if getattr(self, clean_var+'_data', None) is None:  # attribute not already loaded
            for func in worker_functions:
                try:
                    data, time = func(self.df, var)
                    setattr(self, clean_var+'_data', data)
                    setattr(self, clean_var+'_time', time)
                    finished = True
                    break
                except:
                    pass
            if not finished:
                raise ValueError(f'could not find {var} in the logs')

        return getattr(self, clean_var+'_data'), getattr(self, clean_var+'_time')

    @property
    def chmap(self):
        "returns the channel map of the session"
        if self._chmap is not None:
            return self._chmap
        self._chmap = logTools.load_channel_map(self.df)
        return self._chmap

    def get_hold_times(self) -> tuple[np.ndarray, np.ndarray]:
        """
        get the hold times of the session
        The output is 2 numpy arrays: the hold times and the time they start
        """
        try:
            cur_val, cur_t = self.get_log_data("cursor_value")
        except ValueError:
            cur_val, cur_t = self.get_log_data("cursor value")
        
        th_x = []
        th_t = []
        for val0, val1, t0, t1 in zip(cur_val[:-1], cur_val[1:], cur_t[:-1], cur_t[1:]):
            if val0 == 1 and val1 == 0:
                th_x.append(t1-t0)
                th_t.append(t0)
        self._hold_times = np.array(th_x)
        return self._hold_times, np.array(th_t)

    def rezero_log_df(self):
        """
        This function will sync the logs with the pyControl and Ephys data
        Based on first rising edge of the sync chanel in the raw bin.
        The raw ap.bin file from the g1 recording must be present.
        Updates `self.df` in place
        """
        ephys_fs = read_npx.SampRate(read_npx.readMeta(self.raw_paths['meta'][1]))
        
        clk = read_npx.ExtractDigital(
            rawData= read_npx.makeMemMapRaw(self.raw_paths['bin'][1]),  # g1
            meta= read_npx.readMeta(self.raw_paths['meta'][1]),
            firstSamp=0,
            lastSamp=int(60 * ephys_fs),  # 60 seconds of data
        )
        # following from `get_rising_frames_from_ttl` from BND
        flattened_trace = np.ravel(clk)  # Shapes like (1, x, 1, 1) might result from slicing patterns and are allowed
        if np.max(clk.shape) != flattened_trace.shape[0]:  # TODO: when 3.7 dropped, use math.prod to avoid overflow
            raise ValueError(f"This function expects a one-dimensional array! Received shape of {clk.shape}.")

        threshold = np.mean(clk)
        sign = np.sign(flattened_trace - threshold)
        diff = np.diff(sign)
        rising_frames = np.where(diff > 0)[0] + 1
        first_rising_edge = rising_frames[0] / ephys_fs  # seconds
        
        self.df['timestamp'] = self.df['timestamp'] - first_rising_edge
        print("\nLOGS SYNCED WITH EPHYS \n")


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
        df_ = pyal.apply_dim_reduce_model(df_, rates_model, field, '_pca')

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
                        overlap_or_step: float = 0.9) -> np.ndarray:
    """
    Generate overlapping windows along the first dimension of a 2D NumPy array.
    [WARNING] This function uses `np.lib.stride_tricks.as_strided`, which creates views of the input array.
    DO NOT modify the output, as it may affect the original array.
    
    Parameters:
    - arr (numpy.ndarray): Input 2D array of shape (L, N), where L is the long dimension.
    - window_size (int): The size of each window along the long dimension.
    - overlap_or_step (float | int): Overlap fraction (default: 0.9) or number of samples to be used as step.

    Returns:
    - windows (numpy.ndarray): A 3D view of the overlapping windows: (num_windows, window_size, N).
    """
    assert arr.ndim == 2, "Input array must be 2D"
    assert arr.shape[0] >= window_size, "Window size must be less than or equal to the array length"
    assert arr.shape[0] > arr.shape[1], "Array must have more rows than columns"
    if 0 <= overlap_or_step < 1:
        step = int(window_size * (1 - overlap_or_step))
    elif overlap_or_step >= 1:
        step = int(overlap_or_step)
    else:
        raise ValueError("`overlap_or_step` must be a positive number")
    
    from numpy.lib.stride_tricks import as_strided

    L, N = arr.shape  # Get dimensions
    num_windows = (L - window_size) // step + 1  # Compute number of windows

    # Define new shape and strides
    new_shape = (int(num_windows), int(window_size), N)
    new_strides = (step * arr.strides[0], arr.strides[0], arr.strides[1])

    return as_strided(arr, shape=new_shape, strides=new_strides, writeable=False)

