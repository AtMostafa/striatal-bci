
import pickle
from pathlib import Path
import datetime
import warnings
import numpy as np
import pandas as pd
import pyaldata as pyal
from sklearn.decomposition import PCA
from typing import Callable

import bnd

from . import logTools, fileTools, read_npx
from .. import params
from ..config import defs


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
        self._df: pd.DataFrame | None = None  # the log dataframe
        self._pyal: pd.DataFrame | None = None  # the pyaldata object
        self._chmap: dict | None = None  # the channel map
        self._config: dict[str, str] | None = None  # bci_config
        self._hold_times: np.ndarray | None = None  # the hold times
        self._bin_size: float | None = None  # the bin size in seconds
        self._prerec: pd.DataFrame | None = None  # prerec in pyaldata format
        self._bci_area: str | None = None  # brain area containing BCI channels
        self._log_rezero_correction: None | float = None  # whether timestamp has been rezeroed
        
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
    def df(self) -> pd.DataFrame:
        "log dataframe of the session"
        if self._df is None:
            self.load_logs()
        assert self._df is not None
        return self._df
    
    @property
    def pyal(self) -> pd.DataFrame:
        "pyaldata object of the session"
        if self._pyal is None:
            self._pyal = load_pyal_data(self.session_path)
        return self._pyal
    
    @property
    def hold_times(self) -> np.ndarray:
        "hold times of the session"
        if self._hold_times is None:
            self._hold_times, _ = self.get_hold_times()
        return self._hold_times
    
    @property
    def bin_size(self) -> float:
        "bin_size of the session logs in seconds"
        if self._bin_size is None:
            self._bin_size = int(self.config['BinSize']) / 1000
        return self._bin_size
    
    @property
    def prerec(self) -> pd.DataFrame:
        "load prerec kilosorted data in pyaldata format"
        if self._prerec is None:
            prerec_path = self.session_path / (self.session + '_prerec')
            self._prerec = pyal.load_pyaldata(prerec_path)
            self._prerec = clean_prerec_pyal(self._prerec)
        return self._prerec
    
        
    def load_logs(self):
        "load the logs from the session and add the `self._df` to the object"
        self._df = logTools.get_bci_logs(self.session_path)
        self._rezero_log_df()

        return self._df
    
    def load_pyal(self):
        "load the pyaldata object from the session and add the `self._pyal` to the object"
        self._pyal = load_pyal_data(self.session_path)
        return self._pyal
    
    def load_bin_size(self):
        "load the bin size from the session config and add the `self._bin_size` to the object in seconds"
        self._bin_size = int(self.config['BinSize'])/1000
        return self._bin_size
    
    def load_prerec(self):
        "load prerecording data in pyaldata format"
        prerec_path = self.session_path / (self.session + '_prerec')
        self._prerec = pyal.load_pyaldata(prerec_path)
        self._prerec = clean_prerec_pyal(self._prerec)
        return self._prerec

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
    def chmap(self) -> dict:
        "returns the channel map of the session"
        if self._chmap is None:
            self._chmap = logTools.load_channel_map(self.df)
        return self._chmap

    @property
    def config(self) -> dict[str, str]:
        "returns the `bc_config` of the session"
        if self._config is None:
            self._config = logTools.load_bci_config(self.df)
        return self._config

    @property
    def bci_area(self) -> str:
        "identify the brain area containing the BCI channels (mop or cp)"
        if self._bci_area is None:
            try:
                bci_chs = self.chmap['BCI']
            except KeyError:
                self._bci_area = ""
                return self._bci_area
            areas = [col.split("_")[0] for col in self.pyal.columns if col.endswith('_unit_guide')]
            for area in areas:
                ch_mask = np.isin(self.pyal[area+'_unit_guide'][0][:,0], bci_chs)
                if np.sum(ch_mask) > 0:
                    self._bci_area = area.lower()
                    break
        return self._bci_area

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
            if (val0 == 1 and val1 == 0) or val0 == 100:
                th_x.append(t1-t0)
                th_t.append(t0)
        self._hold_times = np.array(th_x)
        return self._hold_times, np.array(th_t)

    def _rezero_log_df(self) -> float:
        """
        This function will sync the logs with the pyControl and Ephys data
        Based on first rising edge of the sync chanel in the raw bin.
        Updates `self.df` in place if needed
        Returns the log offset in seconds
        """
        if self._log_rezero_correction is not None:
            return self._log_rezero_correction

        try:
            ephys_fs = int(self.config["SamplingRate"])
        except Exception:
            ephys_fs = 30_000

        _sync_cache_file = self.session_path / (self.session + '_first_sync_rising_edge.txt')

        try:
            if _sync_cache_file.exists():
                first_rising_edge = int(_sync_cache_file.read_text().strip())
            else:
                first_rising_edge = self.get_log_data("first_sync_rising_idx")[0][0]
                _sync_cache_file.write_text(str(int(first_rising_edge)))
        except ValueError:
            if len(self.raw_paths["bin"]) > 1:  # data file exists locally
                first_rising_edge, _ = read_npx.sync_ch_rising_edge_idx(self.raw_paths['bin'][1])
            else:
                # Try RDS via bnd
                try:
                    bnd_config = bnd.config._load_config()
                    rds_session_path = bnd_config.get_remote_session_path(self.session)
                    rds_bin_files = fileTools.find_file(rds_session_path, (".ap.bin",))
                    first_rising_edge, _ = read_npx.sync_ch_rising_edge_idx(rds_bin_files[1])
                    _sync_cache_file.write_text(str(int(first_rising_edge)))
                except Exception as e:
                    raise TypeError(f"RDS not available: {str(e)}")

        _log_offset_s = first_rising_edge / ephys_fs
        self.df['timestamp'] = self.df['timestamp'] - _log_offset_s
        self._log_rezero_correction = _log_offset_s

        return _log_offset_s

def load_pyal_data(session_path: Path | str) -> pd.DataFrame:
    """
    Loads pyal_data files. If it's a *.mat file, it is loaded, gets pickled and returned.
    If the pickle already exists, the pickle gets loaded instead of the *.mat file.
    
    Parameters
    ----------
    `session_path`: path to session containing either *.mat file(s) or a *.p file.
    
    Returns
    -------
    `out`: a pyaldata pd.DataFrame
    """
    def load_pickle(pickle_path):
        with pickle_path.open('rb') as f:
            out = pickle.load(f)
            assert isinstance(out, pd.DataFrame), f'wrong data in pickle {pickle_path}'
        return out

    if isinstance(session_path, str):
        session_path = Path(session_path)
    
    assert session_path.is_dir(), f'path is not to a directory: {session_path}'
    p_list = list(session_path.glob("*pyaldata*.p"))
    mat_list = sorted(list(session_path.glob("*pyaldata*.mat")))
    if p_list:
        return load_pickle(p_list[0])  # there is only one pickle file
    elif mat_list:
        pickle_path = mat_list[0].with_suffix('.p')
        if pickle_path.exists():
            return load_pickle(pickle_path)
        else:
            df = []
            for file in mat_list:
                df.append(pyal.mat2dataframe(file, shift_idx_fields=False))
            df = pd.concat(df, ignore_index=True)
            with open(pickle_path, 'wb') as f:
                pickle.dump(df, f)
            return df
    else:
        raise NameError(f'wrong file suffix: {session_path}')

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

    rng = defs.rng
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

def add_history_to_pyaldata(df: pd.DataFrame, n_hist: int) -> pd.DataFrame:
    """
    Apply `add_history` to every ``*_rates`` and ``*_pca`` column in a
    pyaldata-style DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        A pyaldata DataFrame produced by ``frbciTools.frbci_preprocess``.
        All columns whose names end with ``'_rates'`` or ``'_pca'`` are
        treated as time-varying neural arrays of shape ``(T, n)`` and
        expanded in-place with history bins.
    n_hist : int
        Number of previous time bins to append as extra features.

    Returns
    -------
    pd.DataFrame
        A copy of ``df`` with every ``*_rates`` / ``*_pca`` array expanded
        from shape ``(T, n)`` to ``(T, n * (n_hist + 1))``.
    """
    assert isinstance(df, pd.DataFrame), "bad input"
    df = df.copy()
    hist_fields = [c for c in df.columns if c.endswith('_rates') or c.endswith('_pca')]
    for field in hist_fields:
        df[field] = pd.Series(
            [add_history(arr, n_hist) for arr in df[field]],
            dtype=object,
            index=df.index,
        )
    return df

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

def clean_prerec_pyal(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean pre-recording neural data fields from a pyaldata-style to only keep the
    neural data in a single-row new df. It also corrects for caps in the field names.
     
    Returns
    -------
    pandas.DataFrame
        A single-row DataFrame containing neural fields as kslabel or chan_best 
        and concatenated spikes.
    """
    
    # Get neural fields to keep
    spike_fields = [col for col in df.columns if col.endswith('_spikes')]
    prefixes = [x.rsplit("_", 1)[0] for x in spike_fields]
    cols_to_keep = [col.lower() for col in df.columns if col.startswith(tuple(prefixes))]
    
    new_df = pd.DataFrame(columns=cols_to_keep)
    for p in prefixes:
        # Spikes info fields
        new_df[p.lower() + '_chan_best'] = [df[p + '_chan_best'][0]]
        new_df[p.lower() + '_unit_guide'] = [df[p + '_unit_guide'][0]]
        new_df[p.lower() + '_kslabel'] = [df[p + '_kslabel'][0]]
        # Concatenate and add spikes
        arrays = [x for x in df[p + '_spikes'] if x.size > 0] # remove empty arrays
        new_df[p.lower() + '_spikes'] = [np.concatenate(arrays, axis=0)]
    
    # Add other fields
    new_df['bin_size'] = df['bin_size'][0]
        
    return new_df