"This is a collection of usuful functions to use on pyaldata"

import warnings
import pandas as pd
import numpy as np
import pyaldata as pyal
from sklearn.decomposition import PCA

from ..config import defs
from . import dataTools, profileTools


def _apply_profile_trim(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop the trials that fall outside the usable window recorded in the profile.
    """
    session_name = df['session'].iloc[0]
    start_s, end_s = profileTools.profile.get_trim(session_name)
    if start_s is None and end_s is None:
        return df

    if start_s is not None and end_s is not None and end_s <= start_s:
        raise ValueError(
            f"Session '{session_name}': empty profile trim window"
        )
    if not df['idx_trial_start'].is_monotonic_increasing:
        raise ValueError(
            f"Session '{session_name}': 'idx_trial_start' does not increase"
        )

    bin_size = df['bin_size'].iloc[0]
    trial_start = df['idx_trial_start'].to_numpy() * bin_size
    trial_end = df['idx_trial_end'].to_numpy() * bin_size
    keep = np.ones(len(df), dtype=bool)
    if start_s is not None:
        keep &= trial_start >= start_s
    if end_s is not None:
        keep &= trial_end <= end_s

    if not keep.any():
        raise ValueError(
            f"Session '{session_name}': profile trim [{start_s}, {end_s}] leaves no trials"
        )

    trimmed = df[keep].reset_index(drop=True)
    return trimmed


def convert_pyal_to_trial_df(df: pd.DataFrame, apply_trim: bool = True) -> pd.DataFrame:
    """
    Convert a DataFrame from BND's pyaldata format to a trial-based DataFrame.

    apply_trim (bool): (default = True) drop trials outside the `start_s` / `end_s` window
        recorded in the profile. Pass False to see the whole session, which is what you need
        when deciding the trim in the first place.
    """
    FIXED_COLS_SUFFIX = (
        '_chan_best',
        '_unit_guide',
        '_KSLabel',
        '_kslabel',
        'animal',
        'session',
        'bin_size'
    )
    SPIKE_COLS_SUFFIX = '_spikes'
    POSE_COLS_PREFIX = 'camera'

    cols = df.columns

    idx_cols = [c for c in cols if c.startswith('idx_')]

    print_idx_cols = []
    print_cols = []
    for c in idx_cols:
        if c.replace('idx_', 'values_') in cols:
            print_cols.append((c, c.replace('idx_', 'values_')))
            print_idx_cols.append(c)

    event_cols = [c for c in idx_cols if c not in print_idx_cols and c != 'idx_trial_start' and c != 'idx_trial_end']


    assert df.trial_name[0] == 'trial', "Expected `trial_name` of the first row to be 'trial'"

    new_idx_cols = ['idx_'+name for name in np.unique(df['trial_name'].to_numpy()) if name !='trial']

    # define the new dataFrame
    df2 = pd.DataFrame(columns=df.columns.to_list() + new_idx_cols)
    df2.drop('trial_name', axis=1, inplace=True)  # remove the trial_name column
    df2['reward'] = False
    df2['catch'] = False
    df2 = df2.astype({'reward': 'bool', 'catch': 'bool'})

    # Find the df chunks from one trial to the next
    trial_indices = df.index[df['trial_name'] == 'trial'].tolist()
    # Add the end index (length of DataFrame) to simplify slicing
    trial_indices.append(len(df))

    chunk_error = []  # to hold any errors encountered during chunk processing
    data_for_df2 = []  # list to hold the data for the new DataFrame
    for i in range(len(trial_indices)-1):
        chunk = df.iloc[trial_indices[i]:trial_indices[i+1]]
        assert chunk['trial_name'].values[0] == 'trial'
        row_dict = dict.fromkeys(df2.columns, None)

        try:
            for col in df2.columns: # Fill all the columns
                if col == 'reward':
                    row_dict[col] = True if 'reward' in chunk['trial_name'].values or 'catch_reward' in chunk['trial_name'].values else False
                elif col == 'catch':
                    row_dict[col] = True if 'catch_cursor_match' in chunk['trial_name'].values else False
                # Fixed cols
                elif any([col.endswith(suffix) for suffix in FIXED_COLS_SUFFIX]):
                    row_dict[col] = chunk[col].values[0]
                elif col == 'trial_id':
                    row_dict[col] = len(data_for_df2)
                elif col == 'trial_length':
                    row_dict[col] = np.sum(chunk['trial_length'].to_numpy())
                elif col == 'idx_trial_start':
                    row_dict[col] = chunk.at[chunk.index[0], 'idx_trial_start']
                    row_dict['idx_trial_end'] = chunk.at[chunk.index[-1], 'idx_trial_end']
                elif col == 'idx_trial_end':
                    pass  # already set above
                elif col.endswith(SPIKE_COLS_SUFFIX) or col.startswith(POSE_COLS_PREFIX):
                    # 1-bin rows come squeezed to (n_feat,) and empty ones as (0,) or (1, 0): restore 2-D
                    signal = chunk[col].values
                    n_feat = max((arr.shape[1] for arr in signal if np.ndim(arr) == 2), default=None)
                    if n_feat is not None:
                        signal = [np.reshape(arr, (-1, n_feat)) for arr in signal]
                    row_dict[col] = np.concatenate(signal, axis=0)
                elif col in new_idx_cols:
                    idx = chunk.index[chunk['trial_name'] == col.removeprefix('idx_')]
                    total = []
                    if len(idx) > 0:
                        subset = chunk.loc[:idx[0]].iloc[:-1]
                        total = [subset['trial_length'].sum() + 1]
                    row_dict[col] = total
                elif col in event_cols:
                    col_values = chunk[col].to_numpy()
                    trial_len = chunk['trial_length'].to_list()
                    temp = [
                        val+offset if isinstance(val, np.ndarray) else np.array([val+offset])
                        for val, offset in zip(col_values, np.cumsum([0]+trial_len))
                        if isinstance(val, (int, np.integer)) or len(val) > 0
                    ]
                    row_dict[col] = np.concatenate(temp).tolist() if len(temp) > 0 else []
                elif col in [tup[0] for tup in print_cols]:
                    # only look for idx_ cols and fix values_ col too.
                    idx = col
                    val = col.replace('idx_', 'values_')
                    idx_values = chunk[idx].to_numpy()
                    val_values = chunk[val].to_numpy()
                    trial_len = chunk['trial_length'].to_list()
                    idx_temp = [
                        val+offset if isinstance(val, np.ndarray) else np.array([val+offset])
                        for val, offset in zip(idx_values, np.cumsum([0]+trial_len))
                        if isinstance(val, (int, np.integer)) or len(val) > 0
                    ]
                    row_dict[col] = np.concatenate(idx_temp).tolist() if len(idx_temp) > 0 else []
                    val_temp = [
                        val if isinstance(val, np.ndarray) else np.array([val])
                        for val in val_values
                    ]
                    row_dict[val] = np.concatenate(val_temp).tolist() if len(val_temp) > 0 else []
                    assert len(row_dict[val]) == len(row_dict[col])
                elif col in [tup[1] for tup in print_cols]:
                    pass  # already set above
                else:
                    raise ValueError(f"Unexpected column: {col}")
            data_for_df2.append(row_dict)
        except Exception as e:
            chunk_error.append(f'error in chunk{i} col {col}: {str(e)}')
            continue
    if chunk_error:
        warnings.warn("Errors encountered during chunk processing:")
        for error in chunk_error:
            warnings.warn(error)

    df2 = pd.DataFrame(data_for_df2, columns=df2.columns)
    for col in df2.columns:
        if isinstance(df2[col][0], (np.integer, int)):
            df2[col] = df2[col].astype(np.int64)
        elif isinstance(df2[col][0], (np.floating, float)):
            df2[col] = df2[col].astype(np.float64)
        elif isinstance(df2[col][0], list):
            df2[col] = df2[col].apply(lambda x: np.array(x))

        if 'idx_' in col:
            df2[col] = [arr.astype(np.int64) if isinstance(arr, np.ndarray) else arr for arr in df2[col]]
        if col.endswith(SPIKE_COLS_SUFFIX) or col.endswith(FIXED_COLS_SUFFIX):
            df2.rename(columns={col: col.lower()}, inplace=True)
    df2.attrs['note']= 'bnd pyal data converted by `convert_pyal_to_trial_df'

    if apply_trim:
        df2 = _apply_profile_trim(df2)

    return df2


def preprocess_general(df, min_len_trial=2, remove_mua=True, remove_low_firing_neurons=True, get_firing_rates=True, apply_trim=True):
    """
    This function is the general preprocessing

    INPUTS
    df(pandas dataframe): pyaldata dataframe
    min_len_trial (int): (default = 2) Remove trials with length < min_len_trial. If you want to discard short trials. Remove len=1 trials is useful becuase the numpy arrays will trigger a lot of errors in the pyaldata funcions
    remove_mua (bool): (default = True) Remove all units labeled as mua from kilosort.
    apply_trim (bool): (default = True) Drop trials outside the `start_s` / `end_s` window recorded in the profile. Pass False to see the whole session, which is what you need when deciding the trim in the first place.

    OUTPUTs:
    df(pandas dataframe): preprocessed pyaldata dataframe
    """
    df = convert_pyal_to_trial_df(df, apply_trim=apply_trim)

    # Check for last trials missing spiking data (Ephys stopped too early)
    spike_fields = [col for col in df.columns if col.endswith('_spikes')]
    for area in spike_fields:
        n_units = np.array([arr.shape[1] for arr in df[area]])
        n_units_ref = n_units[0]
        mismatched = np.flatnonzero(n_units != n_units_ref)
        if mismatched.size == 0:
            continue
        if np.array_equal(mismatched, np.arange(len(df) - mismatched.size, len(df))):
            warnings.warn(f"Dropping last {mismatched.size} trial: no spiking data")
            df = df.iloc[:mismatched[0]].reset_index(drop=True)
        else:
            raise ValueError(
                f"'{area}' inconsistent unit count across trials in {area}"
            )

    # Remove untis labeled as mua from all the areas
    if remove_mua:
        areas = [col.split("_")[0] for col in df.columns if col.endswith('_kslabel')] 
        for area in areas:
            not_mua = df[area+"_kslabel"][0] != 'mua'
            df[area.lower()+"_spikes"] = df[area.lower()+"_spikes"].apply(lambda arr: arr[:, not_mua])
            df[area+"_unit_guide"] = df[area+"_unit_guide"].apply(lambda arr: arr[not_mua,:])
            df[area+"_chan_best"] = df[area+"_chan_best"].apply(lambda arr: arr[not_mua])
            df[area+"_kslabel"] = df[area+"_kslabel"].apply(lambda lst: lst[not_mua])

    # Find spikes columns    
    neural_fields = [col for col in df.columns if col.endswith('_spikes')]

    # Remove low firing neurons 
    if remove_low_firing_neurons:
        for area in neural_fields:
            df = pyal.remove_low_firing_neurons(df, area,  1)
    
    # df = pyal.combine_time_bins(df, int(defs.BIN_SIZE/df.bin_size[0]))
    
    if get_firing_rates:
        # SQRT transform the spikes 
        for area in neural_fields:
            df = pyal.sqrt_transform_signal(df, area)
                
        # Smooth signals to get the firing rates
        df= pyal.add_firing_rates(df, 'smooth', std=0.05)
    
    # Remove trials with len < min_let_trial
    df = df.drop(df[df['trial_length'] < min_len_trial].index).reset_index(drop=True)  
    
    # Remove last trial if sensor and ephys data are missmatched
    if df['values_MotSen1_X'][len(df)-1].shape[0] != df[neural_fields[0]][len(df)-1].shape[0]:
        df = df.iloc[:-1]
        warnings.warn("Removed last trial due to inconsistent time length")
    
    return df


def preprocess_pyaldata(df, remove_first_trial=False, min_len_trial=2, remove_mua=True):
    """This will preprocess the pyal data for the usual analysis
    
    INPUTS
    df(pandas dataframe): pyaldata dataframe
    remove_first_trial (bool): (default = True) Remove the first trial of the session. This will also correct the inices so the trial is completely remove. Useful for the first 5 mins of the BCI not ready yet.
    min_len_trial (int): (default = 2) Remove trials with length < min_len_trial. If you want to discard short trials. Remove len=1 trials is useful becuase the numpy arrays will trigger a lot of errors in the pyaldata funcions
    remove_mua (bool): (default = True) Remove all units labeled as mua from kilosort.
    
    OUTPUTs:    
    df(pandas dataframe): preprocessed pyaldata dataframe
    """
    
    # Look for the fields ending in _spikes and make sure the area name is lower case
    # Fix needed because some channelmaps were saved with caps and others without
    areas = [col.split("_")[0] for col in df.columns if col.endswith('_spikes')]
    neural_fields = ["_".join(col.split("_")[1:]) for col in df.columns if col.startswith(areas[0])]
    for area in areas:
        for f in neural_fields:
            df.rename(columns={area+"_"+f: area.lower()+"_"+f}, inplace=True)
            
    # Remove first trial because of late bci iniziation    
    if remove_first_trial:
        df = df.drop(0).reset_index(drop=True)
        # Fix idx_trial_start and idx_trial_end after removing the first trial so it starts at 0
        df['idx_trial_end'] = df['idx_trial_end'] - df['idx_trial_start'][0]
        df['idx_trial_start'] = df['idx_trial_start'] - df['idx_trial_start'][0]
    
    # Remove trials with len < min_let_trial
    df = df.drop(df[df['trial_length'] < min_len_trial].index).reset_index(drop=True)  

    # Remove untis labeled as mua from all the areas    
    if remove_mua:
        areas = [col.split("_")[0] for col in df.columns if col.endswith('_spikes')] 
        for area in areas:
            not_mua = df[area+"_KSLabel"][0] != 'mua'
            df[area+"_spikes"] = df[area+"_spikes"].apply(lambda arr: arr[:, not_mua])
            df[area+"_unit_guide"] = df[area+"_unit_guide"].apply(lambda arr: arr[not_mua,:])
            df[area+"_chan_best"] = df[area+"_chan_best"].apply(lambda arr: arr[not_mua])
            df[area+"_KSLabel"] = df[area+"_KSLabel"].apply(lambda lst: lst[not_mua])
    return df


def preprocess_neuraldata(df, low_firing_threshold=1, smooth_std=0.05):
    """
    This function will preprocess the neural data for the usual analysis
    
    INPUTS    
    df(pandas dataframe): pyaldata dataframe
    low_firing_threshold (int): (default = 1) Remove neurons with firing rate < low_firing_threshold (Hz)
    smooth_std (float): (default = 0.05) Standad deviation of the gaussian kernel used to smooth the firing rates (seconds)
    
    OUTPUTS    
    df(pandas dataframe): pyaldata dataframe with cleaned neurons and the new fields "_rates"
    """
    
    # Find spikes columns    
    areas = [col.split("_")[0] for col in df.columns if col.endswith('_spikes')]

    # Remove low firing neurons 
    for area in areas:
        df = pyal.remove_low_firing_neurons(df, area + "_spikes",  low_firing_threshold)
    
    df = pyal.combine_time_bins(df, int(defs.BIN_SIZE/df.bin_size[0]))
    
    # SQRT transform the spikes 
    for area in areas:
        df = pyal.sqrt_transform_signal(df, area + "_spikes")
            
    # Smooth signals to get the firing rates
    df= pyal.add_firing_rates(df, 'smooth', std=smooth_std)
    
    return df


def do_pca(df, pca_dims = 10):
    """
    This function will perfomed PCA on the firing rates
    
    INPUTS
    df(pandas dataframe): pyaldata dataframe
    pca_dims (int): (default = 10) Number of PCA dimensions to keep
    
    OUTPUT
    df(pandas dataframe): pyaldata dataframe with the new fields "_pca"  
    """

    # Find rates columns    
    areas = [col.split("_")[0] for col in df.columns if col.endswith('_rates')]

    # Do PCA on the firing rates
    for area in areas:
        if df[area + "_rates"][0].shape[1] < pca_dims:
            warnings.warn(f"Ignoring area {area} becuase not enough neurons for PCA")
            continue
        df = pyal.dim_reduce(df, PCA(pca_dims), area + "_rates", area + "_pca")

    return df


def pyal_info(df):
    """
    This function will print useful information about the pyaldata dataframe
    
    INPUTS
    df(pandas dataframe): pyaldata dataframe
    """
    _= [print('Neurons in',col, ': ', df[col][0].shape[1]) for col in df.columns if col.endswith('spikes')]
    _= [print('Trials of', trial_name, ': ', np.sum(df['trial_name']==trial_name)) for trial_name in set(df['trial_name'])]


def combine_neural_fields(df):
    """
    This function will combine all the neural fields with a new prefix called "combined"
    It will reorder the neurons based on the channel number, new order can be found in 
    "combined_chan_best" and "combined_unit_guide"
    """
    
    areas = [col.split("_")[0] for col in df.columns if col.endswith('_spikes')]
    
    # combined_unit_guide
    combined_unit_guide = []
    combined_chan_best = []
    combined_kslabel = []
    for area in areas:
        combined_unit_guide.append(df[area + "_unit_guide"][0])
        combined_chan_best.append(df[area + "_chan_best"][0])
        combined_kslabel.append(df[area + "_kslabel"][0])
    combined_unit_guide = np.vstack(combined_unit_guide)
    combined_chan_best = np.hstack(combined_chan_best)
    combined_kslabel = np.hstack(combined_kslabel)
    
    # Reorder neurons based on channel number
    sort_idx = np.argsort(combined_unit_guide[:,0])
    df["combined_unit_guide"] = [combined_unit_guide[sort_idx,:]] * len(df)
    df["combined_chan_best"] = [combined_chan_best[sort_idx]] * len(df)
    df["combined_kslabel"] = [combined_kslabel[sort_idx]] * len(df)

    # Get other neural fields as anything that starts with the name of a brain area (i.e. spikes, rates...)
    # Then combine and reorder the neurons
    signals = [col.split("_", 1)[1] for col in df.columns if col.startswith(areas[0]) and not col.endswith(("chan_best", "unit_guide", "kslabel"))]
    for signal in signals:
        fields = [f"{a}_{signal}" for a in areas]
        df[f'combined_{signal}'] = [np.hstack([row[field] for field in fields])[:, sort_idx]
        for _, row in df.iterrows()]

    return df


def get_rates_full_session(df, spike_field, std=0.05, sqrt_transform=False):
    """
    This function will get the firing rate of all the trials concatenated. It will return a 2D array of shape (n_timepoints, n_neurons)
    This is needed because the function pyal.add_firing_rates does it for individual trials so there are discontinuities in the concatenated data
    
    Args:
        df (pd.DataFrame): pyaldata dataframe
        spike_field (str): name of the field with the spikes to get the firing rates from
        std (float): standard deviation of the gaussian kernel used to smooth the firing rates (seconds
        sqrt_transform (bool): square-root the spike counts before smoothing, as `preprocess_general(get_firing_rates=True)` does.
            Leave False if `spike_field` was already sqrt-transformed, otherwise the sqrt is applied twice.
    
    Returns:
        rates (np.ndarray): firing rates of shape (n_timepoints, n_neurons)
    """
    if not spike_field.endswith('_spikes'):
        raise ValueError("spike_field should end with '_spikes'")
    
    spikes = np.vstack(df[spike_field])
    if sqrt_transform:
        spikes = np.sqrt(spikes)
    bin_size = df.bin_size[0]
    
    win = pyal.smoothing.norm_gauss_window(bin_size, std)
    
    rates = pyal.smoothing.smooth_data(spikes, win=win/np.sum(win), backend="convolve1d") / bin_size
    
    return rates    


def restrict_to_interval_inclusive(df, event_name, t_before, t_after, extract_field, only_rewarded=True, overlapping=True, sqrt_transform=False):
    '''
    Custom restrict_to_interval function that will include time before/after cursor match found in the other trials.
    For simplicity, it will return the relevant signal already concatenated into a 3D array
    
    Args:
        df: pyaldata DataFrame with `event_name` and the field in `extract_field`.
        event_name (str): Name of the column in df with the start point indices.
        t_before (float): Time before cursor match in seconds. It has to be negative to be before the event.
        t_after (float): Time after cursor match in seconds.
        extract_field (str): Name of the column in df with the data to extract.
        only_rewarded (bool): If True, only include rewarded trials.
        overlapping (bool): If False, discard events if there is another event in the interval. If True, keep all events even if they overlap.
        sqrt_transform (bool): Passed to `get_rates_full_session` when `extract_field` is a spikes field.
        
    Returns:
        np.ndarray: Extracted data of shape (n_trials, n_timepoints, n_neurons).
    '''
    
    n_before, n_after = int(t_before/df.bin_size[0]), int(t_after/df.bin_size[0])
    
    # Get absolute values for event with respect to session start
    idx_trial_start = np.concatenate(([0], np.cumsum(np.array(df.trial_length))[:-1]))

    if only_rewarded:
        idx_global_event = [df[event_name][trial] + idx_trial_start[trial]
            for trial in range(len(df)) if df['reward'][trial]]
    else:
        idx_global_event = [df[event_name][trial] + idx_trial_start[trial]
            for trial in range(len(df))]    
    idx_global_event = np.concatenate(idx_global_event)
    
    # Concatenate all data for the extract field
    if extract_field.endswith('_spikes'):
        extracted_data = get_rates_full_session(df, spike_field=extract_field, std=0.05, sqrt_transform=sqrt_transform)
    else:
        extracted_data = np.vstack(df[extract_field])

    # Check that there is enough data before and after cm
    idx_good = idx_global_event[(idx_global_event + n_before >= 0) & (idx_global_event + n_after < extracted_data.shape[0])]

    if not overlapping:
        # Discard events if there is another event in the interval
        keep_idx = np.array([i for i in range(1, len(idx_good) - 1)
            if (idx_good[i] - idx_good[i-1] > abs(n_before)) and (idx_good[i+1] - idx_good[i] > abs(n_after))])
        idx_good = idx_good[keep_idx]
    
    # Get the slices and stack them into an array
    data = np.stack([extracted_data[i + n_before : i + n_after + 1, :] for i in idx_good], axis=0)
        
    return data


def resample_log_to_pyal(
    session: str | dataTools.bci_session,
    pyal_df: pd.DataFrame,
    log_var: str,
    method: str = "anchor",
) -> np.ndarray:
    """
    Resample irregularly-sampled log data onto the bin grid of a pyaldata DataFrame.

    Parameters
    ----------
    session : str or dataTools.bci_session
        Session identifier string or an already-loaded bci_session object.
        Used only to retrieve the log data via ``session.get_log_data(log_var)``.
        If a string is given, the session is loaded automatically.
    pyal_df : pd.DataFrame
        A pyaldata-style DataFrame whose rows define the bins to resample onto.
        This can be ``session.pyal`` directly or any downstream derivative such
        as the output of ``frbciTools.frbci_preprocess()``.
    log_var : str
        Name of the log variable to retrieve via ``session.get_log_data()``.
        E.g. ``"cursor_value"``.
    method : {'anchor', 'nearest', 'linear'}, optional
        Interpolation strategy (default ``'anchor'``).
        - ``'anchor'``: use ``idx_cursor_update`` events in pyaldata as anchor
          points for 1:1 alignment with log entries, then zero-order hold.
          Matches ``expand_event_to_timeseries`` output for cursor_value / led_number.
          Falls back to ``'nearest'`` if ``idx_cursor_update`` is not in pyal_df.
        - ``'nearest'``: pick the log sample closest in time to each bin centre.
        - ``'linear'``:  linearly interpolate between surrounding log samples.

    Returns
    -------
    np.ndarray, shape (n_total_bins,)
        Log data resampled at every bin of ``pyal.concat_trials(pyal_df, ...)``,
        i.e. one value per bin across all remaining rows of ``pyal_df``.
        Bins outside the range of the log timestamps are filled with the nearest
        edge value (``'nearest'``) or clamped by ``np.interp`` (``'linear'``).

    Raises
    ------
    ValueError
        If ``method`` is not ``'anchor'``, ``'nearest'``, or ``'linear'``.
    """
    if isinstance(session, str):
        session = dataTools.bci_session(session)

    if pyal_df["idx_trial_start"].isna().any():
        raise ValueError("'idx_trial_start' has NaNs")

    log_data, log_times = session.get_log_data(log_var)
    bin_size = pyal_df["bin_size"].iloc[0]
    log_data = np.asarray(log_data, dtype=float)
    log_times = np.asarray(log_times, dtype=float)

    sync_offset_s = 0 # session._rezero_log_df() already synced

    ref_field = next(
        (c for c in pyal_df.columns if c.endswith("_rates") or c.endswith("_spikes")), None)

    if method == "anchor" and "idx_cursor_update" not in pyal_df.columns:
        method = "nearest"

    if method == "anchor":
        # Each idx_cursor_update event corresponds 1:1 to a log entry (same BCI cycle).
        # The displayed LED value may appear at cursor_update or cursor_update+1
        # depending on session firmware. Auto-detect the offset from idx_led_number.
        cu_abs_bins = []
        cu_abs_times = []
        for _, row in pyal_df.iterrows():
            cu = np.atleast_1d(row['idx_cursor_update'])
            for c in cu:
                if np.isnan(c):
                    continue
                abs_bin = int(row['idx_trial_start'] + c)
                cu_abs_bins.append(abs_bin)
                cu_abs_times.append(abs_bin * bin_size - sync_offset_s)

        cu_abs_bins = np.array(cu_abs_bins)
        cu_abs_times = np.array(cu_abs_times)

        # Auto-detect bin offset: led_number minus nearest cursor_update
        anchor_offset = 1  # default
        if "idx_led_number" in pyal_df.columns:
            offsets = []
            for _, row in pyal_df.iterrows():
                cu = np.atleast_1d(row['idx_cursor_update'])
                ln = np.atleast_1d(row['idx_led_number'])
                if len(cu) == 0 or len(ln) == 0:
                    continue
                for l in ln:
                    if np.isnan(l):
                        continue
                    nearest_cu = cu[np.argmin(np.abs(cu - l))]
                    offsets.append(int(l) - int(nearest_cu))
                if len(offsets) > 200:
                    break
            if offsets:
                from scipy.stats import mode as _mode
                anchor_offset = int(_mode(offsets, keepdims=False).mode)

        # Map each cursor_update to the last log entry at or before its time
        log_idx = np.searchsorted(log_times, cu_abs_times, side='right') - 1
        log_idx = np.clip(log_idx, 0, len(log_data) - 1)
        anchor_vals = log_data[log_idx]
        anchor_bins = cu_abs_bins + anchor_offset

        # Build all absolute bin indices
        all_bins = np.concatenate([
            row["idx_trial_start"] + np.arange(
                row[ref_field].shape[0] if ref_field is not None else row["trial_length"]
            )
            for _, row in pyal_df.iterrows()
        ])

        # Validate: spot-check that anchored log values match led_number events
        if "idx_led_number" in pyal_df.columns and "values_led_number" in pyal_df.columns:
            import warnings
            n_check = min(200, len(anchor_vals))
            sample_idx = np.linspace(0, len(anchor_vals) - 1, n_check, dtype=int)
            led_lookup = {}
            for _, row in pyal_df.iterrows():
                ln = np.atleast_1d(row["idx_led_number"])
                lv = np.atleast_1d(row["values_led_number"])
                for li, lval in zip(ln, lv):
                    if not np.isnan(li):
                        led_lookup[int(row["idx_trial_start"] + li)] = float(lval)
            n_matched = 0
            n_agree = 0
            for si in sample_idx:
                ab = int(anchor_bins[si])
                if ab in led_lookup:
                    n_matched += 1
                    if anchor_vals[si] == led_lookup[ab]:
                        n_agree += 1
            if n_matched > 10:
                agreement = n_agree / n_matched
                if agreement < 0.5:
                    warnings.warn(
                        f"resample_log_to_pyal: anchor values match only "
                        f"{agreement:.0%} of led_number events ({n_agree}/{n_matched}). "
                        f"The log '{log_var}' may not be properly synced for this session.",
                        stacklevel=2,
                    )

        # Zero-order hold from anchor points
        pos = np.searchsorted(anchor_bins, all_bins, side='right') - 1
        pos = np.clip(pos, 0, len(anchor_vals) - 1)
        result = anchor_vals[pos]
    else:
        # Build absolute time of every bin (centre of each bin), in log-zeroed seconds
        bin_times = np.concatenate([
            (row["idx_trial_start"] + np.arange(
                row[ref_field].shape[0] if ref_field is not None else row["trial_length"]
            )) * bin_size + bin_size / 2 - sync_offset_s
            for _, row in pyal_df.iterrows()
        ])

        if method == "nearest":
            idx = np.searchsorted(log_times, bin_times)
            idx = np.clip(idx, 1, len(log_times) - 1)
            left = log_times[idx - 1]
            right = log_times[idx]
            choose_right = (bin_times - left) > (right - bin_times)
            nearest_idx = np.where(choose_right, idx, idx - 1)
            result = log_data[nearest_idx]
        elif method == "linear":
            result = np.interp(bin_times, log_times, log_data)
        else:
            raise ValueError(f"Unknown method '{method}'. Use 'anchor', 'nearest', or 'linear'.")

    return result


def expand_event_to_timeseries(
    pyal_df: pd.DataFrame,
    field: str,
    out_field: str,
) -> pd.DataFrame:
    """
    Expand a sparse event sequence (``idx_*`` / ``values_*`` pair) into a
    dense time-varying signal aligned to the neural bin grid, and add it as
    a new column to the DataFrame.

    The output column has shape ``(trial_length,)`` per row, matching the
    layout of ``_rates`` / ``_spikes`` columns.

    Parameters
    ----------
    pyal_df : pd.DataFrame
        A pyaldata-style DataFrame.
    field : str
        Name of the event pair.  May be given as the base name
        (e.g. ``'led_number'``) or with the ``idx_`` / ``values_`` prefix
        (e.g. ``'idx_led_number'``); the prefix is stripped automatically.
    out_field : str
        Name of the new column to add to the returned DataFrame.

    Returns
    -------
    pd.DataFrame
        A copy of ``pyal_df`` with ``out_field`` added as a 1-D float array
        of length ``trial_length`` per row.
    """
    base = field.removeprefix("idx_").removeprefix("values_")
    idx_field = f"idx_{base}"
    values_field = f"values_{base}"

    def _step_interp(trial):
        n = trial["trial_length"]
        idx = np.asarray(trial[idx_field], dtype=float)
        vals = np.asarray(trial[values_field], dtype=float)

        valid_mask = np.isfinite(idx)

        if not np.any(valid_mask):
            if len(vals) > 0:
                return np.full(n, vals[-1])
            return np.full(n, np.nan)

        idx_valid = idx[valid_mask].astype(int)
        vals_valid = vals[valid_mask]

        # Zero-order hold for all bins
        pos = np.searchsorted(idx_valid, np.arange(n), side="right") - 1
        # Clamp trailing end: bins after last in-window event get the last value
        result = vals_valid[np.clip(pos, 0, len(vals_valid) - 1)]

        first_valid_pos = int(np.argmax(valid_mask))
        if first_valid_pos > 0:
            # vals[first_valid_pos - 1] is the last pre-window LED value
            result[pos < 0] = vals[first_valid_pos - 1]
        # else: no pre-window events; already filled with vals_valid[0]
        return result

    pyal_df[out_field] = pyal_df.apply(_step_interp, axis=1)

    # Fix leading bins: when a trial's first event is not at bin 0 
    carry = None
    for i, row in pyal_df.iterrows():
        idx = np.asarray(row[idx_field], dtype=float)
        valid_mask = np.isfinite(idx)
        ts = row[out_field].copy()
        if carry is not None and np.any(valid_mask):
            first_valid_pos = int(np.argmax(valid_mask))
            first_idx = int(idx[valid_mask][0])
            if first_valid_pos == 0 and first_idx > 0:
                ts[:first_idx] = carry
                pyal_df.at[i, out_field] = ts
        carry = float(ts[-1])

    return pyal_df
