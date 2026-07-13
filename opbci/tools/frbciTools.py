"Tools to analyze firing rate BCI"
import warnings
import numpy as np
import pyaldata as pyal
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.decomposition import PCA
from . import pyalTools, dataTools, logTools
from .cacheTools import session_cache


@session_cache
def frbci_preprocess(session, pca_dims = 10, bci_rate_sum = True) -> pd.DataFrame:
    "adds useful fields to dataframe for bci analysis, including session-long PCA on cp and mop rates"
    df0 = pyalTools.preprocess_general(session.pyal)
    # df0 = pyal.combine_time_bins(df0, int(defs.BIN_SIZE / df0['bin_size'][0]))
    
    session,df0 = correct_changing_bci_channels(session, df0)
    
    df0 = pyal.select_trials(df0, f"trial_length > {1 / df0["bin_size"][0]}")

    bci_ch_list = session.chmap['BCI']
    bci_area = get_bci_area(df0, bci_ch_list)
    bci_ch_mask = np.isin(df0[f"{bci_area}_unit_guide"][0][:,0], bci_ch_list)
    dls_ch_list = session.chmap['CP'][session.chmap['CP'] > session.chmap['CP'].max() // 2]
    dls_mask = np.isin(df0.cp_unit_guide[0][:,0], dls_ch_list)
    ext_bci_ch_list = np.arange(bci_ch_list[0]-5,bci_ch_list[-1]+6)
    ext_bci_ch_mask = np.isin(df0[f"{bci_area}_unit_guide"][0][:,0], ext_bci_ch_list)

    # sum of firing rates of bci units
    if bci_rate_sum:
        df0['bci_rate'] = df0[f'{bci_area}_rates'].apply(lambda row: row[:,bci_ch_mask].sum(axis=1, keepdims=True))
    else:
        df0['bci_rate'] = df0[f'{bci_area}_rates'].apply(lambda row: row[:,bci_ch_mask].mean(axis=1, keepdims=True))

    df0['notbci_rates'] = df0[f'{bci_area}_rates'].apply(lambda row: row[:,np.logical_not(ext_bci_ch_mask)])
    df0['dls_rates'] = df0['cp_rates'].apply(lambda row: row[:,dls_mask])
    df0['vs_rates'] = df0['cp_rates'].apply(lambda row: row[:,np.logical_not(dls_mask)])
    if bci_area == 'cp':
        df0['dls_notbci_rates'] = df0['cp_rates'].apply(lambda row: row[:,np.logical_and(dls_mask,np.logical_not(bci_ch_mask))])
    
    if isinstance(pca_dims, int) and pca_dims > 1:
        df0 = pyal.dim_reduce(df0, PCA(pca_dims, svd_solver='full'), "cp_rates", "cp_pca")
        df0 = pyal.dim_reduce(df0, PCA(pca_dims, svd_solver='full'), "mop_rates", "mop_pca")
        df0 = pyal.dim_reduce(df0, PCA(pca_dims, svd_solver='full'), "notbci_rates", "notbci_pca")
    return df0


################################################################################################
######################################## Channel map tools #####################################
################################################################################################


def correct_changing_bci_channels(session, df) -> tuple[dataTools.bci_session, pd.DataFrame]:
    """correct for whether BCI channels are the same throughout the session. 
    if the BCI channels HAVE changed, all data before the last change is removed.
    """
    if isinstance(session, str):
        session = dataTools.bci_session(session)
    try:
        ch_list, ch_list_t = session.get_log_data('BCI_ch_list')
    except ValueError:
        same_bci_ch = True # Assume bci channels are the same if log data not found
    else:
        same_bci_ch = np.all([x == ch_list[0] for x in ch_list])  # True/False
    
    if not same_bci_ch:
        warnings.warn("BCI CHANNELS CHANGED DURING SESSION! TRIMMING DATA TO LAST CHANGE.")
        idx_change = np.where([x != ch_list[0] for x in ch_list])[0][0]
        # Trimming data to last change in bci channels
        time_of_change = ch_list_t[idx_change]
        df = df[df['idx_trial_start'] > time_of_change/df.bin_size[0]].reset_index(drop=True)
        # Save new bci channels in session chmap
        session.chmap['BCI'] = ch_list[idx_change]
        
    return session, df


def get_bci_channels(session, df):
    """Return BCI channels and BCI neurons.
    Also return session and pyaldata objects, in case the bci channels changed mid-session.

    Args:
        session: Session object with `session` name and `chmap`.
        df: pyaldata DataFrame with `combined_unit_guide` and `bin_size`. If the field 
        `combined_unit_guide` is not present, it will be created using `pyalTools.combine_neural_fields`.

    Returns:
        tuple[object, pd.DataFrame, np.ndarray, np.ndarray]: (session, df, bci_chs, bci_neurons),
        where `bci_chs` are the bci channel number and `bci_neurons` are indices into
        `combined_spikes` corresponding to bci channels. 
        `session` and `df` may be updated if bci channels changed during the session.
    """
    
    session, df = correct_changing_bci_channels(session, df)
    bci_chs = session.chmap['BCI']
    if 'combined_unit_guide' not in df.columns:
        df = pyalTools.combine_neural_fields(df)
    ch_mask = np.isin(df['combined_unit_guide'][0][:,0], bci_chs)
    bci_neurons = np.where(ch_mask)[0]

    return session, df, bci_chs, bci_neurons


def get_bci_area(df, bci_chs):
    """Identify the brain area containing the BCI channels.

    Args:
        df: pyaldata DataFrame with `*_spikes` and `*_unit_guide` columns.
        bci_chs (np.ndarray): array containing BCI channels.

    Returns:
        str: Area name (prefix of `*_spikes`) containing BCI channels.
    """
    areas = [col.split("_")[0] for col in df.columns if col.endswith('_spikes')]
    for area in areas:
        ch_mask = np.isin(df[area+'_unit_guide'][0][:,0], bci_chs)
        if np.sum(ch_mask)==0:
            continue
        else:
            bci_area = area
            # print(f"Found bci channels in {area}")
            break
    return bci_area


def get_fr_threshold(session) -> tuple[np.ndarray, np.ndarray]:
    """Return the adaptive firing-rate threshold of an FR-BCI session as a step profile.

    Args:
        session (dataTools.bci_session): session to read the logs of.

    Returns:
        np.ndarray: threshold values.
        np.ndarray: session time (s) at which each value comes into effect, so value `i`
            is used during `[t[i], t[i+1])`, and the last one until the end of the session.
    """
    thresholds, times = [], []
    try:  # threshold the session starts with, computed on the pre-recording
        th0, _ = logTools.load_single_value_from_log_df(session.df, 'fr_threshold')
        thresholds.append(th0[0])
        times.append(0.)
    except (AssertionError, ValueError, IndexError):
        pass
    try:  # adaptive updates
        th, t = logTools.load_single_value_from_log_df(session.df, 'firing_rate_th')
        thresholds.extend(th)
        times.extend(t)
    except (AssertionError, ValueError, IndexError):
        pass

    if not thresholds:
        raise ValueError('no firing-rate threshold in the logs; not an FR-BCI session')

    return np.array(thresholds), np.array(times)


def get_area_limits(df):
    """Return neuron index boundaries for MOp and CP regions in combined_unit_guide.
    If combined_unit_guide is not present, it will be created using pyalTools.combine_neural_fields.

    Args:
        df: pyaldata DataFrame with `mop_unit_guide`, `cp_unit_guide`,
            and `combined_unit_guide`.

    Returns:
        tuple[int, int]: (mop_edge_neuron, cp_edge_neuron) indices in
        `combined_unit_guide`.
    """
    
    if 'combined_unit_guide' not in df.columns:
        df = pyalTools.combine_neural_fields(df)
        
    mop_edge_ch = np.min(df['mop_unit_guide'][0][:,0])
    mop_edge_neuron = np.where(np.isin(df['combined_unit_guide'][0][:,0], mop_edge_ch))[0][0]
    cp_edge_ch = np.max(df['cp_unit_guide'][0][:,0])
    cp_edge_neuron = np.where(np.isin(df['combined_unit_guide'][0][:,0], cp_edge_ch))[0][0]

    return mop_edge_neuron, cp_edge_neuron


def change_bci_channels(session, df):
    """Manually change the BCI channels for the sessions where the bci channels were changed mid-sessions.
    For the known sessions, check that the channels change and data trim have not already been applied, if it hasn't,
    trim df to eliminate time before change of bci channels, and update bci channels in session channel map.

    Args:
        session: Session object with `session` name and `chmap`.
        df: pyaldata DataFrame with `idx_trial_start` and `bin_size`.

    Returns:
        tuple[object, pd.DataFrame]: (session, df) possibly trimmed and remapped.
    """

    if session.session == "M079_2025_09_24_10_30":
        if not np.array_equal(session.chmap['BCI'], np.arange(185, 190)):
            # Eliminate time before change in bci channels
            time_of_change = 35*60 #35 minutes
            df = df[df['idx_trial_start'] > time_of_change/df.bin_size[0]].reset_index(drop=True)
            # Reset time inidces
            df['idx_trial_end'] = df['idx_trial_end'] -df['idx_trial_start'][0]
            df['idx_trial_start'] = df['idx_trial_start'] -df['idx_trial_start'][0]
            df['trial_id'] = df['trial_id'] - df['trial_id'][0]
            # New bci channels
            bci_chs = np.arange(185, 190)
            session.chmap['BCI'] = bci_chs
            warnings.warn("BCI CHANNELS CHANGED!")  
        
    elif session.session == "M079_2025_09_25_10_30":
        if not np.array_equal(session.chmap['BCI'], np.arange(182, 187)):      
            # Eliminate time before change in bci channels
            time_of_change = 10*60 #10 minutes
            df = df[df['idx_trial_start'] > time_of_change/df.bin_size[0]].reset_index(drop=True)
            # Reset time inidces
            df['idx_trial_end'] = df['idx_trial_end'] -df['idx_trial_start'][0]
            df['idx_trial_start'] = df['idx_trial_start'] -df['idx_trial_start'][0]
            df['trial_id'] = df['trial_id'] - df['trial_id'][0]
            # New bci channels
            bci_chs = np.arange(182, 187)
            session.chmap['BCI'] = bci_chs
            warnings.warn("BCI CHANNELS CHANGED!")          
        
    elif session.session == "M079_2025_09_26_10_30":
        if not np.array_equal(session.chmap['BCI'], np.arange(179, 184)):         
            # Eliminate time before change in bci channels
            time_of_change = 10*60 #10 minutes
            df = df[df['idx_trial_start'] > time_of_change/df.bin_size[0]].reset_index(drop=True)
            # Reset time inidces
            df['idx_trial_end'] = df['idx_trial_end'] -df['idx_trial_start'][0]
            df['idx_trial_start'] = df['idx_trial_start'] -df['idx_trial_start'][0]
            df['trial_id'] = df['trial_id'] - df['trial_id'][0]
            # New bci channels
            bci_chs = np.arange(179, 184)
            session.chmap['BCI'] = bci_chs
            warnings.warn("BCI CHANNELS CHANGED!")        
    
    elif session.session == "M098_2026_01_23_10_00":
        if not np.array_equal(session.chmap['BCI'], np.arange(276, 281)):      
            # Eliminate time before change in bci channels
            time_of_change = 10*60 #10 minutes
            df = df[df['idx_trial_start'] > time_of_change/df.bin_size[0]].reset_index(drop=True)
            # Reset time inidces
            df['idx_trial_end'] = df['idx_trial_end'] -df['idx_trial_start'][0]
            df['idx_trial_start'] = df['idx_trial_start'] -df['idx_trial_start'][0]
            df['trial_id'] = df['trial_id'] - df['trial_id'][0]
            # New bci channels
            bci_chs = np.arange(276, 281)
            session.chmap['BCI'] = bci_chs
            warnings.warn("BCI CHANNELS CHANGED!")      
            
    elif session.session == "M097_2026_02_08_14_00":
        if not np.array_equal(session.chmap['BCI'], np.arange(185, 190)):      
            # Eliminate time before change in bci channels
            time_of_change = 10*60 #10 minutes
            df = df[df['idx_trial_start'] > time_of_change/df.bin_size[0]].reset_index(drop=True)
            # Reset time inidces
            df['idx_trial_end'] = df['idx_trial_end'] -df['idx_trial_start'][0]
            df['idx_trial_start'] = df['idx_trial_start'] -df['idx_trial_start'][0]
            df['trial_id'] = df['trial_id'] - df['trial_id'][0]
            # New bci channels
            bci_chs = np.arange(185, 190)
            session.chmap['BCI'] = bci_chs
            warnings.warn("BCI CHANNELS CHANGED!")  
            
    return session, df