"Tools to analyze firing rate BCI"
import warnings
import numpy as np
import pyaldata as pyal
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.decomposition import PCA
from . import utilityTools, pyalTools


def frbci_preprocess(session, pca_dims = 10) -> pd.DataFrame:
    "adds useful fields to dataframe for bci analysis, including session-long PCA on cp and mop rates"
    df0 = pyalTools.preprocess_general(session.pyal)
    # df0 = pyal.combine_time_bins(df0, int(defs.BIN_SIZE / df0['bin_size'][0]))

    df0 = pyal.dim_reduce(df0, PCA(pca_dims, svd_solver='full'), "cp_rates", "cp_pca")
    df0 = pyal.dim_reduce(df0, PCA(pca_dims, svd_solver='full'), "mop_rates", "mop_pca")
    df0 = pyal.select_trials(df0, f"trial_length > {1 / df0["bin_size"][0]}")

    bci_ch_list = session.chmap['BCI']
    bci_area = get_bci_area(df0, bci_ch_list)
    bci_ch_mask = np.isin(df0[f"{bci_area}_unit_guide"][0][:,0], bci_ch_list)
    dls_ch_list = session.chmap['CP'][session.chmap['CP'] > session.chmap['CP'].max() // 2]
    dls_mask = np.isin(df0.cp_unit_guide[0][:,0], dls_ch_list)
    ext_bci_ch_list = np.arange(bci_ch_list[0]-5,bci_ch_list[-1]+6)
    ext_bci_ch_mask = np.isin(df0[f"{bci_area}_unit_guide"][0][:,0], ext_bci_ch_list)

    # sum of firing rates of bci units
    df0['bci_rate'] = df0[f'{bci_area}_rates'].apply(lambda row: row[:,bci_ch_mask].sum(axis=1, keepdims=True))

    df0['notbci_rates'] = df0[f'{bci_area}_rates'].apply(lambda row: row[:,np.logical_not(ext_bci_ch_mask)])
    df0['dls_rates'] = df0['cp_rates'].apply(lambda row: row[:,dls_mask])
    df0['vs_rates'] = df0['cp_rates'].apply(lambda row: row[:,np.logical_not(dls_mask)])
    if bci_area == 'cp':
        df0['dls_notbci_rates'] = df0['cp_rates'].apply(lambda row: row[:,np.logical_and(dls_mask,np.logical_not(bci_ch_mask))])
    
    df0 = pyal.dim_reduce(df0, PCA(pca_dims, svd_solver='full'), "notbci_rates", "notbci_pca")
    return df0


################################################################################################
######################################## Channel map tools #####################################
################################################################################################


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
    
    session, df = change_bci_channels(session, df) # If needed
    bci_chs = session.chmap['BCI']
    if 'combined_unit_guide' not in df.columns:
        df = pyalTools.combine_neural_fields(df)
    ch_mask = np.isin(df['combined_unit_guide'][0][:,0], bci_chs)
    bci_neurons = np.where(ch_mask)[0]

    return session, df, bci_chs, bci_neurons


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
            # New bci channels
            bci_chs = np.arange(185, 190)
            session.chmap['BCI'] = bci_chs
            warnings.warn("BCI CHANNELS CHANGED!")  
        
    elif session.session == "M079_2025_09_25_10_30":
        if not np.array_equal(session.chmap['BCI'], np.arange(182, 187)):      
            # Eliminate time before change in bci channels
            time_of_change = 10*60 #10 minutes
            df = df[df['idx_trial_start'] > time_of_change/df.bin_size[0]].reset_index(drop=True)
            # New bci channels
            bci_chs = np.arange(182, 187)
            session.chmap['BCI'] = bci_chs
            warnings.warn("BCI CHANNELS CHANGED!")          
        
    elif session.session == "M079_2025_09_26_10_30":
        if not np.array_equal(session.chmap['BCI'], np.arange(179, 184)):         
            # Eliminate time before change in bci channels
            time_of_change = 10*60 #10 minutes
            df = df[df['idx_trial_start'] > time_of_change/df.bin_size[0]].reset_index(drop=True)
            # New bci channels
            bci_chs = np.arange(179, 184)
            session.chmap['BCI'] = bci_chs
            warnings.warn("BCI CHANNELS CHANGED!")        
    
    elif session.session == "M098_2026_01_23_10_00":
        if not np.array_equal(session.chmap['BCI'], np.arange(276, 281)):      
            # Eliminate time before change in bci channels
            time_of_change = 10*60 #10 minutes
            df = df[df['idx_trial_start'] > time_of_change/df.bin_size[0]].reset_index(drop=True)
            # New bci channels
            bci_chs = np.arange(276, 281)
            session.chmap['BCI'] = bci_chs
            warnings.warn("BCI CHANNELS CHANGED!")      
            
    return session, df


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







################################################################################################
######################################## Firing rate plots #####################################
################################################################################################

def cm_aligned(session, df, t_before, t_after):
    """Plot trial-wise and average of FR and motion amplitude aligned to cursor match.

    Args:
        session: Session object with `session` name and `chmap`.
        df: pyaldata DataFrame with `bin_size`, `idx_cursor_match`, and rates.
        t_before (float): Seconds before cursor match. It has to be negative to be before the event.
        t_after (float): Seconds after cursor match.

    Returns:
        None
    """
    session, df, _, bci_neurons = get_bci_channels(session, df)
    if 'combined_unit_guide' not in df.columns:
        df = pyalTools.combine_neural_fields(df)

    n_before = int(t_before/df.bin_size[0])
    n_after = int(t_after/df.bin_size[0])
    df_cursor = pyal.restrict_to_interval(df, start_point_name='idx_cursor_match', rel_start=n_before, rel_end=n_after)
    time = np.arange(n_before, n_after+1)*df.bin_size[0]

    _, ax = plt.subplots(2, 1, figsize=(15, 10), sharex=True)

    # Firing rate
    avg_data = np.mean(np.stack(df_cursor['combined_rates'], axis=2), axis=2)
    for trial in range(len(df_cursor)):
        data = np.mean(df_cursor['combined_rates'][trial][:, bci_neurons], axis=1)
        ax[0].plot(time, data, alpha=0.5)
    ax[0].plot(time, np.mean(avg_data[:, bci_neurons], axis=1), color='k', label="average FR")
    ax[0].axvline(0, color='r', linestyle='--', label='cursor_match')
    ax[0].legend()
    ax[0].set_ylabel('Firing rate')
    ax[0].set_title(f'{session.session} - BCI channels firing rate around cursor match (n= {len(df_cursor)})')

    # Motion amplitude
    avg_motion = np.mean(np.stack(df_cursor['values_motion_amp'], axis=1), axis=1)
    for trial in range(len(df_cursor)):
        data = df_cursor['values_motion_amp'][trial]
        ax[1].plot(time, data, alpha=0.5)
    ax[1].plot(time, avg_motion, color='k', label="average motion amplitude")
    ax[1].axvline(0, color='r', linestyle='--', label='cursor_match')
    ax[1].legend()
    ax[1].set_xlabel('Time to cursor match(s)')
    ax[1].set_ylabel('Motion amplitude')
    ax[1].set_title(f'{session.session} - motion amplitude around cursor match (n= {len(df_cursor)})')

    plt.tight_layout()
    plt.show()  
    

def cm_raster(session, df, t_before, t_after, only_rewarded=False): 
    """Plot normalized trial average firing-rate raster aligned to cursor match.

    Args:
        session: Session object with `session` name and `chmap`.
        df: Trial DataFrame with `combined_rates`, `bin_size`, and cursor match indices.
        t_before (float): Seconds before cursor match.
        t_after (float): Seconds after cursor match.
        only_rewarded (bool): If True, only include rewarded trials.

    Returns:
        None
    """

    if 'combined_unit_guide' not in df.columns:
        df = pyalTools.combine_neural_fields(df)
    combined_rates = pyalTools.restrict_to_interval_inclusive(df, start_point_name='idx_cursor_match', t_before=t_before, t_after=t_after, extract_field='combined_rates', only_rewarded=only_rewarded)
    
    max_fr_neurons = np.max(np.concatenate(df.combined_rates), axis=0)
    mean_combined_rates = np.mean(combined_rates, axis=0)
    mean_combined_rates = mean_combined_rates/max_fr_neurons

    session, df, _, bci_neurons = get_bci_channels(session, df)
    mop_edge_neuron, cp_edge_neuron = get_area_limits(df)
    
    data = mean_combined_rates.copy()
    time = np.arange(data.shape[0])*df.bin_size[0] + t_before
    # data[data>0.5] = 0.5
    plt.figure(figsize=(6, 8))
    plt.imshow(data.T, aspect='auto', cmap='magma',origin="lower", extent=(time[0], time[-1], 0, data.shape[1]))
    plt.axvline(0, color="w", linestyle="--", linewidth=1)  # line at cursor match
    plt.axhline(bci_neurons[0], color="w", linestyle="--", linewidth=1)
    plt.axhline(bci_neurons[-1], color="w", linestyle="--", linewidth=1)
    plt.axhline(mop_edge_neuron, color=(0, 1, 1), linestyle="--", linewidth=1)
    plt.axhline(cp_edge_neuron, color=(0, 1, 1), linestyle="--", linewidth=1)
    plt.colorbar(label='Firing Rate (spikes/bin)')
    plt.ylabel('Sorted neurons -> 0 tip of the probe')
    plt.xlabel('Time to cursor match (s)')
    plt.title('Average FR aligned to cursor match, normalized by max FR per neuron')
    plt.suptitle(f'{session.session}   trials={combined_rates.shape[0]}')
    # plt.savefig('Raster_at_cursor_match.pdf')
    plt.show()
    
    
# Plot percentage of change per neuron    
def cm_change(session, df, only_rewarded=True, change_type='perc_change', do_plot=True):
    """Compute and optionally plot per-neuron FR change around cursor match.

    Args:
        session: Session object with `session` name and `chmap`.
        df: Trial DataFrame with `combined_rates`, `bin_size`, and cursor match indices.
        only_rewarded (bool): If True, only include rewarded trials.
        change_type (str): One of {'diff', 'perc_change', 'ratio'}.
        do_plot (bool): If True, plot the per-neuron change summary.

    Returns:
        np.ndarray: Per-trial change values, shape (n_trials, n_neurons).
    """

    t0, t1 = -0.1, 0.1
    cm_rates = pyalTools.restrict_to_interval_inclusive(df, start_point_name='idx_cursor_match', t_before=t0, t_after=t1, extract_field='combined_rates', only_rewarded=only_rewarded)

    mean_fr_neurons = np.mean(np.concatenate(df.combined_rates), axis=0)
    
    cm_rates = np.mean(cm_rates, axis=1)
    if change_type =='diff':
        change = cm_rates-mean_fr_neurons
    elif change_type =='perc_change':
        change = (cm_rates-mean_fr_neurons)/mean_fr_neurons
    elif change_type =='ratio':
        change = cm_rates/mean_fr_neurons
    
    if do_plot:
        session, df, _, bci_neurons = get_bci_channels(session, df)
        mop_edge_neuron, cp_edge_neuron = get_area_limits(df)

        _, ax = plt.subplots(figsize=(10, 4))
        utilityTools.shaded_errorbar(ax, np.arange(change.shape[1]), change.T)
        ax.axvline(bci_neurons[0], color="red", linestyle="--", linewidth=1)
        ax.axvline(bci_neurons[-1], color="red", linestyle="--", linewidth=1)
        ax.axvline(mop_edge_neuron, color="black", linestyle="--", linewidth=1)
        ax.axvline(cp_edge_neuron, color="black", linestyle="--", linewidth=1)
        ax.set_xlabel('Neurons')
        ax.set_ylabel('Change in FR at cursor match')
        ax.set_title(f'Change in FR at cursor match per neuron (n={change.shape[0]})')
        
        plt.show()    
    
    return change

def get_perc_changed_neurons(df, change, threshold=3):
    """Compute percent of tuned neurons in DLS and MOP based on a change threshold.
    I want to discard vetral striatum, so I'll discard all units belonging to the first 120 channels

    Args:
        df: pyaldata DataFrame with `combined_unit_guide`, `cp_unit_guide`, and `mop_unit_guide`.
        change (np.ndarray): Per-trial change values, shape (n_trials, n_neurons) from funciton "cm_change"
        threshold (float): Threshold on mean change for a neuron to be counted as tuned.

    Returns:
        tuple[float, float]: (dls_change, mop_change) percentage of tuned neurons in DLS and MOP.
    """
    
    cp_edge_ch = np.max(df['cp_unit_guide'][0][:,0])
    dls_neurons = np.where((df['combined_unit_guide'][0][:,0]>120) & (df['combined_unit_guide'][0][:,0]<=cp_edge_ch))[0]
    mop_edge_ch = np.min(df['mop_unit_guide'][0][:,0])
    mop_neurons = np.where(df['combined_unit_guide'][0][:,0]>=mop_edge_ch)[0]

    mean_change = np.mean(change, axis=0)
    tuned = mean_change>threshold
    
    dls_change = np.sum(tuned[dls_neurons])/len(dls_neurons)*100
    mop_change = np.sum(tuned[mop_neurons])/len(mop_neurons)*100

    return dls_change, mop_change


def get_changed_neurons_dist(session, df, change, threshold=3, area=False):
    
    mean_change = np.mean(change, axis=0)
    tuned_neurons = np.where(mean_change>threshold)

    unit_guide = df['combined_unit_guide'][0][:,0]
    tuned_chs = unit_guide[tuned_neurons]

    session, df, bci_chs, _ = get_bci_channels(session, df)
    main_bci_ch = bci_chs[2] # middle bci channel

    if not area:
        tuned_dist = tuned_chs-main_bci_ch
        
        return tuned_dist
    
    if area:
        
        mop_edge_ch = np.min(df['mop_unit_guide'][0][:,0])
        cp_edge_ch = np.max(df['cp_unit_guide'][0][:,0])
        dls_edge_ch = 120
        
        mop_tuned_dist = tuned_chs[tuned_chs > mop_edge_ch] -main_bci_ch
        dls_tuned_dist = tuned_chs[(tuned_chs > dls_edge_ch) & (tuned_chs < cp_edge_ch)] -main_bci_ch
        
        return dls_tuned_dist, mop_tuned_dist

