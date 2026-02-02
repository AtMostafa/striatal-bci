"Tools to analyze firing rate BCI"

import numpy as np
import pyaldata as pyal
import matplotlib.pyplot as plt
from . import utilityTools, pyalTools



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
            print("BCI CHANNELS CHANGED!")  
        
    elif session.session == "M079_2025_09_25_10_30":
        if not np.array_equal(session.chmap['BCI'], np.arange(182, 187)):      
            # Eliminate time before change in bci channels
            time_of_change = 10*60 #10 minutes
            df = df[df['idx_trial_start'] > time_of_change/df.bin_size[0]].reset_index(drop=True)
            # New bci channels
            bci_chs = np.arange(182, 187)
            session.chmap['BCI'] = bci_chs
            print("BCI CHANNELS CHANGED!")          
        
    elif session.session == "M079_2025_09_26_10_30":
        if not np.array_equal(session.chmap['BCI'], np.arange(179, 184)):         
            # Eliminate time before change in bci channels
            time_of_change = 10*60 #10 minutes
            df = df[df['idx_trial_start'] > time_of_change/df.bin_size[0]].reset_index(drop=True)
            # New bci channels
            bci_chs = np.arange(179, 184)
            session.chmap['BCI'] = bci_chs
            print("BCI CHANNELS CHANGED!")        
    
    elif session.session == "M098_2026_01_23_10_00":
        if not np.array_equal(session.chmap['BCI'], np.arange(276, 281)):      
            # Eliminate time before change in bci channels
            time_of_change = 10*60 #10 minutes
            df = df[df['idx_trial_start'] > time_of_change/df.bin_size[0]].reset_index(drop=True)
            # New bci channels
            bci_chs = np.arange(276, 281)
            session.chmap['BCI'] = bci_chs
            print("BCI CHANNELS CHANGED!")      
            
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
    

def restrict_to_interval_inclusive(df, start_point_name='idx_cursor_match', t_before=-1.5, t_after=1.5, extract_field='combined_rates', only_rewarded=True):
    '''
    Custom restrict_to_interval function that will include time before/after cursor match found in the other trials.
    For simplicity, it will return the relevant signal already concatenated into a 3D array
    
    Args:
        df: pyaldata DataFrame with `start_point_name` and the field in `extract_field`.
        start_point_name (str): Name of the column in df with the start point indices.
        t_before (float): Time before cursor match in seconds.
        t_after (float): Time after cursor match in seconds.
        extract_field (str): Name of the column in df with the data to extract.
        only_rewarded (bool): If True, only include rewarded trials.
        
    Returns:
        np.ndarray: Extracted data of shape (n_trials, n_timepoints, n_neurons).
    '''
    
    n_before = int(t_before/df.bin_size[0])
    n_after = int(t_after/df.bin_size[0])
    
    # Get absolute values for cm with respect to session start
    if only_rewarded:
        idx_cm = [cm + start for cm, start, reward in zip(df[start_point_name], df["idx_trial_start"], df["reward"]) if (cm.size>0) & (reward==True)]
    else:
        idx_cm = [cm + start for cm, start in zip(df[start_point_name], df["idx_trial_start"]) if cm.size>0]
    idx_cm = np.asarray(idx_cm, dtype=int)
    # Concatenate all data for the extract field
    extracted_data = np.vstack(df[extract_field])

    # Check that there is enough data before and after cm
    idx_good_cm = idx_cm[(idx_cm + n_before >= 0) & (idx_cm + n_after < extracted_data.shape[0])]

    # Get the slices and stack them into an array
    data = np.stack([extracted_data[i + n_before : i + n_after + 1, :] for i in idx_good_cm], axis=0)
        
    return data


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

    combined_rates = restrict_to_interval_inclusive(df, start_point_name='idx_cursor_match', t_before=t_before, t_after=t_after, extract_field='combined_rates', only_rewarded=only_rewarded)
    all_time_normalization = np.max(np.concatenate(df.combined_rates), axis=0)
    mean_combined_rates = np.mean(combined_rates, axis=0)
    mean_combined_rates = mean_combined_rates/all_time_normalization

    _, bci_neurons = get_bci_channels(session, df)
    mop_edge_neuron, cp_edge_neuron = get_area_limits(df)
    
    data = mean_combined_rates.copy()
    # data[data>0.5] = 0.5
    plt.figure(figsize=(6, 8))
    plt.imshow(data.T, aspect='auto', cmap='magma',origin="lower", extent=(time[0], time[-1], 0, data.shape[1]))
    plt.axvline(0, color="w", linestyle="--", linewidth=1)  # line at 0.5 s
    # plt.axvline(-1.5, color="w", linestyle="--", linewidth=1)  # line at 0.5 s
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
    
    
# Plot number of neurons
def plot_n_neurons(sessions, n_mop, n_cp):
    """Plot MOp, CP, and total neuron counts across sessions.

    Args:
        sessions (list[str]): Session labels for the x-axis.
        n_mop (list[int]): MOp neuron counts per session.
        n_cp (list[int]): CP neuron counts per session.

    Returns:
        None
    """

    n_total = np.array(n_mop) + np.array(n_cp)
    
    plt.figure(figsize=(15,6))

    plt.plot(sessions, n_mop, label = "mop neurons", marker='o')
    plt.plot(sessions, n_cp, label = "cp neurons", marker='o')
    plt.plot(sessions, n_total, label = "total neurons", marker='o')
    plt.xticks(rotation=45)
    plt.ylabel('Number of neurons')
    plt.title('Number of neurons across sessions')
    plt.grid()
    plt.legend()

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
    
    all_time_baseline = np.mean(np.concatenate(df.combined_rates), axis=0)

    t0 = -0.1
    t1 = 0.1
    n0 = int(t0/df.bin_size[0])
    n1 = int(t1/df.bin_size[0])
    cm_rates = restrict_to_interval_inclusive(df, start_point_name='idx_cursor_match', rel_start=n0, rel_end=n1, extract_field='combined_rates', only_rewarded=only_rewarded)

    cm_rates = np.mean(cm_rates, axis=1)
    if change_type =='diff':
        change = cm_rates-all_time_baseline
    elif change_type =='perc_change':
        change = (cm_rates-all_time_baseline)/all_time_baseline
    elif change_type =='ratio':
        change = cm_rates/all_time_baseline
    
    if do_plot:
        _, bci_neurons = get_bci_channels(session, df)
        mop_edge_neuron, cp_edge_neuron = get_area_limits(df)

        fig, ax = plt.subplots(figsize=(10, 4))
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
    # I want to discard vetral striatum, so I'll discard all units belonging to the first 120 channels
    
    cp_edge_ch = np.max(df['cp_unit_guide'][0][:,0])
    dls_neurons = np.where((df['combined_unit_guide'][0][:,0]>120) & (df['combined_unit_guide'][0][:,0]<=cp_edge_ch))[0]
    mop_edge_ch = np.min(df['mop_unit_guide'][0][:,0])
    mop_neurons = np.where(df['combined_unit_guide'][0][:,0]>=mop_edge_ch)[0]

    change = np.mean(change, axis=0)
    tuned = change>threshold
    
    dls_change = np.sum(tuned[dls_neurons])/len(dls_neurons)*100
    mop_change = np.sum(tuned[mop_neurons])/len(mop_neurons)*100

    return dls_change, mop_change

def plot_perc_change(bci_area, animal, dls_change, mop_change, threshold):
    
    areas = sorted(set(bci_area))
    animals = sorted(set(animal))

    colour_map = {areas[0]: "tab:blue", areas[1]: "tab:orange"}
    marker_map = dict(zip(animals, ["o", "s", "^", "D"]))  # 4 markers

    for a in areas:
        for an in animals:
            idx = [(ba == a) and (ani == an) for ba, ani in zip(bci_area, animal)]
            if any(idx):
                plt.scatter(
                    [d for d,i in zip(dls_change, idx) if i],
                    [m for m,i in zip(mop_change, idx) if i],
                    c=colour_map[a],
                    marker=marker_map[an],
                    label=f"{an}, {a} BCI",
                    alpha=0.7
                )
    # plt.xlim(0, 100)
    # plt.ylim(0, 100)
    plt.xlabel("Percentage of neurons in DLS (%)")
    plt.ylabel("Percentage of neurons in MOP (%)")
    plt.title(f"Percentage of neurons whose activity increased more than {threshold*100} % at CM")
    plt.legend()
    plt.show()
