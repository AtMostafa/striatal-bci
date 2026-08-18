"Tools to analyze firing rate BCI"
import warnings
import numpy as np
import pyaldata as pyal
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.decomposition import PCA
from . import pyalTools, dataTools, logTools, latents
from .cacheTools import session_cache
from ..config import defs


@session_cache
def frbci_preprocess(session, pca_dims = 10, bci_rate_sum = True) -> pd.DataFrame:
    "adds useful fields to dataframe for bci analysis, including session-long PCA on cp and mop rates"
    df0 = pyalTools.preprocess_general(session.pyal)
    # df0 = pyal.combine_time_bins(df0, int(defs.BIN_SIZE / df0['bin_size'][0]))
    
    session = correct_changing_bci_channels(session, df0)
    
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


def correct_changing_bci_channels(session, df) -> dataTools.bci_session:
    """check whether BCI channels are the same throughout the session. Raise and error if they changed.
    Also corrects the chmap if neccessary.
    """
    if isinstance(session, str):
        session = dataTools.bci_session(session)
    try:
        ch_list, ch_list_t = session.get_log_data('BCI_ch_list')
        trial_start_s = df['idx_trial_start'].iloc[0] * df['bin_size'].iloc[0]
        trial_end_s = df['idx_trial_start'].iloc[-1] * df['bin_size'].iloc[0]
        in_range_idx = [index for index, t in enumerate(ch_list_t) if trial_start_s <= t <= trial_end_s]
        ch_list = [ch_list[index] for index in in_range_idx]
        ch_list_t = [ch_list_t[index] for index in in_range_idx]
        session.chmap['BCI'] = ch_list[0] # Update the channel map in case there was a BCI channel change outside the session
    except (ValueError, IndexError):
        same_bci_ch = True # Assume bci channels are the same if log data not found (or none within this df's trial window)
    else:
        same_bci_ch = np.all([x == ch_list[0] for x in ch_list])  # True/False
    
    if not same_bci_ch:
        idx_change = np.where([x != ch_list[0] for x in ch_list])[0][0]
        time_of_change = ch_list_t[idx_change]        
        raise ValueError(f"BCI channels are not consistent throughout the session. Change at time {time_of_change} s.")
        
    return session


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
    
    session = correct_changing_bci_channels(session, df)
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


@session_cache
def fr_ramping_score(session, n_iter=1000):
    """Firing-rate ramping score: where the best-ramping BCI-channel unit (highest
    mean within-block rank across blocks) falls, as a percentile, among the best units
    of same-sized, channel-neighbouring groups drawn from the rest of the population.
    """
    def _block_ranges(df, th_times, bin_size, min_block_min=2.0):
        """Map each concatenated-rate bin to a fixed-threshold block and return the
        (start, end) bin ranges of blocks lasting at least ``min_block_min`` minutes.
        """
        ref = next(c for c in df.columns if c.endswith('_rates'))
        abs_bins = np.concatenate([
            row['idx_trial_start'] + np.arange(row[ref].shape[0])
            for _, row in df.iterrows()
        ])
        bin_times = abs_bins * bin_size
        block_id = np.searchsorted(np.sort(th_times), bin_times, side='right')
        min_bins = int(min_block_min * 60 / bin_size)
        ranges = []
        for bid in np.unique(block_id):
            idx = np.flatnonzero(block_id == bid)  # contiguous: bin_times is monotonic
            if idx.size >= min_bins:
                ranges.append((idx[0], idx[-1] + 1))
        return ranges

    def _column_slopes(y):
        """OLS slope (per column) of ``y`` (n_bins, n_units) vs bin index.
        Returns slope of y = bx + a:  b = Σ(x - x̄)(y - ȳ) / Σ(x - x̄)²"""
        x = np.arange(y.shape[0])
        xc = x - x.mean()
        yc = y - y.mean(axis=0, keepdims=True)
        return (xc @ yc) / (xc @ xc)

    def _group_score(block_ranks, neuron_idx):
        """Highest mean-across-blocks rank among `neuron_idx` (i.e. the group's
        best-performing unit, judged by its average rank across blocks)."""
        return block_ranks[:, neuron_idx].mean(axis=0).max()

    df = pyalTools.preprocess_general(
        session.pyal,
        remove_mua=True,
        remove_low_firing_neurons=True
    )
    session, df, bci_chs, bci_neurons = get_bci_channels(session, df)

    bin_size = df['bin_size'].iloc[0]
    rates = np.concatenate(df['combined_rates'])  # (n_bins, n_units) -- all units
    n_units = rates.shape[1]

    _, th_times = session.get_log_data('firing_rate_th')
    th_times = np.asarray(th_times, dtype=float)
    ranges = _block_ranges(df, th_times, bin_size)
    if len(ranges) == 0:
        raise ValueError('no fixed-threshold block long enough')

    block_ranks = np.empty((len(ranges), n_units))
    for i, (s, e) in enumerate(ranges):
        sl = _column_slopes(rates[s:e]) / bin_size  # Hz
        sorted_sl = np.sort(sl)
        block_ranks[i] = np.searchsorted(sorted_sl, sl, side='left') / n_units

    bci_score = _group_score(block_ranks, bci_neurons)

    channels = df['combined_unit_guide'][0][:, 0]
    non_bci_neurons = np.setdiff1d(np.arange(n_units), bci_neurons)
    non_bci_by_channel = non_bci_neurons[np.argsort(channels[non_bci_neurons])]
    n_bci = len(bci_neurons)
    max_start = len(non_bci_by_channel) - n_bci
    null_scores = np.array([
        _group_score(block_ranks, non_bci_by_channel[start:start + n_bci])
        for start in defs.rng.integers(0, max_start + 1, size=n_iter)
    ])

    score = np.mean(null_scores < bci_score)

    return score, bci_score, null_scores, bci_neurons

@session_cache
def frbci_manifold_contribution_score(session: dataTools.bci_session, n_iter=1000):
    """
    Session-wide score for how much BCI-channel units contribute to the BCI-area PCA
    manifold, comparable across sessions with different unit counts and different
    numbers of BCI units.
    score is the probability of BCI manifold contribution being more than chance.
    similar to `frbciTools.fr_ramping_score`
    """
    df = pyalTools.preprocess_general(session.pyal, remove_mua=True,
                                      remove_low_firing_neurons=True)
    session, df, bci_chs, _ = get_bci_channels(session, df)

    bci_area = get_bci_area(df, bci_chs)
    rates = np.concatenate(df[bci_area + '_rates'])
    area_chs = df[bci_area + '_unit_guide'][0][:, 0]
    bci_neurons = np.where(np.isin(area_chs, bci_chs))[0]
    n_units = rates.shape[1]

    pca = PCA(n_components=min(defs.n_components, n_units), svd_solver='full').fit(rates)
    rm = latents.unit_pca_contribution(pca, rates)

    sorted_rm = np.sort(rm)
    ranks = np.searchsorted(sorted_rm, rm, side='left') / n_units

    bci_score = ranks[bci_neurons].max()

    non_bci_neurons = np.setdiff1d(np.arange(n_units), bci_neurons)
    non_bci_by_channel = non_bci_neurons[np.argsort(area_chs[non_bci_neurons])]
    n_bci = len(bci_neurons)
    max_start = len(non_bci_by_channel) - n_bci
    null_scores = np.array([
        ranks[non_bci_by_channel[start:start + n_bci]].max()
        for start in defs.rng.integers(0, max_start + 1, size=n_iter)
    ])

    score = np.mean(null_scores < bci_score)

    return score, bci_score, null_scores, bci_neurons, bci_area
