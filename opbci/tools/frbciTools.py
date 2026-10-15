"Tools to analyze firing rate BCI"
import warnings
import numpy as np
import pyaldata as pyal
import matplotlib.pyplot as plt
import pandas as pd
import scipy.signal
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.metrics import get_scorer, make_scorer
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from . import pyalTools, dataTools, logTools, latents, behavTools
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


def online_bci_fr(session) -> tuple[np.ndarray, np.ndarray]:
    """Real-time firing rate the FR-BCI decoder computed at each update, rebuilt from the
    logged `spike_count`: the Gaussian(std=1.5)-weighted average, across the BCI channels,
    of the raw threshold-crossing counts of one BCI bin (`session.bin_size`). Same as
    `Nodes.NODE2_cursor_calculation` in real-time-neuropixels (branch `str-fr-bci`), whose
    cursor is `clip(round(fr / fr_th * 100), 1, 100)`.

    Call `correct_changing_bci_channels(session, df)` first, so that `session.chmap['BCI']`
    holds the channels of the analysed window.

    Returns:
        np.ndarray: online firing rate, one value per BCI update.
        np.ndarray: log time (s) of each update, on the neural t=0 (first sync rising edge).
    """
    spike_count, times = session.get_log_data('spike_count')
    bci_chs = session.chmap['BCI']
    weights = scipy.signal.windows.gaussian(len(bci_chs), std=1.5)
    online_fr = np.average(np.asarray(spike_count, dtype=float)[:, bci_chs], weights=weights, axis=1)
    return online_fr, np.asarray(times, dtype=float)


def rates_at_log_times(df, field, log_times, window_s, lag_s=0.) -> tuple[np.ndarray, np.ndarray]:
    """Average of `field` per unit over `[t - lag_s - window_s, t - lag_s)` for each log time
    `t`, on the absolute bin grid of `df` (`idx_trial_start` + bin, `df['bin_size'][0]`).
    Windows touching a bin that `df` does not hold (trimmed or dropped trials) are dropped.

    Args:
        df: pyaldata DataFrame holding `field`, e.g. `cp_rates`.
        field (str): time-varying field, `(T, n_units)` per trial.
        log_times (np.ndarray): log times (s), on the neural t=0.
        window_s (float): window length (s), e.g. `session.bin_size` for the online BCI bin.
        lag_s (float): shift of the window back from `t` (s); may be negative.

    Returns:
        np.ndarray: averaged `field`, `(n_kept, n_units)`.
        np.ndarray: boolean mask over `log_times` of the kept windows.
    """
    bin_size = df['bin_size'].iloc[0]
    abs_bins = np.concatenate([start + np.arange(arr.shape[0])
                               for start, arr in zip(df['idx_trial_start'], df[field])])
    signal = np.concatenate(df[field].values).astype(float)

    first_bin = abs_bins.min()
    n_grid = abs_bins.max() - first_bin + 1
    dense = np.zeros((n_grid, signal.shape[1]))
    covered = np.zeros(n_grid)
    dense[abs_bins - first_bin] = signal
    covered[abs_bins - first_bin] = 1
    cum_signal = np.vstack([np.zeros((1, signal.shape[1])), np.cumsum(dense, axis=0)])
    cum_covered = np.concatenate([[0], np.cumsum(covered)])

    n_win = int(round(window_s / bin_size))
    ends = np.floor((np.asarray(log_times) - lag_s) / bin_size).astype(int) - first_bin
    starts = ends - n_win
    keep = (starts >= 0) & (ends <= n_grid)
    keep[keep] = (cum_covered[ends[keep]] - cum_covered[starts[keep]]) == n_win

    window_rates = (cum_signal[ends[keep]] - cum_signal[starts[keep]]) / n_win
    return window_rates, keep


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


def fr_ramping_score_df(df, bci_neurons, th_times, n_iter=1000):
    """Firing-rate ramping score of whatever trials `df` holds (a whole session, or a
    time window of one): where the best-ramping BCI-channel unit (highest mean
    within-block rank across blocks) falls, as a percentile, among the best units of
    same-sized, channel-neighbouring groups drawn from the rest of the population.

    Args:
        df: preprocessed pyaldata DataFrame with `combined_rates` / `combined_unit_guide`
            (as returned by `get_bci_channels`).
        bci_neurons (np.ndarray): indices of BCI units in `combined_rates`.
        th_times (np.ndarray): session times (s) of the adaptive threshold updates.
        n_iter (int): number of null draws.

    Returns:
        tuple: (score, bci_score, null_scores, bci_neurons).

    Raises:
        ValueError: if no fixed-threshold block of >= 2 min falls within `df`.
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

    bin_size = df['bin_size'].iloc[0]
    rates = np.concatenate(df['combined_rates'])  # (n_bins, n_units) -- all units
    n_units = rates.shape[1]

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
def fr_ramping_score(session, n_iter=1000):
    """Whole-session `fr_ramping_score_df`.
    The cache hashes only this wrapper's source: after editing `fr_ramping_score_df`, rerun
    with `force_recompute=True`.
    """
    df = pyalTools.preprocess_general(
        session.pyal,
        remove_mua=True,
        remove_low_firing_neurons=True
    )
    session, df, _, bci_neurons = get_bci_channels(session, df)
    _, th_times = session.get_log_data('firing_rate_th')

    return fr_ramping_score_df(df, bci_neurons, th_times, n_iter)


def manifold_score_df(df, bci_chs, unit_metric, n_iter=1000):
    """
    Score for how much BCI-channel units contribute to the BCI-area PCA manifold, over
    whatever trials `df` holds (a whole session, or a time window of one). Comparable
    across sessions with different unit counts and different numbers of BCI units.
    score is the probability of the BCI units' `unit_metric` being more than chance.
    similar to `frbciTools.fr_ramping_score_df`

    Args:
        df: preprocessed pyaldata DataFrame (`preprocess_general`).
        bci_chs (np.ndarray): BCI channels (from `get_bci_channels`).
        unit_metric: per-unit metric with signature `(pca, X) -> (n_units,)`, e.g.
            `latents.unit_pca_contribution` or `latents.unit_pca_r2`.
        n_iter (int): number of null draws.

    Returns:
        tuple: (score, bci_score, null_scores, bci_neurons, bci_area).
    """
    bci_area = get_bci_area(df, bci_chs)
    rates = np.concatenate(df[bci_area + '_rates'])
    area_chs = df[bci_area + '_unit_guide'][0][:, 0]
    bci_neurons = np.where(np.isin(area_chs, bci_chs))[0]
    n_units = rates.shape[1]

    pca = PCA(n_components=min(defs.n_components, n_units), svd_solver='full').fit(rates)
    unit_scores = unit_metric(pca, rates)

    sorted_scores = np.sort(unit_scores)
    ranks = np.searchsorted(sorted_scores, unit_scores, side='left') / n_units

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


def _session_manifold_score(session, unit_metric, n_iter):
    """Preprocess the whole session and run `manifold_score_df` on it."""
    df = pyalTools.preprocess_general(session.pyal, remove_mua=True,
                                      remove_low_firing_neurons=True)
    session, df, bci_chs, _ = get_bci_channels(session, df)

    return manifold_score_df(df, bci_chs, unit_metric, n_iter)


@session_cache
def frbci_manifold_contribution_score(session: dataTools.bci_session, n_iter=1000):
    """Whole-session `manifold_score_df` with `latents.unit_pca_contribution`.
    The cache hashes only this wrapper's source: after editing `manifold_score_df`, rerun
    with `force_recompute=True`.
    """
    return _session_manifold_score(session, latents.unit_pca_contribution, n_iter)


def frbci_manifold_r2_score(session: dataTools.bci_session, n_iter=1000):
    """
    Drop-in alternative to `frbci_manifold_contribution_score` (same signature and
    returns): whole-session `manifold_score_df` with `latents.unit_pca_r2`, the R² of
    reconstructing each BCI-area unit from the top-k PCs of the BCI area.
    """
    return _session_manifold_score(session, latents.unit_pca_r2, n_iter)


def bci_intrinsic_corr(df, bci_chs) -> float:
    """Mean absolute pairwise Pearson correlation among the BCI-channel units' firing
    rates, over whatever trials `df` holds. NaN if there are fewer than 2 BCI units.
    """
    bci_area = get_bci_area(df, bci_chs)
    area_chs = df[bci_area + '_unit_guide'][0][:, 0]
    bci_rates = np.concatenate(df[bci_area + '_rates'])[:, np.isin(area_chs, bci_chs)]
    n_bci = bci_rates.shape[1]
    if n_bci < 2:
        return np.nan
    corr = np.corrcoef(bci_rates, rowvar=False)
    return float(np.abs(corr[np.triu_indices(n_bci, k=1)]).mean())


def pearson_r(y_true, y_pred) -> float:
    """Pearson correlation between true and predicted values (both flattened)."""
    return float(np.corrcoef(np.ravel(y_true), np.ravel(y_pred))[0, 1])


def decode_scorer(scoring='r2'):
    """sklearn scorer for decoding: 'pearson' gives the Pearson r between the held-out target
    and its prediction (bounded in [-1, 1], unlike R²); any other value is passed to
    `sklearn.metrics.get_scorer` (e.g. 'r2', 'explained_variance'). The scorer is called as
    `scorer(fitted_model, X, y)` and can be passed as `scoring=` to `cross_val_score`.
    """
    if scoring == 'pearson':
        return make_scorer(pearson_r)
    return get_scorer(scoring)


def decode_bci_rate_score(df, input_field='notbci_pca', target_field='bci_rate',
                          n_hist=10, n_splits=10, scoring='r2') -> float:
    """Whole-trial decoding score of `target_field` from `input_field` (with `n_hist` bins
    of history), as in Section C of `mo-bcifr-decoding.ipynb`: StandardScaler + RidgeCV,
    contiguous (unshuffled) `n_splits`-fold CV over all bins of `df`.

    `scoring` is any value accepted by `decode_scorer` ('r2', 'pearson', ...).

    Returns:
        float: mean cross-validated score.
    """
    features = np.concatenate([dataTools.add_history(arr, n_hist) for arr in df[input_field]])
    target = np.concatenate(df[target_field].values)
    model = make_pipeline(
        StandardScaler(),
        RidgeCV(alphas=np.array((0.01, 0.1, 1, 10), dtype=float))
    )
    scores = cross_val_score(model, features, target, scoring=decode_scorer(scoring),
                             cv=KFold(n_splits=n_splits))
    return float(scores.mean())


def cm_fr_change(df, area, only_rewarded=True, change_type='perc_change') -> np.ndarray:
    """Per-trial, per-unit firing-rate change at cursor match, relative to the session mean.
    Same definition as `cm_change` in `analysis/ce/ce-fr-tuning.ipynb`, for one area:
    the mean rate in [-0.1, 0.1] s around `idx_cursor_match` (smoothed `{area}_spikes`)
    compared with the session mean of `{area}_rates`.

    Args:
        df: preprocessed pyaldata DataFrame with `{area}_spikes` and `{area}_rates`.
        area (str): area prefix, e.g. 'cp' or 'mop'.
        only_rewarded (bool): if True, only use cursor matches of rewarded trials.
        change_type (str): one of {'diff', 'perc_change', 'ratio'}.

    Returns:
        np.ndarray: change values, shape (n_events, n_units).
    """
    cm_rates = pyalTools.restrict_to_interval_inclusive(
        df, event_name='idx_cursor_match', t_before=-0.1, t_after=0.1,
        extract_field=f'{area}_spikes', only_rewarded=only_rewarded
    ).mean(axis=1)
    mean_rates = np.concatenate(df[f'{area}_rates'].values).mean(axis=0)

    if change_type == 'diff':
        return cm_rates - mean_rates
    if change_type == 'perc_change':
        return (cm_rates - mean_rates) / mean_rates
    if change_type == 'ratio':
        return cm_rates / mean_rates
    raise ValueError(f"unknown change_type: {change_type}")


def get_tuned_units(df, area, threshold=4) -> np.ndarray:
    """Boolean mask over `{area}_unit_guide` of units tuned to cursor match: mean
    `cm_fr_change` (perc_change) above `threshold`, as in `analysis/ce/ce-fr-tuning.ipynb`.
    """
    return cm_fr_change(df, area).mean(axis=0) > threshold


def early_window_forecast_features(session: dataTools.bci_session, window_min=15,
                                   n_pca=30, n_iter_early=300) -> dict | tuple:
    """Compact per-session feature set computed ONLY from the first ``window_min``
    minutes of an FR-BCI session, paired with the two whole-session forecast targets:
    reward rate (rewards/min) and prelick score (`behavTools.prelick_score`).

    "First `window_min` minutes" = the first N trials (in chronological order) whose
    cumulative trial duration is <= `window_min` minutes -- trial boundaries are
    respected so behavioural (lick/reward/cursor-match) and neural features come from
    exactly the same early-window trials.

    Features (all from the early window only, or logged at/before session start):
      - BCI-channel temporal dynamics: level, variability, drift (Hz/s).
      - BCI-area manifold contribution: variance-weighted PCA loading and the
        BCI-vs-rest loading ratio, plus manifold dimensionality (participation ratio),
        from a PCA on the BCI area alone (`n_pca` components, default 30).
      - Intrinsic correlation among BCI-channel units: mean absolute pairwise Pearson
        correlation of their early-window firing rates.
      - BCI-channel RMS vs the rest of the BCI area, from the once-per-session
        `rms_thresholds` log (same construction as
        `analysis/ce/session-quality-check.py:plot_rmse`).
      - Firing-rate threshold: the pre-recording-derived initial value (`init_th`) and
        the first 3 adaptive updates within the early window (`th_update_1..3`,
        chronological, NaN-padded if fewer than 3 occurred), plus a `th_early_change`
        summary (last in-window value minus `init_th`) for diagnostics.
      - Non-BCI-area (the other recorded region) firing-rate level and variability, as
        a cross-area engagement proxy.
      - Behavioural/log features: trial count, reward rate, cursor-match rate, lick
        rate, and an early "prelick proxy" (same excess-P(lick)-over-chance construction
        as `behavTools.prelick_score`, but restricted to the early window and with a
        cheaper permutation budget).

    Returns a flat dict, or ``(None, str(e), session.session)`` on failure (session too
    short, too few units, etc.) -- self-contained/loky-safe when called from a joblib
    worker since the whole computation lives inside this cached, importable function.
    """
    try:
        df = pyalTools.preprocess_general(session.pyal, remove_mua=True,
                                          remove_low_firing_neurons=True)
        bin_size = df['bin_size'].iloc[0]

        session_dur_min = float(df['trial_length'].sum() * bin_size / 60)
        if session_dur_min < window_min:
            return (None, f'session shorter than {window_min} min '
                          f'({session_dur_min:.1f} min recorded)', session.session)

        window_bins = window_min * 60 / bin_size
        cumulative_bins = df['trial_length'].cumsum()
        early_df = df[(cumulative_bins <= window_bins).to_numpy()].reset_index(drop=True)
        if len(early_df) < 5:
            return (None, f'too few trials in first {window_min} min '
                          f'({len(early_df)} trials)', session.session)
        early_dur_min = float(early_df['trial_length'].sum() * bin_size / 60)

        session, early_df, bci_chs, _ = get_bci_channels(session, early_df)
        bci_area = get_bci_area(early_df, bci_chs)
        other_area = 'cp' if bci_area == 'mop' else 'mop'

        rates_early = np.concatenate(early_df[bci_area + '_rates'].to_numpy())  # (n_bins, n_units)
        area_chs = early_df[bci_area + '_unit_guide'].iloc[0][:, 0]
        is_bci = np.isin(area_chs, bci_chs)
        if rates_early.shape[1] < 3 or is_bci.sum() == 0 or (~is_bci).sum() == 0:
            return (None, 'too few units / no separable BCI vs non-BCI units', session.session)

        # --- BCI-channel temporal dynamics ---
        bci = rates_early[:, is_bci]
        time_bins = np.arange(bci.shape[0])
        time_bins_centered = time_bins - time_bins.mean()
        slopes = ((time_bins_centered @ (bci - bci.mean(0)))
                  / (time_bins_centered @ time_bins_centered))

        bci_level = float(bci.mean())
        bci_var = float(bci.std(axis=0).mean())
        bci_drift = float((slopes / bin_size).mean())  # Hz/s

        # --- intrinsic correlation among BCI-channel units ---
        n_bci_units = int(bci.shape[1])
        intrinsic_corr = bci_intrinsic_corr(early_df, bci_chs)

        # --- manifold: variance-weighted loading + participation ratio (BCI area alone) ---
        n_pca_used = min(n_pca, rates_early.shape[1])
        pca = PCA(n_components=n_pca_used, svd_solver='full').fit(rates_early)
        explained_variance_ratio = pca.explained_variance_ratio_
        eigenvalues = pca.explained_variance_
        variance_weighted_loadings = (np.sqrt(explained_variance_ratio)[:, None]
                                      * pca.components_)  # (n_components, n_units)
        unit_contribution = np.sqrt((variance_weighted_loadings ** 2).sum(0))

        bci_loading = float(unit_contribution[is_bci].mean())
        loading_ratio = float(unit_contribution[is_bci].mean() / unit_contribution[~is_bci].mean())
        eff_dim = float((eigenvalues.sum() ** 2) / (eigenvalues ** 2).sum())
        n_units_area = int(rates_early.shape[1])

        # --- per-channel RMS: BCI channels vs the rest of the BCI area ---
        # `rms_thresholds` is logged once per session, so this is inherently an
        # "at/before session start" quantity. Same construction as
        # `analysis/ce/session-quality-check.py:plot_rmse`, including the `< 1000`
        # filter for the float16 dead-channel sentinel (-65504). `chmap` values are
        # used here as positional indices into the RMS array, matching that module --
        # a different convention from the channel-*number* matching against
        # `unit_guide[:, 0]` used elsewhere in this file. Taking a ratio of two
        # same-area sets cancels a uniform offset between the two conventions.
        try:
            rms_data, _ = session.get_log_data('rms_thresholds')
            rms_raw = np.abs(np.asarray(rms_data[0]).ravel()) / abs(float(session.config['RmsFactor']))

            area_chs_all = np.asarray(session.chmap[bci_area], dtype=int)
            bci_ch_idx = np.asarray(bci_chs, dtype=int)
            bci_ch_idx = bci_ch_idx[bci_ch_idx < rms_raw.size]
            notbci_ch_idx = np.setdiff1d(area_chs_all, bci_ch_idx)
            notbci_ch_idx = notbci_ch_idx[notbci_ch_idx < rms_raw.size]

            bci_rms_vals = rms_raw[bci_ch_idx]
            bci_rms_vals = bci_rms_vals[bci_rms_vals < 1000]
            notbci_rms_vals = rms_raw[notbci_ch_idx]
            notbci_rms_vals = notbci_rms_vals[notbci_rms_vals < 1000]

            bci_rms = float(bci_rms_vals.mean())
            notbci_rms = float(np.median(notbci_rms_vals))
            bci_rms_ratio = bci_rms / notbci_rms
        except Exception:
            bci_rms = notbci_rms = bci_rms_ratio = np.nan

        # --- firing-rate threshold: pre-rec initial value + early-window adaptation ---
        try:
            th_values, th_times = get_fr_threshold(session)
            window_end_s = float(early_df['idx_trial_end'].iloc[-1] * bin_size)
            has_init = bool(th_times[0] == 0.)
            init_th = float(th_values[0]) if has_init else np.nan

            in_window = th_times <= window_end_s
            th_early_last = float(th_values[in_window][-1]) if in_window.any() else init_th
            th_early_change = th_early_last - init_th
            n_th_updates = int(in_window.sum()) - (1 if has_init else 0)
            durations = np.diff(np.append(th_times[in_window], window_end_s))
            th_early_mean = (float(np.average(th_values[in_window], weights=durations))
                             if in_window.any() else np.nan)

            # first 3 adaptive threshold updates within the early window (excludes the
            # pre-recording `init_th`) -- the individual trajectory, finer-grained than
            # the single `th_early_change` summary
            adaptive_values = th_values[1:] if has_init else th_values
            adaptive_times = th_times[1:] if has_init else th_times
            early_updates = adaptive_values[adaptive_times <= window_end_s][:3].astype(float)
            th_update_1, th_update_2, th_update_3 = (
                list(early_updates) + [np.nan] * (3 - len(early_updates))
            )
        except Exception:
            init_th = th_early_change = th_early_mean = np.nan
            th_update_1 = th_update_2 = th_update_3 = np.nan
            n_th_updates = 0

        # --- cross-area engagement (other recorded region, early window) ---
        other_field = other_area + '_rates'
        if other_field in early_df.columns:
            rates_other = np.concatenate(early_df[other_field].to_numpy())
            other_level = float(rates_other.mean())
            other_var = float(rates_other.std(axis=0).mean())
        else:
            other_level = np.nan
            other_var = np.nan

        # --- behavioural / log features, early window only ---
        n_trials_early = int(len(early_df))
        early_reward_count = int(early_df['reward'].sum())
        early_reward_rate = early_reward_count / early_dur_min
        early_cm_rate = float(early_df['idx_cursor_match'].map(len).gt(0).mean())
        early_lick_rate = float(early_df['idx_lick'].map(len).sum() / early_dur_min)

        try:
            p_licks_early, _ = behavTools.p_lick_before_cm(early_df, min_time=1, max_time=0, win=0.5)
            p_rand_early = behavTools.p_lick_rand_session(early_df, win=0.5, n_iter=n_iter_early,
                                                           n_repeats=1)[0]
            upper_bound_early = np.percentile(p_rand_early, 90)
            early_prelick_proxy = float(
                np.nansum(np.clip(p_licks_early - upper_bound_early, 0, None)) / upper_bound_early
            )
        except Exception:
            early_prelick_proxy = np.nan

        # --- whole-session targets ---
        n_reward_total = int(df['reward'].sum())
        reward_rate = n_reward_total / session_dur_min
        prelick_score = behavTools.prelick_score(session)[0]

        return dict(
            session_name=session.session,
            animal=session.animal,
            bci_area=bci_area,
            window_min=window_min,
            n_reward_total=n_reward_total,
            session_dur_min=session_dur_min,
            reward_rate=reward_rate,
            prelick_score=prelick_score,
            n_trials_early=n_trials_early,
            early_dur_min=early_dur_min,
            bci_level=bci_level,
            bci_var=bci_var,
            bci_drift=bci_drift,
            bci_intrinsic_corr=intrinsic_corr,
            n_bci_units=n_bci_units,
            bci_loading=bci_loading,
            loading_ratio=loading_ratio,
            eff_dim=eff_dim,
            n_pca_used=n_pca_used,
            n_units_area=n_units_area,
            bci_rms=bci_rms,
            notbci_rms=notbci_rms,
            bci_rms_ratio=bci_rms_ratio,
            init_th=init_th,
            th_early_change=th_early_change,
            th_early_mean=th_early_mean,
            n_th_updates=n_th_updates,
            th_update_1=th_update_1,
            th_update_2=th_update_2,
            th_update_3=th_update_3,
            other_level=other_level,
            other_var=other_var,
            early_reward_rate=early_reward_rate,
            early_cm_rate=early_cm_rate,
            early_lick_rate=early_lick_rate,
            early_prelick_proxy=early_prelick_proxy,
        )
    except Exception as e:
        return (None, str(e), session.session)
