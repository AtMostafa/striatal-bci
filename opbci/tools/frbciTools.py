"Tools to analyze firing rate BCI"
import warnings
import numpy as np
import pyaldata as pyal
import matplotlib.pyplot as plt
import pandas as pd
import scipy.signal
from sklearn.decomposition import PCA, FactorAnalysis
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


def reward_cm_rates(df) -> dict:
    """Reward and cursor-match counts and per-minute rates of a preprocessed FR session.

    Args:
        df: DataFrame from `frbci_preprocess` (rewards / cursor matches counted on its trials).

    Returns:
        dict with `n_rewards`, `n_cursor_matches`, `session_min`, `reward_rate`, `cm_rate`.
        `session_min` is the realised (post-trim) span, first trial start to last trial end.
    """
    n_rewards = int(df['reward'].sum())
    n_cursor_matches = int(df['idx_cursor_match'].map(len).gt(0).sum())
    session_min = float((df['idx_trial_end'].max() - df['idx_trial_start'].min() + 1)
                        * df['bin_size'].iloc[0] / 60)
    return dict(n_rewards=n_rewards, n_cursor_matches=n_cursor_matches,
                session_min=session_min, reward_rate=n_rewards / session_min,
                cm_rate=n_cursor_matches / session_min)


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


def fr_ramping_score_df(df, bci_neurons, th_times, n_iter=1000, rng=None):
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
        rng: random generator for the null draws; the shared `defs.rng` by default. Pass a
            per-session generator when calling from parallel workers, whose `defs.rng`
            state depends on which sessions each worker happened to run before.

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

    rng = defs.rng if rng is None else rng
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
        for start in rng.integers(0, max_start + 1, size=n_iter)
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


def manifold_score_df(df, bci_chs, unit_metric, n_iter=1000, rng=None):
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
        rng: random generator for the null draws; the shared `defs.rng` by default (see
            `fr_ramping_score_df`).

    Returns:
        tuple: (score, bci_score, null_scores, bci_neurons, bci_area).
    """
    rng = defs.rng if rng is None else rng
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
        for start in rng.integers(0, max_start + 1, size=n_iter)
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


def column_scores(y_true, y_pred, scoring='pearson') -> np.ndarray:
    """Score every column of `y_pred` against the same column of `y_true`, both `(n, k)`:
    'pearson' (Pearson r) or 'r2' (coefficient of determination).

    Returns:
        np.ndarray: `(k,)` scores.
    """
    true_dev = y_true - y_true.mean(axis=0)
    if scoring == 'pearson':
        pred_dev = y_pred - y_pred.mean(axis=0)
        return np.sum(true_dev * pred_dev, axis=0) / np.sqrt(
            np.sum(true_dev ** 2, axis=0) * np.sum(pred_dev ** 2, axis=0))
    if scoring == 'r2':
        return 1 - np.sum((y_true - y_pred) ** 2, axis=0) / np.sum(true_dev ** 2, axis=0)
    raise ValueError(f"scoring must be 'pearson' or 'r2', not {scoring!r}")


def unit_decoding_scores(unit_trials, target_trials, model='linear', n_hist=10, n_splits=10, n_null=100,
                         shuffle_groups=None, min_shift=1000, seg_len=300, scoring='pearson', rng=None,
                         **lstm_kwargs) -> tuple[np.ndarray, np.ndarray]:
    """Decode a 1-D target from every unit **on its own**, with a local circular-shift null.

    Each unit gets its own decoder, cross-validated over contiguous folds of trials (unshuffled
    `KFold`, as in `decode_bci_rate_score`). Trials may differ in length (e.g. trial start to cursor
    match). For the null, the trials sharing a `shuffle_groups` label (e.g. the same 5-min stretch of
    the session) are concatenated and their target is circularly shifted by a random offset of at
    least `min_shift` bins (`n_null` shifts, shared by all units). The null keeps the slow drift that a
    unit and the target share within a group, and breaks their moment-to-moment covariation. A group
    shorter than `2 * min_shift` bins keeps its own target in the null, which is conservative.

    Args:
        unit_trials (list[np.ndarray]): `(T_i, n_units)` rates, one per trial, in time order.
        target_trials (list[np.ndarray]): `(T_i,)` target, one per trial.
        model (str): 'linear' — OLS on the unit's rate with `n_hist` bins of history
            (`dataTools.add_history`; rates are centred first, so the history of a trial's first
            bins is padded with the unit's mean rate), solved exactly from per-fold sufficient
            statistics, so every target column is scored without building predictions; 'lstm' — a small LSTM per unit
            (`lstm.GroupedLSTM`) fed the raw rate, on trials cut into `seg_len`-bin segments.
            `lstm_kwargs` go to `GroupedLSTM`.
        n_splits (int): contiguous CV folds over trials.
        n_null (int): number of circular shifts.
        shuffle_groups (np.ndarray | None): `(n_trials,)` labels; `None` shifts across the whole session.
        min_shift (int): smallest shift, in bins.
        scoring (str): 'pearson' or 'r2' (see `column_scores`), averaged over folds.
        rng: random generator for the shifts; `params.rng` by default.

    Returns:
        np.ndarray: `(n_units,)` observed CV scores.
        np.ndarray: `(n_units, n_null)` CV scores against the shifted targets.
    """
    from .. import params
    rng = params.rng if rng is None else rng
    n_trials, n_units = len(target_trials), unit_trials[0].shape[1]
    lengths = np.array([len(target) for target in target_trials])
    bounds = np.concatenate([[0], np.cumsum(lengths)])
    target = np.concatenate(target_trials).astype(float)

    # column 0: observed target, then one locally shifted copy per null
    targets = np.repeat(target[:, None], 1 + n_null, axis=1)
    shuffle_groups = np.zeros(n_trials) if shuffle_groups is None else np.asarray(shuffle_groups)
    for label in np.unique(shuffle_groups):
        group_bins = np.concatenate([np.arange(bounds[trial], bounds[trial + 1])
                                     for trial in np.flatnonzero(shuffle_groups == label)])
        if len(group_bins) < 2 * min_shift:
            continue
        for col in range(1, 1 + n_null):
            targets[group_bins, col] = np.roll(target[group_bins], rng.integers(min_shift, len(group_bins) - min_shift + 1))

    trial_folds = [test for _, test in KFold(n_splits=n_splits).split(np.arange(n_trials))]
    # a unit silent in a test fold gives a constant prediction (Pearson r undefined): it scores 0
    scores = np.zeros((n_units, 1 + n_null))
    if model == 'linear':
        targets -= targets.mean(axis=0)  # centring leaves OLS with an intercept, and both scores, unchanged
        bin_folds = [slice(bounds[test[0]], bounds[test[-1] + 1]) for test in trial_folds]
        fold_n = np.array([fold.stop - fold.start for fold in bin_folds])
        fold_sum = np.stack([targets[fold].sum(axis=0) for fold in bin_folds])          # fold x target
        fold_sq = np.stack([(targets[fold] ** 2).sum(axis=0) for fold in bin_folds])
        rates = np.concatenate(unit_trials).astype(float)
        rates -= rates.mean(axis=0)
        for unit in range(n_units):
            features = np.concatenate([dataTools.add_history(rates[start:stop, unit:unit + 1], n_hist)
                                       for start, stop in zip(bounds[:-1], bounds[1:])])
            features = np.hstack([features, np.ones((len(features), 1))])
            gram = np.stack([features[fold].T @ features[fold] for fold in bin_folds])   # fold x f x f
            cross = np.stack([features[fold].T @ targets[fold] for fold in bin_folds])   # fold x f x target
            ridge = 1e-8 * np.trace(gram.sum(axis=0)) * np.eye(gram.shape[1])
            for fold in range(n_splits):
                beta = np.linalg.solve(gram.sum(axis=0) - gram[fold] + ridge, cross.sum(axis=0) - cross[fold])
                pred_sum = gram[fold][-1] @ beta                                         # Σ ŷ (last column is ones)
                pred_sq = np.sum(beta * (gram[fold] @ beta), axis=0)                     # Σ ŷ²
                pred_true = np.sum(beta * cross[fold], axis=0)                           # Σ ŷ y
                var_true = fold_sq[fold] - fold_sum[fold] ** 2 / fold_n[fold]
                if scoring == 'pearson':
                    var_pred = pred_sq - pred_sum ** 2 / fold_n[fold]
                    cov = pred_true - pred_sum * fold_sum[fold] / fold_n[fold]
                    with np.errstate(divide='ignore', invalid='ignore'):
                        fold_score = cov / np.sqrt(var_true * var_pred)
                    fold_score[var_pred <= 1e-12 * var_true] = np.nan
                elif scoring == 'r2':
                    fold_score = 1 - (fold_sq[fold] - 2 * pred_true + pred_sq) / var_true
                else:
                    raise ValueError(f"scoring must be 'pearson' or 'r2', not {scoring!r}")
                scores[unit] += np.nan_to_num(fold_score)
    elif model == 'lstm':
        from .lstm import GroupedLSTM
        # cut every trial into seg_len-bin segments; the last one is padded (zero rate, NaN target)
        seg_rates, seg_targets, seg_trial = [], [], []
        for trial, (start, stop) in enumerate(zip(bounds[:-1], bounds[1:])):
            for seg_start in range(start, stop, seg_len):
                n_valid = min(seg_len, stop - seg_start)
                rate_seg = np.zeros((seg_len, n_units))
                target_seg = np.full((seg_len, 1 + n_null), np.nan)
                rate_seg[:n_valid] = unit_trials[trial][seg_start - start:seg_start - start + n_valid]
                target_seg[:n_valid] = targets[seg_start:seg_start + n_valid]
                seg_rates.append(rate_seg)
                seg_targets.append(target_seg)
                seg_trial.append(trial)
        unit_input = np.stack(seg_rates).transpose(2, 0, 1).astype(np.float32)        # unit x segment x time
        target_input = np.stack(seg_targets).transpose(2, 0, 1).astype(np.float32)    # target x segment x time
        seg_trial = np.array(seg_trial)
        for test_trials in trial_folds:
            test = np.isin(seg_trial, test_trials)
            decoder = GroupedLSTM(**lstm_kwargs).fit(unit_input[:, ~test], target_input[:, ~test])
            pred = decoder.predict(unit_input[:, test])                                # unit x target x segment x time
            valid = ~np.isnan(target_input[0, test])
            true_flat = target_input[:, test][:, valid].T                              # bin x target
            for unit in range(n_units):
                scores[unit] += np.nan_to_num(column_scores(true_flat, pred[unit][:, valid].T, scoring))
    else:
        raise ValueError(f"model must be 'linear' or 'lstm', not {model!r}")

    scores /= n_splits
    return scores[:, 0], scores[:, 1:]


def good_predictors(obs, null, alpha=0.001) -> tuple[np.ndarray, np.ndarray, float]:
    """Units whose decoding score beats their own trial-shuffle null (`unit_decoding_scores`).

    Units differ in their null level (a unit locked to the shared time course scores well even
    on shuffled targets), so each score is first z-scored against that unit's own null. Each null
    sample is z-scored the same way, leaving itself out of the mean and SD. The null z's of all
    units are then pooled, and a unit is a good predictor when its z exceeds the `1 - alpha`
    quantile of that pool. Use tens of shuffles per unit: with ~10 the leave-one-out z's have
    heavy tails and the threshold inflates (≈ 6.8 with 10 shuffles vs ≈ 4.4 with 50 on one session).

    Args:
        obs (np.ndarray): `(n_units,)` observed scores.
        null (np.ndarray): `(n_units, n_null)` null scores, `n_null >= 3`.
        alpha (float): false-positive rate per unit.

    Returns:
        np.ndarray: `(n_units,)` boolean mask of good predictors.
        np.ndarray: `(n_units,)` z-scored observed scores.
        float: z threshold.
    """
    n_null = null.shape[1]
    z_obs = (obs - null.mean(axis=1)) / (null.std(axis=1, ddof=1) + 1e-12)
    # leave-one-out mean and SD of the other n_null - 1 null samples
    loo_mean = (null.sum(axis=1, keepdims=True) - null) / (n_null - 1)
    loo_sq = ((null ** 2).sum(axis=1, keepdims=True) - null ** 2) / (n_null - 1)
    loo_std = np.sqrt(np.clip(loo_sq - loo_mean ** 2, 0, None) * (n_null - 1) / (n_null - 2))
    z_null = (null - loo_mean) / (loo_std + 1e-12)
    threshold = float(np.quantile(z_null, 1 - alpha))
    return z_obs > threshold, z_obs, threshold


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


def pre_cm_stereotypy(df, field='notbci_pca', n_trials=10, n_repeats=100, win_s=1.0,
                      rng=None) -> tuple[float, int]:
    """Stereotypy of the pre-cursor-match trajectories of `field`, over whatever trials `df`
    holds (a whole session, or a time window of one), as in `mo-bcifr-stereotypy.ipynb`.

    Each non-catch trial whose first cursor match comes at least `win_s` into the trial
    contributes its last `win_s` before CM, flattened to a (time x features) vector.
    Stereotypy is the mean pairwise Pearson r among `n_trials` such vectors, averaged over
    `n_repeats` random subsets drawn without replacement (a matched trial count keeps
    sessions / windows with different CM counts comparable).

    Args:
        df: `frbci_preprocess` DataFrame (needs `catch`, `idx_cursor_match` and `field`).
        field (str): time-varying field to take the trajectories from.
        n_trials (int): trials per subset.
        n_repeats (int): number of random subsets.
        win_s (float): pre-CM window length, in seconds.
        rng: random generator for the subsets; the shared `defs.rng` by default.

    Returns:
        tuple: (stereotypy, n_pre_cm). `stereotypy` is NaN when fewer than `n_trials`
        pre-CM trials are available.
    """
    rng = defs.rng if rng is None else rng
    win = int(win_s / df['bin_size'].iloc[0])
    noncatch = df[~df['catch']]
    trajectories = [trial[cm[0] - win:cm[0]].reshape(-1)
                    for trial, cm in zip(noncatch[field], noncatch['idx_cursor_match'])
                    if len(cm) > 0 and cm[0] >= win]
    n_pre_cm = len(trajectories)
    if n_pre_cm < n_trials:
        return np.nan, n_pre_cm

    trajectories = np.stack(trajectories)
    upper = np.triu_indices(n_trials, k=1)
    stereotypy = float(np.mean([
        np.corrcoef(trajectories[rng.choice(n_pre_cm, n_trials, replace=False)])[upper].mean()
        for _ in range(n_repeats)
    ]))
    return stereotypy, n_pre_cm


def early_window_cm_features(session: dataTools.bci_session, window_min=10, n_pca=10,
                             n_factors=10, n_trials=10, n_repeats=100, seed=0) -> dict:
    """Per-session predictors of cursor-match (CM) rate, computed ONLY from the first
    ``window_min`` minutes of an FR-BCI session, plus the whole-session CM-rate target.

    The window is cut on absolute time: trials ending within ``window_min`` minutes of the
    first trial start. ``notbci_pca`` is refit on the window alone, so no feature sees data
    from after the window (the PCA stored by `frbci_preprocess` spans the whole session).

    Features (all from the window):
      - ``intrinsic_corr``: mean |pairwise r| among BCI-channel units (`bci_intrinsic_corr`,
        as in `mo-fr_inc.ipynb`).
      - ``stereotypy``: mean pairwise correlation of the 1 s pre-CM ``notbci_pca``
        trajectories of non-catch trials, averaged over ``n_repeats`` random subsets of
        ``n_trials`` trials (as in `mo-bcifr-stereotypy.ipynb`). NaN when fewer than
        ``n_trials`` pre-CM trials are available.
      - ``decode_r``: whole-trial ``notbci_pca -> bci_rate`` decoding, Pearson r
        (`decode_bci_rate_score`, Section C of `mo-bcifr-decoding.ipynb`).
      - ``pr_dim``: participation ratio of a PCA on ``notbci_rates``.
      - ``shared_frac``: factor analysis (``n_factors``) fit on ``notbci_rates``; mean
        per-unit shared / (shared + private) sum of squares over the window bins.
      - ``bci_fr``: mean firing rate (Hz) of the BCI-channel units.
      - ``prelick``: `behavTools.prelick_score_df` on the window trials (NaN if not finite).
      - ``early_lick_rate``: licks per minute.
      - ``early_cm_rate``: CMs per minute. The target also covers the window, so this is
        a reference baseline, not an independent predictor.

    Target: ``cm_rate`` over the whole (trimmed) session, from `reward_cm_rates`.

    Raises ValueError if the session is shorter than the window or has too few trials.
    """
    df = frbci_preprocess(session)
    bci_chs = session.chmap['BCI']
    bci_area = get_bci_area(df, bci_chs)
    bin_size = df['bin_size'].iloc[0]
    target = reward_cm_rates(df)
    if target['session_min'] < window_min:
        raise ValueError(f"session shorter than {window_min} min ({target['session_min']:.1f} min)")

    window_end = df['idx_trial_start'].min() + window_min * 60 / bin_size
    early_df = df[(df['idx_trial_end'] <= window_end).to_numpy()].reset_index(drop=True)
    if len(early_df) < 5:
        raise ValueError(f'only {len(early_df)} trials in the first {window_min} min')
    early_min = float((early_df['idx_trial_end'].max() - early_df['idx_trial_start'].min() + 1)
                      * bin_size / 60)
    early_df = pyal.dim_reduce(early_df, PCA(n_pca, svd_solver='full'), 'notbci_rates', 'notbci_pca')

    # --- stereotypy of the 1 s pre-CM notbci_pca trajectories (non-catch trials) ---
    stereotypy, n_pre_cm = pre_cm_stereotypy(early_df, n_trials=n_trials, n_repeats=n_repeats,
                                             rng=np.random.default_rng(seed))

    # --- dimensionality of the non-BCI population: PR and FA % shared ---
    notbci = np.concatenate(early_df['notbci_rates'].to_numpy())
    notbci = notbci[:, notbci.var(0) > 1e-8]
    if notbci.shape[1] <= n_factors:
        raise ValueError(f'only {notbci.shape[1]} active non-BCI units')
    eigenvalues = PCA(svd_solver='full').fit(notbci).explained_variance_
    pr_dim = float(eigenvalues.sum() ** 2 / (eigenvalues ** 2).sum())
    fa = FactorAnalysis(n_components=n_factors, random_state=0).fit(notbci)
    shared = fa.transform(notbci) @ fa.components_
    private = notbci - fa.mean_ - shared
    shared_power, private_power = (shared ** 2).sum(0), (private ** 2).sum(0)
    shared_frac = float(np.mean(shared_power / (shared_power + private_power)))

    # --- BCI units: firing rate (spikes are sqrt-transformed counts) ---
    is_bci = np.isin(early_df[bci_area + '_unit_guide'].iloc[0][:, 0], bci_chs)
    bci_counts = np.concatenate(early_df[bci_area + '_spikes'].to_numpy())[:, is_bci] ** 2
    bci_fr = float(bci_counts.mean() / bin_size)

    prelick = float(behavTools.prelick_score_df(early_df)[0])

    return dict(
        session_name=session.session,
        animal=session.session.split('_')[0],
        bci_area=bci_area,
        n_cursor_matches=target['n_cursor_matches'],
        session_min=target['session_min'],
        cm_rate=target['cm_rate'],
        early_min=early_min,
        n_early_trials=int(len(early_df)),
        n_pre_cm=n_pre_cm,
        n_bci_units=int(is_bci.sum()),
        n_notbci_units=int(notbci.shape[1]),
        intrinsic_corr=bci_intrinsic_corr(early_df, bci_chs),
        stereotypy=stereotypy,
        decode_r=decode_bci_rate_score(early_df, scoring='pearson'),
        pr_dim=pr_dim,
        shared_frac=shared_frac,
        bci_fr=bci_fr,
        prelick=prelick if np.isfinite(prelick) else np.nan,
        early_lick_rate=float(early_df['idx_lick'].map(len).sum() / early_min),
        early_cm_rate=float(early_df['idx_cursor_match'].map(len).gt(0).sum() / early_min),
    )
