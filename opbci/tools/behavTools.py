"Tools for behavioural analysis"

from pathlib import Path
import datetime
import numpy as np
import pandas as pd
import pyaldata as pyal
from scipy.stats import binomtest
from sklearn.decomposition import PCA
from typing import Callable
from . import logTools, fileTools, pyalTools
from .cacheTools import session_cache
from .. import params


def p_lick_before_cm(df0:pd.DataFrame, min_time = 5, max_time = 0, win= 0.5):
    """df0 is the output of `pyalTools.preprocess_general`
    min_time: is the minimum time before cursor match. 5 means from -5s to cursor match
    max_time: is the maximum time after cursor match. 1 means extending to +1s after cursor match
    win: size of the window to calculate the probability of licking in seconds
    """
    binsize = df0.bin_size.iloc[0]
    min_time = abs(min_time)
    max_time = abs(max_time)
    win = abs(win)
    # Remove trials without idx_cursor_match
    df0 = df0[df0["idx_cursor_match"].map(len).eq(1)]
    # remove trials with shorter than 1s cursor match
    df0 = pyal.select_trials(df0, "idx_cursor_match > (1 / bin_size)")

    # Extract scalar per trial (idx_cursor_match may be stored as a 1-element array)
    idx_cm = np.array([np.atleast_1d(v)[0] for v in df0['idx_cursor_match']])
    trial_lengths = df0['trial_length'].values

    # Pre-compute lick indices (in bins, relative to trial start) — do this ONCE
    lick_indices = []
    for licks in df0['idx_lick']:
        lick_arr = np.atleast_1d(licks).astype(float)
        lick_indices.append(np.sort(lick_arr[~np.isnan(lick_arr)]))

    timepoints = np.arange(-min_time - win, max_time - win + binsize, binsize)
    # Window offsets relative to trial start, per timepoint (same formula as the old
    # per-t scalar loop, just evaluated once for the whole vector).
    rel_start_all = timepoints / binsize
    rel_end_all = (timepoints + win) / binsize

    n_trials = len(lick_indices)
    n_timepoints = len(timepoints)

    # Drop (trial, t) pairs where the window doesn't fit (matches pyal.restrict_to_interval)
    fits_matrix = (
        (idx_cm[:, None] + rel_start_all[None, :] >= 0)
        & (idx_cm[:, None] + rel_end_all[None, :] + 1 <= trial_lengths[:, None])
    )

    # For each trial, find which timepoints have >=1 lick in [win_start, win_end + 1]
    # via searchsorted on the (already sorted) per-trial lick bins — avoids the
    # O(n_timepoints * n_trials) nested Python loop.
    has_lick_matrix = np.zeros((n_trials, n_timepoints), dtype=bool)
    for trial_idx, licks in enumerate(lick_indices):
        if len(licks) == 0:
            continue
        win_start = idx_cm[trial_idx] + rel_start_all
        win_end = idx_cm[trial_idx] + rel_end_all
        idx_left = np.searchsorted(licks, win_start, side='left')
        idx_right = np.searchsorted(licks, win_end + 1, side='right')
        has_lick_matrix[trial_idx] = idx_right > idx_left

    n_lick_per_t = (has_lick_matrix & fits_matrix).sum(axis=0)
    n_trials_per_t = fits_matrix.sum(axis=0)
    p_licks = np.where(n_trials_per_t > 0, n_lick_per_t / n_trials_per_t, np.nan)

    return p_licks, timepoints + win


def p_lick_before_reward(df0:pd.DataFrame, min_time = 5, win= 0.5):
    """df0 is the output of `pyalTools.preprocess_general`
    min_time: is the minimum time before cursor match. 10 means from 10s to 0s
    win: size of the window to calculate the probability of licking in seconds
    """
    binsize = df0.bin_size[0]
    min_time = abs(min_time)
    win = abs(win)
    # Remove trials without idx_cursor_match
    df0 = df0[df0["idx_cursor_match"].map(len).eq(1)]
    # remove trials with shorter than 1s cursor match
    df0 = pyal.select_trials(df0, "idx_cursor_match > (1 / bin_size)")
    df0 = pyal.select_trials(df0, "reward == True")

    # Extract scalar per trial (idx_cursor_match may be stored as a 1-element array)
    idx_cm = np.array([np.atleast_1d(v)[0] for v in df0['idx_cursor_match']])
    trial_lengths = df0['trial_length'].values

    # Pre-compute lick indices (in bins, relative to trial start) — do this ONCE
    lick_indices = []
    for licks in df0['idx_lick']:
        lick_arr = np.atleast_1d(licks).astype(float)
        lick_indices.append(lick_arr[~np.isnan(lick_arr)])

    timepoints = np.arange(-min_time, -win + binsize, binsize)

    p_licks = []
    for t in timepoints:
        # Window in bins relative to trial start
        win_start = idx_cm + t / binsize          # = idx_cm + rel_start
        win_end   = idx_cm + (t + win) / binsize  # = idx_cm + rel_end

        # Drop trials where the window doesn't fit (matches pyal.restrict_to_interval behavior)
        fits = (win_start >= 0) & (win_end + 1 <= trial_lengths)

        n_lick = sum(
            bool(np.any((licks >= ws) & (licks <= we + 1)))
            if len(licks) > 0 else False
            for licks, ws, we, f in zip(lick_indices, win_start, win_end, fits)
            if f
        )
        n_trials = fits.sum()
        p_licks.append(n_lick / n_trials if n_trials > 0 else np.nan)

    return np.array(p_licks), timepoints + win

def led_transition_before_cm(df0:pd.DataFrame, n_led_back = 10) -> tuple[np.ndarray, np.ndarray]:
    """df0 is the output of `pyalTools.preprocess_general`
    n_led_back: is the minimum time before cursor match. 10 means from 10s to 0s
    return a 2d array of previous LED numbers, padded with zeros
    """
    n_led_back = abs(n_led_back)
    binsize = df0.bin_size.iloc[0]
    
    df0["_led_cm"] = df0.apply(lambda row: np.array([led_number
        for led_number, led_idx in zip(row['values_led_number'], row['idx_led_number'])
        if led_idx.size > 0 
        and row['idx_cursor_match'].size > 0 
        and led_idx <= row['idx_cursor_match']])
    , axis=1)

    df0["_led_cm_idx"] = df0.apply(lambda row: np.array([led_idx 
        for led_idx in row['idx_led_number']
        if led_idx.size > 0 
        and row['idx_cursor_match'].size > 0 
        and led_idx <= row['idx_cursor_match']])
    , axis=1)
    df0["_led_cm_idx"] = df0.apply(lambda row: np.array([led_idx - row["_led_cm_idx"].max() for led_idx in row["_led_cm_idx"]]), axis=1)

    t_min = np.min([np.min(t) for t in df0["_led_cm_idx"] if len(t)>1])
    common_time = np.arange(t_min, 1, 1)
    resampled_signals = [np.interp(common_time, t, s, left=0, right=np.nan)
        for t, s in zip(df0["_led_cm_idx"], df0["_led_cm"])
        if len(t)>0
        ]
    X = np.vstack(resampled_signals)[:,-n_led_back:]
    common_time = common_time[-n_led_back:] * binsize

    return X, common_time


def led_before_cm(df, n_led_back=30):
    """Return LED numbers in the n_led_back bins before cursor match.

    Time axis is relative to cursor match (0 = CM, negative = before CM).
    Trials without a cursor match are skipped.
    Trials shorter than n_led_back bins before CM are zero-padded on the left.

    Returns
    -------
    X : (n_trials, n_led_back) array of LED numbers
    common_time : (n_led_back,) array of times in seconds relative to CM
    """
    n_led_back = abs(n_led_back)
    binsize = df["bin_size"].iloc[0]

    df = pyalTools.expand_event_to_timeseries(df, "values_led_number", "led_number")

    rows = []
    for _, row in df.iterrows():
        if row["idx_cursor_match"].size == 0:
            continue
        cm_idx = int(row["idx_cursor_match"].max())
        segment = row["led_number"][max(0, cm_idx - n_led_back):cm_idx]
        if len(segment) < n_led_back:
            segment = np.concatenate([np.zeros(n_led_back - len(segment)), segment])
        rows.append(segment)

    X = np.vstack(rows)
    common_time = np.arange(-n_led_back, 0) * binsize
    return X, common_time


def p_lick_rand_session(df0:pd.DataFrame, win:float = 0.5, n_iter: int = 0, n_repeats: int = 1) -> np.ndarray:
    """df0 is the output of `pyalTools.preprocess_general`
    win: size of the window to calculate the probability of licking in seconds
    n_iter: number of epochs to use for random sampling. If 0, use one window per trial.
    n_repeats: number of times to repeat the entire procedure 
    """
    # Remove trials shorter than 1s, consistent with `p_lick_before_cm`
    # Remove trials without idx_cursor_match
    df0 = df0[df0["idx_cursor_match"].map(len).eq(1)]
    # remove trials with shorter than 1s cursor match
    df0 = pyal.select_trials(df0, "idx_cursor_match > (1 / bin_size)")

    binsize = df0.bin_size[0]
    n_iter = n_iter if n_iter > 0 else df0.shape[0]
    win = abs(win)
    n_sample = int(win / binsize)

    # Pre-extract once — avoids n_iter*n_repeats calls to df.iloc
    trial_lengths = df0['trial_length'].values
    lick_indices = []
    for licks in df0['idx_lick']:
        lick_arr = np.atleast_1d(licks).astype(float)
        lick_indices.append(np.sort(lick_arr[~np.isnan(lick_arr)]))
    n_trials = len(lick_indices)

    total_draws = n_repeats * n_iter
    draws = params.rng.random(2 * total_draws)
    trial_rand = draws[0::2]
    start_rand = draws[1::2]

    trial_ids = (trial_rand * n_trials).astype(int)
    start_inds = (start_rand * (trial_lengths[trial_ids] - n_sample)).astype(int)

    # Group draws by trial so each trial's sorted lick array is searched once
    # (via searchsorted) for all of its draws, instead of once per draw.
    has_lick = np.zeros(total_draws, dtype=bool)
    for trial_id in np.unique(trial_ids):
        licks = lick_indices[trial_id]
        if len(licks) == 0:
            continue
        mask = trial_ids == trial_id
        starts = start_inds[mask]
        idx_left = np.searchsorted(licks, starts, side='left')
        idx_right = np.searchsorted(licks, starts + n_sample, side='left')
        has_lick[mask] = idx_right > idx_left

    return has_lick.reshape(n_repeats, n_iter).sum(axis=1) / n_iter

def filter_led_number_before_cm(df, win=(-30, -1), filt_func=None) -> tuple[np.ndarray, np.ndarray]:
    """Return LED numbers in a time window before cursor match.

    Parameters
    ----------
    win : (int, int)
        (start, end) bin offsets relative to CM (both <= 0).
        E.g. win=(-100, -10) extracts bins 100 to 10 before CM.
        win=(-30, 0) extracts the 30 bins immediately before CM.
    filt_func : callable, optional
        Applied to each extracted segment (1-D array of length win[1]-win[0]).
        Returns True to keep the trial. Defaults to ``lambda s: np.all(s < 50)``.

    Returns
    -------
    X : (n_trials, win_len) array of LED numbers
    common_time : (win_len,) array of times in seconds relative to CM
    trial_indices : list of original DataFrame row indices for kept trials
    """
    def default_filt_func(s):
        return np.all(s < 50)
    if filt_func is None:
        filt_func = default_filt_func

    t_start, t_end = abs(int(win[0])), abs(int(win[1]))
    assert t_start > t_end, "win must satisfy start < end"

    df = pyalTools.expand_event_to_timeseries(df, "values_led_number", "led_number")
    df = pyal.restrict_to_interval(
                df,
                start_point_name="idx_cursor_match",
                rel_start=-t_start,
                rel_end=-t_end,
                ignore_warnings=True
            )
    df = df[df["idx_cursor_match"].apply(lambda x: len(x) != 0)]

    mask = df["led_number"].apply(filt_func)  #type: ignore
    kept = df[mask]

    X = np.vstack(kept["led_number"].values)
    return X, kept["trial_id"].values

@session_cache
def prelick_score(session, win=0.5, band_percentile=90, n_iter=1000, n_repeats=1000):
    """Anticipatory-lick ("prelick") score: excess P(lick) in the 1s before cursor
    match, relative to the session's random-lick chance level.

    Sums `max(0, P(lick) - upper_bound)` over the 1s-before-CM window and normalizes
    by `upper_bound`.
    A session with no anticipatory licking scores ~0; 
    a session where licking rises above chance ahead of CM scores positive, 
    scaling with how far above chance and for how long.
    """
    df0 = pyalTools.preprocess_general(session.pyal)
    p_licks, timepoints = p_lick_before_cm(df0, min_time=1, max_time=0, win=win)
    p_rand = p_lick_rand_session(df0, win=win, n_iter=n_iter, n_repeats=n_repeats)
    upper_bound = np.percentile(p_rand, band_percentile)

    score = np.nansum(np.clip(p_licks - upper_bound, 0, None)) / upper_bound
    return score, p_licks, timepoints, upper_bound, p_rand


def prelick_score_df(df0: pd.DataFrame, win=0.5, band_percentile=90, n_iter=1000, n_repeats=1000):
    """Anticipatory-lick ("prelick") score on an already-preprocessed trial DataFrame.

    Same score as `prelick_score`, but takes a DataFrame (the output of
    `pyalTools.preprocess_general`, or a subset of it such as the trials inside a
    time window of the session) instead of a session, and is not disk-cached.
    """
    p_licks, timepoints = p_lick_before_cm(df0, min_time=1, max_time=0, win=win)
    p_rand = p_lick_rand_session(df0, win=win, n_iter=n_iter, n_repeats=n_repeats)
    upper_bound = np.percentile(p_rand, band_percentile)

    score = np.nansum(np.clip(p_licks - upper_bound, 0, None)) / upper_bound
    return score, p_licks, timepoints, upper_bound, p_rand

@session_cache
def catch_trial_score(session, catch_win_s=5.0, n_iter=10_000, n_grid=101, min_catch=1) -> dict:
    """Catch-trial licking score of one FR-BCI session (disk-cached): how much more (or less)
    likely the animal is to lick during a held catch-reward window and trigger a catch reward
    than during a random working (non-ITI) window of the same length.

    The scalar session score is ``score = p_obs - p_chance``, where:
      - ``p_obs = n_trig / n_catch`` is the fraction of held catch-reward windows
        (``catch == True`` and non-empty ``idx_catch_reward``) in which the animal licked
        within ``catch_win_s`` seconds and triggered a catch reward;
      - ``p_chance`` is the exact fraction of all ``catch_win_s`` windows lying entirely inside
        working (non-ITI) time that contain at least one lick. Working time comprises every
        non-rewarded trial plus the pre-reward portion of normal rewarded and catch-reward
        trials, excluding post-reward ITIs where water consumption inflates lick rate.

    Built on ``pyalTools.convert_pyal_to_trial_df(session.pyal)``, which applies the profile
    ``start_s`` / ``end_s`` trim while retaining short (< 1 s) trials so the bin timeline has
    no gaps. The null draws use ``params.rng``. The whole computation lives in this function so the cache
    (which hashes this function's source) invalidates automatically on any edit.

    Args:
        session (dataTools.bci_session): FR-BCI session.
        catch_win_s (float): catch-reward response window length in seconds (default 5.0).
        n_iter (int): random-window draws for the per-session chance null (default 10_000).
        n_grid (int): number of evenly spaced points in ``[0, catch_win_s]`` for cumulative
            first-lick curves (default 101).
        min_catch (int): minimum number of catch-reward trials required (default 1).

    Raises:
        ValueError: fewer than ``min_catch`` catch-reward trials or no valid non-ITI windows.

    Returns:
        dict: session metadata (``session``, ``animal``, ``bci_area``), counts
        (``n_catch_cm``, ``n_catch``, ``n_trig``), probabilities and scalar score
        (``p_obs``, ``p_chance``, ``p_chance_all``, ``score``), significance
        (``null_counts``, ``p_more``, ``p_less``, ``p_binom``), latencies and cumulative
        curves (``time_grid``, ``cum_obs``, ``cum_chance``, ``latencies``, ``med_lat``),
        and diagnostic lick rates (``rate_noniti``, ``rate_iti``).
    """
    df_trial = pyalTools.convert_pyal_to_trial_df(session.pyal)
    bin_size = float(df_trial['bin_size'].iloc[0])
    win_bins = int(round(catch_win_s / bin_size))

    first_bin = int(df_trial['idx_trial_start'].min())
    last_bin = int(df_trial['idx_trial_end'].max())
    n_bins = last_bin - first_bin + 1

    lick_vec = np.zeros(n_bins, dtype=bool)
    non_iti = np.zeros(n_bins, dtype=bool)
    has_crew = 'idx_catch_reward' in df_trial.columns
    has_rnum = 'idx_reward_number' in df_trial.columns

    n_catch_cm = int(df_trial['catch'].sum())
    n_catch = 0
    n_trig = 0
    latencies = []

    for _, row in df_trial.iterrows():
        start = int(row['idx_trial_start']) - first_bin
        length = int(row['trial_length'])
        end = min(start + length, n_bins)
        licks = np.asarray(row['idx_lick'], dtype=int)
        valid_licks = licks[(licks >= 0) & (start + licks < n_bins)]
        lick_vec[start + valid_licks] = True

        if row['catch'] and has_crew and len(row['idx_catch_reward']) > 0:
            crew = int(row['idx_catch_reward'][0])
            non_iti[start:min(start + crew, n_bins)] = True
            n_catch += 1
            post_licks = licks[(licks >= crew) & (licks < crew + win_bins)] - crew
            triggered = (has_rnum and len(row['idx_reward_number']) > 0) or (len(post_licks) > 0)
            if triggered:
                n_trig += 1
                latencies.append(float(post_licks[0] * bin_size) if len(post_licks) > 0 else np.nan)
            else:
                latencies.append(np.nan)
        elif (not row['catch']) and len(row['idx_reward']) > 0:
            rew = int(row['idx_reward'][0])
            non_iti[start:min(start + rew, n_bins)] = True
        else:
            non_iti[start:end] = True

    if n_catch < min_catch:
        raise ValueError(f'only {n_catch} catch_reward trials (min_catch={min_catch})')

    cs_lick = np.concatenate([[0], np.cumsum(lick_vec, dtype=int)])
    cs_noniti = np.concatenate([[0], np.cumsum(non_iti, dtype=int)])
    valid_starts = np.flatnonzero((cs_noniti[win_bins:] - cs_noniti[:-win_bins]) == win_bins)
    if valid_starts.size == 0:
        raise ValueError('no valid non-ITI windows of length catch_win_s')

    has_lick_win = (cs_lick[valid_starts + win_bins] - cs_lick[valid_starts]) > 0
    p_chance = float(has_lick_win.mean())
    has_lick_all = (cs_lick[win_bins:] - cs_lick[:-win_bins]) > 0
    p_chance_all = float(has_lick_all.mean()) if has_lick_all.size > 0 else np.nan

    time_grid = np.linspace(0.0, catch_win_s, n_grid)
    lick_pos = np.flatnonzero(lick_vec)
    next_idx = np.searchsorted(lick_pos, valid_starts, side='left')
    has_next = next_idx < len(lick_pos)
    next_bins = np.full(len(valid_starts), win_bins + 1, dtype=int)
    next_bins[has_next] = lick_pos[next_idx[has_next]] - valid_starts[has_next]
    valid_first_s = np.where(next_bins < win_bins, next_bins * bin_size, np.inf)
    cum_chance = np.array([np.mean(valid_first_s <= time_pt) for time_pt in time_grid])

    lat_arr = np.asarray(latencies, dtype=float)
    p_obs = n_trig / n_catch
    score = p_obs - p_chance
    cum_obs = np.array([np.mean(np.isfinite(lat_arr) & (lat_arr <= time_pt)) for time_pt in time_grid])

    draw_idx = params.rng.integers(0, len(valid_starts), size=(n_iter, n_catch))
    null_counts = has_lick_win[draw_idx].sum(axis=1).astype(int)
    null_probs = null_counts / n_catch
    p_more = float((1 + np.sum(null_probs >= p_obs)) / (1 + n_iter))
    p_less = float((1 + np.sum(null_probs <= p_obs)) / (1 + n_iter))
    p_binom = float(binomtest(n_trig, n_catch, p_chance).pvalue)

    iti_mask = ~non_iti
    rate_noniti = float(lick_vec[non_iti].sum() / (non_iti.sum() * bin_size)) if non_iti.any() else np.nan
    rate_iti = float(lick_vec[iti_mask].sum() / (iti_mask.sum() * bin_size)) if iti_mask.any() else np.nan

    return dict(
        session=session.session,
        animal=session.animal,
        bci_area=session.bci_area,
        n_catch_cm=n_catch_cm,
        n_catch=n_catch,
        n_trig=n_trig,
        p_obs=p_obs,
        p_chance=p_chance,
        p_chance_all=p_chance_all,
        score=score,
        null_counts=null_counts,
        p_more=p_more,
        p_less=p_less,
        p_binom=p_binom,
        time_grid=time_grid,
        cum_obs=cum_obs,
        cum_chance=cum_chance,
        latencies=lat_arr[np.isfinite(lat_arr)],
        med_lat=float(np.nanmedian(lat_arr)) if np.any(np.isfinite(lat_arr)) else np.nan,
        rate_noniti=rate_noniti,
        rate_iti=rate_iti,
    )


def rand_precm_prelick_score(
    session,
    n_draws=100,
    guard_s=1.0,
    win=0.5,
    band_percentile=90,
    min_time=1.0,
    max_time=0.0,
) -> dict:
    """Random pre-CM timepoint control for anticipatory licking (`prelick_score`).

    For each eligible trial (single cursor match with `idx_cursor_match > (min_time + guard_s) / bin_size`),
    draws a random bin uniformly from `(min_time / bin_size, idx_cursor_match - guard_s / bin_size)`
    using `params.rng`, and evaluates `P(lick)` and `prelick_score` around those random pre-CM
    points using the exact same windowing and `fits_matrix` rules as `p_lick_before_cm` and the
    session's own `upper_bound` from `prelick_score(session)`.

    Repeats `n_draws` times to build a within-session null distribution without touching disk caches.
    """
    df_trial = pyalTools.convert_pyal_to_trial_df(session.pyal)
    bin_size = float(df_trial['bin_size'].iloc[0])
    min_time = abs(min_time)
    max_time = abs(max_time)
    win = abs(win)
    guard_s = abs(guard_s)

    actual_score, actual_plick, _, upper_bound, p_rand = prelick_score(
        session, win=win, band_percentile=band_percentile
    )
    actual_score = float(actual_score)
    upper_bound = float(upper_bound)

    sub_df = df_trial[df_trial['idx_cursor_match'].map(len).eq(1)]
    if sub_df.empty:
        raise ValueError('no trials with a single cursor match')

    idx_cm = np.array([int(np.atleast_1d(val)[0]) for val in sub_df['idx_cursor_match']])
    min_bins = int(round(min_time / bin_size))
    guard_bins = int(round(guard_s / bin_size))
    lo_bin = min_bins + 1
    hi_bin = idx_cm - guard_bins
    keep = hi_bin > lo_bin
    if not np.any(keep):
        raise ValueError(
            f'no trials with idx_cursor_match > {min_time + guard_s:.2f} s'
        )

    sub_df = sub_df[keep]
    hi_bin = hi_bin[keep]
    trial_lengths = sub_df['trial_length'].to_numpy(dtype=int)

    lick_indices = []
    for licks in sub_df['idx_lick']:
        lick_arr = np.atleast_1d(licks).astype(float)
        lick_indices.append(np.sort(lick_arr[~np.isnan(lick_arr)]))

    timepoints = np.arange(-min_time - win, max_time - win + bin_size, bin_size)
    rel_start = timepoints / bin_size
    rel_end = (timepoints + win) / bin_size
    n_trials = len(lick_indices)
    n_times = len(timepoints)
    n_draws = int(n_draws)

    sim_scores = np.full(n_draws, np.nan)
    sim_plicks = np.full((n_draws, n_times), np.nan)

    for draw_idx in range(n_draws):
        rand_cm = params.rng.integers(lo_bin, hi_bin)
        fits_mat = (
            (rand_cm[:, None] + rel_start[None, :] >= 0)
            & (rand_cm[:, None] + rel_end[None, :] + 1 <= trial_lengths[:, None])
        )
        has_lick = np.zeros((n_trials, n_times), dtype=bool)
        for trial_idx, licks in enumerate(lick_indices):
            if len(licks) == 0:
                continue
            win_start = rand_cm[trial_idx] + rel_start
            win_end = rand_cm[trial_idx] + rel_end
            idx_left = np.searchsorted(licks, win_start, side='left')
            idx_right = np.searchsorted(licks, win_end + 1, side='right')
            has_lick[trial_idx] = idx_right > idx_left

        n_per_t = fits_mat.sum(axis=0)
        p_licks = np.where(n_per_t > 0, (has_lick & fits_mat).sum(axis=0) / n_per_t, np.nan)
        sim_plicks[draw_idx] = p_licks
        if upper_bound > 0:
            sim_scores[draw_idx] = float(
                np.nansum(np.clip(p_licks - upper_bound, 0, None)) / upper_bound
            )

    finite_scores = sim_scores[np.isfinite(sim_scores)]
    if finite_scores.size > 0:
        sim_median = float(np.median(finite_scores))
        sim_mean = float(np.mean(finite_scores))
        sim_p5 = float(np.percentile(finite_scores, 5))
        sim_p95 = float(np.percentile(finite_scores, 95))
        score_diff = float(actual_score - sim_median)
        pct_rank = float(np.mean(finite_scores < actual_score))
        p_emp = float((1 + np.sum(finite_scores >= actual_score)) / (1 + finite_scores.size))
    else:
        sim_median = sim_mean = sim_p5 = sim_p95 = score_diff = pct_rank = p_emp = np.nan

    return dict(
        session=session.session,
        animal=session.animal,
        bci_area=session.bci_area,
        n_trials=n_trials,
        n_draws=n_draws,
        guard_s=guard_s,
        actual_score=actual_score,
        actual_plick=actual_plick,
        timepoints=timepoints + win,
        upper_bound=upper_bound,
        p_rand=p_rand,
        sim_scores=sim_scores,
        sim_plicks=sim_plicks,
        sim_median=sim_median,
        sim_mean=sim_mean,
        sim_p5=sim_p5,
        sim_p95=sim_p95,
        score_diff=score_diff,
        pct_rank=pct_rank,
        p_emp=p_emp,
    )
