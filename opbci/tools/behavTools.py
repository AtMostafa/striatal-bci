"Tools for behavioural analysis"

from pathlib import Path
import datetime
import numpy as np
import pandas as pd
import pyaldata as pyal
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
