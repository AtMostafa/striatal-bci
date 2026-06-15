"Tools for behavioural analysis"

from pathlib import Path
import datetime
import numpy as np
import pandas as pd
import pyaldata as pyal
from sklearn.decomposition import PCA
from typing import Callable
from . import logTools, fileTools, pyalTools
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
        lick_indices.append(lick_arr[~np.isnan(lick_arr)])

    timepoints = np.arange(-min_time - win, max_time - win + binsize, binsize)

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
        lick_indices.append(lick_arr[~np.isnan(lick_arr)])
    n_trials = len(lick_indices)

    out = np.zeros(n_repeats)
    for rep in range(n_repeats):
        n_licks = 0
        for _ in range(n_iter):
            trial_id = int(params.rng.random() * n_trials)
            start_ind = int(params.rng.random() * (trial_lengths[trial_id] - n_sample))
            licks = lick_indices[trial_id]
            n_licks += bool(len(licks) > 0 and np.any((licks >= start_ind) & (licks < start_ind + n_sample)))
        out[rep] = n_licks

    return out / n_iter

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
