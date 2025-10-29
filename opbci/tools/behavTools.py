"Tools for behavioural analysis"

from pathlib import Path
import datetime
import numpy as np
import pandas as pd
import pyaldata as pyal
from sklearn.decomposition import PCA
from typing import Callable
from . import logTools, fileTools, read_npx
from .. import params


def p_lick_before_cm(df0:pd.DataFrame, min_time = 5, win= 0.5):
    """df0 is the output of `pyalTools.preprocess_general`
    min_time: is the minimum time before cursor match. 10 means from 10s to 0s
    win: size of the window to calculate the probability of licking in seconds
    """
    binsize = df0.bin_size[0]
    min_time = abs(min_time)
    win = abs(win)
    # Remove trials shorter than 1s
    df0 = pyal.select_trials(df0, "idx_cursor_match > (1 / bin_size)")
    t_start, p_licks = [], []
    for i in np.arange(-min_time,-win+binsize,binsize):
        df_ = pyal.restrict_to_interval(df0, start_point_name='idx_cursor_match', rel_start=(i/binsize), rel_end=(i+win)/binsize, ignore_warnings=True)
        cleaned = df_['idx_lick'].apply(
            lambda x: 1 if len([v for v in x if pd.notna(v)])>0 else 0
            )
        t_start.append(i+win)
        p_licks.append(cleaned.sum() / len(cleaned))

    t_start = np.array(t_start)
    p_licks = np.array(p_licks)
    
    return p_licks, t_start

def p_lick_before_reward(df0:pd.DataFrame, min_time = 5, win= 0.5):
    """df0 is the output of `pyalTools.preprocess_general`
    min_time: is the minimum time before cursor match. 10 means from 10s to 0s
    win: size of the window to calculate the probability of licking in seconds
    """
    binsize = df0.bin_size[0]
    min_time = abs(min_time)
    win = abs(win)
    # Remove trials shorter than 1s
    df0 = pyal.select_trials(df0, "idx_cursor_match > (1 / bin_size)")
    df0 = pyal.select_trials(df0, "reward == True")
    t_start, p_licks = [], []
    for i in np.arange(-min_time,-win+binsize,binsize):
        df_ = pyal.restrict_to_interval(df0, start_point_name='idx_cursor_match', rel_start=(i/binsize), rel_end=(i+win)/binsize, ignore_warnings=True)
        cleaned = df_['idx_lick'].apply(
            lambda x: 1 if len([v for v in x if pd.notna(v)])>0 else 0
            )
        t_start.append(i+win)
        p_licks.append(cleaned.sum() / len(cleaned))

    t_start = np.array(t_start)
    p_licks = np.array(p_licks)
    
    return p_licks, t_start

def led_transition_before_cm(df0:pd.DataFrame, n_led_back = 10) -> tuple[np.ndarray, np.ndarray]:
    """df0 is the output of `pyalTools.preprocess_general`
    n_led_back: is the minimum time before cursor match. 10 means from 10s to 0s
    return a 2d array of previous LED numbers, padded with zeros
    """
    n_led_back = abs(n_led_back)
    binsize = df0.bin_size[0]
    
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

def p_lick_rand_session(df0:pd.DataFrame, win:float = 0.5, n_iter: int = 0, n_repeats: int = 1) -> np.ndarray:
    """df0 is the output of `pyalTools.preprocess_general`
    win: size of the window to calculate the probability of licking in seconds
    n_iter: number of epochs to use for random sampling. If 0, use one window per trial.
    n_repeats: number of times to repeat the entire procedure 
    """
    # Remove trials shorter than 1s, consistent with `p_lick_before_cm`
    df0 = pyal.select_trials(df0, "idx_cursor_match > (1 / bin_size)")

    binsize = df0.bin_size[0]
    n_iter = n_iter if n_iter > 0 else df0.shape[0]
    win = abs(win)
    n_sample = int(win / binsize)

    out = np.zeros(n_repeats)
    for rep in range(n_repeats):
        n_licks = 0
        for _ in range(n_iter):
            trial_id = int(params.rng.random() * df0.shape[0])
            trial = df0.iloc[trial_id]
            start_ind = int(params.rng.random() * (trial['trial_length'] - n_sample))
            good_idx = np.arange(start_ind, start_ind + n_sample)
            n_licks = n_licks + (1 if np.isin(trial['idx_lick'], good_idx).any() else 0)
        out[rep] = n_licks

    return out / n_iter
