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
        df_ = pyal.restrict_to_interval(df0, start_point_name='idx_cursor_match', rel_start=(i/binsize), rel_end=(i+win)/binsize)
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
        df_ = pyal.restrict_to_interval(df0, start_point_name='idx_cursor_match', rel_start=(i/binsize), rel_end=(i+win)/binsize)
        cleaned = df_['idx_lick'].apply(
            lambda x: 1 if len([v for v in x if pd.notna(v)])>0 else 0
            )
        t_start.append(i+win)
        p_licks.append(cleaned.sum() / len(cleaned))

    t_start = np.array(t_start)
    p_licks = np.array(p_licks)
    
    return p_licks, t_start
