import numpy as np
import pyaldata as pyal

from .. import params

rng = params.rng

MAX_HISTORY = 3  # int: no of bins to be added as history
BIN_SIZE = 0.03  # sec
WINDOW_ctrl = (-0.95, -0.5)
WINDOW_wide = (-2, 2)  # sec
WINDOW_prep = (-0.4, 0.05)  # sec
WINDOW_exec = (-0.05, 0.4)  # sec
n_components = 10  # min between M1 and Str
areas = ("M1", "Str")
n_targets = 2
output_dims = 3
mini_session_min = 15  # min: window length at each end of a session (within-session drift)

FR_TASKS = {"str": "str-fr-bci", "m1": "m1-fr-bci"}
FR_FILTER = dict(has_feedback=True, spikeglx_crashed=False, good_lickometer=True, is_bad=False, is_control=False)


def get_fr_sessions(profile, area=None, **filters) -> tuple[list[str], dict[str, list[str]]]:
    """Standard FR-BCI session list: the one place FR sessions are selected.
    profile : profileTools.profile (passed in, so importing defs never reads the profile)
    area    : 'str' -> str-fr-bci, 'm1' -> m1-fr-bci, None -> both
    filters : added to / override FR_FILTER; a value of None drops that filter
    Returns (session_list, data_dict) like `profile.get_session_list`, data_dict: animal -> sessions

    Examples
    --------
    >>> session_list, data_dict = defs.get_fr_sessions(profile)
    >>> str_list, _ = defs.get_fr_sessions(profile, 'str', has_prelick=True)
    """
    tasks = set(FR_TASKS.values()) if area is None else {FR_TASKS[area]}
    filters = {key: val for key, val in (FR_FILTER | filters).items() if val is not None}
    data_dict = {}
    for animal in profile.get_animals():
        sessions = [s for s in profile.get_filt_sessions(animal=animal, **filters)
                    if profile.get_session(s).get("task") in tasks]
        if sessions:
            data_dict[animal] = sessions
    return [s for sl in data_dict.values() for s in sl], data_dict


def cm_timeseries(trial) -> np.ndarray:
    """Return a boolean time-series marking the cursor-match hold period within a trial.
    Returns
    is_cm : np.ndarray, shape (trial_length,), dtype bool
        ``True`` for bins in ``[idx_cursor_match[0], idx_reward[0])`` on rewarded trials, or
        ``[idx_cursor_match[0], trial_length)`` when the hold was too short to earn a reward
    """
    n_t = trial["trial_length"]
    is_cm = np.zeros(n_t, dtype=bool)
    if len(trial["idx_cursor_match"]) == 0:
        return is_cm
    start = int(trial["idx_cursor_match"][0])
    end = int(trial["idx_reward"][0]) if len(trial["idx_reward"]) > 0 else n_t
    is_cm[start:end] = True
    return is_cm


def reward_timeseries(trial) -> np.ndarray:
    """Return a boolean time-series marking the reward-delivery bin(s) within a trial.
    Returns
    is_reward : np.ndarray, shape (trial_length,), dtype bool
        ``True`` at the bin(s) in ``idx_reward`` (point event); all-``False`` if the trial
        was not rewarded.
    """
    n_t = trial["trial_length"]
    is_reward = np.zeros(n_t, dtype=bool)
    if len(trial["idx_reward"]) == 0:
        return is_reward
    is_reward[trial["idx_reward"]] = True
    return is_reward


def trial_epoch(trial):
    " epoch function to return everything in a trial until cursor match"
    if trial["catch"] is True:
        good_slice = slice(0, trial['idx_catch_cursor_match'][0])
    elif len(trial['idx_cursor_match']) > 0:
        good_slice = slice(0, trial['idx_cursor_match'][0])
    else:
        good_slice = slice(0, 0)

    return good_slice

def clean_trial_epoch(trial):
    """Epoch function returning a slice from trial start up to **1 s** before cursor match.
    Returns an empty slice when cursor-match is absent or occurs within the first
    second of the trial.
    """
    offset = int(1.0 / trial['bin_size']) 
    if trial["catch"] is True:
        end = trial['idx_catch_cursor_match'][0] - offset if len(trial['idx_catch_cursor_match']) > 0 else 0
    elif len(trial['idx_cursor_match']) > 0:
        end = trial['idx_cursor_match'][0] - offset
    else:
        end = 0
    return slice(0, max(0, end))


def random_epoch(win_len: int):
    """Return an epoch function that selects a random window of fixed length within a trial.
    win_len : int Window length in time bins.
    Examples
    --------
    >>> df_trial = pyal.restrict_to_interval(df_trial, epoch_fun=epoch_fun, ignore_warnings=True)
    """
    def epoch_fun(trial):
        """Return an epoch function that selects a random window of fixed length within a trial.
        win_len : int Window length in time bins.
        """
        max_start = trial["trial_length"] - win_len
        start = params.rng.integers(0, max_start + 1)
        return slice(start, start + win_len)

    return epoch_fun

wide_cursor_match_win = pyal.generate_epoch_fun(
    start_point_name="idx_cursor_match",
    rel_start=int(WINDOW_wide[0] / BIN_SIZE),
    rel_end=int(WINDOW_wide[1] / BIN_SIZE),
)
