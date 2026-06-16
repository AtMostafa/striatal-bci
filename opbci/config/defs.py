import numpy as np
import pyaldata as pyal

from .. import params

# Canonical seeded RNG (seed 12345) for reproducible subsampling/shuffling,
# distinct from params.rng (seed 54321). Shared module-level instance.
rng = np.random.default_rng(np.random.SeedSequence(12345))

_example = (
    "js2p0_tbytSpkHandJsTrj10msBin_WR38_052219_ss.p",
    "js2p0_tbytSpkHandJsTrj10msBin_WR40_081919_ss.p",
)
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

def cm_timeseries(trial) -> np.ndarray:
    """Return a boolean time-series marking the cursor-match hold period within a trial.
    Returns
    is_cm : np.ndarray, shape (trial_length,), dtype bool
        ``True`` only for bins in ``[idx_cursor_match[0], idx_reward[0])``.
        All False when either event is absent.
    """
    n_t = trial["trial_length"]
    is_cm = np.zeros(n_t, dtype=bool)
    if len(trial["idx_cursor_match"]) == 0 or len(trial["idx_reward"]) == 0:
        return is_cm
    start = int(trial["idx_cursor_match"][0])
    end = int(trial["idx_reward"][0])
    is_cm[start:end] = True
    return is_cm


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
exec_epoch = pyal.generate_epoch_fun(
    start_point_name="idx_movement_on",
    rel_start=int(WINDOW_exec[0] / BIN_SIZE),
    rel_end=int(WINDOW_exec[1] / BIN_SIZE),
)
fixation_epoch = pyal.generate_epoch_fun(
    start_point_name="idx_movement_on",
    rel_start=int(WINDOW_ctrl[0] / BIN_SIZE),
    rel_end=int(WINDOW_ctrl[1] / BIN_SIZE),
)
exec_epoch_decode = pyal.generate_epoch_fun(
    start_point_name="idx_movement_on",
    rel_start=int(WINDOW_exec[0] / BIN_SIZE) - MAX_HISTORY,
    rel_end=int(WINDOW_exec[1] / BIN_SIZE),
)

# Windows for analyses aligned on the Pull phase
WINDOW_exec_pull = (-0.05, 0.3)  # sec
exec_epoch_pull = pyal.generate_epoch_fun(
    start_point_name="idx_pull_on",
    rel_start=int(WINDOW_exec_pull[0] / BIN_SIZE),
    rel_end=int(WINDOW_exec_pull[1] / BIN_SIZE),
)
