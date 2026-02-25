import numpy as np
import pyaldata as pyal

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

def trial_epoch(trial):
    " epoch function to return everything in a trial until cursor match"
    if trial["catch"] is True:
        good_slice = slice(0, trial['idx_catch_cursor_match'][0])
    elif len(trial['idx_cursor_match']) > 0:
        good_slice = slice(0, trial['idx_cursor_match'][0])
    else:
        good_slice = slice(0, 0)

    return good_slice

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
