"Tools for motion analysis"

from pathlib import Path
import datetime
import numpy as np
import pandas as pd
import pyaldata as pyal
from sklearn.decomposition import PCA
from . import logTools, fileTools, read_npx
from .. import params

def add_sensor_motion_amp(
    df: pd.DataFrame,
    out_field_name:str = "values_motion_amp",
    bin_size: float = 0,
    smooth_std: float = 0.05
) -> pd.DataFrame:
    "add a field that contains motion amplitude calculated from motion sensors"
    if bin_size==0:
        bin_size = df['bin_size'][0]

    # compute amplitude from X and Y sensor components (use X and Y, not Y twice)
    df['values_motion_amp'] = (df['values_MotSen1_X'] ** 2) + (df['values_MotSen1_Y'] ** 2)
    df['values_motion_amp'] = df['values_motion_amp'].apply(lambda a: np.sqrt(a))
    # Series.apply does not accept axis; remove axis argument so the callable returning ndarray is allowed
    df[out_field_name] = df.apply(lambda a: pyal.smooth_data(a['values_motion_amp'], bin_size, smooth_std), axis=1)

    return df

def smooth_motion_sensor(
    df: pd.DataFrame,
    bin_size: float = 0,
    smooth_std: float = 0.05
) -> pd.DataFrame:
    "smooth motion sensor data in the dataframe"
    if bin_size==0:
        bin_size = df['bin_size'][0]
    
    if 'values_MotSen1_X' not in df.columns or 'values_MotSen1_Y' not in df.columns:
        raise ValueError("DataFrame must contain 'values_MotSen1_X' and 'values_MotSen1_Y' columns to smooth motion sensor data.")
    
    df['values_MotSen1_X'] = df.apply(lambda a: pyal.smooth_data(a['values_MotSen1_X'], bin_size, smooth_std), axis=1)
    df['values_MotSen1_Y'] = df.apply(lambda a: pyal.smooth_data(a['values_MotSen1_Y'], bin_size, smooth_std), axis=1)
    
    return df