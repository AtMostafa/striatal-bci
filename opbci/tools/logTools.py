"Functions to load and parse bci log files"

from . import fileTools

import ast
from pathlib import Path

import pandas as pd
import numpy as np


def load_bci_log(log_path):
    log_path = Path(log_path)
    with open(log_path, "r") as file:
        lines = file.readlines()

    if not lines:
        return pd.DataFrame(columns=["timestamp", "loglevel", "message", "file"])

    # Get the prefix from the first line by splitting based on ":"
    prefix = lines[0].split(":")[0] + ":"

    # Parse the content into a DataFrame
    data = []
    combined_line = "" # This will be used if the data spans several lines
    for line in lines:
        if line.startswith(prefix): # New data entry
            if combined_line:
                # Process the previously combined line
                try:
                    # Extract timestamp: text between the first ":" and "-"
                    timestamp = combined_line.split()[1].strip()
                    timestamp = timestamp.rsplit("_", 1)[-1]
                    
                    # Extract log level: text after the first "-" and before the next ":"
                    log_level = combined_line.split()[3].strip()[:-1]
                    
                    # Extract message: text after the second ":"
                    message = combined_line.split(' ',4)[4].strip()
                    
                    # Append parsed data
                    data.append([timestamp, log_level, message, log_path.name])
                except (IndexError, ValueError) as e:
                    print(f"Skipping line due to error: {e}")
                    print(f"Line: {combined_line}")
                combined_line = ""
            combined_line = line.strip()
        else:
            combined_line += " " + line.strip()

    # Process the last combined line if any
    if combined_line:
        try:
            # Extract timestamp: text between the first ":" and "-"
            timestamp = combined_line.split()[1].strip()
            timestamp = timestamp.rsplit("_", 1)[-1]
            
            # Extract log level: text after the first "-" and before the next ":"
            log_level = combined_line.split()[3].strip()[:-1]
            
            # Extract message: text after the second ":"
            message = combined_line.split(' ',4)[4].strip()
            
            # Append parsed data
            data.append([timestamp, log_level, message, log_path.name])
        except (IndexError, ValueError) as e:
            print(f"Skipping line due to error: {e}")
            print(f"Line: {combined_line}")

    # Create the DataFrame
    df = pd.DataFrame(data, columns=["timestamp", "loglevel", "message", "file"])
    
    # Convert the timestamp column to numeric
    df['timestamp'] = pd.to_numeric(df['timestamp'], errors='coerce')
    
    return df    


def get_bci_logs(data_path, combine=True):
    log_files = fileTools.find_file(data_path, "log")
    log_data = {}
    for log_file in log_files:
        log_data[log_file.stem] = load_bci_log(log_file)
    if combine:
        log_data = pd.concat(log_data.values(), ignore_index=True)
        log_data = set_time_zero(log_data)
        log_data = log_data.sort_values(by='timestamp').reset_index(drop=True)
    return log_data


def set_time_zero(log_data):
    "function to find the line contianing 'start fetch cycle' and set that timestamp as 0"

    # Find the line containing "start fetch cycle"
    time_zero_line = log_data[log_data['message'].str.contains("start fetch cycle", case=False)]
    if time_zero_line.empty:
        print("No line containing 'start fetch cycle' found")
        return log_data
    time_zero = time_zero_line['timestamp'].values[0]
    log_data['timestamp'] = log_data['timestamp'] - time_zero
    return log_data


def load_2d_array_from_log_df(df: pd.DataFrame, var: str = 'data_buffer') -> tuple[list[np.ndarray], list[float]]:
    """
    Returns the 2D array from the DataFrame of the log files
    This DataFrame is the output of `get_bci_logs` function.
    The 2D array is stored in the `message` column of the DataFrame

    Args:
        df (pd.DataFrame): output of `get_bci_logs`
        var (str): the name of the variable to be loaded, 
        stored in the og files as 'var=[[...] \n [...] \n ...]'

    Returns:
        list: list of 2D arrays
        list: list of corresponding timestamps
    """
    assert 'message' in df.columns and 'timestamp' in df.columns, \
        "DataFrame must have 'message' and 'timestamp' columns"

    df2 = df[df['message'].str.contains(var)].reset_index(drop=True)

    var_series = df2['message'].str.extract(rf'{var}=(\[\[.*?\]\])')[0]
    var_data = [np.array(ast.literal_eval(row)) for row in var_series]
    var_timestamp = df2['timestamp'].values.astype(float).tolist()
    
    return var_data, var_timestamp

def load_1d_array_from_log_df(df: pd.DataFrame, var: str = 'spike_count') -> tuple[list[np.ndarray], list[float]]:
    """
    Returns the 1D array from the DataFrame of the log files
    This DataFrame is the output of `get_bci_logs` function.
    The 2D array is stored in the `message` column of the DataFrame

    Args:
        df (pd.DataFrame): output of `get_bci_logs`
        var (str): the name of the variable to be loaded, 
        stored in the log files as 'var=[...]'

    Returns:
        list: list of 1D arrays
        list: list of corresponding timestamps
    """
    assert 'message' in df.columns and 'timestamp' in df.columns, \
        "DataFrame must have 'message' and 'timestamp' columns"

    df2 = df[df['message'].str.contains(f'{var}=')].reset_index(drop=True)

    var_series = df2['message'].str.extract(rf'{var}=(\[.*?\])')[0]
    var_data = [np.array(ast.literal_eval(row)) for row in var_series]
    var_timestamp = df2['timestamp'].values.astype(float).tolist()
    
    return var_data, var_timestamp

def load_log_data(
    session_name_or_path: Path | str,
    var: str = 'spike_count',
    loading_func: callable = None
):
    """
    This is a wrapper function to load the variable `var` from the log files of a session
    variable must be either saved as a 1D array, a 2D array, or a single value

    Args:
        session_name_or_path (Path or str): 
        the path to the session directory 'C:\data\raw\M000\M000_2025_10_11_12_13',
        or the session name only 'M000_2025_10_11_12_13'
        
        var (str): the name of the variable to be loaded

    Returns:
        all the returned values, depending on the variable type
        consult `logTools.load_1d_array_from_log_df`
    """
    session_name_or_path = Path(session_name_or_path)
    if session_name_or_path.is_absolute() and session_name_or_path.exists():
        session = session_name_or_path
    else:  # session_name_or_path is the session name
        animal = str(session_name_or_path)[:4]
        session = params.root / "raw" / animal / session_name_or_path
    
    log_df = logTools.get_bci_logs(session)
    
    if loading_func:
        return loading_func(log_df, var)
    
    # functions that will try to load the data in order of priority
    worker_functions = (load_1d_array_from_log_df,
                        load_2d_array_from_log_df,
                        load_single_value_from_log_df)
    
    for func in worker_functions:
        try:
            return func(log_df, var)
        except:
            continue
    raise RuntimeError("None of the worker funcitons executed successfully")
