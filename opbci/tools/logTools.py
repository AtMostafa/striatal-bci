"Functions to load and parse bci log files"

from tools import fileTools
import pandas as pd
from pathlib import Path

# LOOK FOR THIS FOR TIME 0
#MainProcess: 2025_02_22_12_14_49_231863.812970 - DEBUG: start fetch cycle: [53061648]

def load_bci_log(log_path):
    file_path = Path(file_path)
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
    log_files = fileTools.find_files(data_path, "log")
    log_data = {}
    for log_file in log_files:
        log_data[log_file.stem] = load_bci_log(log_file)
    if combine:
        log_data = pd.concat(log_data.values(), ignore_index=True)
        log_data.sort_values(by='timestamp').reset_index(drop=True)
    return log_data

# To do
# - fix timestmap
# - extract actual values from message