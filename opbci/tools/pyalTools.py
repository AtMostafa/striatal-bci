"# This is a collection of usuful functions to use on pyaldata"

import pandas as pd
import numpy as np
import pyaldata as pyal
from sklearn.decomposition import PCA

from ..config import defs

def preprocess_general(df, remove_first_trial=True, min_len_trial=2, remove_mua=True):
    """
    This function is the general preprocessing
    
    INPUTS
    df(pandas dataframe): pyaldata dataframe
    remove_first_trial (bool): (default = True) Remove the first trial of the session. This will also correct the inices so the trial is completely remove. Useful for the first 5 mins of the BCI not ready yet.
    min_len_trial (int): (default = 2) Remove trials with length < min_len_trial. If you want to discard short trials. Remove len=1 trials is useful becuase the numpy arrays will trigger a lot of errors in the pyaldata funcions
    remove_mua (bool): (default = True) Remove all units labeled as mua from kilosort.
    
    OUTPUTs:    
    df(pandas dataframe): preprocessed pyaldata dataframe
    """
    # Look for the fields ending in _spikes and make sure the area name is lower case
    # Fix needed because some channelmaps were saved with caps and others without
    areas = [col.split("_")[0] for col in df.columns if col.endswith('_spikes')]
    neural_fields = ["_".join(col.split("_")[1:]) for col in df.columns if col.startswith(areas[0])]
    for area in areas:
        for f in neural_fields:
            df.rename(columns={area+"_"+f: area.lower()+"_"+f}, inplace=True)
            
    # Remove first trial because of late bci iniziation    
    if remove_first_trial:
        df = df.drop(0).reset_index(drop=True)
        # Fix idx_trial_start and idx_trial_end after removing the first trial so it starts at 0
        df['idx_trial_end'] = df['idx_trial_end'] - df['idx_trial_start'][0]
        df['idx_trial_start'] = df['idx_trial_start'] - df['idx_trial_start'][0]
        df['trial_id'] = df['trial_id'] - 1
    
    # Remove untis labeled as mua from all the areas    
    if remove_mua:
        areas = [col.split("_")[0] for col in df.columns if col.endswith('_spikes')] 
        for area in areas:
            not_mua = df[area+"_KSLabel"][0] != 'mua'
            df[area+"_spikes"] = df[area+"_spikes"].apply(lambda arr: arr[:, not_mua])
            df[area+"_unit_guide"] = df[area+"_unit_guide"].apply(lambda arr: arr[not_mua,:])
            df[area+"_chan_best"] = df[area+"_chan_best"].apply(lambda arr: arr[not_mua])
            df[area+"_KSLabel"] = df[area+"_KSLabel"].apply(lambda lst: lst[not_mua])

    # Find spikes columns    
    areas = [col.split("_")[0] for col in df.columns if col.endswith('_spikes')]

    # Remove low firing neurons 
    for area in areas:
        df = pyal.remove_low_firing_neurons(df, area + "_spikes",  1)
    
    df = pyal.combine_time_bins(df, int(defs.BIN_SIZE/df.bin_size[0]))
    
    # SQRT transform the spikes 
    for area in areas:
        df = pyal.sqrt_transform_signal(df, area + "_spikes")
            
    # Smooth signals to get the firing rates
    df= pyal.add_firing_rates(df, 'smooth', std=0.05)
    
    # Remove trials with len < min_let_trial
    df = df.drop(df[df['trial_length'] < min_len_trial].index).reset_index(drop=True)  
    
    return df


def preprocess_pyaldata(df, remove_first_trial=True, min_len_trial=2, remove_mua=True):
    """This will preprocess the pyal data for the usual analysis
    
    INPUTS
    df(pandas dataframe): pyaldata dataframe
    remove_first_trial (bool): (default = True) Remove the first trial of the session. This will also correct the inices so the trial is completely remove. Useful for the first 5 mins of the BCI not ready yet.
    min_len_trial (int): (default = 2) Remove trials with length < min_len_trial. If you want to discard short trials. Remove len=1 trials is useful becuase the numpy arrays will trigger a lot of errors in the pyaldata funcions
    remove_mua (bool): (default = True) Remove all units labeled as mua from kilosort.
    
    OUTPUTs:    
    df(pandas dataframe): preprocessed pyaldata dataframe
    """
    
    # Look for the fields ending in _spikes and make sure the area name is lower case
    # Fix needed because some channelmaps were saved with caps and others without
    areas = [col.split("_")[0] for col in df.columns if col.endswith('_spikes')]
    neural_fields = ["_".join(col.split("_")[1:]) for col in df.columns if col.startswith(areas[0])]
    for area in areas:
        for f in neural_fields:
            df.rename(columns={area+"_"+f: area.lower()+"_"+f}, inplace=True)
            
    # Remove first trial because of late bci iniziation    
    if remove_first_trial:
        df = df.drop(0).reset_index(drop=True)
        # Fix idx_trial_start and idx_trial_end after removing the first trial so it starts at 0
        df['idx_trial_end'] = df['idx_trial_end'] - df['idx_trial_start'][0]
        df['idx_trial_start'] = df['idx_trial_start'] - df['idx_trial_start'][0]
    
    # Remove trials with len < min_let_trial
    df = df.drop(df[df['trial_length'] < min_len_trial].index).reset_index(drop=True)  

    # Remove untis labeled as mua from all the areas    
    if remove_mua:
        areas = [col.split("_")[0] for col in df.columns if col.endswith('_spikes')] 
        for area in areas:
            not_mua = df[area+"_KSLabel"][0] != 'mua'
            df[area+"_spikes"] = df[area+"_spikes"].apply(lambda arr: arr[:, not_mua])
            df[area+"_unit_guide"] = df[area+"_unit_guide"].apply(lambda arr: arr[not_mua,:])
            df[area+"_chan_best"] = df[area+"_chan_best"].apply(lambda arr: arr[not_mua])
            df[area+"_KSLabel"] = df[area+"_KSLabel"].apply(lambda lst: lst[not_mua])
    return df


def preprocess_neuraldata(df, low_firing_threshold=1, smooth_std=0.03):
    """
    This function will preprocess the neural data for the usual analysis
    
    INPUTS    
    df(pandas dataframe): pyaldata dataframe
    low_firing_threshold (int): (default = 1) Remove neurons with firing rate < low_firing_threshold (Hz)
    smooth_std (float): (default = 0.03) Standad deviation of the gaussian kernel used to smooth the firing rates (seconds)
    
    OUTPUTS    
    df(pandas dataframe): pyaldata dataframe with cleaned neurons and the new fields "_rates"
    """
    
    # Find spikes columns    
    areas = [col.split("_")[0] for col in df.columns if col.endswith('_spikes')]

    # Remove low firing neurons 
    for area in areas:
        df = pyal.remove_low_firing_neurons(df, area + "_spikes",  low_firing_threshold)
    
    df = pyal.combine_time_bins(df, int(defs.BIN_SIZE/df.bin_size[0]))
    
    # SQRT transform the spikes 
    for area in areas:
        df = pyal.sqrt_transform_signal(df, area + "_spikes")
            
    # Smooth signals to get the firing rates
    df= pyal.add_firing_rates(df, 'smooth', std=0.05)
    
    return df


def do_pca(df, pca_dims = 10):
    """
    This function will perfomed PCA on the firing rates
    
    INPUTS
    df(pandas dataframe): pyaldata dataframe
    pca_dims (int): (default = 10) Number of PCA dimensions to keep
    
    OUTPUT
    df(pandas dataframe): pyaldata dataframe with the new fields "_pca"  
    """

    # Find rates columns    
    areas = [col.split("_")[0] for col in df.columns if col.endswith('_rates')]

    # Do PCA on the firing rates
    for area in areas:
        df = pyal.dim_reduce(df, PCA(pca_dims), area + "_rates", area + "_pca")

    return df

def pyal_info(df):
    """
    This function will print useful information about the pyaldata dataframe
    
    INPUTS
    df(pandas dataframe): pyaldata dataframe
    """
    _= [print('Neurons in',col, ': ', df[col][0].shape[1]) for col in df.columns if col.endswith('spikes')]
    _= [print('Trials of', trial_name, ': ', np.sum(df['trial_name']==trial_name)) for trial_name in set(df['trial_name'])]

