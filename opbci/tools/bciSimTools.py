"Tools to simulate bci processes on log data or on spike-sorted pyaldata"

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from scipy.ndimage import gaussian_filter1d
from scipy import signal, stats
from . import dataTools, similarity


def design_bandpass_filter(sample_rate, low_cutoff, high_cutoff, order):
    """
    Butterworth band-pass filter coefficients matching the online BCI's spike-detection
    pre-processing (session.config's FilterLowCutoff / FilterHighCutoff / FilterOrder).

    INPUTS:
    sample_rate(float): raw ephys sampling rate in Hz (meta['imSampRate'])
    low_cutoff(float): low cutoff frequency in Hz
    high_cutoff(float): high cutoff frequency in Hz
    order(int): filter order

    OUTPUT:
    filter_coeffs(tuple of np.array): (numerator, denominator) coefficients for scipy.signal.lfilter
    """
    nyquist = 0.5 * sample_rate
    return signal.butter(order, [low_cutoff / nyquist, high_cutoff / nyquist], btype='band', analog=False)


def car_bandpass_filter(raw_data, filter_coeffs):
    """
    Common-average-reference raw ephys data then band-pass filter it, matching the online
    BCI's pre-processing ahead of threshold-crossing spike detection.

    INPUTS:
    raw_data(np.array): TxN raw voltage traces (T samples, N channels)
    filter_coeffs(tuple of np.array): (numerator, denominator) coefficients from design_bandpass_filter

    OUTPUT:
    filtered_data(np.array): TxN common-average-referenced, band-pass filtered data
    """
    numer_coeffs, denom_coeffs = filter_coeffs
    car_data = raw_data - np.mean(raw_data, axis=1, keepdims=True)
    return np.apply_along_axis(lambda trace: signal.lfilter(numer_coeffs, denom_coeffs, trace), axis=0, arr=car_data)


def spike_count_from_raw(raw_data, bin_edges, rms_thresholds, filter_coeffs, spike_distance):
    """
    Replicate the online BCI's threshold-crossing spike detection on raw ephys data, to
    validate the logged spike counts against the raw recording.

    INPUTS:
    raw_data(np.array): TxN raw voltage traces (T samples, N channels + 1 sync channel,
        the last column is dropped)
    bin_edges(np.array): monotonically increasing sample indices into raw_data delimiting
        each spike-count bin; the returned spike_count has len(bin_edges)-1 rows
    rms_thresholds(np.array): Nx1 RMS threshold per channel (negative-going crossings)
    filter_coeffs(tuple of np.array): (numerator, denominator) coefficients from design_bandpass_filter
    spike_distance(int): refractory period in samples; a crossing closer than this to the
        previous one on the same channel is dropped

    OUTPUT:
    spike_count(np.array): (len(bin_edges)-1) x N spike counts, one row per bin
    """
    n_channels = rms_thresholds.shape[0]
    spike_count = []
    for start_idx, end_idx in zip(bin_edges[:-1], bin_edges[1:]):
        start_idx = max(0, start_idx)
        end_idx = min(raw_data.shape[0], end_idx)
        filtered_data = car_bandpass_filter(raw_data[start_idx:end_idx, :-1], filter_coeffs)

        crossings = np.diff((filtered_data.T < rms_thresholds).astype(int)) > 0
        crossings_flat = crossings.reshape(-1)
        crossing_samples = np.where(crossings_flat)[0]
        too_close = np.where(np.diff(crossing_samples) < spike_distance)[0] + 1
        crossings_flat[crossing_samples[too_close]] = 0
        crossings = crossings_flat.reshape(n_channels, -1)

        spike_count.append(np.sum(crossings, axis=1))

    return np.array(spike_count)


def compute_rms_thresholds(raw_data, sample_rate, bin_size_ms, rms_factor, filter_coeffs, bad_channel_z=2.5):
    """
    Recompute the online BCI's per-channel RMS spike-detection thresholds from the
    pre-recording, matching process_apdata.py exactly: accumulate the sum of squares of the
    CAR'd, band-pass-filtered signal bin by bin (non-overlapping bins of `bin_size_ms`, the
    same fixed window the online detector fits its threshold on) over the whole recording,
    dropping a trailing partial bin, then take the RMS over all accumulated samples at once
    -- not bin-by-bin RMS averaged afterwards.

    A channel whose RMS exceeds `median(rms) + bad_channel_z * std(rms)` is flagged bad
    (`remove_high_rms_channels`) and has its threshold clamped to `np.finfo(np.float16).min`
    -- the sentinel already seen in the logged `rms_thresholds` for channels excluded from
    spike detection, since this same clamped array is what both the online per-session spike
    counter and the pre-recording PCA/RRR calibration read.

    INPUTS:
    raw_data(np.array): TxN raw voltage traces (T samples, N channels + 1 sync channel,
        the last column is dropped), from the pre-recording (session.raw_paths['bin'][0])
    sample_rate(float): raw ephys sampling rate in Hz (meta['imSampRate'])
    bin_size_ms(float): RMS-accumulation bin size in ms (session.config['BinSize'])
    rms_factor(float): signed multiplier converting RMS to a threshold (session.config['RmsFactor'])
    filter_coeffs(tuple of np.array): (numerator, denominator) coefficients from design_bandpass_filter
    bad_channel_z(float): number of standard deviations above the median RMS beyond which a
        channel is flagged bad

    OUTPUT:
    rms(np.array): (N,) per-channel RMS of the CAR'd, filtered pre-recording (bad channels
        included, unclamped)
    rms_thresholds(np.array): (N, 1) per-channel threshold, rms * rms_factor; bad channels are
        `np.finfo(np.float16).min`
    bad_channels(np.array of bool): (N,) True where the channel was flagged bad
    """
    samples_per_bin = int(bin_size_ms * sample_rate / 1000)
    n_bins = raw_data.shape[0] // samples_per_bin
    n_channels = raw_data.shape[1] - 1

    sum_squares = np.zeros(n_channels)
    for bin_idx in range(n_bins):
        start_idx = bin_idx * samples_per_bin
        end_idx = start_idx + samples_per_bin
        filtered_data = car_bandpass_filter(raw_data[start_idx:end_idx, :-1], filter_coeffs)
        sum_squares += np.sum(filtered_data ** 2, axis=0)

    rms = np.sqrt(sum_squares / (n_bins * samples_per_bin))

    bad_channels = rms > (np.median(rms) + bad_channel_z * np.std(rms))
    rms_thresholds = rms * rms_factor
    rms_thresholds[bad_channels] = np.finfo(np.float16).min
    rms_thresholds = rms_thresholds.reshape(-1, 1)

    return rms, rms_thresholds, bad_channels


def filt_spikes(spikes, gaussian_sigma=1.5):
    """
    Filtered spike counts to simulate online processing, i.e., sqrt and gaussian filter
    
    INPUTS:
    spikes(np.array): TxN spike counts from the logs 
    gaussian_sigma(float): sigma value for the scipy function "gaussian_filter1d"
    
    OUTPUT:
    spikes_filt(np.array): TxN array of filtered spike counts
    """
    sqrt_spikes = np.sqrt(spikes)
    spikes_filt = gaussian_filter1d(sqrt_spikes, sigma=gaussian_sigma, axis=0, mode='nearest')
    
    return spikes_filt


def buffered_pca(
    spikes, 
    pca_buffer_win=3000, # in samples, default 5 mins at 0.1s bin size
    pca_dims=10,
    gaussian_sigma=1.5):
    """
    Simulate pca from spike counts as calculated online, i.e., update the weights every 5 mins (or other buffer_win time)
    For the first 5 mins of data, it will use the weights obtained in those same 5 mins. For the next consecutive windows, 
    it will use the weights calculated in the previous window.
    
    INPUTS:
    spikes(np.array): TxN spike counts from the logs 
    pca_buffer_win(int): Buffer time to update the pca weights (in samples)
    pca_dims(int): Number of PCA dimensions to keep
    
    OUTPUT:
    pca_data(np.array): TxPCs PCA dyanmics from the buffered pca applied on spikes for pca_dims dimensions
    """
    spikes_filt = filt_spikes(spikes, gaussian_sigma=gaussian_sigma)
    buffer_wins = dataTools.sliding_window_view(spikes_filt, pca_buffer_win, pca_buffer_win)
    
    # PCA every 5 mins
    # First buffer window PCA
    pca_model = PCA(n_components=pca_dims)
    pca_model.fit(buffer_wins[0,:,:])
    
    pca_data = []
    for buffer_win in buffer_wins:
        
        # Get PCA data
        pca_data.append(buffer_win @ pca_model.components_.T)
        
        # Fit new PCA model
        pca_model = PCA(n_components=pca_dims)
        pca_model.fit(buffer_win)
        
    # Get PCA data of finishing data
    windowed_samples = buffer_wins.shape[0]*buffer_wins.shape[1]
    pca_data.append(spikes_filt[windowed_samples:,:] @ pca_model.components_.T)
    
    # Get PCA data as a single 2D array
    pca_data = np.concatenate(pca_data)
    
    return pca_data


def rolling_rrr_r2(predictor_data, 
                   respose_data, 
                   window_size=15, # samples, default 1.5 seconds at 0.1s bin size
                   rank=2, 
                   win_filt=False, 
                   gaussian_sigma=1.5, 
                   demean=True, 
                   fullReturn=False):
    """
    Simulate rolling rrr as calculated on the online bci, i.e., for every small sliding window, calculate the r2 values
    of an rrr between regions, usually predict STR from M1. This function is very flexible to be able to input spikes,
    filtered spikes, or PCA dynamics
    
    INPUTS:
    predictor_data(np.array): TxN array containing predictors data (e.g. m1 spike counts, m1 latent dynamics)
    respose_data(np.array): TxN array containing response data to be predicted (e.g. str spike counts, str latent dynamics)
    window_size(int): Size of the sliding window in number of samples, step will be 1
    rank(int): Rank for the rrr computation
    win_filt(bool): If True, data from the small sliding window should be filter before rrr, using the function "filt_spikes". 
                    This will depend on the type of input.
    gaussian_sigma(float): If win_filt is True, this is the sigma value for the scipy function "gaussian_filter1d"
    demean(bool): If True, data from the small slifing window should be demean before rrr
    fullReturn(bool): If True, returns the full projection matrices of each rrr computation, otherwise only the R2
    
    OUTPUT:
    r2_values(list): List of R2 values obtained per sliding window as returned from the function similarity.rrr
    w_list, v_list(list): List of projection matrices obtained per sliding window as returned from the function similarity.rrr
    Zx_list, Zy_list(list): List of projected data obtained per sliding window as returned from the function similarity.rrr
    """
    predictor_wins = dataTools.sliding_window_view(predictor_data, window_size, 1)
    response_wins = dataTools.sliding_window_view(respose_data, window_size, 1)

    r2_list = []
    w_list, v_list, Zx_list, Zy_list = [], [], [], []
    for predictor_win, response_win in zip(predictor_wins, response_wins):
        if win_filt:
            predictor_win = filt_spikes(predictor_win, gaussian_sigma)
            response_win = filt_spikes(response_win, gaussian_sigma) 
        if demean:
            predictor_win = predictor_win-np.mean(predictor_win, axis=0)
            response_win = response_win-np.mean(response_win, axis=0)  
        
        try:    
            w, v, r2, Zx, Zy = similarity.rrr(predictor_win, response_win
                                                        , rank, fullReturn=True)
        except:
            w = np.zeros((predictor_win.shape[1], rank))
            v = np.zeros((response_win.shape[1], rank))
            r2 = np.nan
            Zx = np.zeros((predictor_win.shape[0], rank))
            Zy = np.zeros((response_win.shape[0], rank))
            
        w_list.append(w)
        v_list.append(v)
        Zx_list.append(Zx)
        Zy_list.append(Zy)
        r2_list.append(r2)   
    r2_values = np.asarray(r2_list)
    
    if not fullReturn:
        return r2_values
    
    return w_list, v_list, r2_values, Zx_list, Zy_list

def rolling_cca(predictor_data, 
                   respose_data, 
                   window_size=15, # samples, default 1.5 seconds at 0.1s bin size
                   rank=2, 
                   win_filt=False, 
                   gaussian_sigma=1.5, 
                   demean=True, 
                   fullReturn=False):
    """
    Same as rolling_rrr_r2 but using CCA.Simulate rolling rrr as calculated on the online bci, i.e., for every small sliding window, calculate the r2 values
    of an rrr between regions, usually predict STR from M1. This function is very flexible to be able to input spikes,
    filtered spikes, or PCA dynamics
    
    INPUTS:
    predictor_data(np.array): TxN array containing predictors data (e.g. m1 spike counts, m1 latent dynamics)
    respose_data(np.array): TxN array containing response data to be predicted (e.g. str spike counts, str latent dynamics)
    window_size(int): Size of the sliding window in number of samples, step will be 1
    rank(int): Rank for the rrr computation
    win_filt(bool): If True, data from the small sliding window should be filter before rrr, using the function "filt_spikes". 
                    This will depend on the type of input.
    gaussian_sigma(float): If win_filt is True, this is the sigma value for the scipy function "gaussian_filter1d"
    demean(bool): If True, data from the small slifing window should be demean before rrr
    fullReturn(bool): If True, returns the full projection matrices of each rrr computation, otherwise only the R2
    
    OUTPUT:
    r2_values(list): List of R2 values obtained per sliding window as returned from the function similarity.rrr
    w_list, v_list(list): List of projection matrices obtained per sliding window as returned from the function similarity.rrr
    Zx_list, Zy_list(list): List of projected data obtained per sliding window as returned from the function similarity.rrr
    """
    predictor_wins = dataTools.sliding_window_view(predictor_data, window_size, 1)
    response_wins = dataTools.sliding_window_view(respose_data, window_size, 1)

    r_list = []
    w_list, v_list, Zx_list, Zy_list = [], [], [], []
    for predictor_win, response_win in zip(predictor_wins, response_wins):
        if win_filt:
            predictor_win = filt_spikes(predictor_win, gaussian_sigma)
            response_win = filt_spikes(response_win, gaussian_sigma) 
        if demean:
            predictor_win = predictor_win-np.mean(predictor_win, axis=0)
            response_win = response_win-np.mean(response_win, axis=0)  
        
        try:    
            w, v, r, Zx, Zy = similarity.cca(predictor_win, response_win, fullReturn=True)
            r = np.sum(r)
        except:
            w = np.zeros((predictor_win.shape[1], rank))
            v = np.zeros((response_win.shape[1], rank))
            r = np.nan
            Zx = np.zeros((predictor_win.shape[0], rank))
            Zy = np.zeros((response_win.shape[0], rank))
            
        w_list.append(w)
        v_list.append(v)
        Zx_list.append(Zx)
        Zy_list.append(Zy)
        r_list.append(r)   
    r_values = np.asarray(r_list)
    
    if not fullReturn:
        return r_values

    return w_list, v_list, r_values, Zx_list, Zy_list


def continuous_counts(df, field, bin_size=None):
    """
    Stitch a pyaldata field back into the continuous session-long stream the BCI saw.

    INPUTS:
    df(pandas dataframe): pyaldata dataframe, with raw counts if it is fed to the simulation
    field(str): name of the time-varying field, e.g. 'mop_spikes'
    bin_size(float): target bin size in seconds (e.g. `session.bin_size`). None keeps the df's own

    OUTPUT:
    counts(np.array): TxN continuous session stream
    t(np.array): T absolute session time (s) of each bin, i.e. time since the start of the recording
    """
    starts = df['idx_trial_start'].to_numpy()
    ends = df['idx_trial_end'].to_numpy()
    assert np.all(starts[1:] == ends[:-1] + 1), 'trials do not tile the session, cannot stitch a stream'

    counts = np.vstack(df[field].to_numpy())
    src_bin = df['bin_size'].iloc[0]
    t0 = starts[0] * src_bin

    if bin_size is None or np.isclose(bin_size, src_bin):
        return counts, t0 + np.arange(counts.shape[0]) * src_bin

    factor = int(round(bin_size / src_bin))
    assert factor >= 1, f'cannot rebin {src_bin}s bins to {bin_size}s'
    # window == step -> non-overlapping bins, summed
    counts = dataTools.sliding_window_view(counts, factor, factor).sum(axis=1)

    return counts, t0 + np.arange(counts.shape[0]) * (factor * src_bin)


def simulate_online_rrr(predictor_counts,
                        response_counts,
                        window_size=15,
                        n_pc=10,
                        gaussian_sigma=1.5,
                        rank=2,
                        bin_size=None,
                        chunk_win=5000,
                        pca_buffer_win=None):
    """
    Replay the closed-loop RRR read-out bin by bin, as NODE2/NODE3 compute it online: per bin,
    sqrt + smooth the last `window_size` counts, PCA-project each area, demean, read out RRR R2.

    INPUTS: predictor_counts/response_counts(np.array): TxN raw spike counts (X=M1, Y=Str).
    window_size(int)=`NumPastBins`, n_pc(int)=`N_PC`, gaussian_sigma(float)=`SpikeFilterSigma`,
    rank(int), bin_size(float): only used to scale `t`. chunk_win(int): bounds strided-copy size.
    pca_buffer_win(int, optional): if given, refit each area's PCA basis every `pca_buffer_win`
    bins on non-overlapping blocks -- as the rig's `data_buffer.py` does for its live 5-minute
    buffer -- and apply each completed fit to the block that follows it (a window is always
    projected with whichever basis is currently active at the window's *last* bin, matching
    `NODE2_pca_projection` reading a single shared `pca_matrix`). The first block has no prior
    basis (the rig seeds its first fit from a pre-recording that isn't logged offline), so it
    bootstraps by fitting on and projecting itself -- callers should treat that block as warm-up
    and exclude it from downstream analysis. None (default) fits one basis on the whole session,
    as before, and this is exactly the pca_buffer_win=None code path from before this argument
    was added -- unaffected by it.

    OUTPUT: r2(np.array) one per bin from `window_size-1` on, nan where rrr failed.
    t(np.array): time of each window's *last* bin (bins, or seconds if `bin_size` given).
    """
    assert predictor_counts.shape[0] == response_counts.shape[0], "both areas must have the same number of bins"

    n_bins = predictor_counts.shape[0]
    # gaussian_filter1d along axis 0 is linear: filtering a window == G @ window
    G = gaussian_filter1d(np.eye(window_size), gaussian_sigma, axis=0, mode='nearest')
    n_windows = n_bins - window_size + 1
    r2 = np.full(n_windows, np.nan)

    if pca_buffer_win is None:
        # PCA per area, fit once on the whole session (filt_spikes = sqrt + gaussian, as the rig fits)
        Zx_all = np.sqrt(predictor_counts) @ PCA(n_pc).fit(filt_spikes(predictor_counts, gaussian_sigma)).components_.T
        Zy_all = np.sqrt(response_counts) @ PCA(n_pc).fit(filt_spikes(response_counts, gaussian_sigma)).components_.T

        for start in range(0, n_windows, chunk_win):
            stop = min(start + chunk_win, n_windows)
            # windows starting in [start, stop) reach `window_size-1` bins further
            Zx = dataTools.sliding_window_view(Zx_all[start: stop + window_size - 1], window_size, 1)
            Zy = dataTools.sliding_window_view(Zy_all[start: stop + window_size - 1], window_size, 1)
            # smooth within each window and demean it, as NODE2/NODE3 do
            Zx = np.einsum('ij,njk->nik', G, Zx)
            Zy = np.einsum('ij,njk->nik', G, Zy)
            Zx -= Zx.mean(axis=1, keepdims=True)
            Zy -= Zy.mean(axis=1, keepdims=True)

            for i, (win_x, win_y) in enumerate(zip(Zx, Zy)):
                try:
                    r2[start + i] = similarity.rrr(win_x, win_y, rank)
                except Exception:
                    r2[start + i] = np.nan
    else:
        # With a basis that changes over time, projection and within-window smoothing no
        # longer commute (a window can straddle a refit that swaps the basis), so -- unlike
        # the whole-session path above -- windows must be smoothed in channel space first and
        # projected afterwards with the one basis active at the window's last bin.
        sqrt_x, sqrt_y = np.sqrt(predictor_counts), np.sqrt(response_counts)

        # `data_buffer.py::update_pca` smooths each 5-min block in isolation (gaussian_filter1d
        # with mode='nearest' pads at the BLOCK's own edges) -- so each block's PCA-fit input is
        # computed from that block's raw counts alone, not sliced out of a whole-session smooth
        # (which would leak context across the block boundary from the neighbouring block).
        block_starts = np.arange(0, n_bins, pca_buffer_win)
        bases_x, bases_y = [], []
        prev_basis_x = prev_basis_y = None
        for block_start in block_starts:
            block_stop = min(block_start + pca_buffer_win, n_bins)
            block_filt_x = filt_spikes(predictor_counts[block_start:block_stop], gaussian_sigma)
            block_filt_y = filt_spikes(response_counts[block_start:block_stop], gaussian_sigma)
            if prev_basis_x is None:  # bootstrap: block 0 fits on and projects itself
                prev_basis_x = PCA(n_pc).fit(block_filt_x).components_.T
                prev_basis_y = PCA(n_pc).fit(block_filt_y).components_.T
            bases_x.append(prev_basis_x)
            bases_y.append(prev_basis_y)
            prev_basis_x = PCA(n_pc).fit(block_filt_x).components_.T
            prev_basis_y = PCA(n_pc).fit(block_filt_y).components_.T

        # window ending at bin `t` uses whichever basis was active at time `t`
        window_end_bins = np.arange(window_size - 1, n_bins)
        basis_idx = np.searchsorted(block_starts, window_end_bins, side='right') - 1

        for start in range(0, n_windows, chunk_win):
            stop = min(start + chunk_win, n_windows)
            win_x = dataTools.sliding_window_view(sqrt_x[start: stop + window_size - 1], window_size, 1)
            win_y = dataTools.sliding_window_view(sqrt_y[start: stop + window_size - 1], window_size, 1)
            win_x = np.einsum('ij,njk->nik', G, win_x)
            win_y = np.einsum('ij,njk->nik', G, win_y)

            for i in range(stop - start):
                basis = basis_idx[start + i]
                Zx = win_x[i] @ bases_x[basis]
                Zy = win_y[i] @ bases_y[basis]
                Zx = Zx - Zx.mean(axis=0, keepdims=True)
                Zy = Zy - Zy.mean(axis=0, keepdims=True)
                try:
                    r2[start + i] = similarity.rrr(Zx, Zy, rank)
                except Exception:
                    r2[start + i] = np.nan

    t = np.arange(n_windows) + window_size - 1
    if bin_size is not None:
        t = t * bin_size

    return r2, t


def count_rewards(r2, t, r2_th, min_bins=2, timeout_s=10.0):
    """
    Detect rewards from a simulated (or logged) R2 stream, replaying NODE3's reward rule:
    `min_bins` consecutive bins with R2 < r2_th trigger a reward; a `timeout_s` refractory
    period then follows during which no bin counts toward the next reward at all (i.e. the
    consecutive-bin count does not run in the background during the timeout); once the
    timeout elapses, `min_bins` fresh consecutive below-threshold bins are required again
    before the next reward can fire.

    INPUTS:
    r2(np.array): R2 per bin. NaN bins break a run (treated as "not below threshold"), as if
    the decoder produced no valid readout that bin.
    t(np.array): time (s) of each r2 bin, same length as r2, strictly increasing.
    r2_th(float): reward threshold -- a bin counts as "below" when r2 < r2_th.
    min_bins(int): consecutive below-threshold bins required to trigger a reward.
    timeout_s(float): refractory period after each reward, in seconds.

    OUTPUT:
    reward_times(np.array): time (s) of each detected reward, one entry per reward.
    run_lengths(np.array): length (in bins) of every below-threshold run counted while not in
    a timeout, whether or not it reached `min_bins` -- for diagnosing the criterion against
    the run-length distribution actually seen in the data.
    """
    below = np.where(np.isnan(r2), False, r2 < r2_th)

    reward_times = []
    run_lengths = []
    consec = 0
    next_eligible_t = -np.inf
    for i in range(len(r2)):
        if t[i] < next_eligible_t:
            if consec > 0:
                run_lengths.append(consec)
            consec = 0
            continue
        if not below[i]:
            if consec > 0:
                run_lengths.append(consec)
            consec = 0
            continue
        consec += 1
        if consec >= min_bins:
            reward_times.append(t[i])
            run_lengths.append(consec)
            next_eligible_t = t[i] + timeout_s
            consec = 0
    if consec > 0:
        run_lengths.append(consec)

    return np.array(reward_times), np.array(run_lengths)


def rrr_decomposition(predictor_win, response_win, rank=2):
    """
    Decompose the online decoder's RRR-R2 into the two factors that generate it.

    With alpha=0 the RRR fit is exactly the rank-`rank` truncation of the OLS fit,
    `X @ w @ v.T = [P_X Y]_rank`, where `P_X = X @ pinv(X)`. Because the residual of that
    truncation is orthogonal to the fit, the R2 the rig computes reduces in closed form to

        r2 = (s_1^2 + ... + s_rank^2) / ||Y||^2,       s_i = singular values of P_X Y

    which factorises as `r2 = containment * concentration`:

    - `containment` = ||P_X Y||^2 / ||Y||^2, the fraction of the response captured by the
      predictor's temporal subspace. This is the only term the predictor's identity enters.
      At containment == 1 the predictor is irrelevant and the decoder is a pure response-side
      spectrum readout.
    - `concentration` = (s_1^2 + ... + s_rank^2) / ||P_X Y||^2, how concentrated the projected
      response is in its leading `rank` dimensions.

    Both inputs are demeaned here, matching NODE3_decoder.

    INPUTS:
    predictor_win(np.array): TxN predictor window (X), e.g. Str latent dynamics
    response_win(np.array): TxM response window (Y), e.g. M1 latent dynamics
    rank(int): Rank of the RRR bottleneck

    OUTPUT:
    r2(float): the decoder's R2, identical to similarity.rrr(predictor_win, response_win, rank)
    containment(float): ||P_X Y||^2 / ||Y||^2, in [0, 1]
    concentration(float): leading-`rank` energy fraction of P_X Y, in [0, 1]
    response_frac(float): leading-`rank` energy fraction of Y itself -- the value r2 collapses
    to in the containment == 1 limit, i.e. the predictor-free readout
    """
    predictor_win = predictor_win - np.mean(predictor_win, axis=0)
    response_win = response_win - np.mean(response_win, axis=0)

    response_energy = np.sum(response_win**2)
    projected = predictor_win @ np.linalg.pinv(predictor_win) @ response_win
    projected_energy = np.sum(projected**2)

    projected_sv = np.linalg.svd(projected, compute_uv=False)
    response_sv = np.linalg.svd(response_win, compute_uv=False)

    r2 = np.sum(projected_sv[:rank] ** 2) / response_energy
    containment = projected_energy / response_energy
    concentration = np.sum(projected_sv[:rank] ** 2) / projected_energy
    response_frac = np.sum(response_sv[:rank] ** 2) / response_energy

    return r2, containment, concentration, response_frac


def spectrum_measures(response_win, rank=2):
    """
    Dimensionality measures of a single window's covariance spectrum, for asking whether the
    decoder's leading-`rank` energy fraction moves together with standard dimensionality
    estimators.

    The window is demeaned, so the squared singular values are the eigenvalues of the
    within-window covariance up to a constant factor that cancels in every measure below.

    INPUTS:
    response_win(np.array): TxM window, e.g. M1 latent dynamics
    rank(int): Number of leading dimensions for `rank_frac`

    OUTPUT:
    rank_frac(float): fraction of variance in the leading `rank` dimensions -- the quantity the
    decoder reads out. Falls as activity spreads across dimensions.
    participation_ratio(float): (sum l_i)^2 / sum l_i^2, in [1, M]
    effective_rank(float): exp(entropy of the normalised spectrum), in [1, M]
    """
    response_win = response_win - np.mean(response_win, axis=0)
    eigenvalues = np.linalg.svd(response_win, compute_uv=False) ** 2

    total = eigenvalues.sum()
    rank_frac = eigenvalues[:rank].sum() / total

    participation_ratio = total**2 / np.sum(eigenvalues**2)

    proportions = eigenvalues / total
    proportions = proportions[proportions > 0]
    effective_rank = np.exp(-np.sum(proportions * np.log(proportions)))

    return rank_frac, participation_ratio, effective_rank


def synth_latents(n_samples, n_units=150, rate=0.5, gaussian_sigma=1.5, pca_dims=10, rng=None):
    """
    Synthesise one area's latent dynamics through the online pipeline's own preprocessing:
    Poisson spike counts -> sqrt -> Gaussian smoothing over time -> PCA projection.

    Independent Poisson counts carry no cross-area or temporal structure of their own, so any
    subspace overlap between two areas built this way comes from the shared smoothing kernel
    and the window geometry, not from simulated coupling. That is what makes this the right
    null for asking whether the decoder's R2 depends on its predictor at all.

    INPUTS:
    n_samples(int): number of time bins to generate
    n_units(int): number of units before PCA
    rate(float): Poisson rate per bin
    gaussian_sigma(float): sigma for the Gaussian filter, in bins
    pca_dims(int): number of principal components to keep
    rng(np.random.Generator): generator to draw from; defaults to the seeded params.rng

    OUTPUT:
    latents(np.array): (n_samples, pca_dims) latent dynamics
    """
    if rng is None:
        from .. import params

        rng = params.rng

    spikes = rng.poisson(rate, size=(n_samples, n_units)).astype(float)
    smoothed = filt_spikes(spikes, gaussian_sigma=gaussian_sigma)

    return PCA(n_components=pca_dims).fit_transform(smoothed)


def synth_spectrum_latents(n_samples, eigenvalues, gaussian_sigma=1.5, rng=None):
    """
    Synthesise latent dynamics with a prescribed covariance spectrum, for driving the decoder
    with a controlled amount of leading-dimension concentration.

    White noise is smoothed over time (so windows sit in the same low-frequency regime the real
    pipeline produces), whitened across dimensions, then scaled to the requested spectrum.

    INPUTS:
    n_samples(int): number of time bins to generate
    eigenvalues(np.array): length-M target variance per latent dimension, any positive scale
    gaussian_sigma(float): sigma for the Gaussian filter, in bins
    rng(np.random.Generator): generator to draw from; defaults to the seeded params.rng

    OUTPUT:
    latents(np.array): (n_samples, M) latent dynamics whose covariance spectrum is `eigenvalues`
    """
    if rng is None:
        from .. import params

        rng = params.rng

    eigenvalues = np.asarray(eigenvalues, dtype=float)
    noise = rng.standard_normal((n_samples, len(eigenvalues)))
    smoothed = gaussian_filter1d(noise, sigma=gaussian_sigma, axis=0, mode='nearest')
    smoothed = smoothed - smoothed.mean(axis=0)

    # whiten across dimensions so the imposed spectrum is not contaminated by the sample
    # covariance of the smoothed noise, then scale to the requested eigenvalues
    covariance = np.cov(smoothed, rowvar=False)
    eigval, eigvec = np.linalg.eigh(covariance)
    whitener = eigvec @ np.diag(1 / np.sqrt(np.maximum(eigval, 1e-12))) @ eigvec.T

    return smoothed @ whitener * np.sqrt(eigenvalues)

# --------------------------------------------------------------------------------------
# FR-BCI replay: adaptive threshold + hold-to-reward rule, shared by BCI and decoys
# --------------------------------------------------------------------------------------

def online_weights(n_channels, sigma=1.5):
    """
    Gaussian weights across the BCI channels, as the online FR-BCI applies them to one bin of
    spike counts to obtain the rate that drives the cursor. They sum to 1.
    """
    offsets = np.arange(n_channels) - (n_channels - 1) / 2
    weights = np.exp(-0.5 * (offsets / sigma) ** 2)

    return weights / weights.sum()


def channel_counts(unit_counts, unit_channels, channels):
    """
    Pool sorted-unit spike counts into per-channel counts, using each unit's channel.

    INPUTS:
    unit_counts(np.array): TxU spike counts
    unit_channels(np.array): (U,) channel of each unit (first column of `*_unit_guide`)
    channels(np.array): (C,) channels to return; a channel without units is all zeros

    OUTPUT:
    counts(np.array): TxC counts
    """
    onehot = (np.asarray(unit_channels)[:, None] == np.asarray(channels)[None, :]).astype(float)

    return unit_counts @ onehot


def block_thresholds(signal, update_bins, window=3000, percentile=99, reference=None):
    """
    Adaptive threshold: at every update bin, take the last `window` bins, discard those above
    the `percentile`-th percentile and set the threshold to the same percentile of the rest.

    INPUTS:
    signal(np.array): (T,) the rate being thresholded
    update_bins(np.array): bins from which each new threshold applies
    window(int): bins of history used at each update (3000 = 5 min of 100 ms bins)
    percentile(float): used both for outlier removal and for the threshold
    reference(np.array): (T,) rate the threshold is computed on, if it differs from `signal`
    (online, the threshold uses the plain channel mean and the cursor the weighted one)

    OUTPUT:
    thresholds(np.array): (T,) threshold in force at each bin. NaN before the first update and
    after any update with less than half a window of history.
    """
    history = np.asarray(signal if reference is None else reference, dtype=float)
    thresholds = np.full(len(history), np.nan)
    for update in np.asarray(update_bins, dtype=int):
        if not 0 <= update < len(history):
            continue
        recent = history[max(0, update - window):update]
        if len(recent) < window // 2:
            thresholds[update:] = np.nan
            continue
        kept = recent[recent <= np.percentile(recent, percentile)]
        thresholds[update:] = np.percentile(kept, percentile)

    return thresholds


def hold_rewards(above, hold_bins=2, lockout_bins=100, engaged=None):
    """
    Hold-to-reward rule: `hold_bins` consecutive bins above threshold give a reward, followed
    by `lockout_bins` bins in which the decoder is disengaged.

    INPUTS:
    above(np.array of bool): (T,) the cursor is at the target
    hold_bins(int): consecutive bins needed
    lockout_bins(int): bins ignored after each reward
    engaged(np.array of bool): (T,) bins in which the task allowed a reward at all (e.g. the
    animal's real inter-trial intervals are False). None = always.

    OUTPUT:
    reward_bins(np.array of int): bin that completed each hold
    active(np.array of bool): (T,) engaged and outside this signal's own lockouts
    """
    above = np.asarray(above, dtype=bool)
    engaged = np.ones(len(above), dtype=bool) if engaged is None else np.asarray(engaged, dtype=bool)
    active = engaged.copy()

    reward_bins = []
    run_length, previous, free_from = 0, -2, 0
    for idx in np.flatnonzero(above & engaged):
        if idx < free_from:
            continue
        run_length = run_length + 1 if idx == previous + 1 else 1
        previous = idx
        if run_length >= hold_bins:
            reward_bins.append(idx)
            free_from = idx + 1 + lockout_bins
            active[idx + 1:free_from] = False
            run_length = 0

    return np.array(reward_bins, dtype=int), active


def simulate_bci(signal, threshold_rule, reward_rule, target_fraction=0.995):
    """
    Replay the FR-BCI on any rate trace, so that the BCI channels and decoys are treated
    identically.

    INPUTS:
    signal(np.array): (T,) rate driving the cursor
    threshold_rule(callable): signal -> (T,) thresholds, e.g.
    `partial(block_thresholds, update_bins=...)`
    reward_rule(callable): above -> (reward_bins, active), e.g.
    `partial(hold_rewards, hold_bins=2, lockout_bins=100, engaged=...)`
    target_fraction(float): the cursor is `round(signal / threshold * 100)` and the target is
    100, so it is reached from 0.995 of the threshold

    OUTPUT:
    thresholds(np.array): (T,) threshold in force
    reward_bins(np.array of int): simulated rewards
    active(np.array of bool): (T,) bins counting towards rates (engaged, outside own lockouts,
    threshold defined)
    """
    thresholds = np.asarray(threshold_rule(signal), dtype=float)
    defined = np.isfinite(thresholds) & (thresholds > 0)
    above = defined & (signal >= target_fraction * np.where(defined, thresholds, np.inf))
    reward_bins, active = reward_rule(above)

    return thresholds, reward_bins, active & defined


def block_counts(reward_bins, above, active, edges):
    """
    Rewards, threshold crossings and active bins inside each segment [edges[i], edges[i+1]).
    A crossing is the onset of a run of active above-threshold bins.

    OUTPUT:
    rewards, crossings, active_bins (np.array): one value per segment
    """
    valid = np.asarray(above, dtype=bool) & active
    onsets = np.flatnonzero(valid & ~np.r_[False, valid[:-1]])
    edges = np.asarray(edges, dtype=int)

    rewards = np.diff(np.searchsorted(np.sort(reward_bins), edges))
    crossings = np.diff(np.searchsorted(onsets, edges))
    active_bins = np.diff(np.r_[0, np.cumsum(active)][edges])

    return rewards, crossings, active_bins


def window_mask(times, starts, duration):
    "True for the `times` that fall inside any window [start, start + duration)"
    inside = np.zeros(len(times), dtype=bool)
    for start in starts:
        inside[np.searchsorted(times, start):np.searchsorted(times, start + duration)] = True

    return inside


def cursor_rewards(event_times, event_values, lockout_s, hold_s=0.2, latency_s=0.01):
    """
    The pyControl reward rule applied to the cursor updates pyControl received: the cursor
    reaching 100 starts a `hold_s` timer, which any new cursor value cancels. Updates are only
    sent when the value changes. `latency_s` is the grace given to an update that is queued
    when the timer expires.

    OUTPUT: np.array of reward times (s)
    """
    times, values = np.asarray(event_times), np.asarray(event_values)
    until_next = np.r_[np.diff(times), np.inf]

    reward_times = []
    free_from = -np.inf
    for start in times[(values == 100) & (until_next >= hold_s + latency_s)]:
        if start >= free_from:
            reward_times.append(start + hold_s)
            free_from = start + hold_s + lockout_s

    return np.array(reward_times)


def match_events(reference, detected, tolerance=0.3):
    """
    Fraction of `reference` events with a `detected` event within `tolerance` (recall), and
    the reverse (precision). Both NaN-safe for empty inputs.
    """
    def covered(events, others):
        if len(events) == 0:
            return np.nan
        if len(others) == 0:
            return 0.0
        gaps = np.abs(np.asarray(events)[:, None] - np.asarray(others)[None, :])
        return float(np.mean(gaps.min(axis=1) <= tolerance))

    return covered(reference, detected), covered(detected, reference)


def log_offset(reward_times, target_times, lead=0.23, search=30.0, step=0.01, tolerance=0.05):
    """
    Clock offset between the BCI logs and pyaldata, from the fact that every real reward
    follows a cursor value of 100 by `lead` seconds.

    INPUTS:
    reward_times(np.array): reward times on the pyaldata clock
    target_times(np.array): sorted log times at which the cursor was 100

    OUTPUT:
    offset(float): seconds to subtract from log times to get pyaldata times
    matched(float): fraction of rewards explained at that offset
    """
    offsets = np.arange(-search, search + step, step)
    centres = np.asarray(reward_times)[None, :] - lead + offsets[:, None]
    hits = (np.searchsorted(target_times, centres + tolerance)
            > np.searchsorted(target_times, centres - tolerance))
    matched = hits.mean(axis=1)
    best = offsets[matched >= matched.max() - 1e-9]

    return float(best[np.argmin(np.abs(best - np.median(best)))]), float(matched.max())


def group_slopes(table, xcol, ycol, by, min_points=4):
    """
    Least-squares slope of `ycol` on `xcol` within every group of the `by` columns. Groups with
    fewer than `min_points` finite points are skipped.

    OUTPUT: DataFrame with the `by` columns, `slope` and `n`
    """
    clean = table.replace([np.inf, -np.inf], np.nan).dropna(subset=[xcol, ycol])
    rows = [dict(zip(by, keys)) | {'slope': np.polyfit(group[xcol], group[ycol], 1)[0], 'n': len(group)}
            for keys, group in clean.groupby(by) if len(group) >= min_points and group[xcol].nunique() > 1]

    return pd.DataFrame(rows, columns=[*by, 'slope', 'n'])


def test_areas(slopes, label, by=(), areas=('DLS', 'M1'), n_resamples=20000, seed=54321):
    """
    Permutation tests on one value per session: a sign-flip test of the mean against zero in
    each area, and a label permutation test of the difference between the two areas. Run once
    with sessions as the unit and once on animal means, since sessions of an animal are not
    independent.

    INPUTS:
    slopes(pandas dataframe): columns `area`, `animal`, `slope` and the `by` columns
    label(str): name of the measure, copied into the output
    by(tuple): columns to test separately

    OUTPUT: DataFrame with one row per group and unit
    """
    def mean_gap(first, second, axis):
        return np.mean(first, axis=axis) - np.mean(second, axis=axis)

    rows = []
    groups = slopes.groupby(list(by)) if by else [((), slopes)]
    for keys, group in groups:
        for unit in ('session', 'animal'):
            values = (group if unit == 'session'
                      else group.groupby(['area', 'animal'], as_index=False)['slope'].mean())
            split = [values.loc[values['area'] == area, 'slope'].dropna().to_numpy() for area in areas]
            row = dict(zip(by, keys)) | {'measure': label, 'unit': unit}
            for area, data in zip(areas, split):
                row[f'n_{area}'] = len(data)
                row[f'mean_{area}'] = data.mean() if len(data) else np.nan
                row[f'p_{area}'] = stats.permutation_test(
                    (data,), np.mean, permutation_type='samples', n_resamples=n_resamples,
                    rng=np.random.default_rng(seed)).pvalue if len(data) > 1 else np.nan
            row['p_between'] = stats.permutation_test(
                tuple(split), mean_gap, permutation_type='independent', n_resamples=n_resamples,
                rng=np.random.default_rng(seed)).pvalue if min(map(len, split)) > 1 else np.nan
            rows.append(row)

    return pd.DataFrame(rows)
