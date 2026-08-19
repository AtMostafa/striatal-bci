"Tools to simulate bci processes on log data or on spike-sorted pyaldata"

import numpy as np
from sklearn.decomposition import PCA
from scipy.ndimage import gaussian_filter1d
from . import dataTools, similarity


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