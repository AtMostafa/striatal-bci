"""Behavioural performance readouts of FR-BCI sessions.

The main within-session learning readout is `fr_gain_score`: the dimensionless log-product of
working cursor-match rate and adaptive firing-rate threshold relative to the first adaptive block,
`log((cm_work_b / cm_work_1) * (fr_th_b / fr_th_1))`, regressed over block midpoint time and
z-scored against a block-order permutation null.

A second readout, `threshold_trend_score`, asks whether the adaptive threshold itself climbs over
the session: a linear fit of the per-block thresholds against time, scored against a
block-order shuffle null.

Task facts the readouts rely on (FR-BCI, `str-fr-bci` / `m1-fr-bci` rig branch):
- the cursor is `clip(round(fr / fr_th * 100), 1, 100)`, recomputed every BCI update
  (`session.bin_size`, 0.1 s); a CM fires whenever the cursor reaches 100;
- a CM is rewarded only if the cursor then stays at 100 for >= 200 ms; otherwise the trial ends
  and a new one starts at once;
- `fr_th` is reset every ~5 min to the 99th percentile of the previous buffer, so each
  threshold block runs at its own difficulty;
- after a reward the cursor feedback (LED) is switched off for the 10 s inter-trial interval.
"""
import zlib

import numpy as np
import pandas as pd
from scipy.stats import linregress, spearmanr

from . import pyalTools, frbciTools, motionTools
from .cacheTools import session_cache
from .. import params


@session_cache
def fr_gain_score(session, n_perm=10_000, min_blocks=5, min_block_s=60.0,
                  min_work_s=30.0, cm_floor=0.05) -> dict:
    """Dimensionless within-session learning score of one FR-BCI session (disk-cached).

    For each adaptive threshold block b = 1, ..., B inside the trimmed session window
    (skipping pre-recording block 0 at t = 0 and requiring >= `min_block_s` block duration
    and >= `min_work_s` working time), working cursor-match rate (`cm_work`, CMs per
    working minute excluding post-reward ITIs) and the adaptive firing-rate threshold
    (`fr_th`) are divided by their values in the first valid adaptive block:

        cm_rel_b = max(cm_work_b, cm_floor) / cm_work_1
        th_rel_b = fr_th_b / fr_th_1
        log_output_b = log(cm_rel_b * th_rel_b) = log(cm_rel_b) + log(th_rel_b)

    so `log_output` is dimensionless and equals 0 in block 1. The session score is `z`,
    the OLS slope of `log_output` over block midpoint time (per 30 min) z-scored against
    `n_perm` block-order permutations drawn from `params.rng`.

    The whole computation lives in this function so `@session_cache`, which hashes this
    function's source, is automatically invalidated by any edit to it.

    Args:
        session (dataTools.bci_session): FR-BCI session.
        n_perm (int): block-order permutation draws for the primary score.
        min_blocks (int): minimum number of valid adaptive threshold blocks.
        min_block_s (float): minimum block duration (s) inside the trimmed window.
        min_work_s (float): minimum working time (s) for a block's CM rate to be finite.
        cm_floor (float): lower floor on CM / working min before taking logs.

    Raises:
        ValueError: unexpected BCI area or fewer than `min_blocks` valid adaptive blocks.

    Returns:
        dict: session metadata, primary score (`z`, `slope`, `p_up`, `null_mean`, `null_sd`,
        `null_slopes`, `spearman_rho`, `h1`, `h2`, `hdiff`), additive components (`cm_slope`,
        `cm_z`, `th_slope`, `th_z`), robustness/confound variants (`blk0_*`, `blk2_*`, `nl_*`,
        `lm_*`, `ge1s_*`, `lick_slope`, `mot_slope`), and `blocks` DataFrame.
    """
    def perm_slope(times_min, values, n_draws):
        valid = np.isfinite(times_min) & np.isfinite(values)
        if valid.sum() < 4 or np.std(times_min[valid]) == 0 or np.std(values[valid]) == 0:
            return np.nan, np.nan, np.nan, np.array([])
        time_vals = times_min[valid].astype(float)
        score_vals = values[valid].astype(float)
        centred = time_vals - time_vals.mean()
        denom = float(centred @ centred)
        obs_slope = float(((score_vals - score_vals.mean()) @ centred) / denom * 30.0)
        shuffled = params.rng.permuted(np.tile(score_vals, (n_draws, 1)), axis=1)
        null_draws = (shuffled - score_vals.mean()) @ centred / denom * 30.0
        null_sd_val = float(null_draws.std(ddof=1))
        z_score = float((obs_slope - null_draws.mean()) / null_sd_val) if null_sd_val > 1e-12 else np.nan
        p_upper = float((1 + np.sum(null_draws >= obs_slope)) / (1 + n_draws))
        return obs_slope, z_score, p_upper, null_draws

    trials = pyalTools.convert_pyal_to_trial_df(session.pyal)
    bci_area = session.bci_area
    if bci_area not in ('cp', 'mop'):
        raise ValueError(f'unexpected bci_area={bci_area}')

    pyal_bin = float(trials['bin_size'].iloc[0])
    starts = trials['idx_trial_start'].to_numpy(dtype=int)
    lengths = trials['trial_length'].to_numpy(dtype=int)
    noncatch = ~trials['catch'].to_numpy(dtype=bool)
    rewards = trials['reward'].to_numpy(dtype=bool)
    first_cm = trials['idx_cursor_match'].map(lambda arr: int(arr[0]) if len(arr) else -1).to_numpy()

    # Align log clock to neural clock via median CM-to-cursor-100 lag
    try:
        cur_vals, cur_times = session.get_log_data('cursor_value')
    except ValueError:
        cur_vals, cur_times = session.get_log_data('cursor value')  # older log format
    cur_vals = np.asarray(cur_vals, dtype=float).ravel()
    cur_times = np.asarray(cur_times, dtype=float)
    raw_entries = cur_times[np.r_[False, (cur_vals[1:] == 100) & (cur_vals[:-1] < 100)]]
    has_cm = noncatch & (first_cm >= 0)
    if raw_entries.size > 0 and has_cm.any():
        cm_times = (starts[has_cm] + first_cm[has_cm]) * pyal_bin
        if raw_entries.size > 1:
            nearest = np.clip(np.searchsorted(raw_entries, cm_times), 1, len(raw_entries) - 1)
            nearest = np.where(
                np.abs(raw_entries[nearest - 1] - cm_times) < np.abs(raw_entries[nearest] - cm_times),
                nearest - 1, nearest,
            )
        else:
            nearest = np.zeros(len(cm_times), dtype=int)
        lag_s = float(np.median(raw_entries[nearest] - cm_times))
    else:
        lag_s = 0.0

    th_vals, th_times = frbciTools.get_fr_threshold(session)
    order = np.argsort(th_times)
    th_vals = th_vals[order].astype(float)
    th_times = th_times[order].astype(float)
    th_onsets = np.where(th_times > 0, th_times - lag_s, -1e9)

    trial_start = starts * pyal_bin
    trial_end = (starts + lengths) * pyal_bin
    sess_start = float(trial_start.min())
    sess_end = float(trial_end.max())

    # Per-trial working time, lick-free and low-motion (values_motion_amp) working time & CMs
    has_mot = ('values_MotSen1_X' in trials.columns) and ('values_MotSen1_Y' in trials.columns)
    work_dur = np.where(first_cm >= 0, first_cm * pyal_bin, lengths * pyal_bin)
    work_nolick = np.zeros(len(trials), dtype=float)
    work_lowmot = np.zeros(len(trials), dtype=float)
    work_licks = np.zeros(len(trials), dtype=float)
    work_mot = np.full(len(trials), np.nan)
    cm_nolick = np.zeros(len(trials), dtype=bool)
    cm_lowmot = np.zeros(len(trials), dtype=bool)
    lick_pad = int(round(0.5 / pyal_bin))
    post_pad = int(round(0.1 / pyal_bin))

    med_work_mot = np.nan
    if has_mot:
        trials = motionTools.add_sensor_motion_amp(trials)
        work_mot_all = []
        for i in range(len(trials)):
            if not noncatch[i]:
                continue
            work_bins = first_cm[i] if first_cm[i] >= 0 else lengths[i]
            if work_bins > 0:
                mot_work = np.asarray(trials['values_motion_amp'].iloc[i], dtype=float).ravel()[:work_bins]
                if len(mot_work) > 0:
                    work_mot_all.append(mot_work)
        if work_mot_all:
            med_work_mot = float(np.nanmedian(np.concatenate(work_mot_all)))

    for i in range(len(trials)):
        if not noncatch[i]:
            continue
        work_bins = first_cm[i] if first_cm[i] >= 0 else lengths[i]
        licks = np.asarray(trials['idx_lick'].iloc[i], dtype=int)
        work_licks[i] = np.sum((licks >= 0) & (licks < work_bins))
        mot_amp = (np.asarray(trials['values_motion_amp'].iloc[i], dtype=float).ravel()
                   if has_mot else np.array([]))
        if work_bins > 0:
            if licks.size == 0:
                work_nolick[i] = work_bins * pyal_bin
            else:
                lick_mask = np.zeros(work_bins, dtype=bool)
                for lk in licks:
                    if lk + lick_pad >= 0 and lk - lick_pad < work_bins:
                        lick_mask[max(0, lk - lick_pad):min(work_bins, lk + lick_pad + 1)] = True
                work_nolick[i] = float((~lick_mask).sum() * pyal_bin)
            if has_mot and len(mot_amp) > 0:
                mot_work = mot_amp[:work_bins]
                if len(mot_work) > 0:
                    work_mot[i] = float(np.nanmean(mot_work))
                    if np.isfinite(med_work_mot):
                        work_lowmot[i] = float(np.sum(np.isfinite(mot_work) & (mot_work <= med_work_mot)) * pyal_bin)
        if first_cm[i] >= 0:
            cm_bin = first_cm[i]
            near_lick = np.any((licks >= cm_bin - lick_pad) & (licks <= cm_bin + post_pad))
            cm_nolick[i] = not near_lick
            if has_mot and np.isfinite(med_work_mot) and cm_bin < len(mot_amp):
                cm_lowmot[i] = bool(np.isfinite(mot_amp[cm_bin]) and (mot_amp[cm_bin] <= med_work_mot))

    # Build block table across all threshold blocks intersecting the trimmed window
    valid_blocks = []
    for i in range(len(th_vals)):
        blk_lo = max(sess_start, th_onsets[i])
        blk_hi = min(sess_end, th_onsets[i + 1] if (i + 1 < len(th_vals)) else sess_end)
        if blk_hi - blk_lo < min_block_s:
            continue
        valid_blocks.append((th_times[i] == 0.0, blk_lo, blk_hi, float(th_vals[i])))

    adapt_blocks = [blk for blk in valid_blocks if not blk[0]]
    if len(adapt_blocks) < min_blocks:
        raise ValueError(f'only {len(adapt_blocks)} adaptive blocks')

    min_work_min = min_work_s / 60.0
    t_adapt0 = adapt_blocks[0][1]
    win_end = adapt_blocks[-1][2]
    block_rows = []
    adapt_idx = 0
    for is_pre, blk_lo, blk_hi, blk_th in valid_blocks:
        blk_id = -1 if is_pre else adapt_idx
        if not is_pre:
            adapt_idx += 1
        in_blk = noncatch & (trial_start >= blk_lo) & (trial_start < blk_hi)
        work_min = float(work_dur[in_blk].sum() / 60.0)
        work_nl_min = float(work_nolick[in_blk].sum() / 60.0)
        work_lm_min = float(work_lowmot[in_blk].sum() / 60.0)
        n_cm_blk = int((first_cm[in_blk] >= 0).sum())
        n_ge1s_blk = int(((first_cm[in_blk] >= 0) & (lengths[in_blk] * pyal_bin > 1.0)).sum())
        n_rew_blk = int(rewards[in_blk].sum())
        cm_work = n_cm_blk / work_min if work_min >= min_work_min else np.nan
        cm_ge1s = n_ge1s_blk / work_min if work_min >= min_work_min else np.nan
        cm_nl = cm_nolick[in_blk].sum() / work_nl_min if work_nl_min >= min_work_min else np.nan
        cm_lm = cm_lowmot[in_blk].sum() / work_lm_min if work_lm_min >= min_work_min else np.nan
        block_rows.append(dict(
            session=session.session, animal=session.animal, bci_area=bci_area,
            adapt_idx=blk_id, is_pre=is_pre,
            t_mid_min=(0.5 * (blk_lo + blk_hi) - t_adapt0) / 60.0,
            work_min=work_min, fr_th=blk_th,
            n_cm=n_cm_blk, n_rew=n_rew_blk,
            cm_work=cm_work, cm_ge1s=cm_ge1s, cm_nl=cm_nl, cm_lm=cm_lm,
            lick_rate=float(work_licks[in_blk].sum() / max(work_dur[in_blk].sum(), 1.0)),
            mot_mean=float(np.nanmean(work_mot[in_blk])) if np.any(np.isfinite(work_mot[in_blk])) else np.nan,
        ))

    blocks_all = pd.DataFrame(block_rows)
    adapt_df = blocks_all[blocks_all['adapt_idx'] >= 0].reset_index(drop=True)
    valid_adapt = adapt_df[np.isfinite(adapt_df['cm_work'])]
    if len(valid_adapt) < min_blocks:
        raise ValueError(f'only {len(valid_adapt)} valid adaptive blocks')

    # Normalize every block's cm_work and fr_th by the first valid adaptive block (dimensionless)
    init_th = float(valid_adapt['fr_th'].iloc[0])
    init_cm_work = float(max(valid_adapt['cm_work'].iloc[0], cm_floor))

    blocks_all['th_rel'] = blocks_all['fr_th'] / init_th
    blocks_all['cm_rel'] = np.maximum(blocks_all['cm_work'], cm_floor) / init_cm_work
    blocks_all['log_output'] = np.log(blocks_all['cm_rel']) + np.log(blocks_all['th_rel'])

    adapt_df = blocks_all[blocks_all['adapt_idx'] >= 0].reset_index(drop=True)
    log_cm_rel = np.log(adapt_df['cm_rel'].to_numpy(dtype=float))
    log_th_rel = np.log(adapt_df['th_rel'].to_numpy(dtype=float))
    log_output = adapt_df['log_output'].to_numpy(dtype=float)

    def norm_log_variant(series):
        vals = series.to_numpy(dtype=float)
        finite_vals = vals[np.isfinite(vals)]
        base_val = float(max(finite_vals[0], cm_floor)) if finite_vals.size > 0 else cm_floor
        return np.log(np.maximum(vals, cm_floor) / base_val) + log_th_rel

    t_blk1 = adapt_df['t_mid_min'].to_numpy(dtype=float)
    n_sub_perm = min(n_perm, 2000)

    # Primary score & additive components
    slope, z_val, p_up, null_slopes = perm_slope(t_blk1, log_output, n_perm)
    null_mean = float(null_slopes.mean()) if null_slopes.size > 0 else np.nan
    null_sd = float(null_slopes.std(ddof=1)) if null_slopes.size > 1 else np.nan
    cm_slope, cm_z, _, _ = perm_slope(t_blk1, log_cm_rel, n_sub_perm)
    th_slope, th_z, _, _ = perm_slope(t_blk1, log_th_rel, n_sub_perm)
    spearman_rho = float(spearmanr(t_blk1, log_output, nan_policy='omit').statistic)
    half = len(adapt_df) // 2
    half1 = float(np.nanmedian(log_output[:half]))
    half2 = float(np.nanmedian(log_output[half:]))
    half_diff = half2 - half1

    # Sensitivity: skip block 0 AND block 1 (blk2)
    adapt2 = adapt_df[adapt_df['adapt_idx'] >= 1]
    blk2_slope, blk2_z, _, _ = perm_slope(
        adapt2['t_mid_min'].to_numpy(dtype=float),
        adapt2['log_output'].to_numpy(dtype=float),
        n_sub_perm,
    )

    # Sensitivity: include pre-recording block 0 (blk0)
    blk0_slope, blk0_z, _, _ = perm_slope(
        blocks_all['t_mid_min'].to_numpy(dtype=float),
        blocks_all['log_output'].to_numpy(dtype=float),
        n_sub_perm,
    )

    # Sensitivity: lick-free, low-motion, > 1 s trials
    nl_slope, nl_z, _, _ = perm_slope(t_blk1, norm_log_variant(adapt_df['cm_nl']), n_sub_perm)
    lm_slope, lm_z, _, _ = perm_slope(t_blk1, norm_log_variant(adapt_df['cm_lm']), n_sub_perm)
    ge1s_slope, ge1s_z, _, _ = perm_slope(t_blk1, norm_log_variant(adapt_df['cm_ge1s']), n_sub_perm)

    # Confound slopes (working lick rate & locomotion amplitude across adaptive blocks)
    lick_vals = adapt_df['lick_rate'].to_numpy(dtype=float)
    lick_ok = np.isfinite(lick_vals)
    lick_slope = (float(linregress(t_blk1[lick_ok], lick_vals[lick_ok]).slope * 30.0)
                  if lick_ok.sum() >= 3 else np.nan)
    mot_vals = adapt_df['mot_mean'].to_numpy(dtype=float)
    mot_ok = np.isfinite(mot_vals)
    mot_slope = (float(linregress(t_blk1[mot_ok], mot_vals[mot_ok]).slope * 30.0)
                 if mot_ok.sum() >= 3 else np.nan)

    block_cols = [
        'session', 'animal', 'bci_area', 'adapt_idx', 'is_pre', 't_mid_min',
        'work_min', 'fr_th', 'th_rel', 'cm_work', 'cm_rel', 'log_output',
        'n_cm', 'n_rew', 'lick_rate', 'mot_mean',
    ]
    return dict(
        session=session.session, animal=session.animal, bci_area=bci_area,
        lag_s=lag_s, window_min=(win_end - t_adapt0) / 60.0,
        n_blocks=len(adapt_df), init_th=init_th, init_cm_work=init_cm_work,
        n_cm_total=int(has_cm.sum()), n_rewards_total=int(rewards.sum()),
        # Primary score & additive components
        z=z_val, slope=slope, p_up=p_up,
        null_mean=null_mean, null_sd=null_sd, null_slopes=null_slopes,
        spearman_rho=spearman_rho, h1=half1, h2=half2, hdiff=half_diff,
        cm_slope=cm_slope, cm_z=cm_z, th_slope=th_slope, th_z=th_z,
        # Robustness & confound variants
        blk0_z=blk0_z, blk0_slope=blk0_slope,
        blk2_z=blk2_z, blk2_slope=blk2_slope,
        nl_z=nl_z, nl_slope=nl_slope,
        lm_z=lm_z, lm_slope=lm_slope,
        ge1s_z=ge1s_z, ge1s_slope=ge1s_slope,
        lick_slope=lick_slope, mot_slope=mot_slope,
        # Per-block table
        blocks=blocks_all[block_cols].copy(),
    )


@session_cache
def threshold_trend_score(session, n_null=10_000, min_blocks=4) -> dict:
    """Within-session trend of the adaptive FR threshold of one FR-BCI session (disk-cached):
    does the threshold climb over the session? The session score is `z`, the threshold slope
    against its block-order shuffle null.

    Blocks come from `frbciTools.get_fr_threshold`. Only updates logged at t > 0 inside the
    trimmed window count, i.e. from the first trial start to the last trial end of
    `pyalTools.convert_pyal_to_trial_df`, which applies the profile `start_s` / `end_s` trim.
    The pre-recording threshold (t = 0) is dropped. Onsets are in minutes from the window start.

    Fit: OLS of threshold against block onset. Null: the block order is shuffled `n_null` times
    and the slope refitted each time, with a generator seeded from the session name, so the
    score is reproducible and cache-safe. Consecutive thresholds are autocorrelated (each is
    set from the previous buffer), and shuffling breaks that, so the null is lenient if the
    threshold drifts like a random walk: `p_up` is then anti-conservative.

    The whole computation lives in this function so the cache, which hashes this function's
    source, is invalidated by any edit to it.

    Args:
        session (dataTools.bci_session): FR-BCI session.
        n_null (int): block-order shuffles.
        min_blocks (int): minimum number of threshold blocks.

    Raises:
        ValueError: fewer than `min_blocks` blocks.

    Returns:
        dict: `session`, `animal`, `bci_area`, `window_min`; per block `onset_min`,
        `thresholds`; fit (`slope` and `slope_stderr` per 30 min, `intercept`, `r`, `r2`,
        `p_fit`, `spearman_rho`, `rmse`); block summary (`n_blocks`, `mean_th`, `th_change` =
        last - first); null (`null_slopes` per 30 min, `null_mean`, `null_sd`,
        `z` = (slope - null mean) / null SD, one-sided `p_up` = P(null slope >= slope)).
    """
    # --- threshold blocks inside the trimmed window ---
    trials = pyalTools.convert_pyal_to_trial_df(session.pyal)
    bin_size = float(trials['bin_size'].iloc[0])
    window_start = trials['idx_trial_start'].min() * bin_size
    window_end = trials['idx_trial_end'].max() * bin_size

    thresholds, onsets = frbciTools.get_fr_threshold(session)
    order = np.argsort(onsets)
    thresholds, onsets = thresholds[order].astype(float), onsets[order].astype(float)
    keep = (onsets > 0) & (onsets >= window_start) & (onsets < window_end)
    thresholds, onsets = thresholds[keep], onsets[keep]
    if len(thresholds) < min_blocks:
        raise ValueError(f'only {len(thresholds)} threshold blocks')
    onset_min = (onsets - window_start) / 60

    # --- linear fit ---
    fit = linregress(onset_min, thresholds)
    residuals = thresholds - (fit.intercept + fit.slope * onset_min)
    slope = fit.slope * 30

    # --- block-order shuffle null: OLS slope of every permutation, vectorised ---
    rng = np.random.default_rng(zlib.crc32(session.session.encode()))
    shuffled = rng.permuted(np.tile(thresholds, (n_null, 1)), axis=1)
    centred = onset_min - onset_min.mean()
    null_slopes = (shuffled - thresholds.mean()) @ centred / (centred @ centred) * 30
    null_mean, null_sd = null_slopes.mean(), null_slopes.std(ddof=1)

    return dict(
        session=session.session, animal=session.animal, bci_area=session.bci_area,
        window_min=(window_end - window_start) / 60, onset_min=onset_min, thresholds=thresholds,
        n_blocks=len(thresholds), mean_th=thresholds.mean(), th_change=thresholds[-1] - thresholds[0],
        slope=slope, intercept=fit.intercept, slope_stderr=fit.stderr * 30,
        r=fit.rvalue, r2=fit.rvalue ** 2, p_fit=fit.pvalue,
        spearman_rho=spearmanr(onset_min, thresholds).statistic,
        rmse=float(np.sqrt(np.mean(residuals ** 2))),
        null_slopes=null_slopes, null_mean=null_mean, null_sd=null_sd,
        z=(slope - null_mean) / null_sd if null_sd > 0 else np.nan,
        p_up=(1 + np.sum(null_slopes >= slope)) / (1 + n_null),
    )
