"""Behavioural performance readouts of FR-BCI sessions.

The main readout is `session_control`: how much more often the BCI cursor reaches the target
(cursor == 100) while the animal is working than while it rests, pooled over the rig's
fixed-threshold blocks. Unlike the cursor-match (CM) rate, it is insensitive to the adaptive
threshold and to how long the session ran.

A second readout, `threshold_trend_score`, asks whether the adaptive threshold itself climbs over
the session: a linear fit of the per-block thresholds against time, scored against a
block-order shuffle null.

Task facts the readout relies on (FR-BCI, `str-fr-bci` rig branch):
- the cursor is `clip(round(fr / fr_th * 100), 1, 100)`, recomputed every BCI update
  (`session.bin_size`, 0.1 s); a CM fires whenever the cursor reaches 100;
- a CM is rewarded only if the cursor then stays at 100 for >= 200 ms; otherwise the trial ends
  and a new one starts at once;
- `fr_th` is reset every ~5 min to the 99th percentile of the previous buffer, so each
  threshold block runs at its own difficulty;
- after a reward the cursor feedback (LED) is switched off for the 10 s inter-trial interval,
  but the BCI keeps computing the cursor, which the log still records (`cursor_value`, logged
  only when the value changes).
"""
import zlib

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import xlogy
from scipy.stats import chi2, linregress, spearmanr

from . import pyalTools, frbciTools, profileTools
from .cacheTools import session_cache
from .. import params

CURSOR_TOP = 100


def load_cursor(session) -> tuple[np.ndarray, np.ndarray]:
    """Logged BCI cursor of a session: values and their log times (s, neural t=0).

    The log records the cursor only when it changes, so the value holds until the next entry.
    """
    try:
        values, times = session.get_log_data('cursor_value')
    except ValueError:
        values, times = session.get_log_data('cursor value')  # older log format
    return np.asarray(values, dtype=float).ravel(), np.asarray(times, dtype=float)


def cursor_on_grid(values, times, n_bins, bin_size) -> np.ndarray:
    """Zero-order hold of a change-logged cursor onto a regular grid of `n_bins` bins of
    `bin_size` seconds, starting at t=0. Bins before the first log entry are NaN."""
    grid_times = np.arange(n_bins) * bin_size
    idx = np.searchsorted(times, grid_times, side='right') - 1
    return np.where(idx >= 0, values[np.clip(idx, 0, None)], np.nan)


def cursor_entries(cursor) -> np.ndarray:
    """Bin indices of the entries into the target (cursor reaching 100 from below) on a
    gridded cursor."""
    at_top = cursor == CURSOR_TOP
    return np.flatnonzero(at_top[1:] & ~at_top[:-1]) + 1


def block_counts(cursor, working, rest, censored, block_id, n_blocks) -> dict:
    """Events and time at risk per threshold block, in the working and rest epochs.

    All inputs are on the same bin grid. `working` / `rest` are boolean epoch masks,
    `censored` marks rest bins to drop (around licks), `block_id` is the threshold block of
    every bin (-1 = outside the analysed range).

    Time at risk is epoch time with the cursor below 100 (an entry can only start there).
    Each entry is credited to the at-risk bin it leaves (the bin just before the cursor
    reaches 100), so events and exposure always come from the same bins; censored rest bins
    contribute neither time nor entries.

    Returns:
        dict: `work_bins`, `rest_bins` (at-risk bins per block) and `cm_work`, `cm_rest`
        (entries per block).
    """
    below = cursor < CURSOR_TOP  # False for NaN (no log yet)
    in_range = block_id >= 0
    work_risk = working & below & in_range
    rest_ok = rest & ~censored & in_range
    counts = dict(
        work_bins=np.bincount(block_id[work_risk], minlength=n_blocks),
        rest_bins=np.bincount(block_id[rest_ok & below], minlength=n_blocks),
    )
    origin = cursor_entries(cursor) - 1  # the at-risk bin each entry leaves
    for epoch, mask in (('work', work_risk), ('rest', rest_ok & below)):
        counts[f'cm_{epoch}'] = np.bincount(block_id[origin[mask[origin]]], minlength=n_blocks)
    return counts


def fit_control(n_work, n_rest, t_work, t_rest, block_time_s, min_blocks=4, min_events=20,
                min_epoch_events=5) -> dict:
    """Pooled working-vs-rest rate ratio of target entries across threshold blocks.

    Conditional on the events of block b, the number falling in working time is binomial:

        n_work_b ~ Binomial(n_work_b + n_rest_b, p_b)
        logit p_b = log(t_work_b / t_rest_b) + beta0 + beta1 * time_b

    so each block's own event level (threshold, firing drift, arousal) drops out, the offset
    absorbs how time was split, and `exp(beta0)` is the rate ratio. `time_b` is the block
    midpoint centred on the fitted blocks, in units of 30 min: `beta0` is control at the
    session midpoint, `beta1` its change per 30 min.

    Standard errors, p-values and confidence intervals are binomial, inflated by the Pearson
    dispersion across blocks when it exceeds 1 (`dispersion`). They still understate the
    uncertainty: entries come in bursts *within* blocks (the cursor flickers around 100),
    which a handful of blocks cannot reveal. Use the shift null of `session_control`
    (`beta0_z`, `p_null`) for inference.

    Fit quality (deviances are binomial, over the fitted blocks):
      - `deviance`, `pearson_chi2`, `df_resid`: residual misfit of the two-parameter model;
      - `gof_p`: residual-deviance goodness of fit, chi2(`df_resid`). Small = blocks vary more
        than a constant-plus-trend control allows (also seen as `dispersion` > 1);
      - `deviance_null`: deviance of the no-effect model (rate ratio 1 in every block,
        beta0 = beta1 = 0); `deviance_const`: of beta0 alone;
      - `d2`: 1 - deviance / deviance_null, the share of the no-effect deviance the model
        explains (large for either sign of beta0);
      - `lr_p_beta1`: likelihood-ratio test of the time term (beta0 alone vs beta0 + beta1),
        with the statistic divided by the dispersion when it exceeds 1;
      - `fitted_work`, `pearson_resid`: per input block, the fitted working-event count and
        the Pearson residual (NaN for blocks left out). Under the model the residuals are
        roughly standard normal.

    Blocks need time in both epochs and at least one event. Returns NaNs if fewer than
    `min_blocks` blocks or `min_events` events remain, or if either epoch has fewer than
    `min_epoch_events` events (the fit then runs off towards a rate ratio of 0 or infinity).
    """
    n_work, n_rest = np.asarray(n_work, float), np.asarray(n_rest, float)
    t_work, t_rest = np.asarray(t_work, float), np.asarray(t_rest, float)
    use = (t_work > 0) & (t_rest > 0) & (n_work + n_rest > 0)
    out = dict(beta0=np.nan, se0=np.nan, ci0_low=np.nan, ci0_high=np.nan, beta1=np.nan, se1=np.nan,
               p_beta0=np.nan, p_beta1=np.nan, rate_ratio=np.nan, mh_rate_ratio=np.nan,
               dispersion=np.nan, n_blocks_fit=int(use.sum()), deviance=np.nan, pearson_chi2=np.nan,
               df_resid=np.nan, gof_p=np.nan, deviance_null=np.nan, deviance_const=np.nan, d2=np.nan,
               lr_p_beta1=np.nan, fitted_work=np.full(len(use), np.nan),
               pearson_resid=np.full(len(use), np.nan))
    n_events = (n_work + n_rest)[use].sum()
    if (use.sum() < min_blocks or n_events < min_events
            or min(n_work[use].sum(), n_rest[use].sum()) < min_epoch_events):
        return out

    n_work, n_rest, t_work, t_rest = n_work[use], n_rest[use], t_work[use], t_rest[use]
    n_total = n_work + n_rest
    offset = np.log(t_work / t_rest)
    block_time = np.asarray(block_time_s, float)[use]
    time = (block_time - block_time.mean()) / 1800
    model = sm.GLM(np.column_stack([n_work, n_rest]), sm.add_constant(time, has_constant='add'),
                   family=sm.families.Binomial(), offset=offset)
    result = model.fit()
    deviance = float(result.deviance)
    dispersion = result.pearson_chi2 / result.df_resid if result.df_resid > 0 else np.nan
    if dispersion > 1:
        result = model.fit(scale=dispersion)
    ci = result.conf_int()
    t_total = t_work + t_rest

    def binomial_deviance(prob):
        expected = n_total * prob
        return float(2 * np.sum(xlogy(n_work, n_work / expected)
                                + xlogy(n_rest, n_rest / (n_total - expected))))

    deviance_null = binomial_deviance(t_work / t_total)
    deviance_const = float(sm.GLM(np.column_stack([n_work, n_rest]), np.ones((len(n_work), 1)),
                                  family=sm.families.Binomial(), offset=offset).fit().deviance)
    fitted_prob = result.predict()
    fitted_work, pearson_resid = out['fitted_work'], out['pearson_resid']
    fitted_work[use] = n_total * fitted_prob
    pearson_resid[use] = (n_work - n_total * fitted_prob) / np.sqrt(n_total * fitted_prob * (1 - fitted_prob))
    out.update(deviance=deviance, pearson_chi2=float(result.pearson_chi2), df_resid=float(result.df_resid),
               gof_p=float(chi2.sf(deviance, result.df_resid)) if result.df_resid > 0 else np.nan,
               deviance_null=deviance_null, deviance_const=deviance_const,
               d2=1 - deviance / deviance_null if deviance_null > 0 else np.nan,
               lr_p_beta1=float(chi2.sf((deviance_const - deviance) / max(dispersion, 1), 1)))
    out.update(beta0=result.params[0], se0=result.bse[0], ci0_low=ci[0, 0], ci0_high=ci[0, 1],
               beta1=result.params[1], se1=result.bse[1],
               p_beta0=result.pvalues[0], p_beta1=result.pvalues[1],
               rate_ratio=float(np.exp(result.params[0])), dispersion=float(dispersion),
               mh_rate_ratio=float(np.sum(n_work * t_rest / t_total) / np.sum(n_rest * t_work / t_total)))
    return out


@session_cache
def session_control(session, skip_first_block=True, lick_halfwin_s=0.25, rest_skip_s=1.0,
                    min_blocks=4, min_events=20, min_epoch_events=5, n_null=0, min_shift_s=60,
                    rng=None) -> dict:
    """BCI control of one FR-BCI session: how much more often the cursor reaches 100 while the
    animal is working than at rest, pooled over fixed-threshold blocks (see `fit_control`).

    Epochs (catch trials are ignored altogether):
      - working: each non-catch trial from its start up to its first CM (a trial without a CM
        counts whole, as time worked without success);
      - rest: each rewarded non-catch trial from `rest_skip_s` after reward to trial end (the
        ITI, cursor feedback off; the cursor is still at 100 just after the reward),
        optionally minus +-`lick_halfwin_s` around every lick, since licking raises striatal
        firing.
    Events (`cm_*` outputs): every entry of the logged cursor into 100, counted in both epochs
    alike.

    The log clock runs ~60-80 ms off pyControl's; the offset is estimated from the CMs and
    removed. Threshold blocks come from the logged updates (`frbciTools.get_fr_threshold`).
    The profile's `start_s` / `end_s` trim is always applied.

    Args:
        session (dataTools.bci_session): FR-BCI session.
        skip_first_block (bool): drop the block before the first threshold update, which ran
            on the threshold measured on the pre-recording.
        lick_halfwin_s (float | None): half-width (s) of the rest window censored around each
            lick; None keeps all rest time.
        rest_skip_s (float): time after the reward excluded from rest (s).
        min_blocks, min_events, min_epoch_events: minimum data for a fit (see `fit_control`).
        n_null (int): circular-shift null draws (0 = none). Each draw shifts the cursor in time
            within every block by at least `min_shift_s` and refits the model. The null is not
            centred on 0: rest is a small, bursty sample, so the log ratio is skewed upwards
            even without control. For `beta0` and `beta1`, `cm_{beta}_null_mean`,
            `_null_sd` and the calibrated `cm_{beta}_z = (beta - null mean) / null sd`
            correct for this; `cm_p_null` is the one-sided p of `beta0`.
        rng: random generator for the null; `params.rng` by default. Passing an explicit
            generator defeats the cache (its repr changes every call); leave it as None.

    Returns:
        dict: session context, validation fields, `cm_*` fit results (see `fit_control`) and
        null calibration, and `blocks`, a DataFrame with one row per threshold block.

    Disk-cached with `session_cache`. The cache key hashes this function's source and its
    arguments, so editing this function invalidates the cache on its own; the helpers it calls
    (`load_cursor`, `cursor_on_grid`, `cursor_entries`, `block_counts`, `fit_control`) are not
    hashed, so after editing one of them rerun with `force_recompute=True`.
    """
    rng = params.rng if rng is None else rng
    df = pyalTools.convert_pyal_to_trial_df(session.pyal)
    bin_size = float(df['bin_size'].iloc[0])
    n_bins = int(df['idx_trial_end'].max()) + 1
    first_cm = df['idx_cursor_match'].map(lambda idx: idx[0] if len(idx) else -1).to_numpy()
    first_reward = df['idx_reward'].map(lambda idx: idx[0] if len(idx) else -1).to_numpy()
    starts = df['idx_trial_start'].to_numpy()
    lengths = df['trial_length'].to_numpy()
    noncatch = ~df['catch'].to_numpy()

    # --- log clock offset, from the CMs of non-catch trials ---
    values, times = load_cursor(session)
    raw_entries = times[np.r_[False, (values[1:] == CURSOR_TOP) & (values[:-1] < CURSOR_TOP)]]
    has_cm = noncatch & (first_cm >= 0)
    cm_bins = starts[has_cm] + first_cm[has_cm]
    cm_times = cm_bins * bin_size
    nearest = np.clip(np.searchsorted(raw_entries, cm_times), 1, len(raw_entries) - 1)
    nearest = np.where(np.abs(raw_entries[nearest - 1] - cm_times) < np.abs(raw_entries[nearest] - cm_times),
                       nearest - 1, nearest)
    lag_s = float(np.median(raw_entries[nearest] - cm_times))
    cursor = cursor_on_grid(values, times - lag_s, n_bins, bin_size)

    # --- epochs on the bin grid ---
    tol_bins = int(round(0.05 / bin_size))  # 50 ms: residual jitter between log and pyControl
    rest_skip_bins = int(round(rest_skip_s / bin_size))
    working = np.zeros(n_bins, bool)
    rest = np.zeros(n_bins, bool)
    for start, length, cm, reward, ok in zip(starts, lengths, first_cm, first_reward, noncatch):
        if not ok:
            continue
        working[start: start + (cm + tol_bins + 1 if cm >= 0 else length)] = True
        if reward >= 0:
            rest[start + reward + rest_skip_bins: start + length] = True
    working &= ~rest
    censored = np.zeros(n_bins, bool)
    lick_bins = np.concatenate([start + np.asarray(licks, int) for start, licks in zip(starts, df['idx_lick'])])
    lick_bins = lick_bins[(lick_bins >= 0) & (lick_bins < n_bins)]
    if lick_halfwin_s is not None and lick_bins.size:
        half = int(round(lick_halfwin_s / bin_size))
        lick_edges = np.zeros(n_bins + 1, int)
        np.add.at(lick_edges, np.clip(lick_bins - half, 0, n_bins), 1)
        np.add.at(lick_edges, np.clip(lick_bins + half + 1, 0, n_bins), -1)
        censored = (np.cumsum(lick_edges)[:n_bins] > 0) & rest

    # --- threshold blocks ---
    th_values, th_times = frbciTools.get_fr_threshold(session)
    order = np.argsort(th_times)
    th_values, th_times = th_values[order].astype(float), th_times[order]
    is_update = th_times > 0  # t=0 holds the pre-recording threshold, if logged
    update_bins = np.round((th_times[is_update] - lag_s) / bin_size).astype(int)
    block_values = np.r_[th_values[0] if not is_update[0] else np.nan, th_values[is_update]]
    edges_bins = np.r_[0, update_bins, n_bins]
    first_bin = int(starts.min())
    block_id = np.searchsorted(update_bins, np.arange(n_bins), side='right')
    block_id[:first_bin] = -1
    n_blocks = len(block_values)
    used = np.ones(n_blocks, bool)
    if skip_first_block:
        used[0] = False
    block_lo = np.clip(edges_bins[:-1], first_bin, n_bins)
    block_hi = np.clip(edges_bins[1:], first_bin, n_bins)
    used &= block_hi > block_lo
    analysed_id = np.where(np.isin(block_id, np.flatnonzero(used)), block_id, -1)

    counts = block_counts(cursor, working, rest, censored, analysed_id, n_blocks)
    block_time_s = (block_lo + block_hi) / 2 * bin_size
    work_s, rest_s = counts['work_bins'] * bin_size, counts['rest_bins'] * bin_size

    rest_licks = lick_bins[rest[lick_bins] & (analysed_id[lick_bins] >= 0)]
    blocks = pd.DataFrame(dict(
        block=np.arange(n_blocks), start_s=block_lo * bin_size, end_s=block_hi * bin_size,
        threshold=block_values, used=used, work_s=work_s, rest_s=rest_s,
        rest_censored_s=np.bincount(analysed_id[censored & (analysed_id >= 0)], minlength=n_blocks) * bin_size,
        rest_licks=np.bincount(analysed_id[rest_licks], minlength=n_blocks),
    ))
    result = dict(session=session.session, animal=session.animal, bci_area=session.bci_area,
                  trimmed=any(bound is not None for bound in profileTools.profile.get_trim(session.session)),
                  lag_s=lag_s, n_blocks_total=n_blocks, n_blocks_used=int(used.sum()),
                  analysed_min=float((block_hi - block_lo)[used].sum() * bin_size / 60),
                  work_min=float(work_s[used].sum() / 60), rest_min=float(rest_s[used].sum() / 60))
    n_work, n_rest = counts['cm_work'], counts['cm_rest']
    blocks['cm_work'], blocks['cm_rest'] = n_work, n_rest
    with np.errstate(divide='ignore', invalid='ignore'):
        blocks['cm_rate_ratio'] = (n_work / work_s) / (n_rest / rest_s)
    fit = fit_control(n_work[used], n_rest[used], work_s[used], rest_s[used], block_time_s[used],
                      min_blocks, min_events, min_epoch_events)
    for key in ('fitted_work', 'pearson_resid'):
        blocks[f'cm_{key}'] = np.nan
        blocks.loc[used, f'cm_{key}'] = fit.pop(key)
    result.update({f'cm_{key}': val for key, val in fit.items()})
    result.update(cm_n_work=int(n_work[used].sum()), cm_n_rest=int(n_rest[used].sum()),
                  cm_work_rate=float(n_work[used].sum() / (work_s[used].sum() / 60)),
                  cm_rest_rate=float(n_rest[used].sum() / (rest_s[used].sum() / 60)))

    # --- shift null for beta0 and beta1 ---
    for beta in ('beta0', 'beta1'):
        result[f'cm_null_{beta}'] = np.full(n_null, np.nan)
    min_shift = int(round(min_shift_s / bin_size))
    for draw in range(n_null):
        shifted = cursor.copy()
        for block in np.flatnonzero(used):
            lo, hi = block_lo[block], block_hi[block]
            if hi - lo > 2 * min_shift:
                shifted[lo:hi] = np.roll(cursor[lo:hi], rng.integers(min_shift, hi - lo - min_shift))
        null_counts = block_counts(shifted, working, rest, censored, analysed_id, n_blocks)
        null_fit = fit_control(
            null_counts['cm_work'][used], null_counts['cm_rest'][used],
            null_counts['work_bins'][used] * bin_size, null_counts['rest_bins'][used] * bin_size,
            block_time_s[used], min_blocks, min_events, min_epoch_events)
        for beta in ('beta0', 'beta1'):
            result[f'cm_null_{beta}'][draw] = null_fit[beta]
    for beta in ('beta0', 'beta1'):
        null = result[f'cm_null_{beta}']
        null = null[np.isfinite(null)]
        observed = result[f'cm_{beta}']
        valid = null.size > 1 and np.isfinite(observed) and null.std(ddof=1) > 0
        result[f'cm_{beta}_null_mean'] = float(null.mean()) if valid else np.nan
        result[f'cm_{beta}_null_sd'] = float(null.std(ddof=1)) if valid else np.nan
        result[f'cm_{beta}_z'] = float((observed - null.mean()) / null.std(ddof=1)) if valid else np.nan
        if beta == 'beta0':
            result['cm_p_null'] = (float((1 + np.sum(null >= observed)) / (1 + null.size))
                                   if valid else np.nan)

    # --- validation and behavioural context, on the analysed blocks ---
    entries = cursor_entries(cursor)
    pos = np.clip(np.searchsorted(entries, cm_bins), 1, max(len(entries) - 1, 1))
    pos = np.where(np.abs(entries[pos - 1] - cm_bins) < np.abs(entries[pos] - cm_bins), pos - 1, pos)
    matched = np.abs(entries[pos] - cm_bins) <= tol_bins
    in_analysed = analysed_id[cm_bins] >= 0
    result['cm_log_match'] = float(matched[in_analysed].mean()) if in_analysed.any() else np.nan
    rest_used = rest & (analysed_id >= 0)
    result['rest_censored_frac'] = float(censored[rest_used].mean()) if rest_used.any() else np.nan

    analysed_trials = df[(analysed_id[starts] >= 0) & noncatch].reset_index(drop=True)
    rates = frbciTools.reward_cm_rates(analysed_trials) if len(analysed_trials) else {}
    result.update(n_cm=rates.get('n_cursor_matches', 0), n_rewards=rates.get('n_rewards', 0),
                  cm_rate=rates.get('cm_rate', np.nan), reward_rate=rates.get('reward_rate', np.nan))
    duration = (block_hi - block_lo)[used]
    result['mean_threshold'] = (float(np.average(block_values[used], weights=duration))
                                if used.any() and np.isfinite(block_values[used]).all() else np.nan)
    result['threshold_change'] = (float(block_values[used][-1] - block_values[used][0])
                                  if used.sum() > 1 else np.nan)
    result['blocks'] = blocks
    return result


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
