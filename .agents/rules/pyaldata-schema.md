---
trigger: always_on
---

# Pyaldata DataFrame (the core data format)

The core data format is a **pandas DataFrame** following the [pyaldata](https://github.com/BeNeuroLab/pyaldata)
convention: **one row per trial**, with scalar metadata and 2-D numpy arrays of shape
`(trial_length, n_features)` for time-varying signals. `pyal.concat_trials(df, field)` stacks
across rows; `pyal.restrict_to_interval()` crops time-varying fields and adjusts `idx_*` accordingly.

## Raw DataFrame (`session.pyal`)

Loaded via `dataTools.bci_session(name).pyal`. Typical shape: ~2200 trials × 37 columns at `bin_size = 0.01` s (10 ms).

### Scalar / metadata columns
| Column | Type | Example | Notes |
|---|---|---|---|
| `animal` | str | `"M079"` | Animal ID |
| `session` | str | `"M079_2025_09_30_11_30"` | Full session name |
| `trial_id` | int32 | `0` | Sequential trial index |
| `trial_name` | str | `"trial"` | One of: `trial`, `cursor_match`, `catch_cursor_match`, `reward`, `catch_reward` |
| `trial_length` | int32 | `37` | Number of time bins in this trial |
| `bin_size` | float64 | `0.01` | Bin width in seconds |
| `idx_trial_start` | int32 | `0` | Absolute session index of trial start (in bins) |
| `idx_trial_end` | int32 | `36` | Absolute session index of trial end |

### Event index columns (`idx_*`)
Variable-length 1-D int32 arrays with bin indices (relative to trial start) of each event occurrence within the trial. Empty `shape=(0,)` if the event didn't occur.

| Column | Meaning |
|---|---|
| `idx_CPI` | Cursor position indicator events |
| `idx_cursor_update` | Online cursor update bins |
| `idx_led_number` / `values_led_number` | LED state change indices / values |
| `idx_motion` | Motion detected |
| `idx_lick` | Lick events |
| `idx_reward_number` / `values_reward_number` | Reward delivery |
| `idx_ommitted_reward` / `values_ommitted_reward` | Omitted rewards |
| `idx_session_timer` | Session timer ticks |
| `idx_before_camera_trigger` / `values_before_camera_trigger` | Camera trigger |
| `idx_MotSen1_X`, `idx_MotSen1_Y` / `values_MotSen1_X`, `values_MotSen1_Y` | Motion sensor readings (time-varying, length = `trial_length`) |

### Neural data columns (raw) — uppercase prefix matches probe area
| Column | Shape per trial | Meaning |
|---|---|---|
| `MOp_spikes` | `(trial_length, n_MOp_units)` | Raw spike counts, motor cortex |
| `CP_spikes` | `(trial_length, n_CP_units)` | Raw spike counts, caudoputamen |
| `all_spikes` | `(trial_length, n_all_units)` | Spike counts for units not assigned to MOp/CP |
| `MOp_unit_guide` | `(n_MOp_units, 2)` | `[channel, unit_id]` per unit — constant across trials |
| `CP_unit_guide` | `(n_CP_units, 2)` | Same for CP |
| `all_unit_guide` | `(n_all_units, 2)` | Same for unassigned |
| `MOp_chan_best` | `(n_MOp_units,)` | Best channel per unit |
| `CP_chan_best` | `(n_CP_units,)` | Best channel per unit |
| `MOp_kslabel` | `(n_MOp_units,)` | Kilosort label: `"good"` or `"mua"` (object dtype) |
| `CP_kslabel` | `(n_CP_units,)` | Same for CP |

## Preprocessed DataFrame (after `frbci_preprocess`)

Returned by `frbciTools.frbci_preprocess(session)`. Typical shape: ~536 trials × 53 columns. Short ITI trials and bad trials are removed; MUA units are dropped; spike counts are sqrt-transformed and Gaussian-smoothed to produce firing rates.

### Transformations applied
- `trial_name` column is dropped (replaced by boolean `reward` and `catch`)
- Raw uppercase columns (`MOp_spikes`, `CP_spikes`, etc.) are replaced by lowercase versions (`mop_spikes`, `cp_spikes`) after MUA removal
- `*_rates` fields are derived (`sqrt → smooth → float32`)
- PCA projections and BCI-specific signals are added

### New columns after preprocessing

| Column | Shape per trial | Type | Notes |
|---|---|---|---|
| `mop_spikes` | `(T, n_good_mop)` | float64 | MUA-removed, sqrt-transformed MOp spikes |
| `cp_spikes` | `(T, n_good_cp)` | float64 | Same for CP |
| `mop_rates` | `(T, n_good_mop)` | float32 | Smoothed firing rates, MOp |
| `cp_rates` | `(T, n_good_cp)` | float32 | Smoothed firing rates, CP |
| `all_rates` | `(T, n_all)` | float32 | Rates for unassigned units |
| `cp_pca` | `(T, 10)` | float32 | PCA of `cp_rates` (default 10 dims) |
| `mop_pca` | `(T, 10)` | float32 | PCA of `mop_rates` |
| `bci_rate` | `(T, 1)` | float32 | Summed firing rate of BCI-driving units |
| `notbci_rates` | `(T, n_notbci)` | float32 | Non-BCI units in the BCI area |
| `notbci_pca` | `(T, 10)` | float32 | PCA of `notbci_rates` |
| `dls_rates` | `(T, n_dls)` | float32 | Dorsolateral striatum subset |
| `vs_rates` | `(T, n_vs)` | float32 | Ventral striatum subset |
| `dls_notbci_rates` | `(T, n_dls_notbci)` | float32 | DLS units excluding BCI channels |
| `idx_cursor_match` | `(n_cm,)` | int64 | Bin index of cursor match event(s) |
| `idx_reward` | `(n_rew,)` | int64 | Bin index of reward event(s) |
| `idx_catch_cursor_match` | `(n,)` | int64 | Catch trial cursor match |
| `idx_catch_reward` | `(n,)` | int64 | Catch trial reward |
| `reward` | bool | — | Whether this trial was rewarded |
| `catch` | bool | — | Whether this was a catch trial |
| `mop_unit_guide` | `(n_good_mop, 2)` | int32 | Unit guide after MUA removal |
| `cp_unit_guide` | `(n_good_cp, 2)` | int32 | Same for CP |
| `mop_kslabel` / `cp_kslabel` | `(n,)` | object | KS labels (all `"good"` after filtering) |
| `mop_chan_best` / `cp_chan_best` | `(n,)` | int32 | Best channels (after filtering) |

### Typical unit counts (example session M079_2025_09_30_11_30)
- MOp: 226 raw → 115 after MUA removal
- CP: 374 raw → 184 after MUA removal
- BCI: 1 unit, notBCI: 169, DLS: 106, VS: 78

### Key conventions
- `T` = `trial_length` — varies per trial (min ~100, max ~24000 bins at 10 ms)
- All time-varying arrays have shape `(T, n_features)` where `T` matches `trial_length` for that row
- `idx_*` event columns contain bin indices **relative to trial start** (except `idx_trial_start` / `idx_trial_end` which are absolute session indices)
- `pyal.restrict_to_interval()` crops all time-varying fields and adjusts `idx_*` fields accordingly, preserving `idx_trial_start` as absolute
- `pyal.concat_trials(df, field)` vertically stacks the 2-D arrays across all rows → shape `(sum_of_T, n_features)`
- `pyalTools.resample_log_to_pyal(session, df, var)` resamples log data onto the bin grid using `idx_trial_start` for absolute timing

## Neural signal naming (quick reference)

| Field | Meaning |
|---|---|
| `cp_spikes` / `cp_rates` | Caudoputamen (striatum) spike counts / firing rates |
| `mop_spikes` / `mop_rates` | Motor cortex (MOp) spike counts / firing rates |
| `cp_pca` / `mop_pca` | PCA projections of the above |
| `bci_rate` | Summed firing rate of BCI-driving units |
| `notbci_rates` / `notbci_pca` | Non-BCI units in the BCI area |
| `dls_rates` / `vs_rates` | Dorsolateral / ventral striatum subsets |
| `combined_*` | Both areas merged, sorted by channel |

## Within-trial temporal layout (rewarded trial)

Each trial row covers the full trial including all post-CM activity up to (but not including)
the start of the next trial:

```
bin:   0 ─────────── idx_cursor_match ─── idx_reward ─── trial_length
state: [   trial / hold period        ][ CM hold ][ reward / ITI  ]
```

- **`[0, idx_cursor_match)`** — animal is working toward the BCI target (the "trial" / "hold" period). `defs.trial_epoch(trial)` returns this slice.
- **`[idx_cursor_match, idx_reward)`** — cursor is inside the target zone; the animal is holding for reward. This is the **cursor-match (CM) hold period**. `defs.cm_timeseries(trial)` marks these bins `True` (both events must be present; all-False otherwise). Use with `df.apply(defs.cm_timeseries, axis=1)`.
- **`[idx_reward, trial_length)`** — reward is delivered / ITI begins. No longer CM state.
- `idx_*` columns are bin indices **relative to trial start** (except `idx_trial_start` / `idx_trial_end`, which are absolute session indices).

For **non-rewarded trials** (`reward == False`): `idx_cursor_match` may be present (animal briefly entered the zone) but `idx_reward` is absent, so the cursor exit time is unknown. `defs.cm_timeseries()` returns all-False for these trials — they contribute only negative examples to any classifier.
