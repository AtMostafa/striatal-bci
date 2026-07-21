# Copilot Instructions — decorrelation-bci

## Project Overview

Neuroscience research codebase analysing **decorrelation in brain-computer interfaces (BCI)**.
Records simultaneous neural activity from **motor cortex (MOp/M1)** and **striatum (CP)** during a closed-loop BCI task, then studies cross-area dynamics via PCA, CCA, RRR, and decoding.

## Architecture

```
opbci/                  # Installable package (editable install via `uv pip install -e .`)
├── __init__.py         # Re-exports all tools; sets global matplotlib rcParams
├── params.py           # Paths, figure sizes, color palette, seeded RNG
├── config/defs.py      # Analysis constants (BIN_SIZE, epoch functions, windows)
├── tools/              # Core library modules (see below)
└── analysis/           # Jupyter notebooks — one per analysis question
src/                    # Vendored forks (git-ignored): bnd, pyaldata
```

### Key modules in `opbci/tools/`

| Module | Role |
|---|---|
| `dataTools` | `bci_session` class — lazy-loads logs, pyaldata, channel map, config for a session |
| `cacheTools` | `session_cache` decorator — disk-caches a session-based function's output to a pickle in the session dir |
| `frbciTools` | `frbci_preprocess()` — main analysis pipeline; `get_bci_area()` — identifies BCI region |
| `pyalTools` | Extends `pyaldata`: trial conversion, preprocessing, PCA, log resampling |
| `profileTools` | `profile` class — loads session metadata from Excel, filters sessions by criteria |
| `logTools` | Parses BCI log DataFrames, channel maps, BCI config |
| `similarity` | `cca()`, `rrr()`, `procrustes_wrapper()`, `VAF_pc_cc()` |
| `latents` | Subspace alignment indices, cursor-match vs random PCA analysis |
| `behavTools` | Behavioural analysis (lick detection, hold times) |
| `fileTools` | Path utilities; session discovery under `{root}/raw/{animal}/{session}/` |

## Session & Data Conventions

- **Session names**: `M079_2025_09_30_11_30` → `{animal}_{YYYY}_{MM}_{DD}_{HH}_{MM}`
- **Data root**: `/data` (Linux) or `C:\data` (Windows), stored in `params.root`
- **Raw data path**: `params.root / 'raw' / animal / session_name`
- **Profile**: `opbci/config/opbci-profile.xlsx` (git-ignored, auto-downloaded from RDS)
- **Pyaldata files**: `.mat` auto-pickled to `.p` on first load for faster re-use

## Pyaldata DataFrame Structure

The core data format is a **pandas DataFrame** following the [pyaldata](https://github.com/BeNeuroLab/pyaldata) convention: **one row per trial**, with scalar metadata and 2-D numpy arrays for time-varying signals (shape `(trial_length, n_units)`).

### Raw DataFrame (`session.pyal`)

Loaded via `dataTools.bci_session(name).pyal`. Typical shape: ~2200 trials × 37 columns at `bin_size = 0.01` s (10 ms).

#### Scalar / metadata columns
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

#### Event index columns (`idx_*`)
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

#### Neural data columns (raw) — uppercase prefix matches probe area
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

### Preprocessed DataFrame (after `frbci_preprocess`)

Returned by `frbciTools.frbci_preprocess(session)`. Typical shape: ~536 trials × 53 columns. Short ITI trials and bad trials are removed; MUA units are dropped; spike counts are sqrt-transformed and Gaussian-smoothed to produce firing rates.

#### Transformations applied
- `trial_name` column is dropped (replaced by boolean `reward` and `catch`)
- Raw uppercase columns (`MOp_spikes`, `CP_spikes`, etc.) are replaced by lowercase versions (`mop_spikes`, `cp_spikes`) after MUA removal
- `*_rates` fields are derived (`sqrt → smooth → float32`)
- PCA projections and BCI-specific signals are added

#### New columns after preprocessing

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

#### Typical unit counts (example session M079_2025_09_30_11_30)
- MOp: 226 raw → 115 after MUA removal
- CP: 374 raw → 184 after MUA removal
- BCI: 1 unit, notBCI: 169, DLS: 106, VS: 78

#### Key conventions
- `T` = `trial_length` — varies per trial (min ~100, max ~24000 bins at 10 ms)
- All time-varying arrays have shape `(T, n_features)` where `T` matches `trial_length` for that row
- `idx_*` event columns contain bin indices **relative to trial start** (except `idx_trial_start` / `idx_trial_end` which are absolute session indices)
- `pyal.restrict_to_interval()` crops all time-varying fields and adjusts `idx_*` fields accordingly, preserving `idx_trial_start` as absolute
- `pyal.concat_trials(df, field)` vertically stacks the 2-D arrays across all rows → shape `(sum_of_T, n_features)`
- `pyalTools.resample_log_to_pyal(session, df, var)` resamples log data onto the bin grid using `idx_trial_start` for absolute timing

#### Within-trial temporal structure (BCI task)

Each trial row covers the full trial including all post-CM activity up to (but not including) the start of the next trial. The temporal layout within a single rewarded trial is:

```
bin:   0 ─────────── idx_cursor_match ─── idx_reward ─── trial_length
state: [   trial / hold period        ][ CM hold ][ reward / ITI  ]
```

- **`[0, idx_cursor_match)`** — animal is working toward the BCI target (the "trial" or "hold" period). `defs.trial_epoch()` returns this slice.
- **`[idx_cursor_match, idx_reward)`** — cursor is inside the target zone; the animal is holding for reward. This is the **cursor-match (CM) hold period**. `defs.cm_timeseries(trial)` marks these bins `True`.
- **`[idx_reward, trial_length)`** — reward is delivered / ITI begins. No longer CM state.

For **non-rewarded trials** (`reward == False`): `idx_cursor_match` may be present (animal briefly entered the zone) but `idx_reward` is absent, so the cursor exit time is unknown. `defs.cm_timeseries()` returns all-False for these trials — they contribute only negative examples to any classifier.

> **Do not use `idx_reward` as the CM upper bound if you want to label CM bins as `True` right up to reward.**
> **Do not use `trial_length` as the CM upper bound — bins after `idx_reward` belong to the reward/ITI period, not CM.**

## Neural Signal Naming (quick reference)

| Field | Meaning |
|---|---|
| `cp_spikes` / `cp_rates` | Caudoputamen (striatum) spike counts / firing rates |
| `mop_spikes` / `mop_rates` | Motor cortex (MOp) spike counts / firing rates |
| `cp_pca` / `mop_pca` | PCA projections of the above |
| `bci_rate` | Summed firing rate of BCI-driving units |
| `notbci_rates` / `notbci_pca` | Non-BCI units in the BCI area |
| `dls_rates` / `vs_rates` | Dorsolateral / ventral striatum subsets |
| `combined_*` | Both areas merged, sorted by channel |

## Core Data Flow

```
bci_session(name)             # Lazy-loads .pyal, .df (logs), .chmap, .config
    → frbci_preprocess(session)
        1. preprocess_general()   # convert to trials → remove MUA → sqrt → smooth → rates
        2. correct BCI channel changes (session-specific fixes)
        3. PCA on cp_rates, mop_rates
        4. Derive bci_rate, notbci_rates, dls_rates, vs_rates
        5. PCA on notbci_rates
        → Returns enriched pyaldata DataFrame
```

## Patterns for Analysis Notebooks

- **All imports go in the first code cell.** Put every `import` at the top of the notebook in a single first code cell — never scatter imports across later cells. The only exception is an import that *must* live inside a function body (e.g. inside a `joblib`/loky worker, since spawned processes don't inherit notebook state — see below).
- Always import with `import opbci` then access tools via `opbci.dataTools`, `opbci.frbciTools`, etc. (or use the shorthand imports shown in `__init__`).
- Use `pyaldata` (imported as `pyal`) for trial selection, epoch restriction, signal concatenation, and dimensionality reduction.
- Loop over sessions with `profile.get_filt_sessions(animal=..., has_feedback=True, ...)`.
- For multi-session analyses, default to `joblib.Parallel(n_jobs=-1, verbose=5)` + `delayed(worker_fn)`. Worker functions must be self-contained (all imports inside the function body — loky spawns fresh processes that don't inherit notebook state) and return error tuples like `(None, str(e), session_name)` to skip bad sessions. A sequential `try/except` + `tqdm.write()` loop is fine for quick/debug runs.
- **Never construct `profileTools.profile()` inside a joblib worker.** Its constructor overwrites and re-reads the shared local `opbci-profile.xlsx` (copied from RDS) on every call, so parallel workers race on that one file and fail with spurious `Excel file format cannot be determined` / `File is not a zip file` / `Session … not found` errors. Build profile-derived metadata (e.g. `task`, `r_hemi`) **once in the main process** and pass the scalars into the worker as arguments.
- **Lower `n_jobs` when workers load large session data.** Pyaldata `.mat`/`.p` files are multi-GB and logs are read via HDF5 (`pd.read_hdf`) over the `/rds`-backed mount; `n_jobs=-1` (e.g. 32 workers) causes I/O contention (intermittent `Truncated file header` from partial HDF5 reads) and OOM. Use `n_jobs≈5–6` for the data-loading pass. Spurious load failures are nondeterministic (the failing set changes run-to-run) — the tell that they are concurrency artifacts, not corrupt data.
### Canonical multi-session notebook structure

Follow the layout of `opbci/analysis/mo/mo-bcifr-decoding.ipynb` for any analysis that sweeps sessions:

1. **Single-session exploration cell(s) first** — run the analysis on one hand-picked `dataTools.bci_session(...)` to sanity-check the logic before scaling out.
2. **Session-list cell** — `session_list, _ = profile.get_session_list(task=..., ...)` (filter on `task`).
3. **Worker cell** — a self-contained `def _worker(session_name, ...)`: all imports inside the body, wrapped in `try/except` that returns `(key, value, session_name)` on success and `(None, str(e), session_name)` on failure. `key` is whatever you later split the results on (e.g. `bci_area`).
4. **Run + unpack cell** — `results = Parallel(n_jobs=5)(delayed(_worker)(s, ...) for s in session_list)`, then a plain loop that skips `key is None` with `tqdm.write(...)` and appends the rest into per-group lists:
   ```python
   for key, val, name in results:
       if key is None:
           tqdm.write(f"Error processing session {name}: {val}")
           continue
       (str_list if 'cp' in key.lower() else m1_list).append(val)
   ```
5. **Plot cell** — consumes the collected lists (plot functions take `ax`; see plotting conventions above).

- **Don't define one-off helper functions inside a notebook.** Build per-trial array transforms *inline* with the repo's list-comprehension idiom over `df[field].values` (the same way the workers build `X` / `Y` / `groups`), e.g.
  ```python
  win = int(0.5 / df['bin_size'].iloc[0])
  X = np.concatenate([s[: len(s)//win*win].reshape(-1, win*s.shape[1])
                      for s in df[field].values if len(s) >= win])
  ```
  If a transform is genuinely reusable across notebooks, promote it to a **tools module** as a pure-array function plus a DataFrame-level wrapper — the `dataTools.add_history` / `add_history_to_pyaldata` pattern — never as a notebook-level global. A module function is also loky-safe (workers just import it) without copying an inner `def` into every worker.

- Save figures to `params.figPath` (= `opbci/pdfs/`) as PDF at 600 dpi.
- Use `params.colors.color_cycle` for consistent plot colours.
- **Never hardcode font specifics or any sizes** (e.g. `fontsize=8`, `figsize=(8,4)`). Rely on the global `matplotlib` rcParams set in `opbci/__init__.py` and `params.py` for consistent styling.
- **Plot functions always take `ax` as a required first argument** (`def plot_x(ax, ...)`); the caller creates the figure/axes. Never create the axes inside the plot function.
- **Never use `alpha < 1`** in plots — distinguish overlapping elements by colour, marker, or z-order instead.

## Development Setup

```bash
uv venv && source .venv/bin/activate
uv pip install -e .           # editable install of opbci + deps (pyaldata, bnd from GitHub)
```

Dependencies: Python ≥ 3.13, numpy, pandas, scipy, scikit-learn, matplotlib, pyaldata (`AtMostafa/pyaldata`), bnd (`AtMostafa/bnd`) — both pulled from GitHub on the default branch (see `pyproject.toml`).

## Important Gotchas

- `src/` is **git-ignored** — it contains local vendored copies of `bnd` and `pyaldata`; the actual deps are installed from the `AtMostafa` GitHub forks via pip.
- `opbci-profile.xlsx` is git-ignored and fetched from RDS on first use by `profileTools.profile()`.
- Some sessions have **mid-session BCI channel changes** handled by hardcoded corrections in `frbciTools.change_bci_channels()`.
- `frbci_preprocess()` (and any `@session_cache`-decorated function) disk-caches its result to a pickle in the session dir; the cache is invalidated automatically if the call params or the function source change. To override per-call: pass `force_recompute=True` to ignore the existing cache and rewrite it, or `no_cache=True` to skip the cache entirely (no read, no write).
- Two separate seeded RNGs exist: `params.rng` (seed 54321) for general use (the default), and `defs.rng` (seed 12345), a shared module-level instance used for reproducible subsampling/shuffling in `similarity`, `dataTools`, and `lstm`. Note `defs.rng` is stateful and shared, so its draws depend on call order across those modules.
- `defs.trial_epoch()` returns everything in a trial *up to* cursor match (not including post-match).
- `defs.cm_timeseries(trial)` returns a boolean array marking the **cursor-match hold period** (`[idx_cursor_match, idx_reward)`) as `True`. Both events must be present; returns all-False otherwise. Use with `df.apply(defs.cm_timeseries, axis=1)`.
- `defs.random_epoch(win_len)` is a **factory** — it returns an epoch function suitable for `pyal.restrict_to_interval(..., epoch_fun=defs.random_epoch(cm_win_len))`. It draws a uniformly random start position from `params.rng` so results are reproducible.
- When classifying CM vs non-CM bins: **include all non-catch trials** (not just rewarded ones). Rewarded trials supply positive CM labels; non-rewarded trials (`reward == False`) contribute all-False rows and serve as additional negative examples. Filtering to `reward == False` only would leave zero positive examples.
- `LogisticRegression(l1_ratio=...)` — `l1_ratio` only applies with `penalty='elasticnet'`; it is silently ignored with the default `penalty='l2'`. Omit it unless using elasticnet.
- **PCA `svd_solver` for controls and null distributions: always use `'auto'`, never `'full'`.** Null/permutation loops refit PCA hundreds of times and dominate per-session runtime (e.g. ~93% of the cost in `latents.compute_within_session_drift`). Because the alignment index (and most control metrics) only read the top `n_components`, `PCA(n_components, svd_solver='auto')` — which selects randomized truncated SVD on large matrices — is 5–10× faster and numerically equivalent for the retained components. Reserve `svd_solver='full'` for the single observed/primary fit where an exact, fully-reproducible decomposition is wanted. Reference: `latents.compute_within_session_drift` fits the observed subspaces with `'full'` and the null loop with `'auto'`.
- **Three distinct bin sizes exist — never conflate them:**
  | Source | How to access | Units | Typical value | Meaning |
  |---|---|---|---|---|
  | BCI config | `session.config['BinSize']` | ms (int) | e.g. 30 | Online BCI state-update interval |
  | Session property | `session.bin_size` | seconds | e.g. 0.030 | Same as above, converted — the behavioral/log sampling rate |
  | Pyaldata DataFrame | `df['bin_size'][0]` | seconds | 0.01 (raw) or `defs.BIN_SIZE` after `combine_time_bins` | Neural spike-count binning |
  `session.bin_size` and `session.config['BinSize']` represent the same interval in different units. `df['bin_size'][0]` is the neural binning and is independent — use `defs.BIN_SIZE` as the canonical analysis bin after resampling.
