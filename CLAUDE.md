# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository. It is the single source of conventions, DataFrame schemas, gotchas, and analysis patterns — read the relevant section before doing non-trivial work.

## Project

Neuroscience research codebase analysing **decorrelation in brain-computer interfaces (BCI)**. Records simultaneous neural activity from **motor cortex (MOp/M1)** and **striatum (CP)** during a closed-loop BCI task, then studies cross-area dynamics via PCA, CCA, RRR, and decoding.

## RDS is off-limits (read this first)

`params.rds` (`/rds` on Linux, `X:\live` on Windows) is the lab's **shared network storage** and
holds the only copy of the raw recordings and the master profile workbook. It is not a working
directory and it has no undo.

**Never run code, commands, scripts or checks that touch RDS.** Concretely, do not:

- write, move, rename or delete anything under `/rds` (or `X:\live`) — under any circumstance;
- run `bnd up` / `bnd dl`, or `opbci/config/mo-refresh-pyaldata.py`, which upload to and
  re-download from RDS. Those are the user's to run, never Claude's — not even with `--dry-run`;
- list, stat, glob, `du`, `find` or otherwise crawl `/rds` to "check what's there";
- point any analysis, notebook or `session_cache` output at an RDS path.

Everything Claude needs is local: session data lives under `params.root` (`/data`), figures under
`params.figPath`. Work from those. If a task appears to require RDS, stop and say so instead of
touching it — the user runs those steps.

Two library paths reach RDS on their own, so watch for them:

- `profileTools.profile()`, `get_session_row()` and `get_trim()` re-copy the master
  `opbci-profile.xlsx` from RDS on every construction. This is a read-only mirror and is the one
  tolerated exception, since the whole session-filtering layer depends on it — but keep the calls
  to a minimum (build profile-derived metadata once, pass scalars around; see "Notebook patterns").
  To stay fully off RDS, pass a non-existent `rds_path` (`profile(rds_path='/no-rds')`): the
  download silently no-ops and the local `opbci/config/opbci-profile.xlsx` is used as-is.
- `driver.py check` prints `params.rds.exists()`, a bare mount check. Harmless, but it is the only
  RDS access in the skill — nothing else in `/run-decorrelation-bci` reads it.

**Never edit the profile workbook on RDS.** Local edits to `opbci/config/opbci-profile.xlsx` are
also pointless — the next `profile()` overwrites them from the master. Profile edits (including
`start_s` / `end_s` trims) are made by the user in the master workbook.

## Development setup

Uses `uv` (recommended) on Python ≥ 3.13:

```bash
uv venv && source .venv/bin/activate
uv pip install -e .                       # editable install of opbci
uv sync                                   # sync env to pyproject.toml
uv sync --upgrade-package pyaldata        # update a single package
```

Core dependencies: numpy, pandas, scipy, scikit-learn, matplotlib. Two are pulled from GitHub (see `pyproject.toml`): `pyaldata` (`AtMostafa/pyaldata`) and `bnd` (`AtMostafa/bnd`), both tracking the default branch. The `src/` directory contains local vendored copies but is git-ignored — the installed versions come from GitHub.

No automated test or lint commands are configured; this is a research/notebook codebase.

## Architecture

```
opbci/                  # Installable package
├── __init__.py         # Re-exports all tools; sets global matplotlib rcParams
├── params.py           # Paths, figure sizes, colors, seeded RNG (seed 54321)
├── config/defs.py      # Analysis constants (BIN_SIZE, epoch functions, windows)
├── tools/              # Core library modules
└── analysis/           # Jupyter notebooks — one per analysis question
src/                    # Vendored forks (git-ignored): bnd, pyaldata
```

Notebook entry point: `import opbci`, then access tools as `opbci.dataTools`, `opbci.frbciTools`, etc.

### Core data flow

```
bci_session(name)                  # lazy-loads .pyal, .df (logs), .chmap, .config
    → frbci_preprocess(session)    # main pipeline in opbci.frbciTools
        1. preprocess_general()    # trials → drop MUA → sqrt → smooth → rates
        2. correct BCI channel changes (session-specific fixes)
        3. PCA on cp_rates, mop_rates
        4. derive bci_rate, notbci_rates, dls_rates, vs_rates
        5. PCA on notbci_rates
        → enriched pyaldata DataFrame (one row per trial)
```

### Key modules in `opbci/tools/`

| Module | Role |
|---|---|
| `dataTools` | `bci_session` class — lazy-loads logs, pyaldata, channel map, config |
| `cacheTools` | `session_cache` decorator — disk-caches a session-based function's output to a pickle in the session dir |
| `frbciTools` | `frbci_preprocess()` main pipeline; `get_bci_area()` |
| `perfTools` | Behavioural performance: `session_control()` — working-vs-rest cursor-entry rate ratio pooled over threshold blocks (BCI control β₀ and its within-session slope β₁) |
| `pyalTools` | Extends pyaldata: trial conversion, preprocessing, PCA, log resampling |
| `profileTools` | `profile` class — session metadata from Excel; `get_filt_sessions()`. FR session lists go through `defs.get_fr_sessions` |
| `logTools` | Parses BCI log DataFrames, channel maps, BCI config |
| `similarity` | `cca()`, `rrr()`, `procrustes_wrapper()`, `VAF_pc_cc()` |
| `latents` | Subspace alignment indices, cursor-match vs random PCA |
| `behavTools` | Lick detection, hold times |
| `fileTools` | Session discovery under `{root}/raw/{animal}/{session}/` |

## Session and data conventions

- Session names: `M079_2025_09_30_11_30` → `{animal}_{YYYY}_{MM}_{DD}_{HH}_{MM}`.
- Data root: `/data` (Linux) or `C:\data` (Windows) — exposed as `params.root`.
- Raw path: `params.root / 'raw' / animal / session_name`.
- `opbci/config/opbci-profile.xlsx` is git-ignored and auto-fetched (read-only) from RDS by
  `profileTools.profile()`. Never write to either copy — see "RDS is off-limits" above.
- Pyaldata `.mat` files are auto-pickled to `.p` on first load.

## Session types — pick the right ones (read before any multi-session analysis)

The rig ran **three different experiments**. The profile's `task` field is the only
reliable discriminator, and it decides which preprocessing works:

| Type | `task` | Channel map | Preprocess |
|---|---|---|---|
| **FR-BCI** | `*-fr-bci` (e.g. `str-fr-bci`, `m1-fr-bci`) | has `BCI` key | `frbci_preprocess` **and** `preprocess_general` |
| **RRR** | `m1-str-rrr` | **no** `BCI` key | `preprocess_general` **only** |
| **legacy** | `*-cca` | — | none: superseded format, unreadable |

- Most current analyses are **FR**. `frbci_preprocess` is FR-only — it needs
  `session.chmap['BCI']` and raises **`KeyError: 'BCI'`** on an RRR session.
- Some analyses are **RRR** (`ce-rrr-*`, `mo-rrr-*`).
- Analyses that work on **both** are the ones built on `pyalTools.preprocess_general` — the
  shared entry point (and the more common one in `opbci/analysis/`). It gives
  `mop_rates` / `cp_rates` / `all_rates` and omits the BCI-derived fields.
- Legacy `cca` sessions fail even `preprocess_general` with a bare `KeyError: 0`.

**Filter on `task`, never on `animal` alone.** Several animals ran more than one *type* of
session, so an animal filter silently mixes them and the non-FR ones crash
`frbci_preprocess`. `has_feedback=True` is **not** an FR filter either (it returns RRR
sessions too). Some FR animals also switch the BCI between striatum and M1 across days, so
the BCI area comes from the channel map (`frbciTools.get_bci_area`), not the task name.

### Standard FR session list — always use `defs.get_fr_sessions`

**Every FR-BCI session list must come from `defs.get_fr_sessions`** (`opbci/config/defs.py`).
Never build one by hand with `profile.get_session_list` / `get_filt_sessions` and a `*-fr-bci`
task, and never copy the filter kwargs into a notebook.

```python
from opbci import defs, profileTools
profile = profileTools.profile()

session_list, data_dict = defs.get_fr_sessions(profile)          # str-fr-bci + m1-fr-bci
str_list, str_dict = defs.get_fr_sessions(profile, 'str')        # str-fr-bci only
m1_list, m1_dict = defs.get_fr_sessions(profile, 'm1')           # m1-fr-bci only
session_list, _ = defs.get_fr_sessions(profile, has_prelick=True)  # extra criterion on top
```

- The standard filter is `defs.FR_FILTER`: `has_feedback=True, spikeglx_crashed=False,
  good_lickometer=True, is_bad=False`. `defs.FR_TASKS` maps `'str'` / `'m1'` to the task
  names, and the task match is exact.
- It returns `(session_list, data_dict)`, the same pair as `profile.get_session_list`
  (`data_dict`: animal → sessions). Per-animal lists come from `data_dict[animal]`.
- Pass keyword overrides **only** for a real extra criterion (e.g. `has_prelick=True`). A
  value of `None` drops a standard filter. Do this only when the analysis needs every FR
  session (e.g. `config/mo-refresh-pyaldata.py`), never to quietly loosen an analysis.
- `profile` is passed in, so importing `defs` never reads the profile. Build it once in the
  main process.
- `area` is the **task** label. The per-session BCI area still comes from the channel map
  (`frbciTools.get_bci_area`).

RRR has no standard helper yet. Select it on `task` directly:

```python
session_list, data_dict = profile.get_session_list(task='m1-str-rrr', ...)  # RRR
```

Animals and sessions are added continuously — never hardcode their names. For the current
inventory and the up-to-date list of mixed-type animals, run:

```bash
uv run .claude/skills/run-decorrelation-bci/driver.py check
```

The `/run-decorrelation-bci` skill drives all of this headlessly and picks the pipeline for
you (`.claude/skills/run-decorrelation-bci/driver.py`).

## Pyaldata DataFrame (the core data format)

The core data format is a **pandas DataFrame** following the [pyaldata](https://github.com/BeNeuroLab/pyaldata)
convention: **one row per trial**, with scalar metadata and 2-D numpy arrays of shape
`(trial_length, n_features)` for time-varying signals. `pyal.concat_trials(df, field)` stacks
across rows; `pyal.restrict_to_interval()` crops time-varying fields and adjusts `idx_*` accordingly.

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

### Neural signal naming (quick reference)

| Field | Meaning |
|---|---|
| `cp_spikes` / `cp_rates` | Caudoputamen (striatum) spike counts / firing rates |
| `mop_spikes` / `mop_rates` | Motor cortex (MOp) spike counts / firing rates |
| `cp_pca` / `mop_pca` | PCA projections of the above |
| `bci_rate` | Summed firing rate of BCI-driving units |
| `notbci_rates` / `notbci_pca` | Non-BCI units in the BCI area |
| `dls_rates` / `vs_rates` | Dorsolateral / ventral striatum subsets |
| `combined_*` | Both areas merged, sorted by channel |

### Within-trial temporal layout (rewarded trial)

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

## Code style

- **Never use single-letter variable names** (`r`, `sr`, `x`, `n`, etc.), excluding in loop counters, comprehensions, and lambda args. Use descriptive names instead.
- Use `snake_case`, with **at most two underscores** per name — prefer a single word where one clearly suffices.

## Important gotchas

- **Three distinct bin sizes — never conflate**:
  - `session.config['BinSize']` — BCI online state-update interval (ms, int).
  - `session.bin_size` — same interval, in seconds (the behavioral/log sampling rate).
  - `df['bin_size'][0]` — neural binning (0.01 s raw; `defs.BIN_SIZE` = 0.03 s only after running `combine_time_bins`). This is independent of the two above — use `defs.BIN_SIZE` as the canonical analysis bin after resampling.
- Some sessions have mid-session BCI channel changes corrected in `frbciTools.change_bci_channels()`.
- **Session trimming (`start_s` / `end_s` profile columns).** When part of a session is unusable (rig fault, animal disengaged), record the usable window in the profile: `start_s` and `end_s`, in **absolute seconds**, blank = no bound on that side. `pyalTools.convert_pyal_to_trial_df` applies it on every load, so all downstream analysis inherits it. Details that bite:
  - `t = 0` is the **first sync rising edge** — the shared zero of the neural bin grid and the rezeroed log, so trial time is `idx_trial_start * df['bin_size'][0]`.
  - **Read trim times off a plot built with `df['bin_size'][0]` (0.01 s), not `session.bin_size`.** Several notebooks plot `idx_trial_end * session.bin_size`, which is the BCI update interval — times read off those axes are wrong by 2–5×. `analysis/ce/fr-session-quality.py` gets it right.
  - Only trials lying **fully inside** the window survive, so a trim can discard up to a trial-length (~4 min) more than asked at each edge. The emitted warning reports the *realised* window.
  - Pass `apply_trim=False` to `convert_pyal_to_trial_df` / `preprocess_general` to see the whole session — which is what you need when deciding a trim in the first place.
  - Trimming resets the pandas index but deliberately leaves `idx_trial_start` / `idx_trial_end` **absolute** (so logs still align) and does **not** renumber `trial_id` (so trials stay traceable to the untrimmed session).
- `frbci_preprocess()` (and any `@session_cache`-decorated function) disk-caches its result to a pickle in the session dir; the cache is invalidated automatically if the call params, the function source, **or the session's profile row** change. That last one is what stops an edited `start_s`/`end_s` trim from being masked by a stale pickle — but it also means back-filling any profile cell for a session (e.g. `n_rewards`) invalidates its caches. To override per-call: pass `force_recompute=True` to ignore the existing cache and rewrite it, or `no_cache=True` to skip the cache entirely (no read, no write).
- **Write a new session score as one `@session_cache` function holding the whole computation.** The cache hashes only the decorated function's own source, so an edit to a helper it calls (a `compute_*` body, a `*_df` function) does **not** invalidate it, and stale pickles go on being served silently until someone remembers `force_recompute=True`. Put the main code inside the cached function itself, so any change to the score reruns it on the next call. Example: `perfTools.threshold_trend_score`. Only generic, stable building blocks (`get_fr_threshold`, `convert_pyal_to_trial_df`, ...) stay outside. Older scores (`session_control`, `fr_ramping_score`, `frbci_manifold_contribution_score`) still use the wrapper-plus-helper split and need `force_recompute=True` after their helpers are edited.
- Two seeded RNGs: `params.rng` (seed 54321) for general randomness (the default), and `defs.rng` (seed 12345), a shared module-level instance used for reproducible subsampling/shuffling in `similarity`, `dataTools`, and `lstm`. Note `defs.rng` is **stateful and shared**, so its draws depend on call order across those modules.
- `defs.random_epoch(win_len)` is a **factory** returning an epoch function (suitable for `pyal.restrict_to_interval(..., epoch_fun=defs.random_epoch(win_len))`); it draws a uniformly random start from `params.rng`, so results are reproducible.
- **PCA solver for controls/nulls: use `svd_solver='auto'`, never `'full'`.** Control analyses and null-distribution loops refit PCA hundreds of times and dominate runtime; since only the top `n_components` are used, `PCA(n_components, svd_solver='auto')` (fast truncated SVD on large matrices) is far quicker and numerically equivalent for the retained components. Keep `svd_solver='full'` only for the single observed/primary fit where an exact decomposition matters. Pattern: `latents.compute_within_session_drift` — observed fit `'full'`, null loop `'auto'`.
- `LogisticRegression(l1_ratio=...)` — `l1_ratio` only applies with `penalty='elasticnet'`; it is silently ignored with the default `penalty='l2'`. Omit it unless using elasticnet.
- CM vs non-CM classification: include all **non-catch** trials (not only rewarded). Non-rewarded trials supply additional negative examples; filtering to `reward == False` only would yield zero positives.
- Do not use `idx_reward` or `trial_length` as the CM upper bound — `idx_reward` defines the exclusive end; bins after it are reward/ITI, not CM.
- **Never infer a session's reward count from the profile's `n_rewards` column.** Always count from
  the dataframe instead: `int(df['reward'].sum())` after `preprocess_general`/`frbci_preprocess`
  (or `df['idx_cursor_match'].map(len).gt(0).sum()` for cursor-match count). The profile column can
  go stale relative to the actual trimmed/preprocessed session; the dataframe is the source of
  truth. This also means the reward count is only known after loading and preprocessing the
  session — don't use it as a cheap pre-filter before loading.

## Plotting conventions

> Full conventions live in the `/plotting` skill (`.claude/skills/plotting/SKILL.md`). Read it before writing plotting code. Summary:

- Global matplotlib rcParams are set in `opbci/__init__.py`. **Do not hardcode `fontsize=...`** — it is an rcParam. **Never call `plt.style.use()`**: it clobbers the package style.
- `figsize` **is** free to pass per figure (`figure.figsize` is deliberately not an rcParam here).
- Backend defaults to `PDF`. Save with `plt.savefig(params.figPath / 'name.pdf', dpi=600, bbox_inches='tight')`, then `plt.show()`.
- Use `params.colors.color_cycle[i]` for the palette; colour follows the entity, not its rank.
- **Plot functions always take `ax` as a required first argument** (`def plot_x(ax, ...)`); the caller creates the figure/axes. Do not create axes inside the plot function.
- **Any figure saved to `params.figPath` must use `alpha=1`** — separate overlapping elements by colour, marker or `zorder`. The only exception is genuinely overlapping distributions (histograms, violin bodies), where opacity is load-bearing.
- Plot-time randomness (jitter, subsampling) uses the seeded `params.rng`, never bare `np.random`.
- `fig.tight_layout()` immediately before saving.

## Notebook patterns

- **All imports go in the first code cell** — never scatter imports across later cells. The only exception is an import that must live inside a function body (e.g. a `joblib`/loky worker, since spawned processes don't inherit notebook state).
- Iterate FR sessions **only** via `defs.get_fr_sessions(profile, ...)` (see "Standard FR session list" above), and RRR via `profile.get_session_list(task='m1-str-rrr', ...)`. Never filter on `animal` or `has_feedback` alone, or you will mix session types and crash `frbci_preprocess`.
- For multi-session analyses, default to `joblib.Parallel(n_jobs=-1, verbose=5)` + `delayed(worker_fn)`. The worker function must be self-contained (import all modules internally — loky spawns fresh processes that don't inherit notebook state) and return error tuples like `(None, str(e), session_name)` to skip bad sessions gracefully. A sequential `try/except` + `tqdm.write()` loop is fine for quick/debug runs.
- **Constructing `profileTools.profile()` inside a joblib worker is safe, but wasteful.** It used to corrupt the shared local `opbci-profile.xlsx` — the constructor overwrote it in place from RDS, so parallel workers raced and failed with spurious `Excel file format cannot be determined` / `File is not a zip file` / `Truncated file header` errors. `download_profile_from_rds` now copies to a temp file and swaps it in with `os.replace`, so readers only ever see a complete workbook (verified: 300/300 concurrent reads succeed, versus 40/300 with the old in-place copy). Preprocessing itself now reads the profile from workers, so the old prohibition could not hold anyway. What remains is a **performance** point: each construction re-parses the workbook, and re-copies it whenever the RDS master has changed. Still build profile-derived metadata (e.g. `task`, `r_hemi`) **once in the main process** and pass the scalars in, but a lookup in a worker is no longer a correctness bug.
- Reading a session's metadata without a profile object: `profileTools.get_session_row(name)` (whole row, `None` if unavailable) and `profileTools.get_trim(name)` (the `start_s`/`end_s` pair). Both refresh (read-only) from RDS on every call, so an edit to the master is picked up immediately; the copy itself is skipped when the master is unchanged, which keeps them at ~0.05 s instead of ~4 s. That copy is the only RDS access Claude may make — see "RDS is off-limits" above.
- **Lower `n_jobs` when workers load large session data.** Pyaldata `.mat`/`.p` files are multi-GB and logs are read via HDF5 (`pd.read_hdf`) over the `/rds`-backed mount; running `n_jobs=-1` (e.g. 32 workers) causes I/O contention (intermittent `Truncated file header` from partial HDF5 reads) and OOM. Use `n_jobs≈5–6` for the data-loading pass. Spurious load failures are nondeterministic (the failing set changes run-to-run) — that's the tell they're concurrency artifacts, not corrupt data.

### Canonical multi-session notebook structure

Follow the layout of `opbci/analysis/mo/mo-bcifr-decoding.ipynb` for any analysis that sweeps sessions:

1. **Single-session exploration cell(s) first** — run the analysis on one hand-picked `dataTools.bci_session(...)` to sanity-check the logic before scaling out.
2. **Session-list cell** — `session_list, data_dict = defs.get_fr_sessions(profile)` (or `'str'` / `'m1'` for a single area). Never write out the filter kwargs.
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
