# AGENTS.md

This file provides guidance to AI coding agents when working with code in this repository. It is the single source of conventions, gotchas, and analysis patterns — read the relevant section before doing non-trivial work.

Additional always-on project rules live under `.agents/rules/`:
- `.agents/rules/pyaldata-schema.md` — full raw and preprocessed pyaldata DataFrame schemas, signal naming, and within-trial temporal layout.
- `.agents/rules/notebooks-and-plotting.md` — plotting conventions summary, notebook patterns, and canonical multi-session notebook structure.

## Project

Neuroscience research codebase analysing **decorrelation in brain-computer interfaces (BCI)**. Records simultaneous neural activity from **motor cortex (MOp/M1)** and **striatum (CP)** during a closed-loop BCI task, then studies cross-area dynamics via PCA, CCA, RRR, and decoding.

## RDS is off-limits (read this first)

`params.rds` (`/rds` on Linux, `X:\live` on Windows) is the lab's **shared network storage** and
holds the only copy of the raw recordings and the master profile workbook. It is not a working
directory and it has no undo.

**Never run code, commands, scripts or checks that touch RDS.** Concretely, do not:

- write, move, rename or delete anything under `/rds` (or `X:\live`) — under any circumstance;
- run `bnd up` / `bnd dl`, or `opbci/config/mo-refresh-pyaldata.py`, which upload to and
  re-download from RDS. Those are the user's to run, never the agent's — not even with `--dry-run`;
- list, stat, glob, `du`, `find` or otherwise crawl `/rds` to "check what's there";
- point any analysis, notebook or `session_cache` output at an RDS path.

Everything the agent needs is local: session data lives under `params.root` (`/data`), figures under
`params.figPath`. Work from those. If a task appears to require RDS, stop and say so instead of
touching it — the user runs those steps.

Two library paths reach RDS on their own, so watch for them:

- `profileTools.profile()`, `get_session_row()` and `get_trim()` re-copy the master
  `opbci-profile.xlsx` from RDS on every construction. This is a read-only mirror and is the one
  tolerated exception, since the whole session-filtering layer depends on it — but keep the calls
  to a minimum (build profile-derived metadata once, pass scalars around; see "Notebook patterns"
  in `.agents/rules/notebooks-and-plotting.md`).
  To stay fully off RDS, pass a non-existent `rds_path` (`profile(rds_path='/no-rds')`): the
  download silently no-ops and the local `opbci/config/opbci-profile.xlsx` is used as-is.
- `driver.py check` prints `params.rds.exists()`, a bare mount check. Harmless, but it is the only
  RDS access in the skill — nothing else in `run-decorrelation-bci` reads it.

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
uv run .agents/skills/run-decorrelation-bci/scripts/driver.py check
```

The `run-decorrelation-bci` skill drives all of this headlessly and picks the pipeline for
you (`.agents/skills/run-decorrelation-bci/scripts/driver.py`).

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
- **Always use `params.rng` for randomness.** Never create ad-hoc generators with `np.random.default_rng(...)`, `zlib.crc32(...)` session-name hashing, or bare `np.random.*` calls — use `params.rng` (seed 54321) directly everywhere (tools, workers, notebooks, plots). Note: older modules (`similarity`, `dataTools`, `lstm`) still use `defs.rng` (seed 12345), which is also a shared module-level instance; don't introduce new uses of `defs.rng`.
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
