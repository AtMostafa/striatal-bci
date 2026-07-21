# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

> Detailed conventions, DataFrame schemas, gotchas, and analysis patterns live in `.github/copilot-instructions.md`. Read that file before doing non-trivial work; this file is the short index.

## Project

Neuroscience research codebase analysing **decorrelation in brain-computer interfaces (BCI)**. Records simultaneous neural activity from **motor cortex (MOp/M1)** and **striatum (CP)** during a closed-loop BCI task, then studies cross-area dynamics via PCA, CCA, RRR, and decoding.

## Development setup

Uses `uv` (recommended) on Python ≥ 3.13:

```bash
uv venv && source .venv/bin/activate
uv pip install -e .                       # editable install of opbci
uv sync                                   # sync env to pyproject.toml
uv sync --upgrade-package pyaldata        # update a single package
```

Two key dependencies are pulled from GitHub (see `pyproject.toml`): `pyaldata` (`AtMostafa/pyaldata`) and `bnd` (`AtMostafa/bnd`), both tracking the default branch. The `src/` directory contains local vendored copies but is git-ignored — the installed versions come from GitHub.

No automated test or lint commands are configured; this is a research/notebook codebase.

## Architecture

```
opbci/                  # Installable package
├── __init__.py         # Re-exports all tools; sets global matplotlib rcParams
├── params.py           # Paths, figure sizes, colors, seeded RNG (seed 54321)
├── config/defs.py      # Analysis constants (BIN_SIZE, epoch functions, windows)
├── tools/              # Core library modules
└── analysis/           # Jupyter notebooks — one per analysis question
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
| `frbciTools` | `frbci_preprocess()` main pipeline; `get_bci_area()` |
| `pyalTools` | Extends pyaldata: trial conversion, preprocessing, PCA, log resampling |
| `profileTools` | `profile` class — session metadata from Excel; `get_filt_sessions()` |
| `logTools` | Parses BCI log DataFrames, channel maps, BCI config |
| `similarity` | `cca()`, `rrr()`, `procrustes_wrapper()`, `VAF_pc_cc()` |
| `latents` | Subspace alignment indices, cursor-match vs random PCA |
| `behavTools` | Lick detection, hold times |
| `fileTools` | Session discovery under `{root}/raw/{animal}/{session}/` |

## Session and data conventions

- Session names: `M079_2025_09_30_11_30` → `{animal}_{YYYY}_{MM}_{DD}_{HH}_{MM}`.
- Data root: `/data` (Linux) or `C:\data` (Windows) — exposed as `params.root`.
- Raw path: `params.root / 'raw' / animal / session_name`.
- `opbci/config/opbci-profile.xlsx` is git-ignored and auto-fetched from RDS by `profileTools.profile()`.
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

```python
prof.get_filt_sessions(task='str-fr-bci')                    # one FR variant
prof.get_filt_sessions(task='m1-str-rrr')                    # RRR
prof.get_filt_sessions(task='str-fr-bci', animal=my_animal)  # combine; don't rely on animal
```

Animals and sessions are added continuously — never hardcode their names. For the current
inventory and the up-to-date list of mixed-type animals, run:

```bash
uv run .claude/skills/run-decorrelation-bci/driver.py check
```

The `/run-decorrelation-bci` skill drives all of this headlessly and picks the pipeline for
you (`.claude/skills/run-decorrelation-bci/driver.py`).

## Pyaldata DataFrame (the core data format)

One row per trial; scalar metadata + 2-D numpy arrays of shape `(trial_length, n_features)` for time-varying signals. `pyal.concat_trials(df, field)` stacks across rows; `pyal.restrict_to_interval()` crops time-varying fields and adjusts `idx_*` accordingly. See `.github/copilot-instructions.md` for full column schemas (raw and post-`frbci_preprocess`).

### Within-trial temporal layout (rewarded trial)

```
bin:   0 ─────────── idx_cursor_match ─── idx_reward ─── trial_length
state: [   trial / hold period        ][ CM hold ][ reward / ITI  ]
```

- `defs.trial_epoch(trial)` → slice `[0, idx_cursor_match)`.
- `defs.cm_timeseries(trial)` → boolean array `True` on `[idx_cursor_match, idx_reward)`; all-False if either event missing.
- `idx_*` columns are bin indices **relative to trial start** (except `idx_trial_start`/`idx_trial_end`, which are absolute session indices).

## Important gotchas

- **Three distinct bin sizes — never conflate**:
  - `session.config['BinSize']` — BCI online state-update interval (ms, int).
  - `session.bin_size` — same as above, in seconds.
  - `df['bin_size'][0]` — neural binning (0.01 s raw; `defs.BIN_SIZE` = 0.03 s only after running `combine_time_bins`).
- Some sessions have mid-session BCI channel changes corrected in `frbciTools.change_bci_channels()`.
- Two seeded RNGs: `params.rng` (seed 54321) for general randomness (the default), and `defs.rng` (seed 12345), a shared instance used for reproducible subsampling/shuffling in `similarity`, `dataTools`, and `lstm`.
- `defs.random_epoch(win_len)` is a **factory** returning an epoch function; uses `params.rng`.
- **PCA solver for controls/nulls: use `svd_solver='auto'`, never `'full'`.** Control analyses and null-distribution loops refit PCA hundreds of times and dominate runtime; since only the top `n_components` are used, `PCA(n_components, svd_solver='auto')` (fast truncated SVD on large matrices) is far quicker and numerically equivalent for the retained components. Keep `svd_solver='full'` only for the single observed/primary fit where an exact decomposition matters. Pattern: `latents.compute_within_session_drift` — observed fit `'full'`, null loop `'auto'`.
- CM vs non-CM classification: include all **non-catch** trials (not only rewarded). Non-rewarded trials supply additional negative examples; filtering to `reward == False` only would yield zero positives.
- Do not use `idx_reward` or `trial_length` as the CM upper bound — `idx_reward` defines the exclusive end; bins after it are reward/ITI, not CM.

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
- Iterate sessions via `profile.get_filt_sessions(task='str-fr-bci', ...)` — **filter on `task`**, not on `animal` or `has_feedback`, or you will mix session types and crash `frbci_preprocess`. See "Session types" above.
- For multi-session analyses, default to `joblib.Parallel(n_jobs=-1, verbose=5)` + `delayed(worker_fn)`. The worker function must be self-contained (import all modules internally — loky spawns fresh processes that don't inherit notebook state) and return error tuples like `(None, str(e), session_name)` to skip bad sessions gracefully. A sequential `try/except` + `tqdm.write()` loop is fine for quick/debug runs.
- **Canonical multi-session layout**: single-session exploration cell → session-list cell → self-contained worker cell → `Parallel` run+unpack cell (skip `key is None` with `tqdm.write`) → plot cell. Model it on `opbci/analysis/mo/mo-bcifr-decoding.ipynb`.
- **Don't define one-off helper functions inside a notebook.** Write per-trial array transforms inline with the repo's `np.concatenate([... for arr in df[field].values ...])` idiom; if a transform is genuinely reusable, promote it to a tools module as a pure-array fn + DataFrame wrapper (the `dataTools.add_history` / `add_history_to_pyaldata` pattern), never as a notebook global. See the notebook-structure section in `.github/copilot-instructions.md`.
- **Never construct `profileTools.profile()` inside a joblib worker.** Its constructor overwrites and re-reads the shared local `opbci-profile.xlsx` (copied from RDS) on every call, so parallel workers race on that one file and fail with spurious `Excel file format cannot be determined` / `File is not a zip file` / `Session … not found` errors. Build profile-derived metadata (e.g. `task`, `r_hemi`) **once in the main process** and pass the scalars into the worker as arguments.
- **Lower `n_jobs` when workers load large session data.** Pyaldata `.mat`/`.p` files are multi-GB and logs are read via HDF5 (`pd.read_hdf`) over the `/rds`-backed mount; running `n_jobs=-1` (e.g. 32 workers) causes I/O contention (intermittent `Truncated file header` from partial HDF5 reads) and OOM. Use `n_jobs≈5–6` for the data-loading pass. Spurious load failures are nondeterministic (the failing set changes run-to-run) — that's the tell they're concurrency artifacts, not corrupt data.
