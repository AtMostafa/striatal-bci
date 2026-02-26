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

## Neural Signal Naming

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

- Always import with `import opbci` then access tools via `opbci.dataTools`, `opbci.frbciTools`, etc. (or use the shorthand imports shown in `__init__`).
- Use `pyaldata` (imported as `pyal`) for trial selection, epoch restriction, signal concatenation, and dimensionality reduction.
- Loop over sessions with `profile.get_filt_sessions(animal=..., has_feedback=True, ...)`.
- Wrap session loops in `try/except` + `tqdm.write()` to skip bad sessions gracefully.
- Save figures to `params.figPath` (= `opbci/pdfs/`) as PDF at 600 dpi.
- Use `params.colors.color_cycle` for consistent plot colours.

## Development Setup

```bash
uv venv && source .venv/bin/activate
uv pip install -e .           # editable install of opbci + deps (pyaldata, bnd from GitHub)
```

Dependencies: Python ≥ 3.13, numpy, pandas, scipy, scikit-learn, matplotlib, pyaldata (BeNeuroLab fork), bnd (BeNeuroLab).

## Important Gotchas

- `src/` is **git-ignored** — it contains local vendored copies of `bnd` and `pyaldata`; the actual deps are installed from GitHub via pip.
- `opbci-profile.xlsx` is git-ignored and fetched from RDS on first use by `profileTools.profile()`.
- Some sessions have **mid-session BCI channel changes** handled by hardcoded corrections in `frbciTools.change_bci_channels()`.
- Two separate seeded RNGs exist: `params.rng` (seed 54321) for general use and `defs.rng` (seed 12345) — use the appropriate one.
- `defs.trial_epoch()` returns everything in a trial *up to* cursor match (not including post-match).
