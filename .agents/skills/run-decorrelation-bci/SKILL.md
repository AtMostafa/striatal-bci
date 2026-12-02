---
name: run-decorrelation-bci
description: Run, drive, smoke-test and screenshot the opbci decorrelation-BCI analysis pipeline — load a real session, run frbci_preprocess or preprocess_general, render a figure PNG, execute a notebook headlessly, or call internals (CCA/RRR/PCA) on real neural data. Use when asked to run, start, test, verify, or screenshot this project, to pick the right sessions for an analysis, or to confirm a change works on actual session data rather than only in tests.
---

# Run the opbci decorrelation-BCI pipeline

There is no GUI and no server. The runnable thing is the **analysis pipeline**:

```
bci_session(name) -> preprocess -> pyaldata DataFrame -> figure
```

**Which preprocess depends on the session type. Read the next section before running
anything or picking sessions — it is the single most common way to waste an hour here.**

Everything goes through one driver:
**`.agents/skills/run-decorrelation-bci/scripts/driver.py`** (paths relative to the repo root; [driver.py](./scripts/driver.py)).

New animals and sessions are recorded continuously, so this file names **no** animal or
session. Ask the driver — it reads the profile live.

## Session types — choose deliberately

The rig ran **three different experiments**. The `task` field in the profile xlsx is the
only reliable discriminator, and it decides which pipeline works:

| Type | `task` | What it is | Pipeline |
|---|---|---|---|
| **FR** | `*-fr-bci` (e.g. `str-fr-bci`, `m1-fr-bci`) | Closed-loop FR-BCI. Channel map **has** a `BCI` key. | `frbci_preprocess` **and** `preprocess_general` |
| **RRR** | `m1-str-rrr` | No BCI cursor. Channel map has **no** `BCI` key. | `preprocess_general` **only** |
| **legacy** | `*-cca` | Oldest animals, superseded pyaldata format. | none — unreadable |

- **Most current analyses are FR.** `frbci_preprocess` is FR-only: it needs
  `session.chmap['BCI']`, and on an RRR session raises **`KeyError: 'BCI'`**.
- **Some analyses are RRR** (`ce-rrr-*`, `mo-rrr-*` notebooks) and use `preprocess_general`.
- **Some work on both**, and those are exactly the ones built on `preprocess_general` — the
  shared entry point, and in fact the *more* common one across `opbci/analysis/`. It yields
  `mop_rates` / `cp_rates` / `all_rates` and simply omits the BCI-derived fields
  (`bci_rate`, `notbci_*`, `dls_*`).
- **Legacy `cca` sessions cannot be loaded at all** — even `preprocess_general` dies on them
  with a bare `KeyError: 0`.

### Specifying the session profile — the trap

**Filter on `task`, never on `animal` alone.** Several animals ran more than one *type* of
session, so an animal filter silently mixes them: an animal with mostly RRR days plus one
FR day will hand you sessions that crash `frbci_preprocess`. Some FR animals also switch
the BCI between striatum and M1 across days, so the BCI area comes from the channel map
(`frbciTools.get_bci_area`), not the task name.

`driver.py check` prints the **current** list of mixed-type animals — always trust that
over any list written down:

```bash
uv run .agents/skills/run-decorrelation-bci/scripts/driver.py check
```

```
animals that ran MORE THAN ONE session type (4) -- filtering these
by animal= alone silently mixes types; filter on task= instead:
  M0xx  fr(m1-fr-bci), rrr(m1-str-rrr)
  ...
```

So, when selecting sessions:

```python
session_list, data_dict = defs.get_fr_sessions(prof)       # standard FR list: str + m1
str_list, _ = defs.get_fr_sessions(prof, 'str')            # one FR variant
m1_list, _ = defs.get_fr_sessions(prof, 'm1')              # the other FR variant
defs.get_fr_sessions(prof)[1].get(my_animal, [])           # one animal; don't filter on animal alone
prof.get_session_list(task='m1-str-rrr')                   # RRR (no standard helper yet)
```

FR session lists **always** come from `defs.get_fr_sessions` (`opbci/config/defs.py`), never
from hand-written `get_session_list` / `get_filt_sessions` filters. See `AGENTS.md`,
"Standard FR session list".

`has_feedback=True` is **not** an FR filter — it returns RRR sessions too.

## Run (agent path)

`check` gives you the inventory, the mixed-type animals, and a ready-to-run session of each
type. Everything below takes a **session type** (`fr` / `rrr`) in place of a name, and the
driver resolves it to the cheapest session of that type currently on disk:

```bash
uv run .agents/skills/run-decorrelation-bci/scripts/driver.py sessions --type fr --tier cached
uv run .agents/skills/run-decorrelation-bci/scripts/driver.py sessions --type rrr
```

**Run one session and look at the figure.** The driver picks the pipeline from the session's
type and draws the figure that makes sense for it:

```bash
# FR -> frbci_preprocess; BCI rate aligned to cursor match + PCA VAF
uv run .agents/skills/run-decorrelation-bci/scripts/driver.py run fr --fig

# RRR -> preprocess_general; M1<->CP canonical correlations + PCA VAF
uv run .agents/skills/run-decorrelation-bci/scripts/driver.py run rrr --fig
```

Pass an explicit session name instead of `fr`/`rrr` whenever you need a specific one.

PNG lands in `.agents/skills/run-decorrelation-bci/out/`. **Open it.** A healthy FR session
shows BCI rate ramping to a sharp peak exactly at cursor match (t=0); a healthy RRR session
shows canonical correlations decaying from ~0.9.

Override the pipeline with `--pipeline general|frbci` (e.g. to run an FR session through the
shared path). `--no-cache` bypasses the cache, `--force` refreshes it.

FR + `cached` ≈ 4 s. RRR ≈ 10 s (`preprocess_general` is **not** cached, so it re-runs every
time).

## Direct invocation — the layer most changes touch

`exec` hands you a preprocessed session with `session`, `df`, `kind`, `opbci`, `np`, `defs`,
`params` bound, so you never rewrite the loading boilerplate:

```bash
uv run .agents/skills/run-decorrelation-bci/scripts/driver.py exec rrr -c "
import pyaldata as pyal
from sklearn.decomposition import PCA
from opbci.tools import similarity
X = PCA(10).fit_transform(pyal.concat_trials(df, 'mop_rates'))
Y = PCA(10).fit_transform(pyal.concat_trials(df, 'cp_rates'))
print('CCs:', similarity.cca(X, Y).round(3))
print('RRR r2:', similarity.rrr(X, Y, rank=4))
"
```

The same script runs on an FR session (`exec fr ...`), where `df` additionally carries
`bci_rate`, `mop_pca`, `cp_pca`, `notbci_*`, `dls_*`. `exec <session|type> script.py` works
for longer code.

## Notebooks

```bash
uv run .agents/skills/run-decorrelation-bci/scripts/driver.py notebook opbci/analysis/mo/mo-m1-str-compare.ipynb --timeout 600
```

Executes headlessly, writes the executed copy to `out/`. **Almost every notebook in
`opbci/analysis/` loops over all sessions of an animal** and loads many GB;
`mo-m1-str-compare.ipynb` is one of the few single-session ones and is the sane smoke test.
Budget hours for the multi-session ones. Before pointing a notebook at new sessions, check
what type it assumes: if it calls `frbci_preprocess`, it is FR-only.

## Run (human path)

```bash
uv run jupyter lab --no-browser --port 8899
```

Serves at `http://127.0.0.1:8899/lab`. Useless headless — use the driver.

## Gotchas

- **`frbci_preprocess` is FR-only** — on an RRR session it raises `KeyError: 'BCI'` because
  the channel map has no BCI channels. Use `preprocess_general` for RRR, or for anything
  meant to run on both.

- **The two pipelines return different trial counts on the same session.**
  `frbci_preprocess` drops short trials (`trial_length > 1/bin_size`); `preprocess_general`
  does not — on one FR session, 532 trials vs 721. Never compare counts across pipelines.

- **The preprocess cache is keyed on a hash of `frbci_preprocess`'s source code.** Edit that
  function — even a comment — and every cached FR session invalidates at once, so runs
  silently drop from ~4 s to ~45 s. Nothing warns you. `preprocess_general` is **not** cached
  at all.

- **Three bin sizes, and the epoch helpers assume the wrong one.** A fresh `df` has
  `bin_size = 0.01 s`, but every `defs.*` window (`wide_cursor_match_win`, …) is expressed in
  bins of `defs.BIN_SIZE = 0.03 s`. Applying one to a fresh df gives a window **3× too
  short**, silently. `pyal.combine_time_bins(df, 3)` first.

- **Aligning on cursor match silently selects rewarded trials.** The trial *ends* at cursor
  match unless it was rewarded: the median trial has only ~3 bins (0.09 s) after CM. On one
  FR session a symmetric ±2 s window kept 15 of 504 cursor-match trials — all 15 rewarded.
  Any "average aligned to CM" is a rewarded-trial average unless you say otherwise. (For
  CM-vs-non-CM classification use all *non-catch* trials, not only rewarded ones.)

- **Load tiers.** `cached` ≈ 4 s, `pickle` ≈ 45 s, `mat` concatenates several GB of `.mat`
  and **writes a multi-GB `.p` back into `/data`**. Prefer `--tier cached`.

- **Never build `profileTools.profile()` inside a joblib worker** — its constructor re-copies
  the shared xlsx from `/rds` every call, so workers race on one file and fail with spurious
  "not a zip file" errors. Build the metadata map once in the parent (the driver's
  `task_map()` does) and pass scalars in. Keep `n_jobs≈5–6` when workers load session data;
  `-1` causes I/O contention and OOM.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `KeyError: 'BCI'` | Ran `frbci_preprocess` on an **RRR** session. Use `--pipeline general`. |
| `KeyError: 0` after many `Unexpected column: motion_sensor_xy` warnings | A **legacy cca** session (old format), or no pyaldata on disk. Pick an fr/rrr session. |
| Half my sessions crash in a loop over one animal | That animal ran mixed session types. Filter on `task`, not `animal` — `driver.py check` lists the mixed ones. |
| Figure won't render / backend is `PDF` | `matplotlib.use('Agg')` must come **after** `import opbci`. |
| A run that took 4 s now takes 45 s+ | You edited `frbci_preprocess`; its source hash changed and every FR cache invalidated. |
| Window/epoch looks 3× too short | `df` is at 0.01 s bins; `defs.*` windows assume 0.03 s. `combine_time_bins` first. |
| A handful of trials survive alignment to cursor match | Expected — see the CM selection-bias gotcha, not a bug. |
