---
trigger: always_on
---

# Plotting conventions and notebook patterns

## Plotting conventions

> Full conventions live in the `plotting` skill (`.agents/skills/plotting/SKILL.md`). Read it before writing plotting code. Summary:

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
- Iterate FR sessions **only** via `defs.get_fr_sessions(profile, ...)` (see "Standard FR session list" in `AGENTS.md`), and RRR via `profile.get_session_list(task='m1-str-rrr', ...)`. Never filter on `animal` or `has_feedback` alone, or you will mix session types and crash `frbci_preprocess`.
- For multi-session analyses, default to `joblib.Parallel(n_jobs=-1, verbose=5)` + `delayed(worker_fn)`. The worker function must be self-contained (import all modules internally — loky spawns fresh processes that don't inherit notebook state) and return error tuples like `(None, str(e), session_name)` to skip bad sessions gracefully. A sequential `try/except` + `tqdm.write()` loop is fine for quick/debug runs.
- **Constructing `profileTools.profile()` inside a joblib worker is safe, but wasteful.** It used to corrupt the shared local `opbci-profile.xlsx` — the constructor overwrote it in place from RDS, so parallel workers raced and failed with spurious `Excel file format cannot be determined` / `File is not a zip file` / `Truncated file header` errors. `download_profile_from_rds` now copies to a temp file and swaps it in with `os.replace`, so readers only ever see a complete workbook (verified: 300/300 concurrent reads succeed, versus 40/300 with the old in-place copy). Preprocessing itself now reads the profile from workers, so the old prohibition could not hold anyway. What remains is a **performance** point: each construction re-parses the workbook, and re-copies it whenever the RDS master has changed. Still build profile-derived metadata (e.g. `task`, `r_hemi`) **once in the main process** and pass the scalars in, but a lookup in a worker is no longer a correctness bug.
- Reading a session's metadata without a profile object: `profileTools.get_session_row(name)` (whole row, `None` if unavailable) and `profileTools.get_trim(name)` (the `start_s`/`end_s` pair). Both refresh (read-only) from RDS on every call, so an edit to the master is picked up immediately; the copy itself is skipped when the master is unchanged, which keeps them at ~0.05 s instead of ~4 s. That copy is the only RDS access the agent may make — see "RDS is off-limits" in `AGENTS.md`.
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
