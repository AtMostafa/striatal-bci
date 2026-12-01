---
name: plotting
description: Matplotlib conventions for this repo — apply whenever creating or editing any plot, figure, chart, panel or axes, choosing colors, or calling plt.subplots / savefig. Use when asked to plot, graph, visualise, make a figure, add a panel, restyle a chart, or save a figure to pdfs/. Read BEFORE writing the first line of plotting code.
---

# Plotting conventions

Style (fonts, sizes, grid, spines, tick color, `axes.prop_cycle`) is **already set globally**
in `opbci/__init__.py` rcParams. `import opbci` applies it. This file covers only what
rcParams cannot express — structure, color assignment, and saving.

**Never call `plt.style.use(...)`.** It silently clobbers the package rcParams and your
figure stops matching every other figure in the paper. (Some `ce/` notebooks do this; do not
copy them.)

**Never pass `fontsize=`**. It is an rcParam. Ditto tick colors, grid, spine style.

## Canonical figure

```python
import matplotlib.pyplot as plt
from opbci import params

%matplotlib inline          # notebooks only: the package backend is PDF, so plots
                            # will not display inline without this
plt.close()                 # re-running a cell: drop the previous figure first

fig, ax = plt.subplots()    # OO idiom always: build on `ax`, never plt.plot()

c_a, c_b = params.colors.color_cycle[0], params.colors.color_cycle[1]

ax.scatter(x, y, color=c_a, zorder=3, label=f'M1 BCI (n={len(x)})')
ax.set_xlabel('Before cursor match')
ax.set_ylabel('$R^2$')                  # mathtext for symbols
ax.set_title(f'Cursor-match decoding: {input_signal} → bci_rate')
ax.legend()

fig.tight_layout()
plt.savefig(params.figPath / 'bci rate decoding.pdf', dpi=600, bbox_inches='tight')
plt.show()
```

`figsize` is free — pass it when the default aspect is wrong (`figsize=(6,6)` for a square
identity-line scatter, `(10,5)` for wide timeseries), omit it otherwise.

## Color

- **Take every color from `params.colors.color_cycle[i]`.** Never a literal hex or a
  matplotlib name for data.
- **Bind colors to named variables at the top of the cell** (`c_bl, c_cm = ...color_cycle[0],
  ...color_cycle[1]`), then use the names. Makes the entity→color mapping one line.
- **Color follows the entity, not its rank.** The same condition keeps the same index across
  every panel and every figure. Do not let a filter repaint the survivors.
- Semantic constants exist for recurring entities — `params.colors.MouseM1`,
  `MouseStr`, `MainCC`, `LowerCC`, `UpperCC`. Prefer them when plotting those things.
- Heatmaps/continuous: `cmap='plasma'` is the house sequential map.

## Transparency — `alpha`

**Any figure saved to `params.figPath` must be `alpha=1`.** Separate overlapping elements by
color, `zorder`, or marker instead. Scatter over a violin is `zorder=3`, not a faded fill.

Exception, only where opacity is genuinely load-bearing: **overlapping distributions**
(histograms, violin bodies, dense connector lines) where an opaque mark would hide the one
behind it. Use the minimum that works, and never on the mark carrying the headline.

`alpha` is unrestricted in throwaway exploratory cells that never get saved.

## Layout, labels, legend

- `fig.tight_layout()` (object form) immediately before `savefig`. Not
  `plt.tight_layout()`, not `constrained_layout`.
- `ax.set_title()` per panel; `fig.suptitle()` for the figure as a whole.
- `ax.legend()` bare — rcParams handle the frame. Add `loc='upper left'` only when the
  default collides with data.
- **Put the n in the legend label**: `label=f'Baseline (n={n})'`. Standard here; keep it.
- Multi-panel: `plt.subplots(1, 2, sharey=True)` and set the shared `ylabel` on the left axes
  only. Use `gridspec_kw={'width_ratios': [...], 'wspace': ...}` for unequal panels.

## Saving

```python
plt.savefig(params.figPath / 'descriptive human readable name.pdf', dpi=600, bbox_inches='tight')
plt.show()
```

- Always `params.figPath` (= `opbci/pdfs/`), never a bare filename — a bare name lands in
  the notebook's cwd and escapes the figure directory.
- Always **PDF**, always `dpi=600`, always `bbox_inches='tight'`. Never `transparent=`.
- Filenames are descriptive lowercase prose with spaces (`'cursor value decoding - mop vs
  cp.pdf'`), interpolating the session/animal where a figure is per-session
  (`f'rrr_dist_{session_name}.pdf'`).
- `plt.show()` after saving, so the notebook keeps the inline preview.

## Reusable plot functions

If a plot is factored into a function, it takes **`ax` as its required first argument** and
draws into it. The caller owns the figure.

```python
def plot_decoding(ax, allDFs, epoch, area, ...):   # correct: opbci/tools/decodeTools.py
```

Never create a figure inside a plot function, and never call `savefig` or `show` inside one.

## Randomness in plots

Jitter, subsampling, and any other plot-time randomness uses the seeded
**`params.rng`** — never bare `np.random`, or the figure changes on every re-run.

```python
jit = 1 + params.rng.uniform(-0.1, 0.1, n)
```

## Recurring idiom: paired violin + jittered scatter

The house comparison plot (two conditions, one point per session, lines joining the pair):

```python
vp = ax.violinplot([a_data, b_data], showmeans=True, showextrema=True)
for body, color in zip(vp['bodies'], [c_a, c_b]):
    body.set_facecolor(color)
    body.set_edgecolor(color)
    body.set_alpha(0.3)                  # overlapping-distribution exception
for key in ('cmeans', 'cmins', 'cmaxes', 'cbars'):
    vp[key].set_colors([c_a, c_b])

jit_a = 1 + params.rng.uniform(-0.1, 0.1, n)
jit_b = 2 + params.rng.uniform(-0.1, 0.1, n)
for ya, yb, xa, xb in zip(a_data, b_data, jit_a, jit_b):
    ax.plot([xa, xb], [ya, yb], color='gray', linewidth=0.8)
ax.scatter(jit_a, a_data, color=c_a, zorder=3, label=f'Baseline (n={n})')
ax.scatter(jit_b, b_data, color=c_b, zorder=3, label=f'Cursor match (n={n})')

ax.set_xticks([1, 2])
ax.set_xticklabels(['Baseline', 'CM'])
```
