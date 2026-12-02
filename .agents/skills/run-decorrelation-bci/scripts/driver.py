#!/usr/bin/env python
"""Drive the opbci analysis pipeline headlessly.

This is the agent-facing handle on the "app": there is no GUI or server here,
the runnable thing is `bci_session -> frbci_preprocess -> DataFrame -> figure`.

Run everything through `uv run`, e.g.
    uv run .agents/skills/run-decorrelation-bci/scripts/driver.py check
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

import matplotlib  # noqa: E402
import numpy as np  # noqa: E402

import opbci  # noqa: E402

# MUST come after `import opbci`: opbci/__init__.py sets rcParams['backend']='PDF'
# at import time, which clobbers any earlier matplotlib.use(). An agent cannot
# look at a PDF as an image, so force a raster backend here.
matplotlib.use("Agg")

OUT = Path(__file__).resolve().parent.parent / "out"


def task_map():
    """session_name -> task, read from the Excel profile ONCE.

    Never build a profile() inside a joblib worker: its constructor re-copies the
    shared xlsx from RDS on every call and parallel workers race on that one file.
    """
    prof = opbci.profileTools.profile()
    out = {}
    for animal, data in prof.file.items():
        for s in data.get("sessions", []):
            if s.get("session_name"):
                out[s["session_name"]] = s.get("task")
    return out


def _sessions_on_disk(tasks=None):
    """Every session directory under {root}/raw/{animal}/{session}, tagged with
    which artifacts it has and which task it ran.

    Two independent axes decide whether a session is runnable:
      * task  -- frbci_preprocess only handles the '*-fr-bci' paradigm. On an
                 'm1-str-cca'/'m1-str-rrr' session it dies with a bare KeyError: 0.
      * tier  -- what's on disk decides how long loading takes.
    """
    tasks = task_map() if tasks is None else tasks
    raw = opbci.params.root / "raw"
    rows = []
    for animal_dir in sorted(raw.iterdir()):
        if not animal_dir.is_dir() or animal_dir.name == "lost+found":
            continue
        for sdir in sorted(animal_dir.iterdir()):
            if not sdir.is_dir():
                continue
            name = sdir.name
            has_cache = (sdir / "frbci_preprocess_cache.p").exists()
            has_pickle = bool(list(sdir.glob("*pyaldata*.p")))
            has_mat = bool(list(sdir.glob("*pyaldata*.mat")))
            if has_cache:
                tier, note = "cached", "preprocess cache (~4 s)"
            elif has_pickle:
                tier, note = "pickle", "pyaldata pickle, no cache (~45 s)"
            elif has_mat:
                tier, note = "mat", "only .mat: loads GBs + writes a big .p (slow)"
            else:
                tier, note = "none", "NO pyaldata on disk"
            task = tasks.get(name)
            kind = session_type(task)
            if kind == "rrr":
                note = "RRR: preprocess_general only (frbci_preprocess -> KeyError: 'BCI')"
            elif kind == "cca":
                note = "legacy cca: old format, even preprocess_general fails"
            rows.append((name, tier, task, kind, note))
    return rows


def session_type(task) -> str | None:
    """Which experiment a session ran. This decides the pipeline, and it is NOT
    derivable from the animal: several animals ran more than one type (ask
    mixed_animals() -- the set changes as new sessions are recorded).

      'fr'  str-fr-bci / m1-fr-bci  -- closed-loop FR-BCI. chmap HAS a 'BCI' key.
                                       -> frbci_preprocess (or preprocess_general)
      'rrr' m1-str-rrr              -- no BCI cursor. chmap has NO 'BCI' key.
                                       -> preprocess_general ONLY
      'cca' m1-str-cca / m1-m1-cca  -- legacy (early-2025 animals). Mostly an old
                                       pyaldata format that even preprocess_general
                                       cannot read (bare KeyError: 0).
    """
    if not task:
        return None
    t = str(task)
    if "fr-bci" in t:
        return "fr"
    if "rrr" in t:
        return "rrr"
    if "cca" in t or "cc0" in t:
        return "cca"
    return None


def is_frbci(task) -> bool:
    "frbci_preprocess only supports the FR-BCI paradigm ('str-fr-bci', 'm1-fr-bci')."
    return session_type(task) == "fr"


def cmd_check(args):
    """Environment sanity check: imports, data root, profile, session inventory."""
    print(f"python           {sys.version.split()[0]}")
    print(f"opbci            {opbci.__file__}")
    print(f"params.root      {opbci.params.root}  exists={opbci.params.root.exists()}")
    print(f"params.rds       {opbci.params.rds}  exists={opbci.params.rds.exists()}")
    print(f"params.figPath   {opbci.params.figPath}")
    print(f"defs.BIN_SIZE    {opbci.defs.BIN_SIZE}")
    print(f"mpl backend      {matplotlib.get_backend()}")

    try:
        prof = opbci.profileTools.profile()
        print(f"profile          OK, {len(prof.file)} animals: {', '.join(list(prof.file)[:6])}...")
    except Exception as e:
        print(f"profile          FAILED: {type(e).__name__}: {e}")

    rows = _sessions_on_disk()
    print(f"sessions on disk {len(rows)} total")
    labels = {
        "fr": "FR-BCI   frbci_preprocess + preprocess_general",
        "rrr": "RRR      preprocess_general ONLY",
        "cca": "cca      legacy, unreadable",
        None: "unknown  not in profile",
    }
    for kind in ("fr", "rrr", "cca", None):
        sel = [r for r in rows if r[3] == kind]
        if not sel:
            continue
        tiers = {}
        for r in sel:
            tiers[r[1]] = tiers.get(r[1], 0) + 1
        tier_str = " ".join(f"{k}={v}" for k, v in sorted(tiers.items()))
        print(f"  {labels[kind]:45s} {len(sel):3d}  ({tier_str})")
    mixed = mixed_animals()
    if mixed:
        print(f"\nanimals that ran MORE THAN ONE session type ({len(mixed)}) -- filtering these")
        print("by animal= alone silently mixes types; filter on task= instead:")
        for a, kinds in sorted(mixed.items()):
            desc = ", ".join(f"{k}({'/'.join(sorted(v))})" for k, v in sorted(kinds.items(), key=lambda x: str(x[0])))
            print(f"  {a}  {desc}")

    print()
    for kind in ("fr", "rrr"):
        if any(r[3] == kind and r[1] != "none" for r in rows):
            print(f"cheapest {kind.upper():3s} session: {pick_session(kind)}   (or just: driver.py run {kind})")
    return 0


def cmd_sessions(args):
    """List sessions on disk with their task, type and load tier."""
    rows = _sessions_on_disk()
    if args.animal:
        rows = [r for r in rows if r[0].startswith(args.animal)]
    if args.tier:
        rows = [r for r in rows if r[1] == args.tier]
    if args.type:
        rows = [r for r in rows if r[3] == args.type]
    for name, tier, task, kind, note in rows:
        print(f"{str(kind):4s} {tier:7s} {str(task):12s} {name}  # {note}")
    print(f"\n{len(rows)} session(s)", file=sys.stderr)
    return 0


_TIER_ORDER = {"cached": 0, "pickle": 1, "mat": 2, "none": 3}


def pick_session(kind: str) -> str:
    """Resolve a session TYPE ('fr'/'rrr') to the cheapest actual session of that type.

    Exists so that nothing -- not this driver, not the docs -- has to hardcode an
    animal or session name. New animals are recorded continuously; names in prose
    go stale, the profile does not.
    """
    rows = [r for r in _sessions_on_disk() if r[3] == kind and r[1] != "none"]
    if not rows:
        raise SystemExit(f"no {kind!r} session with data on disk")
    rows.sort(key=lambda r: (_TIER_ORDER[r[1]], r[0]))
    return rows[0][0]


def mixed_animals(tasks=None):
    """Animals that ran more than one session TYPE -- computed, never hardcoded.
    Filtering such an animal by `animal=` alone silently mixes fr and rrr sessions.
    """
    tasks = task_map() if tasks is None else tasks
    per_animal = {}
    for name, task in tasks.items():
        per_animal.setdefault(name[:4], {}).setdefault(session_type(task), set()).add(task)
    return {a: k for a, k in per_animal.items() if len(k) > 1}


def load(session_name, no_cache=False, force=False, pipeline="auto"):
    """Run the right pipeline for this session's type. Returns (session, df, kind).

    `session_name` may be a literal session, or just 'fr' / 'rrr' -- a type, which is
    resolved to the cheapest session of that type on disk.

    pipeline:
      'auto'    -- frbci_preprocess for FR sessions, preprocess_general for RRR.
      'frbci'   -- force frbci_preprocess (fails on RRR: chmap has no 'BCI' key).
      'general' -- force preprocess_general. Works on FR *and* RRR, which is why
                   most notebooks use it; it just omits the BCI-derived fields.
    """
    if session_name in ("fr", "rrr"):
        session_name = pick_session(session_name)
        print(f"[driver] resolved to {session_name}", file=sys.stderr)

    t0 = time.time()
    session = opbci.dataTools.bci_session(session_name)
    sdir = session.session_path
    has_cache = (sdir / "frbci_preprocess_cache.p").exists()
    task = task_map().get(session_name)
    kind = session_type(task)

    if not has_cache and not list(sdir.glob("*pyaldata*")):
        raise SystemExit(
            f"{session_name}: no pyaldata (*.p / *.mat) and no preprocess cache in {sdir}.\n"
            "The Excel profile lists sessions that were never copied to this machine.\n"
            "Pick a runnable one:  driver.py sessions --tier cached"
        )
    if kind == "cca":
        raise SystemExit(
            f"{session_name}: task={task!r} is a LEGACY cca session.\n"
            "These are early-2025 animals in an old pyaldata format; even\n"
            "preprocess_general dies on them with a bare KeyError: 0.\n"
            "Use an fr or rrr session:  driver.py sessions --type fr --tier cached"
        )

    if pipeline == "auto":
        pipeline = "frbci" if kind == "fr" else "general"

    if pipeline == "frbci" and kind == "rrr":
        raise SystemExit(
            f"{session_name}: task={task!r} is an RRR session -- it has no BCI cursor,\n"
            "so its channel map has no 'BCI' key and frbci_preprocess raises KeyError: 'BCI'.\n"
            "RRR sessions are analysed with preprocess_general:  driver.py run <s> --pipeline general"
        )

    if pipeline == "frbci":
        kw = {}
        if no_cache:
            kw["no_cache"] = True
        if force:
            kw["force_recompute"] = True
        df = opbci.frbciTools.frbci_preprocess(session, **kw)
    else:
        # Not cached on disk: preprocess_general re-runs every time (~10-45 s).
        df = opbci.pyalTools.preprocess_general(session.pyal)

    print(
        f"[driver] {session_name}: type={kind} pipeline={pipeline} df {df.shape} "
        f"in {time.time() - t0:.1f}s",
        file=sys.stderr,
    )
    return session, df, kind


def summarize(session, df, kind):
    task = task_map().get(session.session)
    print(f"session        {session.session}  (animal {session.animal})")
    print(f"task           {task!r}  ->  type={kind}")
    if kind == "fr":
        bci_area = opbci.frbciTools.get_bci_area(df, session.chmap["BCI"])
        print(f"bci area       {bci_area}   bci channels {list(session.chmap['BCI'])}")
    else:
        print(f"bci area       n/a - RRR session, chmap keys {list(session.chmap)} (no 'BCI')")
    print(f"config BinSize {session.config['BinSize']} ms   session.bin_size {session.bin_size} s")
    print(f"df bin_size    {df['bin_size'][0]} s  (defs.BIN_SIZE={opbci.defs.BIN_SIZE} only after combine_time_bins)")
    n_cm = int(sum(len(t) > 0 for t in df["idx_cursor_match"])) if "idx_cursor_match" in df else 0
    n_catch = int(df["catch"].sum()) if "catch" in df else 0
    print(f"trials         {len(df)}   rewarded {int(df['reward'].sum())}   catch {n_catch}   with cursor-match {n_cm}")
    print(f"units          mop {df['mop_rates'][0].shape[1]}   cp {df['cp_rates'][0].shape[1]}")
    fields = [c for c in df.columns if c.endswith(("_rates", "_pca", "_rate"))]
    print(f"signal fields  {fields}")


def cmd_run(args):
    """Run the right pipeline on one session; print a summary and optionally a figure."""
    session, df, kind = load(
        args.session, no_cache=args.no_cache, force=args.force, pipeline=args.pipeline
    )
    summarize(session, df, kind)
    if args.fig:
        path = make_figure(session, df, kind, Path(args.fig))
        print(f"\nfigure -> {path}")
    return 0


def _pca_vaf_panel(ax, df):
    "Cumulative PCA variance explained for both areas -- meaningful for FR and RRR alike."
    import pyaldata as pyal
    from sklearn.decomposition import PCA

    colors = opbci.params.colors.color_cycle
    for field, color, label in (("mop_rates", colors[1], "MOp/M1"), ("cp_rates", colors[2], "CP/striatum")):
        X = pyal.concat_trials(df, field)
        pca = PCA(10, svd_solver="full").fit(X)
        ax.plot(np.arange(1, 11), np.cumsum(pca.explained_variance_ratio_), "-o", color=color, label=label)
    ax.set_xlabel("PC")
    ax.set_ylabel("cumulative VAF")
    ax.set_ylim(0, 1)
    ax.set_title("PCA variance explained")
    ax.legend(loc="lower right")


def make_figure(session, df, kind, path: Path):
    """A real figure, chosen by session type. Written as PNG so an agent can actually
    look at it (project convention for real analyses is PDF in pdfs/).

      fr  -> BCI firing rate aligned to cursor match + PCA VAF.
      rrr -> M1<->CP canonical correlations + PCA VAF. An RRR session has no
             'bci_rate' field at all, so the FR panel is not merely empty, it
             would raise KeyError.
    """
    import matplotlib.pyplot as plt
    import pyaldata as pyal
    from sklearn.decomposition import PCA

    from opbci.tools import similarity

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6), constrained_layout=True)
    colors = opbci.params.colors.color_cycle
    ax = axes[0]

    if kind == "fr":
        # defs windows are expressed in bins of defs.BIN_SIZE (0.03 s), but a fresh df
        # is binned at 0.01 s -- combine first or the window is 3x too short.
        n_bins = int(round(opbci.defs.BIN_SIZE / df["bin_size"][0]))
        df30 = pyal.combine_time_bins(df, n_bins)
        cm = df30[df30["idx_cursor_match"].apply(len) > 0]
        ep = pyal.restrict_to_interval(
            cm, epoch_fun=opbci.defs.wide_cursor_match_win, ignore_warnings=True
        )
        rates = np.stack([r[:, 0] for r in ep["bci_rate"]])  # (trials, time)
        t = np.arange(rates.shape[1]) * opbci.defs.BIN_SIZE + opbci.defs.WINDOW_wide[0]
        mean, sem = rates.mean(0), rates.std(0) / np.sqrt(len(rates))
        ax.plot(t, mean, color=colors[0], label=f"BCI rate (n={len(rates)})")
        ax.fill_between(t, mean - sem, mean + sem, color=colors[0], linewidth=0)
        ax.axvline(0, color="k", linestyle="--", linewidth=1)
        ax.set_xlabel("time from cursor match (s)")
        ax.set_ylabel("BCI firing rate")
        ax.set_title(f"{session.session} (FR)")
        ax.legend(loc="upper left")
    else:
        # RRR session: the question is cross-area, not BCI-unit, so show M1<->CP coupling.
        X = PCA(10, svd_solver="full").fit_transform(pyal.concat_trials(df, "mop_rates"))
        Y = PCA(10, svd_solver="full").fit_transform(pyal.concat_trials(df, "cp_rates"))
        cc = similarity.cca(X, Y)
        r2 = float(np.asarray(similarity.rrr(X, Y, rank=4)).ravel()[0])
        ax.plot(np.arange(1, len(cc) + 1), cc, "-o", color=colors[0], label=f"RRR r2 (rank 4) = {r2:.3f}")
        ax.set_xlabel("canonical dimension")
        ax.set_ylabel("canonical correlation")
        ax.set_ylim(0, 1)
        ax.set_title(f"{session.session} (RRR)\nM1 <-> CP")
        ax.legend(loc="lower left")

    _pca_vaf_panel(axes[1], df)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def cmd_exec(args):
    """Direct invocation: run a snippet/script with `session`, `df`, `opbci`, `np`
    already bound. This is the path for PRs that touch one internal function --
    no need to re-derive the loading boilerplate."""
    session, df, kind = load(args.session, no_cache=args.no_cache, pipeline=args.pipeline)
    ns = {
        "session": session,
        "df": df,
        "kind": kind,
        "opbci": opbci,
        "np": np,
        "params": opbci.params,
        "defs": opbci.defs,
        "make_figure": make_figure,
        "OUT": OUT,
    }
    if args.code:
        code = args.code
    else:
        code = Path(args.script).read_text()
    exec(compile(code, args.script or "<-c>", "exec"), ns)
    return 0


def cmd_notebook(args):
    """Execute an analysis notebook headlessly and write the executed copy to out/."""
    import subprocess

    OUT.mkdir(parents=True, exist_ok=True)
    nb = Path(args.notebook)
    cmd = [
        "jupyter", "nbconvert", "--to", "notebook", "--execute",
        f"--ExecutePreprocessor.timeout={args.timeout}",
        "--output-dir", str(OUT), "--output", nb.stem + "-executed.ipynb", str(nb),
    ]
    print("[driver] " + " ".join(cmd), file=sys.stderr)
    return subprocess.call(cmd)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("check", help="environment + data sanity check")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("sessions", help="list sessions on disk by load tier")
    p.add_argument("--animal", help="filter by animal id, e.g. M0xx")
    p.add_argument("--tier", choices=["cached", "pickle", "mat", "none"])
    p.add_argument("--type", choices=["fr", "rrr", "cca"], help="session type (see README of this skill)")
    p.set_defaults(func=cmd_sessions)

    p = sub.add_parser("run", help="run the pipeline on one session")
    p.add_argument("session")
    p.add_argument("--fig", nargs="?", const=str(OUT / "session.png"), help="render a PNG figure")
    p.add_argument("--pipeline", choices=["auto", "frbci", "general"], default="auto")
    p.add_argument("--no-cache", action="store_true", help="bypass the session cache entirely")
    p.add_argument("--force", action="store_true", help="recompute and refresh the cache")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("exec", help="run a script/snippet with session+df preloaded")
    p.add_argument("session")
    p.add_argument("script", nargs="?", help="path to a .py file")
    p.add_argument("-c", "--code", help="inline code instead of a file")
    p.add_argument("--pipeline", choices=["auto", "frbci", "general"], default="auto")
    p.add_argument("--no-cache", action="store_true")
    p.set_defaults(func=cmd_exec)

    p = sub.add_parser("notebook", help="execute an analysis notebook headlessly")
    p.add_argument("notebook")
    p.add_argument("--timeout", type=int, default=1800)
    p.set_defaults(func=cmd_notebook)

    args = ap.parse_args()
    try:
        return args.func(args)
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
