#!/usr/bin/env python
"""
Cache bombcell striatal cell-type properties locally for FR-BCI sessions.

For each session, sequentially (keeping local disk usage bounded):
    1. Skip if `<local_session>/<session>_bombcell/ephys_properties.parquet`
       already exists (unless `--force`).
    2. Copy ONLY the `<session>_ksort` folder read-only from RDS
       (`params.rds/raw/<animal>/<session>/<session>_ksort`) to local `/data`.
    3. Run `cellTypes.ks_ephys_properties(session)` and validate
       `cellTypes.unit_properties_table(session, validate=True)`, persisting
       the compact `_bombcell` parquet files and `@session_cache` pickle locally.
    4. Delete ONLY the temporary local copy of `<session>_ksort` (enforcing
       strict path guards under `params.root`, never touching RDS).
    5. Move on to the next session.

NEVER writes to, modifies, or deletes anything on RDS.
This script touches RDS (read-only copy) and is intended to be run by the user.

Usage:
    uv run opbci/config/mo-cache-cp-cell-types.py --limit 1
    uv run opbci/config/mo-cache-cp-cell-types.py --area str
    uv run opbci/config/mo-cache-cp-cell-types.py
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import time
import traceback

from tqdm import tqdm

from opbci import cellTypes, dataTools, defs, params, profileTools

GIGA = 1024 ** 3

# Only the Kilosort files needed by bombcell ephys properties (skips ~3.8 GB pc_features.npy)
KS_KEEP_FILES = {
    "spike_times.npy",
    "spike_times_corrected.npy",
    "spike_clusters.npy",
    "spike_templates.npy",
    "templates.npy",
    "whitening_mat_inv.npy",
    "amplitudes.npy",
    "channel_positions.npy",
    "cluster_group.tsv",
    "cluster_KSLabel.tsv",
    "params.py",
}


def copy_ksort_needed(remote_ks: Path, local_ks: Path) -> int:
    """Copy only the Kilosort files required by bombcell from RDS (read-only).

    Skips bulky unused files like ``pc_features.npy`` (~3.8 GB/session),
    cutting network transfer per session by ~10x. Returns bytes copied.
    """
    copied = 0
    for item in remote_ks.rglob("*"):
        if not item.is_file():
            continue
        if item.name not in KS_KEEP_FILES:
            continue
        rel = item.relative_to(remote_ks)
        dest = local_ks / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item, dest)
        copied += dest.stat().st_size
    return copied


def local_session_dir(session_name: str) -> Path:
    """Return local session directory under ``params.root``."""
    return params.root / "raw" / session_name[:4] / session_name


def remote_ksort_dir(session_name: str) -> Path:
    """Return read-only RDS path to a session's ``*_ksort`` directory."""
    return params.rds / "raw" / session_name[:4] / session_name / f"{session_name}_ksort"


def folder_bytes(path: Path) -> int:
    """Total size in bytes of files under ``path``, or 0 if absent."""
    if not path.exists():
        return 0
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def has_ksort_output(ks_dir: Path) -> bool:
    """True if ``ks_dir`` contains at least one Kilosort ``spike_times.npy``."""
    return ks_dir.is_dir() and any(ks_dir.rglob("spike_times.npy"))


def safe_delete_ksort(local_ks: Path, session_name: str) -> int:
    """Delete ONLY a temporary local ``*_ksort`` folder under ``params.root``.

    Hard-asserts that ``local_ks`` is not a symlink, resolves strictly inside
    ``params.root``, resolves strictly outside ``params.rds``, and matches the
    expected ``<session_name>/<session_name>_ksort`` directory name.
    """
    if not local_ks.exists():
        return 0
    if local_ks.is_symlink():
        raise RuntimeError(f"Refusing to delete symlink: {local_ks}")

    resolved_ks = local_ks.resolve()
    resolved_root = params.root.resolve()
    resolved_rds = params.rds.resolve()

    if not resolved_ks.is_relative_to(resolved_root):
        raise RuntimeError(f"Refusing to delete outside {resolved_root}: {resolved_ks}")
    if resolved_ks.is_relative_to(resolved_rds):
        raise RuntimeError(f"Refusing to delete inside RDS {resolved_rds}: {resolved_ks}")
    if resolved_ks.name != f"{session_name}_ksort":
        raise RuntimeError(f"Refusing to delete unexpected directory name: {resolved_ks}")
    if resolved_ks.parent.name != session_name:
        raise RuntimeError(f"Refusing to delete outside session folder: {resolved_ks}")

    freed = folder_bytes(resolved_ks)
    shutil.rmtree(resolved_ks)
    return freed


def write_json(path: Path, payload) -> None:
    """Atomically write JSON via a temp file."""
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(json.dumps(payload, indent=2, default=str))
    os.replace(temp_path, path)


def process_session(session_name: str, args) -> dict:
    """Copy ksort from RDS (if needed), run bombcell, save local cache, delete local copy."""
    session_dir = local_session_dir(session_name)
    if not session_dir.is_dir():
        raise FileNotFoundError(f"Local session directory missing: {session_dir}")

    nwb_file = session_dir / f"{session_name}.nwb"
    if not nwb_file.is_file():
        raise FileNotFoundError(f"Local NWB file missing: {nwb_file}")

    parquet_path = session_dir / f"{session_name}_bombcell" / "ephys_properties.parquet"
    if parquet_path.is_file() and not args.force:
        sess = dataTools.bci_session(session_name)
        table = cellTypes.unit_properties_table(sess, area="CP", validate=True, fold_uin=True)
        counts = table["cell_type"].value_counts().to_dict()
        return {
            "status": "cached",
            "copied_gb": 0.0,
            "freed_gb": 0.0,
            "n_cp_units": int(len(table)),
            "counts": {str(key): int(val) for key, val in counts.items()},
        }

    local_ks = session_dir / f"{session_name}_ksort"
    copied_rds = False
    copied_bytes = 0
    freed_bytes = 0

    if not has_ksort_output(local_ks):
        free_gb = shutil.disk_usage(params.root).free / GIGA
        if free_gb < args.min_free_gb:
            raise RuntimeError(
                f"Only {free_gb:.1f} GB free on {params.root}; need >= {args.min_free_gb} GB"
            )
        remote_ks = remote_ksort_dir(session_name)
        if not remote_ks.is_dir():
            raise FileNotFoundError(f"RDS ksort directory missing: {remote_ks}")
        print(f"  [{session_name}] copying needed ksort files from RDS...", flush=True)
        copied_rds = True
        copied_bytes = copy_ksort_needed(remote_ks, local_ks)
        print(f"  [{session_name}] copied {copied_bytes / GIGA:.2f} GB; running bombcell...", flush=True)

    try:
        sess = dataTools.bci_session(session_name)
        cellTypes.ks_ephys_properties(
            sess,
            area="CP",
            recompute_ks=args.force,
            force_recompute=args.force,
        )
        print(f"  [{session_name}] validating NWB -> unit_guide mapping...", flush=True)
        table = cellTypes.unit_properties_table(sess, area="CP", validate=True, fold_uin=True)
        counts = table["cell_type"].value_counts().to_dict()
        raw_counts = table["cell_type_raw"].value_counts().to_dict()
    finally:
        if copied_rds and not args.keep_ksort:
            freed_bytes = safe_delete_ksort(local_ks, session_name)
            print(f"  [{session_name}] deleted local ksort copy ({freed_bytes / GIGA:.2f} GB freed).", flush=True)

    return {
        "status": "done",
        "copied_gb": round(copied_bytes / GIGA, 2),
        "freed_gb": round(freed_bytes / GIGA, 2),
        "n_cp_units": int(len(table)),
        "counts": {str(key): int(val) for key, val in counts.items()},
        "raw_counts": {str(key): int(val) for key, val in raw_counts.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Copy *_ksort from RDS one session at a time, cache bombcell CP cell types locally, and delete only the local *_ksort copy."
    )
    parser.add_argument(
        "--area",
        choices=("str", "m1", "all"),
        default="all",
        help="Which FR-BCI sessions to process (default: all standard FR sessions).",
    )
    parser.add_argument(
        "--sessions",
        nargs="+",
        default=None,
        help="Explicit session name(s) instead of standard FR list.",
    )
    parser.add_argument(
        "--animal",
        default=None,
        help="Filter standard FR list to a single animal (e.g. M079).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Stop after processing this many pending sessions.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute even if local _bombcell/ephys_properties.parquet already exists.",
    )
    parser.add_argument(
        "--keep-ksort",
        action="store_true",
        help="Keep the copied local *_ksort folder instead of deleting it after caching.",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Retry sessions previously marked failed in state.json.",
    )
    parser.add_argument(
        "--min-free-gb",
        type=float,
        default=50.0,
        help="Minimum free GB required on local data disk before copying *_ksort.",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path.home() / "bombcell-cache",
        help="Directory for state.json and report.json.",
    )
    args = parser.parse_args()

    if args.sessions:
        session_list = list(args.sessions)
    else:
        prof = profileTools.profile()
        area_arg = None if args.area == "all" else args.area
        session_list, _ = defs.get_fr_sessions(prof, area_arg)
        if args.animal:
            session_list = [name for name in session_list if name.startswith(args.animal)]

    args.outdir.mkdir(parents=True, exist_ok=True)
    state_path = args.outdir / "state.json"
    report_path = args.outdir / "report.json"

    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    report = json.loads(report_path.read_text()) if report_path.exists() else []

    if args.force:
        pending = list(session_list)
    else:
        skip_states = {"done", "cached"} if args.retry_failed else {"done", "cached", "failed"}
        pending = [name for name in session_list if state.get(name) not in skip_states]

    if args.limit is not None:
        pending = pending[: args.limit]

    print(
        f"{len(session_list)} session(s) selected; {len(pending)} pending "
        f"(free on {params.root}: {shutil.disk_usage(params.root).free / GIGA:.1f} GB)"
    )

    for session_name in tqdm(pending, desc="bombcell"):
        started = time.time()
        try:
            record = process_session(session_name, args)
        except Exception as err:
            record = {
                "status": "failed",
                "error": str(err),
                "traceback": traceback.format_exc(),
            }
            tqdm.write(f"[FAILED] {session_name}: {err}")

        record["session"] = session_name
        record["seconds"] = round(time.time() - started, 1)
        report = [entry for entry in report if entry.get("session") != session_name]
        report.append(record)
        state[session_name] = record["status"]
        write_json(report_path, report)
        write_json(state_path, state)

        if record["status"] in ("done", "cached"):
            tqdm.write(
                f"[{record['status']}] {session_name} ({record['seconds']}s, "
                f"copied={record['copied_gb']} GB, freed={record['freed_gb']} GB): "
                f"{record['counts']}"
            )

    done_count = sum(entry["status"] in ("done", "cached") for entry in report)
    fail_count = sum(entry["status"] == "failed" for entry in report)
    print(f"\nFinished: {done_count} cached/done, {fail_count} failed. Report: {report_path}")


if __name__ == "__main__":
    main()
