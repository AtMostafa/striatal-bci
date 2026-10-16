#!/usr/bin/env python
"""
Regenerate the NWB and pyaldata files of every FR-BCI session with the new `bnd` (>= 0.2),
which adds pose tracking to the conversion.

For each session, in order:
    1. delete the local session folder,
    2. `bnd dl`   -- re-download the ephys files and the `_ksort` folder from RDS,
    3. `bnd to-pyal -c -K` -- regenerate the .nwb and the pyaldata .mat, never re-running
       kilosort (the existing `_ksort` results are used),
    4. `bnd up`   -- upload the new files,
    5. delete the bulky local files (`*.bin` and the `_ksort` folder).

Sessions that fail are recorded in the report with their error message and skipped.
The run is resumable: a state file records what has already been done.

Usage:
    uv run opbci/config/mo-refresh-pyaldata.py --dry-run
    uv run opbci/config/mo-refresh-pyaldata.py --sessions M126_2026_08_10_10_30
    uv run opbci/config/mo-refresh-pyaldata.py            # the whole sweep, ~days
"""

import argparse
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
import traceback

from tqdm import tqdm

from opbci import defs, params, profileTools

# The repo venv also ships a `bnd` (0.1.9.3) that shadows the uv tool on PATH,
# so the new one is called by absolute path.
BND_BINARY = pathlib.Path.home() / '.local' / 'bin' / 'bnd'
MIN_BND_VERSION = (0, 2)

# `bnd` asks a handful of yes/no questions (overwrite the .mat, overwrite the .nwb,
# confirm the upload, pick a ksorted recording). This stands in for `yes |`.
PROMPT_ANSWERS = 'y\n' * 100

GIGA = 1024 ** 3


def check_bnd_version() -> str:
    """Abort unless the bnd at BND_BINARY is new enough to write pose tracking."""
    if not BND_BINARY.exists():
        sys.exit(f"bnd not found at {BND_BINARY}. Install it with `uv tool install`.")

    output = subprocess.run([str(BND_BINARY), '--version'], capture_output=True,
                            text=True).stdout
    match = re.search(r'bnd\s+(\d+)\.(\d+)', output)
    if match is None:
        sys.exit(f"could not parse the version of {BND_BINARY}:\n{output}")

    version = (int(match.group(1)), int(match.group(2)))
    if version < MIN_BND_VERSION:
        sys.exit(f"{BND_BINARY} is bnd {version[0]}.{version[1]}, "
                 f"need >= {MIN_BND_VERSION[0]}.{MIN_BND_VERSION[1]} for pose tracking.")
    return f"{version[0]}.{version[1]}"


def local_path(session_name: str) -> pathlib.Path:
    return params.root / 'raw' / session_name[:4] / session_name


def remote_path(session_name: str) -> pathlib.Path:
    return params.rds / 'raw' / session_name[:4] / session_name


def folder_size(path: pathlib.Path) -> int:
    """Total size in bytes of every file under `path`, 0 if it does not exist."""
    if not path.exists():
        return 0
    return sum(file.stat().st_size for file in path.rglob('*') if file.is_file())


def run_bnd(arguments: list[str], log_path: pathlib.Path) -> None:
    """Run one bnd command, answering its prompts, and append its output to the log."""
    with open(log_path, 'a') as log_file:
        log_file.write(f"\n{'=' * 70}\n$ bnd {' '.join(arguments)}\n{'=' * 70}\n")
        log_file.flush()
        process = subprocess.run([str(BND_BINARY), *arguments], input=PROMPT_ANSWERS,
                                 text=True, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT)
        log_file.write(process.stdout)

    if process.returncode != 0:
        tail = '\n'.join(process.stdout.splitlines()[-15:])
        raise RuntimeError(f"`bnd {' '.join(arguments)}` exited with "
                           f"{process.returncode}; see {log_path}\n{tail}")


def preflight(session_name: str) -> dict:
    """Inspect RDS before touching anything; returns the flags recorded in the report."""
    remote = remote_path(session_name)
    if not remote.exists():
        raise FileNotFoundError(f"session not found on RDS: {remote}")

    remote_items = list(remote.iterdir())
    stale_remote = sorted(item.name for item in remote_items
                          if item.suffix in ('.nwb', '.mat'))
    warnings = []
    if stale_remote:
        warnings.append(f"RDS still holds old converted files {stale_remote}; "
                        "`bnd up` cannot replace them, so the upload will be incomplete "
                        "-- delete them from RDS and re-run this session")

    has_ksort = any(item.is_dir() and '_ksort' in item.name for item in remote_items)
    if not has_ksort:
        warnings.append("no `_ksort` folder on RDS; the conversion will have no spikes "
                        "(this script never runs kilosort)")

    has_pose = (any('pose_estimation' in item.name for item in remote_items)
                or any(remote.rglob('*.h5')))
    if not has_pose:
        warnings.append("no pose tracking data on RDS for this session")

    return {'stale_remote': stale_remote, 'has_ksort': has_ksort,
            'has_pose': has_pose, 'warnings': warnings}


def drop_stale_downloads(session_path: pathlib.Path) -> list[str]:
    """
    Remove converted files that `bnd dl` brought back from RDS.

    `to-pyal` silently reuses an existing .nwb, so a leftover pose-free one would defeat
    the whole point of the refresh.
    """
    stale = [file for file in session_path.glob('*')
             if file.is_file() and (file.suffix == '.nwb' or
                                    (file.suffix == '.mat' and 'pyaldata' in file.name))]
    for file in stale:
        file.unlink()
    return [file.name for file in stale]


def cleanup_local(session_path: pathlib.Path) -> int:
    """Delete the bulky local files -- every `*.bin` and each `_ksort` tree. Bytes freed."""
    freed = 0
    for binary_file in session_path.rglob('*.bin'):
        freed += binary_file.stat().st_size
        binary_file.unlink()
    for ksort_dir in session_path.glob('*_ksort'):
        if ksort_dir.is_dir():
            freed += folder_size(ksort_dir)
            shutil.rmtree(ksort_dir, ignore_errors=True)
    return freed


def write_json(path: pathlib.Path, payload) -> None:
    """Write JSON through a temp file so a crash never truncates the report."""
    temp_path = path.with_suffix(path.suffix + '.tmp')
    temp_path.write_text(json.dumps(payload, indent=2, default=str))
    os.replace(temp_path, path)


def process_session(session_name: str, log_path: pathlib.Path, args, record: dict) -> None:
    """
    Run the full refresh for one session, filling `record` as it goes.

    Raises on failure; the caller turns that into a report entry. `record` is updated in
    place so whatever was learned before the failure -- the RDS warnings above all -- still
    reaches the report.
    """
    session_path = local_path(session_name)
    record.update(preflight(session_name))

    free_gb = shutil.disk_usage(params.root).free / GIGA
    if free_gb < args.min_free_gb:
        raise RuntimeError(f"only {free_gb:.0f} GB free on {params.root}, "
                           f"need {args.min_free_gb} GB")

    # 1. delete the local session folder
    shutil.rmtree(session_path, ignore_errors=True)

    # 2. download the ephys files and the ksort folder
    run_bnd(['dl', session_name], log_path)
    record['dropped_stale'] = drop_stale_downloads(session_path)
    record['gb_downloaded'] = round(folder_size(session_path) / GIGA, 1)

    # 3. regenerate the NWB and pyaldata, using the existing kilosort results
    run_bnd(['to-pyal', session_name, '-c', '-K'], log_path)

    nwb_files = sorted(session_path.glob('*.nwb'))
    mat_files = sorted(file for file in session_path.glob('*.mat')
                       if 'pyaldata' in file.name)
    if len(nwb_files) != 1 or not mat_files:
        raise RuntimeError(f"conversion produced {len(nwb_files)} .nwb and "
                           f"{len(mat_files)} pyaldata .mat files")
    record['mat_files'] = [file.name for file in mat_files]

    # 4. upload the new files
    if args.no_upload:
        record['uploaded'] = None
    else:
        run_bnd(['up', session_name], log_path)
        remote = remote_path(session_name)
        expected = [nwb_files[0].name] + record['mat_files']
        missing = [name for name in expected if not (remote / name).exists()]
        record['uploaded'] = not missing
        if missing:
            record['warnings'].append(f"not on RDS after upload: {missing}")

    # 5. remove the big local files
    record['gb_freed'] = 0.0 if args.no_cleanup else round(
        cleanup_local(session_path) / GIGA, 1)


def main():
    parser = argparse.ArgumentParser(
        description="Regenerate NWB + pyaldata for every FR-BCI session with bnd >= 0.2.")
    parser.add_argument('--outdir', type=pathlib.Path,
                        default=pathlib.Path.home() / 'bnd-refresh',
                        help="where report.json, state.json and the per-session logs go")
    parser.add_argument('--sessions', nargs='+', default=None,
                        help="only these sessions, instead of every FR-BCI session")
    parser.add_argument('--animal', default=None, help="only this animal's FR-BCI sessions")
    parser.add_argument('--limit', type=int, default=None,
                        help="stop after this many sessions")
    parser.add_argument('--dry-run', action='store_true',
                        help="print the session list and the RDS preflight, change nothing")
    parser.add_argument('--retry-failed', action='store_true',
                        help="also reprocess sessions the state file marks as failed")
    parser.add_argument('--min-free-gb', type=float, default=200,
                        help="skip a session if less free space than this on the data disk")
    parser.add_argument('--no-upload', action='store_true', help="skip `bnd up`")
    parser.add_argument('--no-cleanup', action='store_true',
                        help="keep the local .bin files and _ksort folder")
    args = parser.parse_args()

    version = check_bnd_version()
    print(f"using bnd {version} at {BND_BINARY}")

    if args.sessions:
        session_list = list(args.sessions)
    else:
        prof = profileTools.profile()
        # every FR session, so the refresh drops the standard quality filters
        session_list, _ = defs.get_fr_sessions(
            prof, has_feedback=None, spikeglx_crashed=None, good_lickometer=None, is_bad=None)
        if args.animal:
            session_list = [name for name in session_list if name.startswith(args.animal)]

    args.outdir.mkdir(parents=True, exist_ok=True)
    log_dir = args.outdir / 'logs'
    log_dir.mkdir(exist_ok=True)
    report_path = args.outdir / 'report.json'
    state_path = args.outdir / 'state.json'

    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    report = json.loads(report_path.read_text()) if report_path.exists() else []

    skip_states = {'done'} if args.retry_failed else {'done', 'failed'}
    pending = [name for name in session_list if state.get(name) not in skip_states]
    if args.limit:
        pending = pending[:args.limit]

    print(f"{len(session_list)} FR-BCI session(s); {len(pending)} pending "
          f"({len(session_list) - len(pending)} already in {state_path.name})")
    print(f"free on {params.root}: {shutil.disk_usage(params.root).free / GIGA:.0f} GB")

    if args.dry_run:
        for name in pending:
            try:
                flags = preflight(name)
            except Exception as error:
                print(f"  {name}: PREFLIGHT ERROR {error}")
                continue
            note = '; '.join(flags['warnings']) if flags['warnings'] else 'ok'
            print(f"  {name}: pose={flags['has_pose']} ksort={flags['has_ksort']} -- {note}")
        return

    for session_name in tqdm(pending, desc='sessions'):
        log_path = log_dir / f"{session_name}.log"
        started = time.time()
        record = {}
        try:
            process_session(session_name, log_path, args, record)
            record['status'] = 'done'
        except Exception as error:
            record['status'] = 'failed'
            record['error'] = str(error)
            record['traceback'] = traceback.format_exc()
            tqdm.write(f"[FAILED] {session_name}: {error}")

        record['session'] = session_name
        record['seconds'] = round(time.time() - started)
        record['log'] = str(log_path)
        report = [entry for entry in report if entry.get('session') != session_name]
        report.append(record)
        state[session_name] = record['status']
        write_json(report_path, report)
        write_json(state_path, state)

        for warning in record.get('warnings', []):
            tqdm.write(f"[warning] {session_name}: {warning}")
        if record['status'] == 'done':
            tqdm.write(f"[done] {session_name} in {record['seconds'] // 60} min, "
                       f"uploaded={record['uploaded']}, freed {record['gb_freed']} GB")

    failed = [entry for entry in report if entry['status'] == 'failed']
    warned = [entry for entry in report if entry.get('warnings')]
    print(f"\n{len(report)} session(s) processed: "
          f"{len(report) - len(failed)} done, {len(failed)} failed, {len(warned)} with warnings")
    for entry in failed:
        print(f"  FAILED {entry['session']}: {entry['error']}")
    print(f"report: {report_path}")


if __name__ == '__main__':
    main()
