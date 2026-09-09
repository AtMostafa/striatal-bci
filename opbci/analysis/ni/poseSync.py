"""Pose access for the ni-*.ipynb notebooks.

Pose ships inside the pyaldata as `camera_{view}_{keypoint}` columns, `(T, 3)` per trial
(x, y, confidence), already on the neural bin grid - `camera_pose_from_columns` reads them.

The rest of the module serves questions about the *unaligned* camera clock - frame-timing
jitter, raw tracking confidence - which the aligned columns cannot answer. See
ni-camera-quality-check.ipynb.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from opbci import params, dataTools, fileTools


def session_camera_names(df: pd.DataFrame) -> list[str]:
    """Camera prefixes present in the pyaldata. Keypoint names are always two tokens
    (hip_center, right_paw, ...), so the camera is everything before the last two.
    """
    return sorted({col.rsplit('_', 2)[0] for col in df.columns if col.startswith('camera_')})


# def camera_pose_from_columns(
#     df: pd.DataFrame,
#     camera_name: str,
#     *,
#     dead_keypoint_confidence: float = 0.05,
# ) -> tuple[np.ndarray, np.ndarray, list[str]]:
#     """`camera_pose_per_trial` flattened: pose `(n_bins, n_keypoints, 2)` and confidence
#     `(n_bins, n_keypoints)` across the whole session.

#     Keypoints this camera never sees still ship as all-NaN columns; those are dropped, so a
#     caller can check `pose.shape[1] == 0` for a camera with nothing usable.

#     Use this only for whole-session statistics. Anything that needs the data back per trial
#     must call `camera_pose_per_trial` instead - `n_bins` is not `sum(trial_length)`, so
#     re-splitting this on `trial_length` silently misaligns every trial after the first
#     disagreement.
#     """
#     pose, confidence, keypoint_names = camera_pose_per_trial(
#         df, camera_name, dead_keypoint_confidence=dead_keypoint_confidence)
#     return np.concatenate(pose), np.concatenate(confidence), keypoint_names


def camera_pose_per_trial(
    df: pd.DataFrame,
    camera_name: str,
    *,
    dead_keypoint_confidence: float = 0.05,
) -> tuple[list[np.ndarray], list[np.ndarray], list[str]]:

    cols = sorted(col for col in df.columns if col.startswith(f'{camera_name}_'))
    if not cols:
        return ([np.empty((n, 0, 2)) for n in df['trial_length']],
                [np.empty((n, 0)) for n in df['trial_length']], [])

    per_trial = [np.stack([np.asarray(df[col].values[i]) for col in cols], axis=1)
                 for i in range(len(df))]

    live = np.nanmedian(
        np.concatenate([trial[:, :, 2] for trial in per_trial]), axis=0
    ) >= dead_keypoint_confidence
    keypoint_names = [col[len(camera_name) + 1:] for col, ok in zip(cols, live) if ok]
    pose = [trial[:, live, :2] for trial in per_trial]
    confidence = [trial[:, live, 2] for trial in per_trial]
    return pose, confidence, keypoint_names


def find_pose_h5_candidates(session: dataTools.bci_session, camera_name: str | None = None) -> list[Path]:
    """All pose-tracking .h5 files for a session, optionally filtered to one camera."""
    pose_roots = [
        params.rds / 'data' / 'raw' / session.animal / session.session / f'{session.session}_pose_estimation',
        params.rds / 'raw' / session.animal / session.session / f'{session.session}_pose_estimation',
    ]
    pose_root = next((root for root in pose_roots if root.exists()), None)
    if pose_root is None:
        searched = '\n'.join(str(root) for root in pose_roots)
        raise FileNotFoundError(f'Pose directory does not exist. Looked in:\n{searched}')

    candidates = fileTools.find_file(pose_root, ('.h5',))
    if camera_name is not None:
        camera_token = camera_name.lower()
        filtered = [p for p in candidates if camera_token in str(p).lower()]
        if filtered:
            candidates = filtered

    if not candidates:
        raise FileNotFoundError(f'No pose .h5 files found under: {pose_root}')

    return candidates


def _resolve_pose_frame_times(pose_path: Path, n_frames: int) -> np.ndarray:
    """Real per-frame capture times, on the camera's own acquisition clock.

    Pose folders are named by role ('Camera_Side_Right') but the raw metadata indexes cameras
    numerically, so the '<n>_interp_idxs.npy' sidecar supplies the mapping. Interpolating the
    metadata's (frame_id -> timestamp) curve onto 0..n_frames-1 recovers the true, non-uniform
    timing, dropped frames included.

    Raises rather than assuming an fps: no fps is stored anywhere in the pose files (checked),
    so a guess would silently misalign pose against neural time. Callers already skip on
    exception.
    """
    camera_num = None
    for candidate in sorted(pose_path.parent.glob('Camera_*_interp_idxs.npy')):
        match = re.match(r'Camera_(\d+)_interp_idxs\.npy', candidate.name)
        if match:
            camera_num = int(match.group(1))
            break

    metadata_csv = None
    for parent in pose_path.parents:
        candidates = sorted(parent.glob('*_cameras/metadata.csv'))
        if candidates:
            metadata_csv = candidates[0]
            break

    if camera_num is not None and metadata_csv is not None:
        metadata = pd.read_csv(metadata_csv, sep=';')
        cam = metadata[metadata['frame_camera_name'] == f'Camera_{camera_num}']
        if not cam.empty:
            cam = cam.sort_values('frame_id')
            frame_id = cam['frame_id'].to_numpy(dtype=float)
            frame_id, unique_idx = np.unique(frame_id, return_index=True)
            raw_timestamp_ns = cam['frame_timestamp'].to_numpy(dtype=float)[unique_idx]
            time_seconds = (raw_timestamp_ns - raw_timestamp_ns[0]) / 1e9
            return np.interp(np.arange(n_frames, dtype=float), frame_id, time_seconds)
        raise RuntimeError(
            f'Camera_{camera_num} has no rows in {metadata_csv}; cannot resolve real frame '
            f'times for {pose_path.name}, and there is no fps to fall back to.'
        )
    raise RuntimeError(
        f'No raw camera acquisition metadata found near {pose_path}; cannot resolve real '
        'frame times, and there is no fps to fall back to.'
    )


def _load_skeleton_names(pose_h5: Path) -> list[str]:
    """Keypoint names from the sidecar SLEAP .slp file, in this camera's own node order (not
    the file's global node list order).
    """
    slp_path = pose_h5.parent / pose_h5.name.replace('.analysis.h5', '.slp.predictions.slp')
    with h5py.File(slp_path, 'r') as h5f:
        meta = json.loads(h5f['metadata'].attrs['json'])
    global_nodes = [n['name'] for n in meta['nodes']]
    local_ids = [n['id'] for n in meta['skeletons'][0]['nodes']]
    return [global_nodes[i] for i in local_ids]


def load_raw_pose(pose_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Raw keypoints/confidence/timestamps from a SLEAP .analysis.h5 - the unaligned camera
    clock, not the neural bin grid. Use the pyaldata `camera_*` columns for aligned pose;
    this is for questions about the raw timeline itself.

    `tracks`' layout varies by SLEAP export version - handled inline as whichever axis holds
    the x/y pair, then transposed to (n_frames, n_nodes, 2).
    """
    with h5py.File(pose_path, 'r') as h5f:
        if 'tracks' not in h5f:
            raise ValueError(f'Unsupported HDF5 pose layout in {pose_path}')
        tracks = np.asarray(h5f['tracks'])
        if tracks.ndim == 4 and tracks.shape[1] == 2:
            x, y = tracks[0, 0, :, :], tracks[0, 1, :, :]
        elif tracks.ndim == 4 and tracks.shape[0] == 2:
            x, y = tracks[0, 0, :, :], tracks[1, 0, :, :]
        elif tracks.ndim == 3 and tracks.shape[0] == 2:
            x, y = tracks[0, :, :], tracks[1, :, :]
        else:
            raise ValueError(f'Unsupported pose track layout with shape {tracks.shape}')
        keypoints = np.stack([np.asarray(x).T, np.asarray(y).T], axis=2)
        n_nodes = keypoints.shape[1]

        try:
            keypoint_names = _load_skeleton_names(pose_path)
        except Exception:
            keypoint_names = []
        if len(keypoint_names) != n_nodes:
            keypoint_names = [f'node_{i}' for i in range(n_nodes)]

        frames = np.asarray(h5f['frames']).astype(np.int64) if 'frames' in h5f else np.arange(keypoints.shape[0])
        if 'point_scores' in h5f:
            # SLEAP layout: (n_tracks, n_nodes, n_frames) -> (n_frames, n_nodes)
            point_scores = np.asarray(h5f['point_scores'])[0].T
        else:
            point_scores = np.ones((keypoints.shape[0], n_nodes), dtype=float)

    time_seconds = _resolve_pose_frame_times(pose_path, n_frames=keypoints.shape[0])
    return time_seconds, keypoints, frames, keypoint_names, point_scores


def camera_pose_files(session: dataTools.bci_session) -> list[tuple[str, Path]]:
    """Every (camera_name, pose_h5_path) pair for this session. The camera name is the
    `Camera_*` segment of the pose file's path; lowercased it matches the pyaldata's
    `camera_{view}_*` column prefix.
    """
    pairs = []
    for pose_h5 in find_pose_h5_candidates(session):
        camera_match = re.search(r'Camera_[^/\\]+', str(pose_h5))
        pairs.append((camera_match.group(0) if camera_match else pose_h5.parent.name, pose_h5))
    return pairs
