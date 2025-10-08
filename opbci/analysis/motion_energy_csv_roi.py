"""
Motion Energy Calculator with ROI & FPS Override - CSV Output Script

This script:
1. Allows interactive selection of a Region of Interest (ROI) for each camera.
2. Calculates motion energy from session videos within the selected ROI.
3. Allows specifying a known FPS for accurate timestamp calculation.
4. Saves the motion energy data as CSV files for each camera.
5. Optionally processes multiple cameras in parallel with memory-aware worker limiting.

Usage:
  python motion_energy_csv_roi.py <session_name>
    [--fps FPS]
    [--sample-rate RATE]
    [--output-dir OUTPUT_DIR]
    [--no-roi]
    [--force]
    [--no-parallel]
    [--max-workers N]
    [--mem-frac F]  # fraction of available RAM to use (default 0.5)
    [--base-data-dir PATH]  # override base data directory when locating sessions
"""

import argparse
import json
import logging
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Optional, Union

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

DEFAULT_CONFIG: Dict[str, Union[str, None, Dict[str, str]]] = {
    "base_data_dir": "/data/raw",
    "output_base_dir": None,
    "video_subdir": "cameras",
    "offline_processed_pattern": "*_offline_processed_g0_g1.npz",
    "pycontrol_pattern": "*pycontrol*.txt",
    "node_patterns": {
        "node1": "*_Node1.txt",
        "node2": "*_Node2.txt",
        "node3": "*_Node3.txt",
        "main": "*_Main.txt",
    },
    "log_keywords": {},
}

SCRIPT_CONFIG_OVERRIDES: Dict[str, Optional[str]] = {
    "base_data_dir": None,       # e.g. "/Volumes/data"
    "output_base_dir": None,    # e.g. "/Volumes/analysis"
}


def _unique(iterable):
    """Yield unique items from an iterable while preserving order."""
    seen = set()
    for item in iterable:
        if item in seen:
            continue
        seen.add(item)
        yield item


def _resolve_config_path(config_path: Optional[Union[str, Path]], must_exist: bool) -> Optional[Path]:
    """Return a candidate config path based on explicit inputs and common locations."""
    candidates = []

    if config_path:
        candidates.append(Path(config_path).expanduser())

    env_path = os.environ.get("BCI_CONFIG_PATH")
    if env_path:
        candidates.append(Path(env_path).expanduser())

    script_path = Path(__file__).resolve()
    search_dirs = [Path.cwd(), script_path.parent, *script_path.parents]
    for directory in _unique(dir_path.resolve() for dir_path in search_dirs if dir_path):
        candidates.append(directory / "config.json")

    seen_paths = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen_paths:
            continue
        seen_paths.add(resolved)
        if must_exist:
            if resolved.is_file():
                return resolved
        else:
            if resolved.parent.exists():
                return resolved
    return None


def _apply_script_overrides(config: Dict) -> Dict:
    """Apply hard-coded overrides defined near the top of this script."""
    updated = dict(config)
    for key, value in SCRIPT_CONFIG_OVERRIDES.items():
        if value:
            updated[key] = str(Path(value).expanduser())
    return updated


def load_config(config_path: Optional[Union[str, Path]] = None) -> Dict:
    """Load configuration from JSON file if available, otherwise fall back to defaults."""
    resolved = _resolve_config_path(config_path, must_exist=True)
    if resolved is not None:
        with open(resolved, "r") as f:
            return _apply_script_overrides(json.load(f))
    return _apply_script_overrides(dict(DEFAULT_CONFIG))


def get_session_path(session_name: str, config: Optional[Dict] = None) -> Path:
    """
    Get full session path from session name.
    
    Parameters
    ----------
    session_name : str
        Session name in format: {subject}_{date}_{time}
        e.g., "M069_2025_05_20_17_00"
    config : dict, optional
        Configuration dictionary. If None, loads from default config.
        
    Returns
    -------
    Path
        Full path to session directory
    """
    if config is None:
        config = load_config()
    
    # Extract subject name from session name
    subject_name = session_name.split('_')[0]
    
    # Build full path
    base_dir = Path(config['base_data_dir'])
    session_path = base_dir / subject_name / session_name
    
    return session_path


def get_output_path(session_name: str, analysis_name: str = "bci_analysis", 
                    config: Optional[Dict] = None) -> Path:
    """
    Get output path for analysis results.
    
    Parameters
    ----------
    session_name : str
        Session name
    analysis_name : str
        Name of analysis (used in output directory name)
    config : dict, optional
        Configuration dictionary
        
    Returns
    -------
    Path
        Output directory path
    """
    if config is None:
        config = load_config()
    
    session_path = get_session_path(session_name, config)
    
    # Check if custom output base directory is specified
    if config.get('output_base_dir'):
        output_base = Path(config['output_base_dir'])
        subject_name = session_name.split('_')[0]
        output_dir = output_base / subject_name / session_name / f"{session_name}_{analysis_name}"
    else:
        # Default: save in session directory
        output_dir = session_path / f"{session_name}_{analysis_name}"
    
    return output_dir


def get_video_dir(session_name: str, config: Optional[Dict] = None) -> Path:
    """
    Get video directory path.
    
    Parameters
    ----------
    session_name : str
        Session name
    config : dict, optional
        Configuration dictionary
        
    Returns
    -------
    Path
        Video directory path
    """
    if config is None:
        config = load_config()
    
    session_path = get_session_path(session_name, config)
    video_subdir = config.get('video_subdir', 'cameras')
    
    return session_path / f"{session_name}_{video_subdir}"


def update_config(updates: Dict, config_path: Optional[Union[str, Path]] = None) -> None:
    """Update configuration file with new values."""
    config = load_config(config_path)
    config.update(updates)

    target_path = _resolve_config_path(config_path, must_exist=False)
    if target_path is None:
        target_path = Path.cwd() / "config.json"

    with open(target_path, "w") as f:
        json.dump(config, f, indent=2)


def find_log_files(session_name: str, config: Optional[Dict] = None) -> Dict[str, Path]:
    """Find all log files for a session using keyword patterns."""
    if config is None:
        config = load_config()

    session_path = get_session_path(session_name, config)
    log_files: Dict[str, Path] = {}

    log_keywords = config.get('log_keywords', {}) or {}
    for log_type, keyword in log_keywords.items():
        if not keyword:
            continue
        log_file = next(session_path.glob(f"*{keyword}*"), None)
        if log_file is not None:
            log_files[log_type] = log_file

    pycontrol_pattern = config.get('pycontrol_pattern', '*-*-*-*-*.txt')
    for pycontrol_file in session_path.glob(pycontrol_pattern):
        if session_name in pycontrol_file.name:
            log_files.setdefault('pycontrol', pycontrol_file)
            break

    return log_files


# Convenience function to check if we're dealing with a session name or path
def parse_session_input(session_input: str, config: Optional[Dict] = None) -> tuple[str, Path]:
    """Parse a session input which could be either a session name or full path."""
    path = Path(session_input)

    if path.exists() and path.is_dir():
        return path.name, path

    session_name = session_input
    config_local = config or load_config()
    session_path = get_session_path(session_name, config_local)

    if not session_path.exists():
        base_dir = config_local.get('base_data_dir', 'unknown')
        raise FileNotFoundError(
            f"Session path not found: {session_path}\n"
            f"Make sure the base_data_dir in config.json is correct: {base_dir}"
        )

    return session_name, session_path




# Set up logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
logger = logging.getLogger("motion_energy_csv")

# ROI configuration functions
def load_roi_config(session_path):
    """Load ROI configuration from JSON file if it exists."""
    config_path = session_path / "motion_energy_roi_config.json"
    if config_path.exists():
        try:
            with open(config_path, 'r') as f:
                roi_config = json.load(f)
                logger.info(f"Loaded ROI configuration from {config_path}")
                return roi_config
        except Exception as e:
            logger.warning(f"Failed to load ROI config: {e}")
    return {}

def get_roi_from_config(roi_config, camera_num):
    """Get ROI for specific camera from configuration."""
    camera_key = f"camera_{camera_num}"
    if camera_key in roi_config:
        roi = roi_config[camera_key]
        # Convert from dict format to tuple format expected by calculate_motion_energy
        return (roi['x'], roi['y'], roi['width'], roi['height'])
    return None

# --- select_roi_and_confirm function (Identical to above, include here) ---
def select_roi_and_confirm(video_path):
    """ Allows the user to select an ROI for a video and confirm it. """
    video_path = Path(video_path)
    cap = cv2.VideoCapture(str(video_path))
    ret, frame = cap.read()
    if not ret:
        logger.error(f"Cannot read video frame for ROI selection from {video_path}.")
        cap.release()
        return None

    window_name_select = f"Select ROI for {video_path.name} (Press ENTER or SPACE to confirm, C to cancel)"
    roi = cv2.selectROI(window_name_select, frame, False, False)
    cv2.destroyWindow(window_name_select)

    if roi == (0, 0, 0, 0):
        logger.warning(f"ROI selection cancelled for {video_path.name}. Processing full frame.")
        cap.release()
        return None

    x, y, w, h = roi
    frame_with_roi = frame.copy()
    cv2.rectangle(frame_with_roi, (x, y), (x + w, y + h), (0, 255, 0), 2)
    window_name_check = f"Check ROI for {video_path.name} (Press 'c' to confirm, 'r' to re-select)"
    cv2.imshow(window_name_check, frame_with_roi)
    logger.info(f"Showing ROI for {video_path.name}. Press 'c' to confirm, or 'r' to re-select.")

    while True:
        key = cv2.waitKey(0) & 0xFF
        if key == ord('c'):
            logger.info(f"ROI confirmed for {video_path.name}.")
            cv2.destroyWindow(window_name_check)
            cap.release()
            return roi
        elif key == ord('r'):
            logger.info(f"Re-selecting ROI for {video_path.name}.")
            cv2.destroyWindow(window_name_check)
            cap.release()
            return select_roi_and_confirm(video_path)
        else:
            logger.warning("Invalid key pressed. Press 'c' to confirm or 'r' to re-select.")

def _get_first_frame_size(video_path):
    """Return (width, height) of the first frame, or (None, None) on failure."""
    cap = cv2.VideoCapture(str(video_path))
    try:
        ret, frame = cap.read()
        if not ret or frame is None:
            return None, None
        h, w = frame.shape[:2]
        return w, h
    finally:
        cap.release()

# --- calculate_motion_energy function ---
def calculate_motion_energy(video_path, roi=None, sample_rate=None, force_fps=None, show_progress=True):
    """ Calculate motion energy for each frame, using specified ROI and FPS. """
    video_path = Path(video_path)

    if not video_path.exists():
        logger.warning(f"Video file not found: {video_path}")
        return np.array([]), np.array([]), np.array([])

    try:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logger.warning(f"Could not open video: {video_path}")
            return np.array([]), np.array([]), np.array([])

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if force_fps:
            fps = force_fps
            logger.info(f"Using user-provided FPS: {fps}")
        else:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps == 0:
                logger.error(f"Could not read FPS from {video_path} and --fps not provided. Cannot proceed.")
                cap.release()
                return np.array([]), np.array([]), np.array([])
            logger.warning(f"Using FPS from video file: {fps:.2f}. This might be inaccurate. Use --fps to override.")

        logger.info(f"Processing video with {frame_count} frames at {fps:.2f} fps")

        motion_energy = []
        timestamps = []
        frame_numbers = []

        ret, prev_frame = cap.read()
        if not ret:
            logger.warning("Failed to read first frame")
            cap.release()
            return np.array([]), np.array([]), np.array([])

        if roi:
            x, y, w, h = roi
            prev_frame = prev_frame[y:y+h, x:x+w]

        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        current_frame_num = 0
        pbar = tqdm(total=frame_count, desc=f"Processing {video_path.name}") if show_progress else None

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            current_frame_num += 1
            if pbar:
                pbar.update(1)

            if sample_rate is not None and current_frame_num % sample_rate != 0:
                continue

            if roi:
                x, y, w, h = roi
                frame = frame[y:y+h, x:x+w]

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frame_diff = cv2.absdiff(gray, prev_gray)
            energy = np.sum(frame_diff)

            motion_energy.append(energy)
            timestamps.append(current_frame_num / fps)
            frame_numbers.append(current_frame_num)
            prev_gray = gray

        if pbar:
            pbar.close()
        cap.release()
        return np.array(motion_energy), np.array(timestamps), np.array(frame_numbers)

    except Exception as e:
        logger.error(f"Error processing video {video_path}: {str(e)}")
        return np.array([]), np.array([]), np.array([])


def _write_motion_csv(csv_path, frame_numbers, timestamps, motion_energy, roi=None):
    """Write motion energy results to CSV."""
    df = pd.DataFrame({
        'frame_number': frame_numbers,
        'timestamp': timestamps,
        'motion_energy': motion_energy
    })
    if roi:
        df.attrs['roi'] = {'x': roi[0], 'y': roi[1], 'width': roi[2], 'height': roi[3]}
    df.to_csv(csv_path, index=False)


def _compute_and_save_task(task):
    """Worker function to compute motion energy and save CSV.

    Parameters in task dict:
      - video_file: Path
      - camera_num: int
      - roi: tuple or None
      - sample_rate: int or None
      - force_fps: float or None
      - csv_path: Path
    Returns: (csv_path_str, n_points) on success, or (None, 0) on failure.
    """
    video_file = Path(task['video_file'])
    roi = task.get('roi')
    sample_rate = task.get('sample_rate')
    force_fps = task.get('force_fps')
    csv_path = Path(task['csv_path'])

    try:
        motion_energy, timestamps, frame_numbers = calculate_motion_energy(
            video_file, roi=roi, sample_rate=sample_rate, force_fps=force_fps, show_progress=False
        )
        if len(motion_energy) > 0:
            _write_motion_csv(csv_path, frame_numbers, timestamps, motion_energy, roi=roi)
            return str(csv_path), int(len(motion_energy))
        else:
            return None, 0
    except Exception:
        # Avoid verbose cross-process tracebacks here; main process logs results
        return None, 0

def _read_mem_available_bytes():
    """Return MemAvailable bytes from /proc/meminfo, or None if unavailable."""
    try:
        with open('/proc/meminfo', 'r') as f:
            for line in f:
                if line.startswith('MemAvailable:'):
                    parts = line.split()
                    # Value is in kB
                    return int(parts[1]) * 1024
    except Exception:
        return None
    return None


def _estimate_workers(tasks, mem_frac=0.5, max_workers=None):
    """Estimate a safe number of workers based on CPU and memory.

    Heuristic memory model per worker: 256MB base + 12 bytes per ROI pixel.
    Uses the largest ROI (or full frame size when ROI is None) across tasks.
    """
    cpu_limit = max(1, (os.cpu_count() or 1) - 1)
    if not tasks:
        return 1

    # Determine the maximum pixel area among tasks
    max_pixels = 0
    for t in tasks:
        roi = t.get('roi')
        if roi and all(isinstance(v, (int, float)) for v in roi):
            _, _, w, h = roi
            max_pixels = max(max_pixels, int(w) * int(h))
        else:
            # Need to infer from first frame size
            w, h = _get_first_frame_size(t['video_file'])
            if w is not None and h is not None:
                max_pixels = max(max_pixels, int(w) * int(h))

    # Heuristic bytes per worker
    bytes_per_worker = 256 * 1024 * 1024 + max_pixels * 12
    mem_avail = _read_mem_available_bytes()
    if mem_avail is None:
        mem_limit = cpu_limit
    else:
        usable = max(1, int(mem_avail * float(mem_frac)))
        mem_limit = max(1, usable // max(1, bytes_per_worker))

    limit = min(cpu_limit, mem_limit, len(tasks))
    if max_workers is not None:
        limit = min(limit, int(max_workers))
    return max(1, limit)


def process_session_videos(
    session_path,
    output_dir=None,
    interactive_roi=True,
    sample_rate=None,
    force_fps=None,
    force_recompute=False,
    parallel=True,
    max_workers=None,
    mem_frac=0.5,
):
    """ Process videos, select ROIs, and save motion energy to CSV using specified FPS.

    If parallel=True, processes camera videos in parallel with a memory-aware
    worker limit. ROI selection (if needed) is performed sequentially first.
    """
    session_path = Path(session_path)
    session_name = session_path.name
    video_dir = session_path / f"{session_name}_cameras"
    output_dir = Path(output_dir) if output_dir else video_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Processing videos in {session_path}")
    logger.info(f"Output directory: {output_dir}")

    # Look for videos in {session_name}_cameras directory
    video_files = list(video_dir.glob("Camera_*.avi"))
    if not video_files:
        logger.warning(f"No camera videos found in {video_dir}")
        return []

    logger.info(f"Found {len(video_files)} video files: {[v.name for v in video_files]}")

    # Try to load ROI configuration
    roi_config = load_roi_config(session_path)
    
    # Resolve ROI assignments first (sequential, to avoid GUI issues)
    rois_by_camera = {}
    for video_file in video_files:
        camera_num = int(video_file.stem.split('_')[1])
        roi = get_roi_from_config(roi_config, camera_num)
        if roi is None and interactive_roi:
            logger.info(f"Selecting ROI for {video_file.name} (Camera {camera_num})")
            roi = select_roi_and_confirm(video_file)
        rois_by_camera[camera_num] = roi

    # Build task list and include ROI suffix in output filenames
    tasks = []
    preexisting = []
    for video_file in video_files:
        camera_num = int(video_file.stem.split('_')[1])
        roi = rois_by_camera.get(camera_num)
        roi_suffix = ""
        if roi:
            x, y, w, h = roi
            roi_suffix = f"_roi_{x}_{y}_{w}_{h}"
        csv_filename = f"motion_energy_camera_{camera_num}{roi_suffix}.csv"
        csv_path = output_dir / csv_filename

        if csv_path.exists() and not force_recompute:
            preexisting.append(csv_path)
            continue

        tasks.append({
            'video_file': str(video_file),
            'camera_num': camera_num,
            'roi': roi,
            'sample_rate': sample_rate,
            'force_fps': force_fps,
            'csv_path': str(csv_path),
        })

    if not tasks:
        if preexisting:
            logger.info("All motion energy CSVs already exist. Use --force to recompute.")
        return preexisting

    # Decide parallelism
    csv_files = list(preexisting)
    if parallel:
        workers = _estimate_workers(tasks, mem_frac=mem_frac, max_workers=max_workers)
        logger.info(f"Running {len(tasks)} video(s) with up to {workers} parallel worker(s)")
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as ex:
            futures = [ex.submit(_compute_and_save_task, t) for t in tasks]
            with tqdm(total=len(futures), desc="Videos") as pbar:
                for fut in as_completed(futures):
                    csv_path_str, n_points = fut.result()
                    if csv_path_str and n_points > 0:
                        csv_files.append(Path(csv_path_str))
                        logger.info(f"Saved {n_points} motion energy points to {csv_path_str}")
                    pbar.update(1)
    else:
        # Sequential fallback
        for t in tasks:
            video_file = Path(t['video_file'])
            roi = t.get('roi')
            sample_rate = t.get('sample_rate')
            force_fps = t.get('force_fps')
            csv_path = Path(t['csv_path'])
            motion_energy, timestamps, frame_numbers = calculate_motion_energy(
                video_file, roi=roi, sample_rate=sample_rate, force_fps=force_fps, show_progress=True
            )
            if len(motion_energy) > 0:
                _write_motion_csv(csv_path, frame_numbers, timestamps, motion_energy, roi=roi)
                csv_files.append(csv_path)
                logger.info(f"Saved {len(motion_energy)} motion energy points to {csv_path}")

    return csv_files

def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Calculate motion energy with ROI/FPS and save to CSV")
    parser.add_argument("session_name", help="Session name (e.g., M069_2025_05_20_17_00)")
    parser.add_argument("--fps", type=float, default=100, help="Force a specific FPS for timestamp calculation")
    parser.add_argument("--sample-rate", type=int, default=None, help="Sample rate for video processing (every Nth frame)")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to save CSV files (defaults to session_path)")
    parser.add_argument("--base-data-dir", type=str, default=None, help="Override the base data directory used to locate sessions")
    parser.add_argument("--no-roi", action="store_true", help="Disable interactive ROI selection and process full frames")
    parser.add_argument("--force", action="store_true", help="Force recomputation even if output files exist")
    parser.add_argument("--no-parallel", action="store_true", help="Disable parallel processing of cameras")
    parser.add_argument("--max-workers", type=int, default=None, help="Max parallel workers (default auto; memory-aware)")
    parser.add_argument("--mem-frac", type=float, default=0.5, help="Fraction of available RAM to use (default 0.5)")
    args = parser.parse_args()

    # Load configuration and apply CLI overrides
    config = load_config()
    if args.base_data_dir:
        config = dict(config)
        config["base_data_dir"] = str(Path(args.base_data_dir).expanduser())

    # Parse session input and get paths
    session_name, session_path = parse_session_input(args.session_name, config=config)

    csv_files = process_session_videos(
        session_path,
        args.output_dir,
        interactive_roi=not args.no_roi,
        sample_rate=args.sample_rate,
        force_fps=args.fps,
        force_recompute=args.force,
        parallel=not args.no_parallel,
        max_workers=args.max_workers,
        mem_frac=args.mem_frac,
    )

    if not csv_files:
        logger.error("No motion energy data calculated")
        return 1

    logger.info(f"Motion energy calculation complete! Created {len(csv_files)} CSV files.")
    return 0

if __name__ == "__main__":
    exit(main())