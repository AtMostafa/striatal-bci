"""Putative striatal cell-type classification via bombcell (Peters et al. 2021).

Labels every caudoputamen (CP) unit as putative MSN, FSI, TAN, or Unknown
(with UIN folded into Unknown by default) from whole-recording Kilosort
extracellular features computed by ``bombcell==0.94``, while overriding
bombcell 0.94's count-based ``propLongISI`` with the MATLAB time-fraction
definition.

Scientific caveats
------------------
- Labels are **putative** classes derived from extracellular waveform and ISI
  features; they are not validated against striatal optotagged ground truth.
  Recent optotagging work (Duhne et al., 2025, bioRxiv) supports wide waveforms
  as SPNs/MSNs but shows narrow-spiking units are not exclusively PV+ FSIs —
  interpret ``FSI`` as putative narrow-spiking interneurons.
- Thresholds (400 us duration, 40 ms post-spike suppression, 0.1 long-ISI time
  fraction) were calibrated on dorsal striatum, Neuropixels 30 kHz recordings,
  and Kilosort templates (Peters et al., 2021). Ventral striatum (VS) labels
  carry lower confidence.
- CP units near the CP/MOp white-matter border may include cortical or axonal
  units; ``ks_unit_guide`` records ``border_dist`` (channels from the dorsal
  CP border) so border counts can be audited.
- Low-firing-rate units yield noisy autocorrelograms (ACGs) and post-spike
  suppression (PSS) estimates; bombcell skips units with fewer than 100 spikes
  (mapped to ``Unknown``).

References
----------
- Peters, Fabre, Steinmetz, Harris & Carandini (2021) Nature 591:420-425.
- Fabre et al. bombcell (Zenodo doi:10.5281/zenodo.8172821).
- Schmitzer-Torbert & Redish (2008) Neuroscience 153:349-360.
- Yamin, Stern & Cohen (2013) J Neurosci 33:473-484.
- Duhne et al. (2025) bioRxiv doi:10.1101/2025.11.08.687375.
"""

from configparser import ConfigParser
import contextlib
import io
from pathlib import Path
import warnings

import h5py
import numpy as np
import pandas as pd

from . import dataTools
from .cacheTools import session_cache

# Peters et al. (2021) / bombcell striatal classification thresholds
DURATION_US = 400.0
PSS_MS = 40.0
LONG_ISI_S = 2.0
PROP_LONG_ISI = 0.1
DEFAULT_FS = 30_000.0
MIN_SPIKES = 100


def _resolve_session(session) -> dataTools.bci_session:
    """Coerce a session name or path into a ``bci_session`` object."""
    if isinstance(session, dataTools.bci_session):
        return session
    return dataTools.bci_session(session)


def _decode_strings(values) -> np.ndarray:
    """Convert an HDF5 string/bytes dataset into a 1-D numpy array of str."""
    return np.array([
        val.decode("utf-8") if isinstance(val, (bytes, np.bytes_)) else str(val)
        for val in values
    ])


def _nwb_path(session: dataTools.bci_session) -> Path:
    """Locate the local NWB file for a session (never touches RDS)."""
    nwb_file = session.session_path / f"{session.session}.nwb"
    if not nwb_file.exists():
        raise FileNotFoundError(f"Local NWB file not found: {nwb_file}")
    return nwb_file


def _probe_sample_rate(session: dataTools.bci_session, probe_name: str, ks_dir: Path) -> float:
    """Read ``imSampRate`` from the matching local ``.ap.meta`` file if present."""
    rec_name = ks_dir.parent.name
    candidates = [
        meta_path
        for meta_path in session.raw_paths.get("meta", [])
        if probe_name in meta_path.name and rec_name in str(meta_path)
    ]
    if not candidates:
        candidates = [
            meta_path
            for meta_path in session.raw_paths.get("meta", [])
            if probe_name in meta_path.name
        ]
    if not candidates:
        return DEFAULT_FS
    parser = ConfigParser()
    parser.optionxform = str
    parser.read_string("[meta]\n" + candidates[0].read_text())
    raw_rate = parser.get("meta", "imSampRate", fallback=None)
    return float(raw_rate) if raw_rate is not None else DEFAULT_FS


def _read_nwb_metadata(nwb_path: Path, area: str = "CP") -> tuple[pd.DataFrame, str, int]:
    """Replicate ``bnd/pipeline/pyaldata.py::_parse_pynwb_probe`` from local NWB.

    Returns ``(area_table, probe_name, total_units)`` where ``area_table`` has
    columns ``cluster_id``, ``channel``, ``rank``, ``kslabel``, ``border_dist``,
    ``probe``, and ``nwb_row``.
    """
    area_key = area.upper() if area.lower() == "cp" else area

    with h5py.File(nwb_path, "r") as nwb_file:
        electrodes = nwb_file["general"]["extracellular_ephys"]["electrodes"]
        group_names = _decode_strings(electrodes["group_name"][:])
        locations = _decode_strings(electrodes["location"][:])
        norm_locs = np.array([loc.replace("-", "_") for loc in locations])

        ecephys = nwb_file["processing"]["ecephys"]
        unit_groups = sorted(key for key in ecephys.keys() if key.startswith("units_"))
        if not unit_groups:
            raise ValueError(f"No units_* groups in {nwb_path}")

        chosen_group = None
        chosen_probe = None
        area_channels = np.array([], dtype=int)
        dorsal_border = np.nan

        for group_key in unit_groups:
            probe_name = group_key.split("_")[-1]
            probe_mask = group_names == probe_name
            probe_idx = np.flatnonzero(probe_mask)
            probe_locs = norm_locs[probe_mask]
            matched = probe_idx[probe_locs == area_key]
            if matched.size > 0:
                chosen_group = group_key
                chosen_probe = probe_name
                area_channels = matched
                non_area = probe_idx[(probe_locs != area_key) & (probe_idx > matched.min())]
                if non_area.size > 0:
                    dorsal_border = float(non_area.min())
                else:
                    dorsal_border = float(matched.max() + 1)
                break

        if chosen_group is None:
            raise ValueError(f"Area '{area}' not found in NWB electrodes: {nwb_path}")

        units = ecephys[chosen_group]
        waveforms = units["waveform_mean"][:]
        cluster_ids = units["original_cluster_id"][:].astype(int)
        ks_labels = _decode_strings(units["KSLabel"][:])
        total_units = int(waveforms.shape[0])

    chan_best = (waveforms ** 2).sum(axis=1).argmax(axis=-1).astype(int)
    area_rows = np.flatnonzero(np.isin(chan_best, area_channels))
    unsorted_ch = chan_best[area_rows]
    sort_order = np.argsort(unsorted_ch)
    sorted_rows = area_rows[sort_order]
    sorted_ch = unsorted_ch[sort_order]

    unique_ch, counts = np.unique(sorted_ch, return_counts=True)
    ranks = np.concatenate([np.arange(1, cnt + 1, dtype=int) for cnt in counts])
    border_dist = np.abs(dorsal_border - sorted_ch)

    guide_df = pd.DataFrame({
        "cluster_id": cluster_ids[sorted_rows],
        "channel": sorted_ch,
        "rank": ranks,
        "kslabel": ks_labels[sorted_rows],
        "border_dist": border_dist,
        "probe": chosen_probe,
        "nwb_row": sorted_rows,
    })
    return guide_df, chosen_probe, total_units


def prop_long_isi(spike_times: np.ndarray, long_isi: float = LONG_ISI_S) -> float:
    """MATLAB/Peters-equivalent fraction of total recording span in long ISIs.

    Bombcell 0.94's Python port computes the fraction of ISIs *by count*
    (``np.mean(isis > 2.0)``), whereas the MATLAB reference
    (``+bc/+ep/computePropLongISI.m``) and Peters et al. (2021) compute the
    fraction of *time* spent in ISIs exceeding ``long_isi`` seconds:

        sum(ISI[ISI > long_isi]) / (t_last - t_first)

    Parameters
    ----------
    spike_times : np.ndarray
        1-D array of spike times in seconds.
    long_isi : float
        Long-ISI threshold in seconds (default ``LONG_ISI_S = 2.0``).

    Returns
    -------
    float
        Time fraction in ``[0, 1]``, or ``np.nan`` if fewer than 2 spikes or
        zero span.
    """
    sorted_times = np.sort(np.asarray(spike_times, dtype=float).ravel())
    if sorted_times.size < 2:
        return float(np.nan)
    span = float(sorted_times[-1] - sorted_times[0])
    if span <= 0.0:
        return float(np.nan)
    intervals = np.diff(sorted_times)
    return float(intervals[intervals > long_isi].sum() / span)


def find_ks_dir(session, area: str = "CP") -> Path:
    """Locate the local Kilosort directory for a session's ``area`` probe.

    Searches strictly under ``session.session_path / f'{session}_ksort'``
    (never falls back to RDS). When multiple recordings (e.g. ``_g0``
    pre-recording and ``_g1`` main recording) exist, matches against the
    session's local NWB unit table (probe name and cluster count) so the
    correct recording is always selected.

    Raises
    ------
    FileNotFoundError
        If no matching local Kilosort directory exists.
    """
    sess = _resolve_session(session)
    ks_root = sess.session_path / f"{sess.session}_ksort"
    if not ks_root.is_dir():
        raise FileNotFoundError(f"Local Kilosort directory not found: {ks_root}")

    candidates = sorted({
        spike_file.parent
        for spike_file in ks_root.rglob("spike_times.npy")
        if (spike_file.parent / "templates.npy").is_file()
    })
    if not candidates:
        raise FileNotFoundError(f"No Kilosort output (spike_times.npy + templates.npy) in {ks_root}")

    nwb_file = _nwb_path(sess)
    guide_df, probe_name, total_units = _read_nwb_metadata(nwb_file, area=area)

    probe_matches = [cand for cand in candidates if cand.name.endswith(probe_name)]
    if probe_matches:
        candidates = probe_matches

    if len(candidates) == 1:
        return candidates[0]

    nwb_cids = set(guide_df["cluster_id"].tolist())
    exact_matches = []
    for cand in candidates:
        templates = np.load(cand / "templates.npy", mmap_mode="r")
        if int(templates.shape[0]) == total_units:
            clusters = np.load(cand / "spike_clusters.npy", mmap_mode="r")
            if nwb_cids.issubset(set(np.unique(clusters).tolist())):
                exact_matches.append(cand)

    if len(exact_matches) == 1:
        return exact_matches[0]

    if exact_matches:
        return exact_matches[-1]

    raise FileNotFoundError(
        f"Could not uniquely match a Kilosort directory in {ks_root} to NWB "
        f"(probe={probe_name}, n_units={total_units}); candidates={candidates}"
    )


@session_cache
def ks_unit_guide(session, area: str = "CP", validate: bool = True) -> pd.DataFrame:
    """Build and validate the Kilosort ``cluster_id -> (channel, rank)`` table.

    Replicates ``bnd/pipeline/pyaldata.py::_parse_pynwb_probe`` from the
    session's local NWB file. When ``validate=True``, verifies ``chan_best``,
    ``unit_guide``, ``kslabel``, and per-unit spike counts against the
    untrimmed raw ``session.pyal`` (allowing at most a +/-1 bin edge
    difference).

    If ``bnd to-pyal`` ran under a different NumPy version whose unstable
    ``np.argsort`` broke within-channel ties differently, units sharing the
    same ``chan_best`` are matched unambiguously to ``session.pyal`` via
    ``(kslabel, spike_count_first_half, spike_count_second_half)`` and then
    strictly re-validated.

    Parameters
    ----------
    session : dataTools.bci_session | str | Path
        Target session.
    area : str
        Brain area name matching NWB electrode ``location`` (default ``'CP'``).
    validate : bool
        Verify alignment against raw ``session.pyal`` (default ``True``).

    Returns
    -------
    pd.DataFrame
        Columns: ``cluster_id``, ``channel``, ``rank``, ``kslabel``,
        ``border_dist``, ``probe``.
    """
    sess = _resolve_session(session)
    nwb_file = _nwb_path(sess)
    guide_df, probe_name, _ = _read_nwb_metadata(nwb_file, area=area)

    if validate:
        raw_df = sess.pyal
        area_key = area.upper() if area.lower() == "cp" else area
        pyal_guide = np.asarray(raw_df[f"{area_key}_unit_guide"].iloc[0], dtype=int)
        pyal_chan = np.asarray(raw_df[f"{area_key}_chan_best"].iloc[0], dtype=int)
        pyal_ks = np.asarray(raw_df[f"{area_key}_kslabel"].iloc[0]).astype(str)

        mapped_guide = guide_df[["channel", "rank"]].to_numpy(dtype=int)
        mapped_chan = guide_df["channel"].to_numpy(dtype=int)

        if not np.array_equal(mapped_chan, pyal_chan):
            raise ValueError(f"{sess.session}: chan_best mismatch between NWB and raw pyaldata")
        if not np.array_equal(mapped_guide, pyal_guide):
            raise ValueError(f"{sess.session}: unit_guide mismatch between NWB and raw pyaldata")

        bin_width = float(raw_df["bin_size"].iloc[0])
        start_s = int(raw_df["idx_trial_start"].iloc[0]) * bin_width
        end_s = (int(raw_df["idx_trial_end"].iloc[-1]) + 1) * bin_width
        mid_row = len(raw_df) // 2
        mid_s = int(raw_df["idx_trial_start"].iloc[mid_row]) * bin_width

        n_units = len(pyal_chan)
        pyal_counts = np.zeros(n_units, dtype=int)
        pyal_first = np.zeros(n_units, dtype=int)
        for row_num, arr in enumerate(raw_df[f"{area_key}_spikes"].values):
            mat = np.asarray(arr)
            if mat.size == 0:
                continue
            if mat.ndim == 1:
                mat = mat.reshape(1, -1)
            row_sum = np.sum(mat, axis=0, dtype=int)
            pyal_counts += row_sum
            if row_num < mid_row:
                pyal_first += row_sum

        with h5py.File(nwb_file, "r") as nwb_handle:
            units = nwb_handle["processing"]["ecephys"][f"units_{probe_name}"]
            all_spikes = units["spike_times"][:]
            spike_ends = units["spike_times_index"][:]

        spike_starts = np.concatenate([[0], spike_ends[:-1]])
        nwb_rows = guide_df["nwb_row"].to_numpy(dtype=int)
        nwb_counts = np.empty(n_units, dtype=int)
        nwb_first = np.empty(n_units, dtype=int)
        edge_counts = np.empty(n_units, dtype=int)
        for idx, row_idx in enumerate(nwb_rows):
            unit_spikes = all_spikes[spike_starts[row_idx]:spike_ends[row_idx]]
            nwb_counts[idx] = int(np.sum((unit_spikes >= start_s) & (unit_spikes < end_s)))
            nwb_first[idx] = int(np.sum((unit_spikes >= start_s) & (unit_spikes < mid_s)))
            near_start = np.sum(np.abs(unit_spikes - start_s) <= bin_width)
            near_end = np.sum(np.abs(unit_spikes - end_s) <= bin_width)
            edge_counts[idx] = int(near_start + near_end)

        mapped_ks = guide_df["kslabel"].to_numpy(dtype=str)
        needs_realign = (
            not np.array_equal(mapped_ks, pyal_ks)
            or np.any(np.abs(nwb_counts - pyal_counts) > np.maximum(2, edge_counts))
        )

        if needs_realign:
            # Resolve unstable np.argsort tie-breaking strictly within each channel
            reordered = np.arange(n_units, dtype=int)
            for chan in np.unique(pyal_chan):
                pos = np.flatnonzero(pyal_chan == chan)
                if pos.size <= 1:
                    continue
                available = list(pos)
                assigned = []
                for target_idx in pos:
                    best_cand = None
                    best_cost = None
                    for cand_idx in available:
                        if mapped_ks[cand_idx] != pyal_ks[target_idx]:
                            continue
                        tot_err = abs(int(nwb_counts[cand_idx]) - int(pyal_counts[target_idx]))
                        half_err = abs(int(nwb_first[cand_idx]) - int(pyal_first[target_idx]))
                        cost = (tot_err, half_err)
                        if best_cost is None or cost < best_cost:
                            best_cost = cost
                            best_cand = cand_idx
                    if best_cand is None:
                        raise ValueError(
                            f"{sess.session}: cannot match kslabel on channel {chan}"
                        )
                    assigned.append(best_cand)
                    available.remove(best_cand)
                reordered[pos] = assigned

            guide_df = guide_df.iloc[reordered].reset_index(drop=True)
            guide_df["rank"] = pyal_guide[:, 1]
            nwb_counts = nwb_counts[reordered]
            edge_counts = edge_counts[reordered]
            mapped_ks = guide_df["kslabel"].to_numpy(dtype=str)

        if not np.array_equal(mapped_ks, pyal_ks):
            raise ValueError(f"{sess.session}: kslabel mismatch between NWB and raw pyaldata")

        count_diff = np.abs(nwb_counts - pyal_counts)
        bad_mask = count_diff > np.maximum(2, edge_counts)
        if np.any(bad_mask):
            worst_idx = int(np.argmax(count_diff))
            raise ValueError(
                f"{sess.session}: spike count mismatch on {int(bad_mask.sum())} units "
                f"(worst unit {worst_idx}: nwb={nwb_counts[worst_idx]}, "
                f"pyal={pyal_counts[worst_idx]}, diff={count_diff[worst_idx]})"
            )

    return guide_df.drop(columns=["nwb_row"]).reset_index(drop=True)


@session_cache
def ks_ephys_properties(session, area: str = "CP", recompute_ks: bool = False) -> pd.DataFrame:
    """Compute (or load) whole-recording bombcell ephys properties for a session.

    Runs ``bombcell.ephys_properties.run_all_ephys_properties`` on the session's
    local Kilosort directory, saves a persistent parquet table under
    ``<session_path>/<session>_bombcell/ephys_properties.parquet``, renames
    bombcell 0.94's count-based ``propLongISI`` to ``propLongISI_count``, and
    adds the corrected MATLAB time-fraction ``propLongISI``.

    Once the persistent parquet exists locally, subsequent calls reload it
    without requiring the bulky ``*_ksort`` directory to remain on disk (even
    if ``@session_cache`` is invalidated by a later ``opbci-profile.xlsx``
    edit), unless ``recompute_ks=True`` is explicitly passed.

    Features are computed on the **whole recording**, ignoring profile
    ``start_s``/``end_s`` trims (as in Peters et al., 2021).
    """
    sess = _resolve_session(session)
    bombcell_dir = sess.session_path / f"{sess.session}_bombcell"
    parquet_path = bombcell_dir / "ephys_properties.parquet"

    if not recompute_ks and parquet_path.is_file():
        return pd.read_parquet(parquet_path)

    ks_dir = find_ks_dir(sess, area=area)
    bombcell_dir.mkdir(parents=True, exist_ok=True)
    _, probe_name, _ = _read_nwb_metadata(_nwb_path(sess), area=area)
    sample_rate = _probe_sample_rate(sess, probe_name, ks_dir)

    sink = io.StringIO()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            from bombcell import ephys_properties as bc_ephys
            from bombcell import loading_utils as bc_load

            ephys_param = bc_ephys.get_ephys_parameters(str(ks_dir))
            ephys_param["ephys_sample_rate"] = sample_rate
            ephys_param["verbose"] = False

            spike_file = (
                ks_dir / "spike_times_corrected.npy"
                if (ks_dir / "spike_times_corrected.npy").is_file()
                else ks_dir / "spike_times.npy"
            )
            spike_samples = np.load(spike_file).squeeze()
            spike_templates = np.load(ks_dir / "spike_templates.npy").squeeze().astype(int)
            templates_white = np.load(ks_dir / "templates.npy")
            winv = np.load(ks_dir / "whitening_mat_inv.npy")
            templates_unwhite = np.einsum("ntc,cd->ntd", templates_white, winv)

            spike_clusters, templates_unwhite, _ = bc_load.handle_manual_curation(
                ks_dir, spike_templates, templates_unwhite, np.nan
            )
            spike_clusters = np.asarray(spike_clusters, dtype=int).ravel()
            spike_times = np.asarray(spike_samples, dtype=np.float64).ravel() / sample_rate

            order = np.argsort(spike_clusters, kind="mergesort")
            sorted_clusters = spike_clusters[order]
            sorted_times = spike_times[order]
            unique_ids, start_idx, counts = np.unique(
                sorted_clusters, return_index=True, return_counts=True
            )

            min_spikes = int(ephys_param.get("min_spikes_for_stats", MIN_SPIKES))
            prop_list = []
            for cid, start_pos, count in zip(unique_ids, start_idx, counts):
                entry = {
                    "unit_id": int(cid),
                    "postSpikeSuppression": np.nan,
                    "acg_tau_rise": np.nan,
                    "acg_tau_decay": np.nan,
                    "isi_cv": np.nan,
                    "isi_cv2": np.nan,
                    "isi_skewness": np.nan,
                    "prop_long_isi": np.nan,
                    "waveform_duration_peak_trough": np.nan,
                    "waveform_half_width": np.nan,
                    "peak_to_trough_ratio": np.nan,
                    "n_peaks": np.nan,
                    "n_troughs": np.nan,
                    "firing_rate_mean": np.nan,
                    "firing_rate_std": np.nan,
                    "fano_factor": np.nan,
                    "postSpikeSuppression_ms": np.nan,
                    "propLongISI": np.nan,
                    "waveformDuration_peakTrough_us": np.nan,
                }
                if count >= min_spikes:
                    unit_times = sorted_times[start_pos:start_pos + count]
                    unit_template = templates_unwhite[int(cid)]

                    acg_props = bc_ephys.compute_acg_properties(unit_times, ephys_param)
                    isi_props = bc_ephys.compute_isi_properties(unit_times, ephys_param)
                    wf_props = bc_ephys.compute_waveform_properties(
                        unit_template, ephys_param, sample_rate
                    )
                    spike_props = bc_ephys.compute_spike_properties(unit_times, ephys_param)

                    entry["postSpikeSuppression"] = acg_props.get("post_spike_suppression_ratio", np.nan)
                    entry["acg_tau_rise"] = acg_props.get("tau_rise_ms", np.nan)
                    entry["acg_tau_decay"] = acg_props.get("tau_decay_ms", np.nan)
                    entry["postSpikeSuppression_ms"] = acg_props.get("post_spike_suppression_ms", np.nan)

                    entry["isi_cv"] = isi_props.get("cv", np.nan)
                    entry["isi_cv2"] = isi_props.get("cv2", np.nan)
                    entry["isi_skewness"] = isi_props.get("isi_skewness", np.nan)
                    entry["prop_long_isi"] = isi_props.get("prop_long_isi", np.nan)
                    entry["propLongISI"] = isi_props.get("prop_long_isi", np.nan)

                    wf_dur = wf_props.get("waveform_duration_us", np.nan)
                    entry["waveform_duration_peak_trough"] = wf_dur
                    entry["waveformDuration_peakTrough_us"] = wf_dur
                    entry["waveform_half_width"] = wf_props.get("half_width_ms", np.nan)
                    entry["peak_to_trough_ratio"] = wf_props.get("peak_to_trough_ratio", np.nan)
                    entry["n_peaks"] = wf_props.get("n_peaks", np.nan)
                    entry["n_troughs"] = wf_props.get("n_troughs", np.nan)

                    entry["firing_rate_mean"] = spike_props.get("mean_firing_rate", np.nan)
                    entry["firing_rate_std"] = spike_props.get("std_firing_rate", np.nan)
                    entry["fano_factor"] = spike_props.get("fano_factor", np.nan)

                prop_list.append(entry)

            bc_ephys.save_ephys_properties(prop_list, str(bombcell_dir), ephys_param)

    props_df = pd.DataFrame(prop_list).rename(columns={
        "unit_id": "cluster_id",
        "propLongISI": "propLongISI_count",
    })
    props_df["cluster_id"] = props_df["cluster_id"].astype(int)

    time_frac = {}
    for cid, start_pos, count in zip(unique_ids, start_idx, counts):
        if count < min_spikes:
            time_frac[int(cid)] = float(np.nan)
        else:
            unit_times = sorted_times[start_pos:start_pos + count]
            time_frac[int(cid)] = prop_long_isi(unit_times, long_isi=LONG_ISI_S)

    props_df["propLongISI"] = [
        time_frac.get(int(cid), float(np.nan)) for cid in props_df["cluster_id"]
    ]
    props_df["sample_rate"] = float(sample_rate)

    # Drop non-scalar array columns before saving compact parquet
    scalar_cols = [
        col for col in props_df.columns
        if not props_df[col].map(lambda val: isinstance(val, (np.ndarray, list, dict))).any()
    ]
    compact_df = props_df[scalar_cols].copy()
    compact_df.to_parquet(parquet_path, index=False)
    try:
        parquet_path.chmod(0o664)
    except OSError:
        pass

    return compact_df


def classify_striatum(
    props: pd.DataFrame,
    fold_uin: bool = True,
    isi_col: str = "propLongISI",
) -> pd.Series:
    """Vectorised Peters et al. (2021) / bombcell striatal cell-type rules.

    Rules (identical to MATLAB ``classifyCells.m``):
    - Any required feature NaN -> ``Unknown``
    - ``waveformDuration_peakTrough_us > 400`` & ``postSpikeSuppression_ms < 40`` -> ``MSN``
    - ``waveformDuration_peakTrough_us > 400`` & ``postSpikeSuppression_ms >= 40`` -> ``TAN``
    - ``waveformDuration_peakTrough_us <= 400`` & ``propLongISI <= 0.1`` -> ``FSI``
    - ``waveformDuration_peakTrough_us <= 400`` & ``propLongISI > 0.1`` -> ``Unknown``
      when ``fold_uin=True`` (default), or ``UIN`` when ``fold_uin=False``.

    Parameters
    ----------
    props : pd.DataFrame
        DataFrame containing ``waveformDuration_peakTrough_us``,
        ``postSpikeSuppression_ms``, and ``isi_col`` (default ``propLongISI``).
    fold_uin : bool
        Fold putative UIN units into ``Unknown`` (default ``True``).
    isi_col : str
        Column name for the long-ISI proportion (pass ``'propLongISI_count'``
        only to audit bombcell 0.94's count-fraction bug).

    Returns
    -------
    pd.Series
        Object-dtype Series named ``'cell_type'`` aligned to ``props.index``.
    """
    duration = pd.to_numeric(props["waveformDuration_peakTrough_us"], errors="coerce").to_numpy(dtype=float)
    pss = pd.to_numeric(props["postSpikeSuppression_ms"], errors="coerce").to_numpy(dtype=float)
    long_isi = pd.to_numeric(props[isi_col], errors="coerce").to_numpy(dtype=float)

    valid = np.isfinite(duration) & np.isfinite(pss) & np.isfinite(long_isi)
    wide = valid & (duration > DURATION_US)
    narrow = valid & (duration <= DURATION_US)

    uin_label = "Unknown" if fold_uin else "UIN"
    labels = np.full(len(props), "Unknown", dtype=object)
    labels[wide & (pss < PSS_MS)] = "MSN"
    labels[wide & (pss >= PSS_MS)] = "TAN"
    labels[narrow & (long_isi <= PROP_LONG_ISI)] = "FSI"
    labels[narrow & (long_isi > PROP_LONG_ISI)] = uin_label

    return pd.Series(labels, index=props.index, name="cell_type", dtype=object)


def unit_properties_table(
    session,
    area: str = "CP",
    validate: bool = True,
    fold_uin: bool = True,
) -> pd.DataFrame:
    """Return one-row-per-unit CP table joining guide, ephys properties, and labels.

    Includes ``cell_type`` (using ``fold_uin``), ``cell_type_raw`` (with ``UIN``
    preserved), and ``cell_type_count`` (using bombcell 0.94's count-based
    ``propLongISI_count`` for disagreement auditing).
    """
    sess = _resolve_session(session)
    guide_df = ks_unit_guide(sess, area=area, validate=validate)
    props_df = ks_ephys_properties(sess, area=area)

    merged = guide_df.merge(props_df, on="cluster_id", how="left", validate="one_to_one")
    merged["cell_type"] = classify_striatum(merged, fold_uin=fold_uin, isi_col="propLongISI")
    merged["cell_type_raw"] = classify_striatum(merged, fold_uin=False, isi_col="propLongISI")
    merged["cell_type_count"] = classify_striatum(merged, fold_uin=False, isi_col="propLongISI_count")
    return merged


def add_cell_types(
    df: pd.DataFrame,
    session,
    area: str = "cp",
    fold_uin: bool = True,
    validate: bool = True,
) -> pd.DataFrame:
    """Attach a ``{area}_cell_type`` column aligned with ``{area}_unit_guide``.

    Works on either raw (``CP_unit_guide``) or preprocessed (``cp_unit_guide``)
    pyaldata DataFrames by joining on ``(channel, rank)``. Units absent from
    Kilosort output receive ``'Unknown'``.

    Parameters
    ----------
    df : pd.DataFrame
        Raw or preprocessed pyaldata DataFrame.
    session : dataTools.bci_session | str | Path
        Corresponding session.
    area : str
        Area prefix (default ``'cp'``; matches either ``cp`` or ``CP`` in ``df``).
    fold_uin : bool
        Fold putative UIN units into ``Unknown`` (default ``True``).
    validate : bool
        Validate NWB-to-pyaldata alignment inside ``ks_unit_guide`` (default ``True``).

    Returns
    -------
    pd.DataFrame
        Shallow copy of ``df`` with ``{prefix}_cell_type`` added (1-D object
        numpy array per trial row, constant across trials like ``cp_kslabel``).
    """
    if f"{area}_unit_guide" in df.columns:
        prefix = area
    elif f"{area.upper()}_unit_guide" in df.columns:
        prefix = area.upper()
    elif f"{area.lower()}_unit_guide" in df.columns:
        prefix = area.lower()
    else:
        raise KeyError(f"Column '{area}_unit_guide' not found in DataFrame")

    table = unit_properties_table(session, area=area.upper(), validate=validate, fold_uin=fold_uin)
    lookup = {
        (int(row.channel), int(row.rank)): row.cell_type
        for row in table[["channel", "rank", "cell_type"]].itertuples(index=False)
    }

    unit_guide = np.asarray(df[f"{prefix}_unit_guide"].iloc[0], dtype=int)
    labels = np.array(
        [lookup.get((int(chan), int(rank)), "Unknown") for chan, rank in unit_guide],
        dtype=object,
    )

    out_df = df.copy()
    out_df[f"{prefix}_cell_type"] = [labels.copy() for _ in range(len(out_df))]
    return out_df
