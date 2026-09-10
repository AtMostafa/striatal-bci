#!/usr/bin/env python3
"""
session_quality_report.py

Regenerates all the plots from `ce-fr_session_quality.ipynb` for a given
session and lays them all out as subplots on a single page of a single PDF
file.

Usage
-----
    python session_quality_report.py SESSION_NAME [-o OUTPUT.pdf]

Example
-------
    python session-quality-check.py M126_2026_08_08_14_00

Panels produced (all on one page):
    Row 1: Overall firing-rate histogram | Good-neuron counts | Good+MUA
           unit counts | Per-channel RMS histogram
    Row 2: Licking trace / Cursor match trace / Reward trace over the whole session
    Row 3: Lick raster aligned to reward, cursor match, catch reward,
           catch cursor match
"""

import argparse

import numpy as np
import matplotlib

import os

matplotlib.use("Agg")  # no display needed, we're just saving to PDF
import matplotlib.pyplot as plt

from opbci import params, dataTools, pyalTools, frbciTools, profileTools
profile = profileTools.profile()

# --------------------------------------------------------------------------- #
# Shared region colors, consistent with the neuron-count bar plot:
#   mop, cp (excluding dls), dls, and "other" (unassigned / in-between
#   channels or neurons, same bucket as the "all_*" fields / total bar).
# --------------------------------------------------------------------------- #
REGION_ORDER = ["mop", "cp", "dls", "other"]
REGION_COLORS = {
    "mop": "tab:blue",
    "cp": "tab:orange",
    "dls": "tab:green",
    "other": "tab:red",
}
REGION_DISPLAY_NAMES = {
    "mop": "mop",
    "cp": "ventral striatum",
    "dls": "dls",
    "other": "other",
}
DLS_CHANNEL_THRESHOLD = 120


def _get_neuron_region_labels(df):
    """
    Return an array of region labels ('mop', 'cp', 'dls', 'other'), one per
    neuron, in the same order as df's `combined_*` fields (e.g.
    `combined_rates`). Mirrors the sorting logic of
    pyalTools.combine_neural_fields so the label order lines up exactly with
    the already-combined/sorted neural fields.
    """
    areas = [col.split("_")[0] for col in df.columns if col.endswith("_spikes")
              and not col.startswith("combined")]

    labels = []
    unit_guides = []
    for area in areas:
        ug = np.asarray(df[area + "_unit_guide"][0])
        ug_col0 = ug[:, 0] if ug.ndim > 1 else ug
        unit_guides.append(ug)

        if area == "cp":
            area_labels = np.where(ug_col0 > DLS_CHANNEL_THRESHOLD, "dls", "cp")
        elif area == "mop":
            area_labels = np.full(ug_col0.shape[0], "mop")
        else:
            area_labels = np.full(ug_col0.shape[0], "other")
        labels.append(area_labels)

    combined_unit_guide = np.vstack(unit_guides)
    labels = np.hstack(labels)
    sort_idx = np.argsort(combined_unit_guide[:, 0])
    return labels[sort_idx]


def _get_channel_region_labels(chmap, n_channels):
    """
    Return an array of region labels ('mop', 'cp', 'dls', 'other'), one per
    channel index (0..n_channels-1), based on chmap['mop'] / chmap['cp'],
    with the cp>120 slice reassigned to 'dls'. Channels not present in
    chmap['mop'] or chmap['cp'] are labeled 'other'.
    """
    labels = np.full(n_channels, "other", dtype=object)

    mop_idx = np.asarray(chmap.get("mop", []), dtype=int)
    cp_idx = np.asarray(chmap.get("cp", []), dtype=int)

    dls_mask = cp_idx > DLS_CHANNEL_THRESHOLD
    dls_idx = cp_idx[dls_mask]
    cp_only_idx = cp_idx[~dls_mask]

    labels[mop_idx] = "mop"
    labels[cp_only_idx] = "cp"
    labels[dls_idx] = "dls"
    return labels


def _stacked_region_hist(ax, values, region_labels, bins, density=False):
    """Plot a stacked histogram of `values`, split and colored by region."""
    grouped = [values[region_labels == r] for r in REGION_ORDER]
    colors = [REGION_COLORS[r] for r in REGION_ORDER]
    display_labels = [REGION_DISPLAY_NAMES[r] for r in REGION_ORDER]
    ax.hist(
        grouped, bins=bins, stacked=True, color=colors,
        label=display_labels, alpha=0.85, density=density,
    )

# --------------------------------------------------------------------------- #
# Individual plot builders. Each draws onto the axes it is given.
# --------------------------------------------------------------------------- #

def plot_overall_firing_rate(ax, session_name):
    session = dataTools.bci_session(session_name)
    df = pyalTools.preprocess_general(
        session.pyal, remove_mua=True, remove_low_firing_neurons=True
    )
    df = pyalTools.combine_neural_fields(df)

    bci_neurons = []
    try:
        session, df, _, bci_neurons = frbciTools.get_bci_channels(session, df)
    except Exception as e:
        print(f"No BCI channels found for session {session_name}, skipping BCI markers: {e}")

    all_rates = np.vstack(df.combined_rates)
    avg_fr = np.mean(all_rates, axis=0)

    region_labels = _get_neuron_region_labels(df)
    _stacked_region_hist(ax, avg_fr, region_labels, bins=50)

    if len(bci_neurons) > 0:
        for i in range(len(bci_neurons) - 1):
            ax.axvline(avg_fr[bci_neurons[i + 1]], color='k', linestyle='--', alpha=0.5)
        ax.axvline(avg_fr[bci_neurons[0]], color='k', linestyle='--', alpha=0.5, label='BCI neurons')
    ax.set_xlabel("Average Firing Rate")
    ax.set_ylabel("Neurons")
    ax.set_title("Overall firing rate")
    ax.legend(fontsize=7)


def plot_neuron_counts(ax_good, ax_mua, session_name):
    # Good (curated) neurons only
    session = dataTools.bci_session(session_name)
    df = pyalTools.preprocess_general(
        session.pyal,
        remove_mua=True,
        remove_low_firing_neurons=True,
        get_firing_rates=False,
    )
    mop_neurons = df["mop_spikes"][0].shape[1]
    cp_neurons = df["cp_spikes"][0].shape[1]
    dls_neurons = np.sum(df["cp_unit_guide"][0] > 120)
    all_neurons = df["all_spikes"][0].shape[1]
    total_neurons = np.array(mop_neurons) + np.array(cp_neurons) + np.array(all_neurons)

    labels_neurons = ["mop_neurons", "cp_neurons", "dls_neurons", "total_neurons"]
    values_neurons = [mop_neurons, cp_neurons, dls_neurons, total_neurons]

    # Good + MUA units
    session = dataTools.bci_session(session_name)
    df = pyalTools.preprocess_general(
        session.pyal,
        remove_mua=False,
        remove_low_firing_neurons=True,
        get_firing_rates=False,
    )
    mop_mua = df["mop_spikes"][0].shape[1]
    cp_mua = df["cp_spikes"][0].shape[1]
    dls_mua = np.sum(df["cp_unit_guide"][0] > 120)
    all_mua = df["all_spikes"][0].shape[1]
    total_mua = np.array(mop_mua) + np.array(cp_mua) + np.array(all_mua)

    labels_mua = ["mop_mua", "cp_mua", "dls_mua", "total_mua"]
    values_mua = [mop_mua, cp_mua, dls_mua, total_mua]

    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]

    ax_good.bar(labels_neurons, values_neurons, color=colors)
    ax_good.set_ylabel("Count")
    ax_good.set_title("Number of GOOD neurons")
    ax_good.tick_params(axis="x", rotation=30, labelsize=10)

    ax_mua.bar(labels_mua, values_mua, color=colors)
    ax_mua.set_title("Number of all (good+mua) units")
    ax_mua.tick_params(axis="x", rotation=30, labelsize=10)


def _load_licking_data(session_name):
    """Shared loading step for all licking-related plots."""
    session = dataTools.bci_session(session_name)
    df = pyalTools.preprocess_general(
        session.pyal,
        remove_mua=True,
        remove_low_firing_neurons=True,
        get_firing_rates=False,
    )

    bin_size = df["bin_size"].iat[0]
    n_bins = int(df["idx_trial_end"].iat[-1])
    time = np.arange(n_bins) * bin_size

    has_lick = "idx_lick" in df.columns
    has_catch_reward = "idx_catch_reward" in df.columns
    has_catch_cursor_match = "idx_catch_cursor_match" in df.columns

    lick = np.zeros(n_bins, dtype=np.uint8)
    reward = np.zeros(n_bins, dtype=np.uint8)
    cursor_match = np.zeros(n_bins, dtype=np.uint8)
    catch_reward = np.zeros(n_bins, dtype=np.uint8) if has_catch_reward else None
    catch_cursor_match = np.zeros(n_bins, dtype=np.uint8) if has_catch_cursor_match else None

    if not has_lick:
        print(f"No 'idx_lick' field found for session {session_name}, leaving lick array all zeros.")

    for _, row in df.iterrows():
        if has_lick:
            idx = row["idx_lick"] + row["idx_trial_start"]
            lick[idx] = 1

        idx = row["idx_reward"] + row["idx_trial_start"]
        reward[idx] = 1

        idx = row["idx_cursor_match"] + row["idx_trial_start"]
        cursor_match[idx] = 1

        if has_catch_reward:
            idx = row["idx_catch_reward"] + row["idx_trial_start"]
            catch_reward[idx] = 1

        if has_catch_cursor_match:
            idx = row["idx_catch_cursor_match"] + row["idx_trial_start"]
            catch_cursor_match[idx] = 1

    return {
        "bin_size": bin_size,
        "n_bins": n_bins,
        "time": time,
        "lick": lick,
        "reward": reward,
        "cursor_match": cursor_match,
        "catch_reward": catch_reward,
        "catch_cursor_match": catch_cursor_match,
    }


def plot_licking_overall(ax_lick, ax_cursor_match, ax_reward, session_name, lick_data):
    time = lick_data["time"]
    lick = lick_data["lick"]
    cursor_match = lick_data["cursor_match"]
    reward = lick_data["reward"]

    ax_lick.plot(time, lick, label="Lick")
    ax_cursor_match.plot(time, cursor_match, label="Cursor match")
    ax_reward.plot(time, reward, label="Reward")
    ax_lick.set_ylabel("Lick")
    ax_cursor_match.set_ylabel("Cursor match")
    ax_reward.set_xlabel("Time (s)")
    ax_reward.set_ylabel("Reward")

    session = dataTools.bci_session(session_name)
    try:
        ch_list, ch_list_t = session.get_log_data("BCI_ch_list")
        bci_ch_change = np.where(np.any(np.diff(np.array(ch_list), axis=0) != 0, axis=1))[0] + 1
        if len(bci_ch_change) > 0:
            bci_ch_change_t = np.asarray(ch_list_t)[bci_ch_change]
            for t in bci_ch_change_t:
                ax_lick.axvline(t, color="black", linestyle="--", linewidth=3, alpha=0.7, label='BCI channel change')
                ax_cursor_match.axvline(t, color="black", linestyle="--", linewidth=3, alpha=0.7, label='BCI channel change')
                ax_reward.axvline(t, color="black", linestyle="--", linewidth=3, alpha=0.7, label='BCI channel change')
    except Exception as e:
        print(f"No BCI channel list found for session {session_name}, skipping BCI channel-change markers: {e}")

    ax_lick.set_xlim([0, time[-1]])
    ax_cursor_match.set_xlim([0, time[-1]])
    ax_reward.set_xlim([0, time[-1]])

    # Remove y-axis ticks/labels
    ax_lick.set_yticks([])
    ax_cursor_match.set_yticks([])
    ax_reward.set_yticks([])
    ax_lick.set_xticks([])
    ax_cursor_match.set_xticks([])

    ax_lick.legend(fontsize=7)
    ax_cursor_match.legend(fontsize=7)
    ax_reward.legend(fontsize=7)

    ax_lick.set_title(f"Licking, cursor match & reward over session (n_rewards: {np.sum(reward)})")


def _lick_raster_around_event(ax, session_name, lick_data, event_key, event_label,
                               pre_time=5, post_time=10):
    event = lick_data[event_key]

    if event is None:
        ax.text(
            0.5, 0.5,
            f"No '{event_key}' data\nfor this session",
            ha="center", va="center", fontsize=9, color="gray",
            transform=ax.transAxes,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"Lick raster around {event_label}", fontsize=9)
        return

    bin_size = lick_data["bin_size"]
    n_bins = lick_data["n_bins"]
    lick = lick_data["lick"]

    pre_bins = int(pre_time / bin_size)
    post_bins = int(post_time / bin_size)
    window_size = pre_bins + post_bins + 1

    indices = np.where(event == 1)[0]
    event_licks = np.zeros((len(indices), window_size), dtype=np.uint8)

    for i, idx in enumerate(indices):
        start = idx - pre_bins
        end = idx + post_bins + 1

        # Handle events close to beginning/end of recording
        valid_start = max(start, 0)
        valid_end = min(end, n_bins)

        array_start = valid_start - start
        array_end = array_start + (valid_end - valid_start)

        event_licks[i, array_start:array_end] = lick[valid_start:valid_end]

    time = np.arange(-pre_bins, post_bins + 1) * bin_size
    n_trials = event_licks.shape[0]
    min_trials_for_scale = 30

    ax.imshow(
        event_licks,
        aspect="auto",
        interpolation="none",
        resample=False,
        extent=[time[0], time[-1], n_trials, 0],
        cmap="Greys",
    )
    ax.axvline(0, color="red", linestyle="--", linewidth=1)
    # Keep tick (row) height consistent across panels: pad the y-limit up to
    # min_trials_for_scale so sessions with fewer events don't get their
    # rows visually stretched to fill the axes.
    ax.set_ylim(max(n_trials, min_trials_for_scale), 0)
    ax.set_xlabel("Time from event (s)")
    ax.set_ylabel("Trial")
    ax.set_title(f"Lick raster around {event_label} (n={np.sum(event)})", fontsize=9)


def plot_rmse(ax, session_name):
    session = dataTools.bci_session(session_name)
    chmap = session.chmap

    data, _ = session.get_log_data("rms_thresholds")
    rms_raw = np.abs(np.asarray(data[0]).ravel()) / abs(float(session.config["RmsFactor"]))

    bci_rms = np.array([])
    try:
        bci_rms = rms_raw[chmap["bci"]]
        bci_rms = bci_rms[bci_rms < 1000]
    except (KeyError, IndexError, TypeError) as e:
        print(f"No BCI channels found for session {session_name}, skipping BCI markers: {e}")

    rms = rms_raw[rms_raw < 1000]
    channel_labels = _get_channel_region_labels(chmap, len(rms_raw))[rms_raw < 1000]

    bins = np.linspace(0, int(np.ceil(max(rms))), int(np.ceil(max(rms))) * 5)
    _stacked_region_hist(ax, rms, channel_labels, bins=bins, density=True)

    if len(bci_rms) > 0:
        for i in range(len(bci_rms) - 1):
            ax.axvline(bci_rms[i], color="k", linestyle="--", alpha=0.5)
        ax.axvline(bci_rms[i + 1], color="k", linestyle="--", alpha=0.5, label=f"BCI channels (n={len(bci_rms)})")
    ax.set_xlabel("per-channel RMS")
    ax.set_ylabel("Density")
    ax.set_title("Per-channel RMS")
    ax.legend(fontsize=7)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def build_report(session_name, output_path):
    fig = plt.figure(figsize=(22, 14))
    outer = fig.add_gridspec(3, 1, height_ratios=[1.1, 0.7, 1.1], hspace=0.45)

    # --- Row 1: firing rate | good neurons | good+mua units | RMS --------- #
    row1 = outer[0].subgridspec(1, 4, wspace=0.35)
    ax_fr = fig.add_subplot(row1[0, 0])
    ax_rms = fig.add_subplot(row1[0, 1])
    ax_good = fig.add_subplot(row1[0, 2])
    ax_mua = fig.add_subplot(row1[0, 3])

    print("Plotting overall firing rate...")
    plot_overall_firing_rate(ax_fr, session_name)

    print("Plotting neuron counts...")
    plot_neuron_counts(ax_good, ax_mua, session_name)

    print("Plotting RMS histogram...")
    plot_rmse(ax_rms, session_name)

    # --- Row 2: licking / cursor match / reward trace over the whole session #
    row2 = outer[1].subgridspec(3, 1, hspace=0.1)
    ax_lick = fig.add_subplot(row2[0, 0])
    ax_cursor_match = fig.add_subplot(row2[1, 0])
    ax_reward = fig.add_subplot(row2[2, 0])

    print("Loading licking data...")
    lick_data = _load_licking_data(session_name)

    print("Plotting overall licking/cursor match/reward trace...")
    plot_licking_overall(ax_lick, ax_cursor_match, ax_reward, session_name, lick_data)

    # --- Row 3: lick rasters around each event type ----------------------- #
    row3 = outer[2].subgridspec(1, 4, wspace=0.35)
    event_specs = [
        ("reward", "rewards"),
        ("cursor_match", "cursor_matches"),
        ("catch_reward", "catch_rewards"),
        ("catch_cursor_match", "catch_cursor_matches"),
    ]
    for col, (event_key, event_label) in enumerate(event_specs):
        ax = fig.add_subplot(row3[0, col])
        print(f"Plotting lick raster around {event_key}...")
        _lick_raster_around_event(ax, session_name, lick_data, event_key, event_label)

    task = profile.get_session(session_name)["task"]
    fig.suptitle(f"Session quality report: {session_name}\nTask: {task}", fontsize=16, y=0.995)    
    fig.savefig(output_path, format="pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)

    print(f"\nSaved report to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate a session-quality PDF report (all plots as pages in one PDF)."
    )
    parser.add_argument("session_name", help="Session name, e.g. M126_2026_08_08_14_00")
    parser.add_argument(
        "-o", "--output",
        default=None,
        help="Output PDF path (default: <session_name>_quality_report.pdf)",
    )
    args = parser.parse_args()

    output_dir = os.path.join(params.figPath, "session-quality-check")
    os.makedirs(output_dir, exist_ok=True)

    output_path = args.output or os.path.join(output_dir, f"{args.session_name}_quality_report.pdf")

    build_report(args.session_name, output_path)


if __name__ == "__main__":
    main()