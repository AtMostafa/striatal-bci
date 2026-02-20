import marimo

__generated_with = "0.19.11"
app = marimo.App()


@app.cell
def _():
    import warnings
    from pprint import pprint
    from importlib import reload

    from tqdm import tqdm
    import PyPDF2 as ppdf
    import numpy as np
    import pandas as pd
    from sklearn.decomposition import PCA
    import scipy
    from scipy.ndimage import gaussian_filter1d
    from scipy import signal
    import scipy.linalg as linalg
    from sklearn.model_selection import KFold
    from scipy.stats import wilcoxon, linregress
    from IPython.display import clear_output

    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D

    from pathlib import Path

    import pyaldata as pyal

    import opbci

    reload(opbci)
    from opbci import params, similarity, fileTools, utilityTools, dataTools, pyalTools, spike, behavTools, defs, frbciTools, profileTools

    profile = profileTools.profile()
    warnings.filterwarnings("ignore")
    return (
        PCA,
        dataTools,
        frbciTools,
        linalg,
        np,
        params,
        pd,
        plt,
        profile,
        pyal,
        warnings,
    )


@app.cell
def _(dataTools, frbciTools, warnings):
    warnings.filterwarnings("ignore")

    session = dataTools.bci_session('M079_2025_09_30_11_30')    #good str bci
    # session = dataTools.bci_session('M084_2025_10_22_10_00')    #str bci: bigger str modulation
    # session = dataTools.bci_session('M098_2026_01_17_10_30')    # good m1 bci
    df_ = frbciTools.frbci_preprocess(session)
    return df_, session


@app.cell
def _(mo):
    mo.md(r"""
    ### Check PCA loading in random trials vs around cursor matches
    """)
    return


@app.cell
def _(PCA, dataTools, frbciTools, params, pd, pyal):
    def fit_cm_vs_random_pca(session: str, plot_win=(1, 0.1), n_components=10):
        """
        Fit two PCA models on a session:
        - pca_cm:  fitted on the cursor-match window
        - pca_rnd: fitted on randomly sampled trial windows of the same size

        Returns
        -------
        pca_cm, pca_rnd, pca_signal
        """
        if isinstance(session, str):
            session = dataTools.bci_session(session)
    
        df = frbciTools.frbci_preprocess(session)
        bci_area = frbciTools.get_bci_area(df, session.chmap['BCI'])
        pca_signal = 'dls_rates' if 'cp' in bci_area.lower() else 'mop_rates'

        bin_size = df["bin_size"][0]
        win_size = int((plot_win[0] + plot_win[1]) / bin_size)

        # cursor-match window
        df_window = pyal.restrict_to_interval(
            df,
            start_point_name="idx_cursor_match",
            rel_start=-int(plot_win[0] / bin_size),
            rel_end=int(plot_win[1] / bin_size),
        )
        pca_cm = pyal.fit_dim_reduce_model(df_window, PCA(n_components, svd_solver='full'), pca_signal)
        n_trials_window = len(df_window)

        # trial windows
        def _epoch(trial):
            if trial["catch"] is True:
                return slice(0, trial['idx_catch_cursor_match'][0])
            elif len(trial['idx_cursor_match']) > 0:
                return slice(0, trial['idx_cursor_match'][0])
            return slice(0, 0)

        df_trial = pyal.restrict_to_interval(df, epoch_fun=_epoch)
        df_trial = df_trial[df_trial[pca_signal].apply(lambda x: x.shape[0]) > win_size]

        rand_idx = params.rng.choice(len(df_trial), size=n_trials_window, replace=False)
        df_sample = df_trial.iloc[rand_idx].reset_index(drop=True)

        windowed = []
        for _, trial in df_sample.iterrows():
            tlen = len(trial[pca_signal])
            s = params.rng.integers(0, tlen - win_size)
            tc = trial.copy()
            tc[pca_signal] = trial[pca_signal][s:s + win_size]
            windowed.append(tc)
        df_sample = pd.DataFrame(windowed).reset_index(drop=True)

        pca_rnd = pyal.fit_dim_reduce_model(df_sample, PCA(n_components, svd_solver='full'), pca_signal)

        return pca_cm, pca_rnd, pca_signal

    return (fit_cm_vs_random_pca,)


@app.cell
def _(df_, fit_cm_vs_random_pca, np, plt, session):
    pca_model_cm, pca_model_random, pca_signal = fit_cm_vs_random_pca(
        session.session,
        plot_win=(1,0.1),
        n_components=10
    )

    fig, axs = plt.subplots(2, 1, figsize=(14, 6), sharex=True, sharey=True)

    # Plot PCA components from random trials
    im0 = axs[0].imshow(pca_model_random.components_[:5,:], aspect='auto', cmap='RdBu_r')
    axs[0].set_title('PCA Components (Random Trials)')
    axs[0].set_ylabel('PC Index')
    plt.colorbar(im0, ax=axs[0])

    # Plot PCA components from cursor match window
    im1 = axs[1].imshow(pca_model_cm.components_[:5,:], aspect='auto', cmap='RdBu_r')
    axs[1].set_title('PCA Components (Cursor Match Window)')
    axs[1].set_xlabel('Neuron #')
    axs[1].set_ylabel('PC Index')
    plt.colorbar(im1, ax=axs[1])

    bci_area = 'mop' if 'mop' in pca_signal else 'cp'
    bci_ch_mask = np.isin(df_[f"{bci_area}_unit_guide"][0][:,0], session.chmap['BCI'])
    # correcting for DLS channel mismatch
    bci_ch_mask = bci_ch_mask[-df_[f'{pca_signal}'][0].shape[1]:]
    # Add vertical lines to indicate BCI channels
    bci_indices = np.where(bci_ch_mask)[0]
    if len(bci_indices) > 0:
        bci_start = bci_indices[0] - 0.5
        bci_end = bci_indices[-1] + 0.5
        for ax in axs:
            ax.axvline(bci_start, linestyle='--', linewidth=2, alpha=0.7)
            ax.axvline(bci_end, linestyle='--', linewidth=2, alpha=0.7)

    fig.suptitle(f'PCA Component Loadings Comparison - {pca_signal}\n{session.session}')
    plt.tight_layout()
    plt.show()
    return pca_model_cm, pca_model_random, pca_signal


@app.cell
def _(mo):
    mo.md(r"""
    #### Now let's compare the two PCA models (cursor match vs random epochs)
    """)
    return


@app.cell
def _(
    linalg,
    np,
    params,
    pca_model_cm,
    pca_model_random,
    pca_signal,
    plt,
    session,
):
    # Get the loadings (transpose to get column vectors representing each PC)
    loadings_cm = pca_model_cm.components_.T
    loadings_random = pca_model_random.components_.T

    # Calculate principal angles between the two subspaces
    principal_angles = linalg.subspace_angles(loadings_cm, loadings_random)
    principal_angles_deg = np.rad2deg(principal_angles)

    # Generate null distribution: principal angles between random manifolds
    n_permutations = params.n_iter
    n_features = loadings_cm.shape[0]
    n_components = loadings_cm.shape[1]
    random_angles = []

    for _ in range(n_permutations):
        # Generate two random orthonormal bases
        random_basis1, _ = np.linalg.qr(params.rng.standard_normal((n_features, n_components)))
        random_basis2, _ = np.linalg.qr(params.rng.standard_normal((n_features, n_components)))

        # Calculate principal angles between random subspaces
        angles = linalg.subspace_angles(random_basis1, random_basis2)
        random_angles.append(np.rad2deg(angles))

    random_angles = np.array(random_angles)

    # Plot the results
    fig_angles, ax_angles = plt.subplots(1, 1)

    # Principal angles comparison
    ax_angles.plot(range(1, n_components + 1), principal_angles_deg, 'o-', 
                linewidth=2, markersize=8, label='Cursor Match vs Random Epochs')
    ax_angles.fill_between(
        range(1, n_components + 1), 
        np.percentile(random_angles, 5, axis=0),
        np.percentile(random_angles, 95, axis=0),
        alpha=0.3, 
        color=params.colors.color_cycle[0])
    ax_angles.plot(range(1, n_components + 1), np.mean(random_angles, axis=0), 'o-', 
                linewidth=2, markersize=8, label='Random Manifolds')

    ax_angles.set_xlabel('Principal Angle Index')
    ax_angles.set_ylabel('Angle (degrees)')
    ax_angles.set_title('Principal Angles Between PCA Subspaces')
    ax_angles.legend()
    ax_angles.grid(True, alpha=0.3)
    ax_angles.set_xticks(range(1, n_components + 1))

    fig_angles.suptitle(f'Principal Angle Analysis - {pca_signal}\n{session.session}', fontsize=14)
    plt.tight_layout()
    plt.show()
    return (n_components,)


@app.cell
def _(
    n_components,
    np,
    pca_model_cm,
    pca_model_random,
    pca_signal,
    plt,
    session,
):
    # Pairwise angles between every pair of eigenvectors
    v_cm = pca_model_cm.components_
    v_rnd = pca_model_random.components_

    # Normalize (should already be unit vectors from PCA, but be safe)
    v_cm = v_cm / np.linalg.norm(v_cm, axis=1, keepdims=True)
    v_rnd = v_rnd / np.linalg.norm(v_rnd, axis=1, keepdims=True)

    dot_matrix = np.abs(v_cm @ v_rnd.T)                          # (n_components, n_components)
    dot_matrix = np.clip(dot_matrix, 0, 1)
    pairwise_angles_deg = np.rad2deg(np.arccos(dot_matrix))       # angle near 0° = aligned

    # Plot
    labels = [f'PC{i+1}' for i in range(dot_matrix.shape[0])]
    vmin, vmax = 0, 90

    fig_pw, axs_pw = plt.subplots(1, 1)
    im_pw = axs_pw.imshow(pairwise_angles_deg, cmap='RdYlGn_r', vmin=vmin, vmax=vmax, aspect='auto')
    axs_pw.set_title(f'Pairwise Angles (degrees)- {pca_signal} \n{session.session}')
    axs_pw.set_xlabel('Random Epochs PCs')
    axs_pw.set_ylabel('Cursor Match PCs')
    axs_pw.set_xticks(range(n_components)); axs_pw.set_xticklabels(labels)
    axs_pw.set_yticks(range(n_components)); axs_pw.set_yticklabels(labels)
    plt.colorbar(im_pw, ax=axs_pw, label='Angle (°)')
    for i in range(n_components):
        for j in range(n_components):
            color = 'white' if pairwise_angles_deg[i, j] < 30 or pairwise_angles_deg[i, j] > 70 else 'black'
            axs_pw.text(j, i, f'{pairwise_angles_deg[i, j]:.0f}°', ha='center', va='center', color=color)

    axs_pw.grid(False)
    plt.show()
    return


@app.cell
def _(mo):
    mo.md(r"""
    Run principal angles analysis for all sessions
    """)
    return


@app.cell
def _(profile):
    data_dict = {}
    for _animal in profile.get_animals():
        data_dict[_animal] = profile.get_filt_sessions(
            animal=_animal, 
            has_feedback=True,
            is_bad = False,
            good_lickometer=True,
            spikeglx_crashed=False)
    session_all = [s for sl in data_dict.values() for s in sl if 'rrr' not in profile.get_session(s)['task']]
    print(f'number of sessions: {len(session_all)}')
    return


@app.cell
def _():
    # n_components_all = 10
    # results = {'mop_rates': [], 'dls_rates': []}

    # def _trial_epoch(trial):
    #     if trial["catch"] is True:
    #         return slice(0, trial['idx_catch_cursor_match'][0])
    #     elif len(trial['idx_cursor_match']) > 0:
    #         return slice(0, trial['idx_cursor_match'][0])
    #     return slice(0, 0)

    # for session_name in tqdm(session_all):
    #     try:
    #         _session = dataTools.bci_session(session_name)
    #         _df = frbciTools.frbci_preprocess(_session)

    #         _bci_area = frbciTools.get_bci_area(_df, _session.chmap['BCI'])
    #         _pca_signal = 'dls_rates' if 'cp' in _bci_area.lower() else 'mop_rates'

    #         _bin_size = _df["bin_size"][0]
    #         _win_size = int((plot_win[0] + plot_win[1]) / _bin_size)

    #         _df_window = pyal.restrict_to_interval(
    #             _df,
    #             start_point_name="idx_cursor_match",
    #             rel_start=-int(plot_win[0] / _bin_size),
    #             rel_end=int(plot_win[1] / _bin_size),
    #         )
    #         _pca_cm = pyal.fit_dim_reduce_model(_df_window, PCA(n_components_all, svd_solver='full'), _pca_signal)

    #         _n_trials_window = len(_df_window)
    #         _df_trial = pyal.restrict_to_interval(_df, epoch_fun=_trial_epoch)
    #         _df_trial = _df_trial[_df_trial[_pca_signal].apply(lambda x: x.shape[0]) > _win_size]

    #         _rand_idx = params.rng.choice(len(_df_trial), size=_n_trials_window, replace=False)
    #         _df_sample = _df_trial.iloc[_rand_idx].reset_index(drop=True)

    #         _windowed = []
    #         for _, _trial in _df_sample.iterrows():
    #             _tlen = len(_trial[_pca_signal])
    #             _s = params.rng.integers(0, _tlen - _win_size)
    #             _tc = _trial.copy()
    #             _tc[_pca_signal] = _trial[_pca_signal][_s:_s + _win_size]
    #             _windowed.append(_tc)
    #         _df_sample = pd.DataFrame(_windowed).reset_index(drop=True)

    #         _pca_rnd = pyal.fit_dim_reduce_model(_df_sample, PCA(n_components_all, svd_solver='full'), _pca_signal)

    #         _angles = np.rad2deg(linalg.subspace_angles(_pca_cm.components_.T, _pca_rnd.components_.T))
    #         results[_pca_signal].append(_angles)

    #     except Exception as e:
    #         print(f"Skipping {session_name}: {e}")

    # mop_angles = np.array(results['mop_rates'])   # (n_mop_sessions, n_components)
    # cp_angles  = np.array(results['dls_rates'])   # (n_cp_sessions, n_components)

    # print(f"M1 sessions: {len(mop_angles)}, CP/DLS sessions: {len(cp_angles)}")

    # # ── scatter: mop mean vs cp mean per PC index, with identity line ──────────
    # fig_cross, ax_cross = plt.subplots(1, 1, figsize=(6, 6))

    # pci = np.arange(1, n_components_all + 1)

    # if len(mop_angles) > 0 and len(cp_angles) > 0:
    #     mop_mean = mop_angles.mean(axis=0)
    #     cp_mean  = cp_angles.mean(axis=0)
    #     mop_sem  = mop_angles.std(axis=0) / np.sqrt(len(mop_angles))
    #     cp_sem   = cp_angles.std(axis=0)  / np.sqrt(len(cp_angles))

    #     sc = ax_cross.scatter(mop_mean, cp_mean, c=pci, cmap='viridis', s=80, zorder=3)
    #     ax_cross.errorbar(mop_mean, cp_mean,
    #                 xerr=mop_sem, yerr=cp_sem,
    #                 fmt='none', color='gray', alpha=0.5, zorder=2)
    #     plt.colorbar(sc, ax=ax_cross, label='PC index')

    # lim = (0, 90)
    # ax_cross.plot(lim, lim, 'k--', linewidth=1.5, label='identity')
    # ax_cross.set_xlim(lim); ax_cross.set_ylim(lim)
    # ax_cross.set_xlabel(f'M1 (mop) principal angle (°)\n[n={len(mop_angles)} sessions]')
    # ax_cross.set_ylabel(f'CP/DLS principal angle (°)\n[n={len(cp_angles)} sessions]')
    # ax_cross.set_title('Principal Angles: Cursor Match vs Random Epochs\nM1 vs CP/DLS across sessions')
    # ax_cross.set_aspect('equal')
    # ax_cross.legend()
    # ax_cross.grid(True, alpha=0.3)
    # plt.tight_layout()
    # plt.show()
    return


if __name__ == "__main__":
    app.run()
