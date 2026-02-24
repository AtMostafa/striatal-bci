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
    from opbci import params, similarity, fileTools, utilityTools, dataTools, pyalTools, spike, behavTools, defs, frbciTools, profileTools, latents

    profile = profileTools.profile()
    warnings.filterwarnings("ignore")
    return (
        dataTools,
        frbciTools,
        latents,
        linalg,
        np,
        params,
        plt,
        profile,
        tqdm,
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
def _(df_, latents, np, plt, session):
    pca_model_cm, pca_model_random, pca_signal = latents.fit_cm_vs_random_pca(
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
    return (session_all,)


@app.cell
def _(latents, linalg, np, session_all, tqdm):
    n_components_all = 5
    results = {'mop_rates': [], 'dls_rates': []}

    for session_name in tqdm(session_all):
        try:
            _pca_cm, _pca_rnd, _pca_signal = latents.fit_cm_vs_random_pca(
                session_name,
                plot_win=(1,0.1),
                n_components=n_components_all
            )
            _angles = np.rad2deg(linalg.subspace_angles(_pca_cm.components_.T, _pca_rnd.components_.T))
            results[_pca_signal].append(_angles)
        except Exception as e:
            tqdm.write(f"Skipping {session_name}: {e}")
    return n_components_all, results


@app.cell
def _(np, params, plt, results):
    _area_labels_vp = {'mop_rates': 'M1', 'dls_rates': 'DLS'}

    # determine n_components from whichever area has data
    _n_comp_vp = next(len(v[0]) for v in results.values() if len(v) > 0)

    fig_vp, axs_vp = plt.subplots(1, _n_comp_vp, figsize=(3 * _n_comp_vp, 5), sharey=True)

    for _pc_idx_vp, _ax_vp in enumerate(axs_vp):
        for _pos_vp, (_signal_vp, _angles_list_vp) in enumerate(results.items()):
            if len(_angles_list_vp) == 0:
                continue
            _arr_vp = np.array(_angles_list_vp)[:, _pc_idx_vp]   # (n_sessions,)
            _label_vp = _area_labels_vp[_signal_vp]

            _vp_obj = _ax_vp.violinplot(
                _arr_vp, 
                positions=[_pos_vp], 
                showmedians=True, 
                showextrema=True, 
                widths=0.6
            )
            _jitter_vp = params.rng.uniform(-0.08, 0.08, size=len(_arr_vp))
            _ax_vp.scatter(
                _pos_vp + _jitter_vp,
                _arr_vp,
                alpha=0.7, 
                s=25, 
                zorder=3, 
                label=_label_vp
            )

        _ax_vp.set_xticks([0, 1])
        _ax_vp.set_xticklabels([_area_labels_vp[k] for k in results])
        _ax_vp.set_title(f'PC{_pc_idx_vp + 1}')
        _ax_vp.axhline(45, color='grey', linestyle='--', alpha=0.5)
        _ax_vp.set_ylim(0, 90)

    axs_vp[0].set_ylabel('Angle (degrees)')
    fig_vp.suptitle('Principal Angles per PC: Cursor Match vs Random Epochs')
    plt.tight_layout()
    plt.show()
    return


@app.cell
def _(latents, n_components_all, np, session_all, tqdm):
    pair_results = {'mop_rates': [], 'dls_rates': []}

    for _session_name in tqdm(session_all):
        try:
            _pca_cm, _pca_rnd, _pca_signal = latents.fit_cm_vs_random_pca(
                _session_name,
                plot_win=(1,0.1),
                n_components=n_components_all
            )
            v_cm_ = _pca_cm.components_
            v_rnd_ = _pca_rnd.components_
            # Normalize (should already be unit vectors from PCA, but be safe)
            v_cm_ = v_cm_ / np.linalg.norm(v_cm_, axis=1, keepdims=True)
            v_rnd_ = v_rnd_ / np.linalg.norm(v_rnd_, axis=1, keepdims=True)

            _dot_matrix = np.abs(v_cm_ @ v_rnd_.T)                          # (n_components, n_components)
            _dot_matrix = np.clip(_dot_matrix, 0, 1)
            _pairwise_angles_deg = np.rad2deg(np.arccos(_dot_matrix))       # angle near 0° = aligned

            pair_results[_pca_signal].append(_pairwise_angles_deg)
        except Exception as e:
            tqdm.write(f"Skipping {_session_name}: {e}")
    return (pair_results,)


@app.cell
def _(n_components_all, pair_results, params, plt):

    _area_labels = {'mop_rates': 'M1', 'dls_rates': 'DLS'}
    _labels = [f'PC{i+1}' for i in range(n_components_all)]
    _vmin, _vmax = 0, 90
    _keys = [k for k in pair_results if len(pair_results[k]) > 0]
    _n_cols = len(_keys)
    _n_rows = max(len(pair_results[k]) for k in _keys)

    fig_all, axs_all = plt.subplots(
        _n_rows, _n_cols,
        figsize=(5 * _n_cols, 4 * _n_rows),
        squeeze=False,
    )

    for _col, _key in enumerate(_keys):
        _matrices = pair_results[_key]
        for _row, _mat in enumerate(_matrices):
            _ax = axs_all[_row][_col]
            _im = _ax.imshow(_mat, cmap='RdYlGn_r', vmin=_vmin, vmax=_vmax, aspect='auto')
            _ax.set_xticks(range(n_components_all)); _ax.set_xticklabels(_labels)
            _ax.set_yticks(range(n_components_all)); _ax.set_yticklabels(_labels)
            _ax.grid(False)
            for _i in range(n_components_all):
                for _j in range(n_components_all):
                    _c = 'white' if _mat[_i, _j] < 30 or _mat[_i, _j] > 70 else 'black'
                    _ax.text(_j, _i, f'{_mat[_i, _j]:.0f}°', ha='center', va='center', color=_c)
            if _row == 0:
                _ax.set_title(_area_labels.get(_key, _key))
        # hide unused rows for this column
        for _row in range(len(_matrices), _n_rows):
            axs_all[_row][_col].set_visible(False)

    _ax.set_xlabel('Random PCs')
    _ax.set_ylabel('CM PCs')
    plt.colorbar(_im, ax=_ax, label='°', shrink=0.8)
    fig_all.suptitle('Pairwise PC Angles: Cursor Match vs Random Epochs', y=1.005)
    plt.tight_layout()
    plt.savefig(params.figPath / "Pairwise PC Angles-Cursor Match vs Random Epochs.pdf", dpi=600)
    plt.show()
    return


@app.cell
def _(latents, params, session_all, tqdm):
    # ── Alignment-Index Analysis (Elsayed et al. 2016, Nat Comms) ─────────────────
    #
    # For each session fit PCA on the cursor-match (CM) window and on randomly
    # sampled trial windows, then compute:
    #
    #   AI = (variance of CM data captured by random-epoch PCs) /
    #        (variance of CM data captured by CM PCs)
    #      [symmetric: average of both cross-epoch directions]
    #
    # A null distribution is built by replacing the cross-epoch PCs with random
    # orthonormal subspaces of the same dimensionality drawn uniformly from
    # R^{n_neurons}.  Low AI (< null) → CM and random subspaces are more
    # orthogonal than expected; high AI (> null) → they are more aligned.

    _n_comp_ai = 5        # dimensionality for alignment-index analysis

    ai_data = {
        'mop_rates': {'ai': [], 'null_ai': []},
        'dls_rates': {'ai': [], 'null_ai': []},
    }

    for _sn_ai in tqdm(session_all):
        try:
            _res = latents.compute_cm_vs_random_alignment(
                _sn_ai,
                n_components=_n_comp_ai,
                n_iter=params.n_iter,
            )
            _sig = _res['pca_signal']
            ai_data[_sig]['ai'].append(_res['ai'])
            ai_data[_sig]['null_ai'].append(_res['null_ai'])
        except Exception as _e:
            tqdm.write(f"Skipping {_sn_ai}: {_e}")
    return (ai_data,)


@app.cell
def _(ai_data, np, params, plt):
    _n_comp_ai = 5
    # ── Summary plot ──────────────────────────────────────────────────────────────
    _area_labels_ai = {'mop_rates': 'M1 (mop)', 'dls_rates': 'DLS (c)'}
    _keys_ai = [k for k in ai_data if len(ai_data[k]['ai']) > 0]
    _pal = [params.colors.color_cycle[i] for i in range(len(_keys_ai))]

    fig_ai, ax_ai = plt.subplots(figsize=(3.5 * len(_keys_ai), 5))

    for _pos, (_sig, _col) in enumerate(zip(_keys_ai, _pal)):
        _ais      = np.array(ai_data[_sig]['ai'])                       # (n_sessions,)
        _null_all = np.concatenate(ai_data[_sig]['null_ai'])            # pooled null

        # ── null shading (90 % CI pooled across sessions) ──
        _null_lo, _null_med, _null_hi = np.percentile(_null_all, [5, 50, 95])
        ax_ai.fill_between(
            [_pos - 0.35, _pos + 0.35], _null_lo, _null_hi,
            color='grey', alpha=0.25, zorder=1, label='Null 90 % CI' if _pos == 0 else ''
        )
        ax_ai.hlines(_null_med, _pos - 0.35, _pos + 0.35,
                     colors='grey', linestyles='--', linewidths=1.5, zorder=2)

        # ── individual session dots ──
        _jitter = params.rng.uniform(-0.12, 0.12, size=len(_ais))
        ax_ai.scatter(
            _pos + _jitter, _ais, s=45, zorder=5, alpha=0.8,
            color=_col, edgecolors='none',
        )

        # ── median diamond ──
        _med = np.median(_ais)
        ax_ai.scatter(
            _pos, _med, s=150, marker='D', zorder=6, color=_col, edgecolors='black', linewidths=1.2
        )

    ax_ai.set_xticks(range(len(_keys_ai)))
    ax_ai.set_xticklabels([_area_labels_ai[k] for k in _keys_ai])
    ax_ai.set_ylabel('Alignment Index')
    ax_ai.set_ylim(0, 1.15)
    ax_ai.set_title(
        f'How well does the random-epoch model explain CM variance?\n'
        f'(Elsayed et al. 2016, top {_n_comp_ai} PCs;  grey = null 90 % CI)'
    )
    ax_ai.legend(loc='upper right')
    plt.tight_layout()
    plt.savefig(params.figPath / "Alignment Index - CM vs Random (Elsayed 2016).pdf", dpi=600)
    plt.show()
    return


if __name__ == "__main__":
    app.run()
