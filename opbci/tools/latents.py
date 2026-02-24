"Tools for working with latents, such as PCA and t-SNE."

import pandas as pd
import numpy as np
import pyaldata as pyal
from sklearn.decomposition import PCA

from opbci import params
from . import dataTools, frbciTools


def subspace_variance_fraction(X: np.ndarray, V: np.ndarray) -> float:
    """
    Fraction of variance of X captured by a given subspace V.

    Computes the ratio of the variance of X projected onto the subspace
    spanned by the rows of V, to the total variance of X (measured as the
    sum of squared values, i.e. X must be pre-centred by the caller).

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, n_features)
        Data matrix, expected to be mean-centred.
    V : np.ndarray, shape (n_components, n_features)
        Projection matrix whose *rows* are the subspace directions
        (e.g. ``PCA.components_``). Rows need not be unit-norm; the
        function uses raw projections so callers should pass orthonormal
        rows when a proper subspace fraction is desired.

    Returns
    -------
    float
        Value in [0, 1] (assuming V spans a subspace of the full space):
        0 means none of X's variance lies in the subspace;
        1 means all of it does.
    """
    denom = float(np.sum(X ** 2))
    if denom == 0:
        return 0.0
    return float(np.sum((X @ V.T) ** 2)) / denom


def symmetric_alignment_index(
    X_a: np.ndarray,
    V_a: np.ndarray,
    X_b: np.ndarray,
    V_b: np.ndarray,
) -> float:
    """
    Symmetric alignment index (AI) between two neural subspaces.

    Implements the alignment index of Elsayed et al. (2016, Nat Comms).
    The AI measures how much of the variance in one epoch's data is
    captured by the PCs of another epoch, normalised by the variance
    captured by that epoch's own PCs. The symmetric version averages
    both cross-epoch directions:

        AI = 0.5 * [var(X_a in V_b) / var(X_a in V_a)
                  + var(X_b in V_a) / var(X_b in V_b)]

    Parameters
    ----------
    X_a : np.ndarray, shape (n_samples_a, n_features)
        Mean-centred data matrix for epoch/condition A.
    V_a : np.ndarray, shape (n_components, n_features)
        PCs fitted on epoch A (rows are directions).
    X_b : np.ndarray, shape (n_samples_b, n_features)
        Mean-centred data matrix for epoch/condition B.
    V_b : np.ndarray, shape (n_components, n_features)
        PCs fitted on epoch B (rows are directions).

    Returns
    -------
    float
        Alignment index in [0, 1]:
        ~1 means the two subspaces are well aligned;
        ~0 means they are orthogonal.
    """
    ai_a = subspace_variance_fraction(X_a, V_b) / subspace_variance_fraction(X_a, V_a)
    ai_b = subspace_variance_fraction(X_b, V_a) / subspace_variance_fraction(X_b, V_b)
    return (ai_a + ai_b) / 2


def fit_cm_vs_random_pca(session: str | dataTools.bci_session,
    plot_win=(1, 0.1), 
    n_components=10
    ) -> tuple[PCA, PCA, str]:
    """
    Fit two PCA models on a session:
    - pca_cm:  fitted on the cursor-match window
    - pca_rnd: fitted on randomly sampled trial windows of the same size

    Returns
    -------
    pca_cm: trained model,
    pca_rnd: trained moel,
    pca_signal: name of the signal on which PCA was fit (e.g. 'dls_rates' or 'mop_rates')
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


def compute_cm_vs_random_alignment(
    session: str | dataTools.bci_session,
    plot_win: tuple = (1, 0.1),
    n_components: int = 5,
    n_iter: int = 200,
) -> dict:
    """
    Compute the alignment index (Elsayed et al. 2016, Nat Comms) for the
    cursor-match epoch vs randomly sampled trial windows.

    The null distribution is obtained by replacing the cross-epoch PCs with
    random orthonormal subspaces of the same dimensionality (k random
    directions drawn uniformly from R^{n_neurons}).

    Parameters
    ----------
    session   : session name or bci_session object
    plot_win  : (pre_s, post_s) around cursor-match for the CM window
    n_components : number of PCs to use
    n_iter    : permutations for the null distribution

    Returns
    -------
    dict with keys
        'ai'         float   – observed alignment index
        'null_ai'    ndarray (n_iter,) – null distribution
        'pca_signal' str     – signal name used (e.g. 'mop_rates' or 'dls_rates')
    """
    if isinstance(session, str):
        session = dataTools.bci_session(session)

    df = frbciTools.frbci_preprocess(session)
    bci_area = frbciTools.get_bci_area(df, session.chmap['BCI'])
    pca_signal = 'dls_rates' if 'cp' in bci_area.lower() else 'mop_rates'

    bin_size = df["bin_size"][0]
    win_size = int((plot_win[0] + plot_win[1]) / bin_size)

    # ── cursor-match window ──────────────────────────────────────────────
    df_cm = pyal.restrict_to_interval(
        df,
        start_point_name="idx_cursor_match",
        rel_start=-int(plot_win[0] / bin_size),
        rel_end=int(plot_win[1] / bin_size),
    )
    pca_cm = pyal.fit_dim_reduce_model(
        df_cm, PCA(n_components, svd_solver='full'), pca_signal
    )
    n_trials_cm = len(df_cm)

    # ── random trial windows (same size & count as CM windows) ──────────
    def _epoch(trial):
        if trial["catch"] is True:
            return slice(0, trial['idx_catch_cursor_match'][0])
        elif len(trial['idx_cursor_match']) > 0:
            return slice(0, trial['idx_cursor_match'][0])
        return slice(0, 0)

    df_trial = pyal.restrict_to_interval(df, epoch_fun=_epoch)
    df_trial = df_trial[
        df_trial[pca_signal].apply(lambda x: x.shape[0]) > win_size
    ]
    rand_idx = params.rng.choice(len(df_trial), size=n_trials_cm, replace=False)
    df_rnd_base = df_trial.iloc[rand_idx].reset_index(drop=True)

    windowed = []
    for _, trial in df_rnd_base.iterrows():
        tlen = len(trial[pca_signal])
        s = params.rng.integers(0, tlen - win_size)
        tc = trial.copy()
        tc[pca_signal] = trial[pca_signal][s : s + win_size]
        windowed.append(tc)
    df_rnd = pd.DataFrame(windowed).reset_index(drop=True)

    pca_rnd = pyal.fit_dim_reduce_model(
        df_rnd, PCA(n_components, svd_solver='full'), pca_signal
    )

    # ── stack data matrices and centre ──────────────────────────────────
    X_cm = np.vstack([t[pca_signal] for _, t in df_cm.iterrows()])
    X_rnd = np.vstack([t[pca_signal] for _, t in df_rnd.iterrows()])
    X_cm_c = X_cm - X_cm.mean(axis=0)
    X_rnd_c = X_rnd - X_rnd.mean(axis=0)

    V_cm = pca_cm.components_   # (n_comp, n_features)
    V_rnd = pca_rnd.components_  # (n_comp, n_features)

    # observed AI
    ai = symmetric_alignment_index(X_cm_c, V_cm, X_rnd_c, V_rnd)

    # ── null distribution (random orthonormal subspaces) ────────────────
    n_features = X_cm_c.shape[1]
    null_ais = []
    for _ in range(n_iter):
        V_rand_a, _ = np.linalg.qr(
            params.rng.standard_normal((n_features, n_components))
        )
        V_rand_a = V_rand_a.T[:n_components]
        V_rand_b, _ = np.linalg.qr(
            params.rng.standard_normal((n_features, n_components))
        )
        V_rand_b = V_rand_b.T[:n_components]
        null_ais.append(
            symmetric_alignment_index(X_cm_c, V_rand_a, X_rnd_c, V_rand_b)
        )

    return {
        'ai': ai,
        'null_ai': np.array(null_ais),
        'pca_signal': pca_signal,
    }
    