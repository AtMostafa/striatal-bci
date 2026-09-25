"Tools for working with latents, such as PCA and t-SNE."

import pandas as pd
import numpy as np
import pyaldata as pyal
from sklearn.decomposition import PCA

from opbci import params
from . import dataTools, frbciTools
from ..config import defs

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


def unit_manifold_contribution(
    components: np.ndarray,
    explained_variance: np.ndarray,
    unit_variance: np.ndarray,
) -> np.ndarray:
    """
    Per-unit contribution to a PCA manifold (Cadima & Jolliffe, 1995).

    For each original unit (variable) ``i``, quantifies how that *single* unit
    relates to the ``m``-dimensional manifold spanned by the principal
    components. Following Cadima & Jolliffe, the measure is built from the 
    variable-PC correlations (their eq. 1).

    Returns ``rm`` -- variance (lambda) weighted:

        RM_i = sqrt( sum_j lambda_j * rho_ij^2 / sum_j lambda_j )

        The single-variable case of the RM criterion of Cadima & Jolliffe (2001),
        as implemented by ``rm.coef`` in the R package ``subselect``. Emphasises
        the leading (high-variance) modes. When *all* components are supplied it
        equals ``subselect::rm.coef`` for a 1-variable subset exactly.

    Parameters
    ----------
    components : np.ndarray, shape (m, n_units)
        Retained principal-component directions; rows are eigenvectors, so
        ``a_ij`` is ``components[j, i]`` (the layout of ``sklearn`` PCA
        ``components_``). Pass all ``n_units`` rows to reproduce the full-space
        ``subselect`` RM; pass the first ``m`` for the manifold-restricted score.
    explained_variance : np.ndarray, shape (m,)
        Eigenvalues ``lambda_j`` of the retained components (``sklearn`` PCA
        ``explained_variance_``).
    unit_variance : np.ndarray, shape (n_units,)
        Variance ``s_ii`` of each unit in the original data (the diagonal of the
        covariance matrix that was decomposed). Must be estimated on the same
        data / with the same ``ddof`` as the PCA (``sklearn`` uses ``ddof=1``).

    Returns
    -------
    ndarray
        ``'rm'``   : ndarray (n_units,) -- fraction of the unit variance
        captured by the manifold, in [0, 1].
    """
    components = np.asarray(components, dtype=float)
    explained_variance = np.asarray(explained_variance, dtype=float)
    unit_variance = np.asarray(unit_variance, dtype=float)

    loading = (components.T ** 2) * explained_variance[None, :]
    rho2 = np.divide(loading, unit_variance[:, None], out=np.zeros_like(loading),
                     where=unit_variance[:, None] > 0)
    rm = np.sqrt((rho2 * explained_variance[None, :]).sum(axis=1) / explained_variance.sum())

    return rm


def unit_pca_contribution(
    pca: PCA,
    X: np.ndarray,
) -> np.ndarray:
    """
    Convenience wrapper around :func:`unit_manifold_contribution` for a fitted
    sklearn ``PCA`` model.

    Pulls ``components_`` and ``explained_variance_`` off ``pca`` and supplies
    the per-unit variances ``s_ii``, so the caller only needs the model (and,
    ideally, the data it was fit on).

    Parameters
    ----------
    pca : sklearn.decomposition.PCA
        A *fitted* PCA model. Its ``n_components_`` retained components define
        the manifold.
    X : np.ndarray, shape (n_samples, n_units)
        The data the PCA was fitted on.

    Returns
    -------
    np.ndarray, shape (n_units,)
        Per-unit RM contribution to the manifold, in [0, 1].
    """
    components = pca.components_               # (m, n_units) -- no transpose needed
    explained_variance = pca.explained_variance_

    X = np.asarray(X, dtype=float)
    if X.shape[1] != components.shape[1]:
        raise ValueError(
            f"X has {X.shape[1]} units but the PCA was fit on "
            f"{components.shape[1]} features."
        )
    unit_variance = np.var(X, axis=0, ddof=1)

    return unit_manifold_contribution(components, explained_variance, unit_variance)


def unit_pca_r2(
    pca: PCA,
    X: np.ndarray,
) -> np.ndarray:
    """
    Per-unit R² of reconstructing each unit from the top-k PCs of a fitted PCA.

    Each unit is reconstructed from its projection onto the ``k`` retained
    components, ``X_hat = pca.inverse_transform(pca.transform(X))``, and scored as

        R²_i = 1 - sum_t (x_ti - x_hat_ti)^2 / sum_t (x_ti - mean_i)^2

    i.e. how well the unit's activity is predicted by the k-dim manifold. On the
    data the PCA was fit on this equals the communality ``sum_j rho_ij^2`` (the
    unweighted square of :func:`unit_manifold_contribution`'s correlations); on
    held-out ``X`` it is a cross-validated R² and can be negative.

    Parameters
    ----------
    pca : sklearn.decomposition.PCA
        A *fitted* PCA model (``whiten=False``). Its ``n_components_`` retained
        components define the manifold.
    X : np.ndarray, shape (n_samples, n_units)
        Data to reconstruct -- usually the data the PCA was fitted on.

    Returns
    -------
    np.ndarray, shape (n_units,)
        Per-unit R², in [0, 1] on the fitting data. Zero-variance units get 0.
    """
    X = np.asarray(X, dtype=float)
    if X.shape[1] != pca.components_.shape[1]:
        raise ValueError(
            f"X has {X.shape[1]} units but the PCA was fit on "
            f"{pca.components_.shape[1]} features."
        )
    reconstruction = pca.inverse_transform(pca.transform(X))
    ss_res = ((X - reconstruction) ** 2).sum(axis=0)
    ss_tot = ((X - X.mean(axis=0)) ** 2).sum(axis=0)

    return np.divide(ss_tot - ss_res, ss_tot, out=np.zeros_like(ss_tot), where=ss_tot > 0)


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

    df_trial = pyal.restrict_to_interval(df, epoch_fun=defs.trial_epoch)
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

    df_trial = pyal.restrict_to_interval(df, epoch_fun=defs.trial_epoch)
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


def compute_within_session_drift(
    df: pd.DataFrame,
    win_min: float = 15.0,
    n_components: int = defs.n_components,
    n_iter: int = params.n_iter,
    compute_null: bool = True,
) -> dict:
    """
    Within-session neural-manifold drift for a session.

    Fits a PCA basis on the first ``win_min`` minutes and on the last ``win_min``
    minutes of the session, then measures the symmetric alignment index (AI;
    Elsayed et al. 2016, Nat Comms) between the two bases -- separately for M1
    (``mop_rates``) and striatum (``cp_rates``).

    The null: the trials of the two windows are pooled
    and randomly re-partitioned into two groups of the same sizes (temporal order
    destroyed), then the AI is recomputed.

    Parameters
    ----------
    df : pandas.DataFrame
        A ``preprocess_general``-processed pyaldata DataFrame (RRR or FR-BCI; must
        carry the ``animal``, ``session``, ``bin_size``, ``idx_trial_start`` /
        ``idx_trial_end``, ``mop_rates`` and ``cp_rates`` columns).
    win_min : float
        Window length at each end of the session, in minutes.
    n_components : int
        PCA dimensionality of each window's basis.
    n_iter : int
        Number of permutations for the null distribution.
    compute_null : bool
        Whether to build the null.

    Returns
    -------
    dict with keys
        'session_name', 'animal', 'n_trials', 'span_min', 'win_min',
        'n_components', and
        'areas' : {'mop_rates': area_dict, 'cp_rates': area_dict}, where each
        ``area_dict`` holds
            'ai'      float   -- observed alignment index (first vs last window)
            'null_ai' ndarray (n_iter,) -- stationarity null distribution
            'n_units' int     -- number of units in the area
            'n_first' int     -- trials in the first window
            'n_last'  int     -- trials in the last window
            'p_left'  float   -- one-sided p-value, P(null <= observed)
    """
    bin_size = df['bin_size'].iloc[0]

    # idx_trial_start / idx_trial_end are absolute session bin indices
    t_start = df['idx_trial_start'].to_numpy() * bin_size
    t0 = t_start.min()
    tend = (df['idx_trial_end'].to_numpy() * bin_size).max()
    win_s = win_min * 60.0

    min_span = 2 * win_s if compute_null else win_s
    assert tend - t0 >= min_span, f'session too short: {(tend - t0) / 60:.1f} min < {min_span / 60:.0f} min'

    first = df[t_start <= t0 + win_s].reset_index(drop=True)
    last = df[t_start >= tend - win_s].reset_index(drop=True)

    out = {
        'session_name': df['session'].iloc[0],
        'animal': df['animal'].iloc[0],
        'n_trials': len(df),
        'span_min': (tend - t0) / 60.0,
        'win_min': win_min,
        'n_components': n_components,
        'areas': {},
    }

    for field in ('mop_rates', 'cp_rates'):
        first_trials = list(first[field].values)   # per-trial (T, n_units) arrays
        last_trials = list(last[field].values)
        X_first = np.vstack(first_trials)
        X_last = np.vstack(last_trials)

        V_first = PCA(n_components, svd_solver='full').fit(X_first).components_
        V_last = PCA(n_components, svd_solver='full').fit(X_last).components_
        ai = symmetric_alignment_index(
            X_first - X_first.mean(axis=0), V_first,
            X_last - X_last.mean(axis=0), V_last,
        )

        if compute_null:
            pooled = first_trials + last_trials
            pooled_len = np.array([len(a) for a in pooled])
            half = pooled_len.sum() / 2
            null_ai = np.empty(n_iter)
            for i in range(n_iter):
                perm = params.rng.permutation(len(pooled))
                cum = np.cumsum(pooled_len[perm])
                k = int(np.searchsorted(cum, half, side='right'))  # almost-mid-point trial
                k = min(max(k, 1), len(pooled) - 1)  # keep both groups non-empty
                X_a = np.vstack([pooled[j] for j in perm[:k]])
                X_b = np.vstack([pooled[j] for j in perm[k:]])
                V_a = PCA(n_components, svd_solver='auto').fit(X_a).components_
                V_b = PCA(n_components, svd_solver='auto').fit(X_b).components_
                null_ai[i] = symmetric_alignment_index(
                    X_a - X_a.mean(axis=0), V_a, X_b - X_b.mean(axis=0), V_b
                )
            p_left = float((np.sum(null_ai <= ai) + 1) / (n_iter + 1))
        else:
            null_ai = np.empty(0)
            p_left = np.nan

        out['areas'][field] = {
            'ai': ai,
            'null_ai': null_ai,
            'n_units': X_first.shape[1],
            'n_first': len(first_trials),
            'n_last': len(last_trials),
            'p_left': p_left,
        }

    return out
