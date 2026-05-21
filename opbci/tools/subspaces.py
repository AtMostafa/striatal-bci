"""
Martin's Module about communication subspaces
"""

import numpy as np
from collections.abc import Callable
from tqdm import tqdm, trange
import scipy
from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics import r2_score, explained_variance_score, make_scorer
from .similarity import ReducedRankRegressor


def compute_private_shared_subspaces(
    td,
    signal_x,
    signal_y,
    target_rank=30,
    origin_rank=30,
    rank=10,
    ranks=np.arange(2, 40, step=2),
    fit_rank=True,
    n_iter=8,
    default_scorer="explained_variance",
    alpha=0,
    cv=KFold(10, shuffle=False),
    reg=None,
    err_th=0.01,
    verbose=True,
):
    """
    Split source-area activity into potent and null subspaces relative to a
    target area.

    The function first fits a Reduced Rank Regression (RRR) communication model
    from ``signal_x`` to ``signal_y`` and extracts:
    - potent subspace: orthonormal basis of predictive directions in ``signal_x``
    - null subspace: orthonormal basis orthogonal to potent directions

    It then iteratively refines the null projection by removing residual shared
    predictive structure detected between the current null activity and
    ``signal_y``.

    Parameters
    ----------
    td : pd.DataFrame
        Trial data in pyaldata format. Each row is a trial; time-varying
        signals are stored as 2-D arrays of shape (n_time, n_features).
    signal_x : str
        Column name of the source area signal (area A), shape (n_time, n_x).
    signal_y : str
        Column name of the target area signal (area B), shape (n_time, n_y).
    target_rank : int, optional
        Number of target dimensions from ``signal_y`` to use when fitting RRR
        (uses ``signal_y[:, :target_rank]``).
    origin_rank : int, optional
        Number of source dimensions from ``signal_x`` to use
        (uses ``signal_x[:, :origin_rank]``).
    ranks : array-like, optional
        Candidate ranks to search over when fit_rank=True.
    rank : int, optional
        Default/initial rank used when fit_rank=False, or as the starting
        rank for the iterative null-space refinement.
    fit_rank : bool, optional
        Whether to select the optimal rank by cross-validation on the first
        iteration. Subsequent null-space iterations always use fit_rank=False.
    n_iter : int, optional
        Maximum number of refinement iterations applied to the null subspace.
    default_scorer : str, optional
        Scoring metric passed to ``sklearn.model_selection.cross_val_score``.
        Use ``"explained_variance"`` (default) or any other sklearn scorer
        string (e.g. ``"r2"``).
    alpha : float, optional
        Regularisation strength passed to ``cross_val_semedo_rrr_td``.
    cv : cross-validation splitter, optional
        Cross-validation strategy passed to ``cross_val_semedo_rrr_td``.
    reg : float or None, optional
        Regularization parameter used in ``ReducedRankCommSubspace``.
    err_th : float, optional
        Refinement stopping threshold. Iteration stops when
        ``mean(cv_score) - std(cv_score) <= err_th``.
    verbose : bool, optional
        If True, print final diagnostics and variance fractions.

    Returns
    -------
    td : pd.DataFrame
        Input DataFrame with two new columns added:
        - ``'{signal_x}_null_{signal_y}'``  : projections of signal_x onto
        the private subspace (n_time, n_private_dims) per trial.
        - ``'{signal_x}_potent_{signal_y}'``: projections of signal_x onto
        the shared subspace (n_time, n_shared_dims) per trial.
    emb_null : np.ndarray, shape (origin_rank, n_private_dims)
        Composite projection from the truncated source space
        ``signal_x[:, :origin_rank]`` to the final private subspace.
        Use as ``new_data_null = new_signal_x[:, :origin_rank] @ emb_null``.
    emb_potent : np.ndarray, shape (n_x, n_shared_dims)
        Basis vectors of the shared (potent) subspace in the truncated source
        space used by the initial decomposition.
    opt_rank : int
        Final communication rank used in the last RRR step.
    """
    if default_scorer == "explained_variance":
        default_scorer = make_scorer(
            explained_variance_score, multioutput="variance_weighted"
        )
    elif default_scorer == "r2" or default_scorer == "r2_score":
        default_scorer = make_scorer(r2_score, multioutput="variance_weighted")

    null_field = f"{signal_x}_null_{signal_y}"
    potent_field = f"{signal_x}_potent_{signal_y}"

    # --- initial decomposition ---
    r2, opt_rank = cross_val_semedo_rrr_td(
        td=td,
        signal_x=signal_x,
        signal_y=signal_y,
        target_rank=target_rank,
        origin_rank=origin_rank,
        alpha=alpha,
        cv=cv,
        ranks=ranks,
        rank=rank,
        fit_rank=fit_rank,
        default_scorer=default_scorer,
    )
    comm_model = ReducedRankCommSubspace(rank=opt_rank, reg=reg)
    emb_null, var_null_init = compute_embedding_on_td(
        td,
        signal_x,
        signal_y,
        comm_model,
        origin_rank=origin_rank,
        target_rank=target_rank,
        null=True,
    )
    emb_potent, var_potent = compute_embedding_on_td(
        td,
        signal_x,
        signal_y,
        comm_model,
        origin_rank=origin_rank,
        target_rank=target_rank,
        null=False,
    )
    composite_null = emb_null  # accumulate: maps original X-space → null
    td = project_signal(td, emb_null, signal_x, null_field, rank=origin_rank)  # private
    td = project_signal(
        td, emb_potent, signal_x, potent_field, rank=origin_rank
    )  # shared

    # --- iterative refinement: remove residual shared signal from null ---
    current_null = null_field
    for i in trange(n_iter):
        r2, opt_rank = cross_val_semedo_rrr_td(
            td=td,
            signal_x=current_null,
            signal_y=signal_y,
            target_rank=target_rank,
            alpha=alpha,
            cv=cv,
            fit_rank=False,
            rank=opt_rank,
            ranks=ranks,
            default_scorer=default_scorer,
        )

        if (r2.mean() - r2.std()) <= err_th:
            tqdm.write(f"Iteration {i + 1}: R² below zero, stopping refinement.")
            break
        comm_model = ReducedRankCommSubspace(rank=opt_rank, reg=reg)
        emb_null, var_null = compute_embedding_on_td(
            td, current_null, signal_y, comm_model, target_rank=target_rank, null=True
        )
        composite_null = composite_null @ emb_null  # chain projections
        td = project_signal(td, emb_null, current_null, current_null)

    if verbose:
        print("==========\nDiagnostics:\n")
        r2, opt_rank = cross_val_semedo_rrr_td(
            td=td,
            signal_x=signal_x,
            signal_y=signal_y,
            target_rank=target_rank,
            rank=opt_rank,
            fit_rank=False,
        )
        print(f"Final Prediction R2 = {r2.mean():.4f}")
        total_var = variance_in_subspace(
            np.concatenate(td[signal_x].values),
            np.eye(np.stack(td[signal_x].values).shape[-1]),
        )
        total_var_origin_rank = variance_in_subspace(
            np.concatenate(td[signal_x].values)[:, :origin_rank], np.eye(origin_rank)
        )
        print(f"Total {signal_x} var:         {total_var:.2f}")
        print(f"Fraction Potent (dim: {opt_rank}) var:    {var_potent / total_var:.3f}")
        try:
            print(
                f"Fraction Null (dim: {np.stack(td[null_field].values).shape[-1]}) var: {var_null / total_var:.3f}"
            )
        except:
            pass
        print(f"Fraction Null init var: {var_null_init / total_var:.3f}")
        print(f"Fraction {signal_x} var: {total_var_origin_rank / total_var:.3f}")

    return td, composite_null, emb_potent, opt_rank


def cross_val_semedo_rrr_td(
    td,
    signal_x,
    signal_y,
    target_rank,
    origin_rank=None,
    alpha=100,
    cv=KFold(5, shuffle=False),
    fit_rank=False,
    rank=10,
    ranks=np.arange(2, 40, step=2),
    default_scorer: str | Callable = "explained_variance",
):
    """
    Cross-validate reduced-rank prediction between two trial-data fields.

    This helper concatenates trials across time, optionally truncates source and
    target dimensions, and delegates rank selection/scoring to
    ``cross_val_semedo_rrr``.

    Parameters
    ----------
    td : pd.DataFrame
        Trial-data DataFrame with array-valued signal columns.
    signal_x : str
        Source signal column name.
    signal_y : str
        Target signal column name.
    target_rank : int
        Number of target dimensions to keep from ``signal_y``.
    origin_rank : int or None, optional
        Number of source dimensions to keep from ``signal_x``. If None, all
        source dimensions are used.
    alpha : float, optional
        Regularization passed to ``ReducedRankRegressor``.
    cv : cross-validation splitter, optional
        Splitter used by ``cross_val_score``.
    fit_rank : bool, optional
        If True, select rank from ``ranks`` using the 1-SEM rule.
    rank : int, optional
        Default rank used when ``fit_rank=False``.
    ranks : array-like, optional
        Candidate ranks for rank search.
    default_scorer : str or Callable, optional
        Scorer passed to ``cross_val_score``.

    Returns
    -------
    r2 : np.ndarray
        Cross-validation scores across folds.
    opt_rank : int
        Selected rank.
    """
    if origin_rank is None:
        X = np.concatenate(td[signal_x].values)
    else:
        X = np.concatenate(td[signal_x].values)[:, :origin_rank]
    y = np.concatenate(td[signal_y].values)[:, :target_rank]
    r2, opt_rank = cross_val_semedo_rrr(
        X,
        y,
        alpha,
        fit_rank=fit_rank,
        default_rank=rank,
        ranks=ranks,
        cv=cv,
        default_scorer=default_scorer,
    )
    return r2, opt_rank
    # print(r2.mean(), opt_rank)


def cross_val_semedo_rrr(
    X,
    y,
    alpha=0,
    cv=KFold(5, shuffle=False),
    fit_rank=False,
    ranks=np.arange(2, 40, step=2),
    default_rank=10,
    default_scorer: str | Callable = "explained_variance",
):
    """
    Run cross-validated Reduced Rank Regression with optional rank search.

    NaN-containing rows in either ``X`` or ``y`` are removed before fitting.
    When ``fit_rank=True``, candidate ranks are evaluated and the selected rank
    is the smallest rank within one SEM of the best mean CV score.

    Returns
    -------
    r2 : np.ndarray
        Cross-validation scores across folds at the selected rank.
    opt_rank : int
        Selected rank.
    """
    mask = ~np.isnan(X).any(axis=1) & ~np.isnan(y).any(axis=1)

    # Apply mask
    X = X[mask]
    y = y[mask]
    if fit_rank:
        cv_scores = [
            cross_val_score(
                ReducedRankRegressor(rank, alpha),
                X,
                y,
                cv=cv,
                scoring=default_scorer,
            )
            for rank in tqdm(ranks)
        ]

        opt_rank = get_opt_rank(ranks, cv_scores)
    else:
        opt_rank = default_rank

    r2 = cross_val_score(
        ReducedRankRegressor(rank=opt_rank, reg=alpha),
        X,
        y,
        cv=cv,
        scoring=default_scorer,
    )

    return r2, opt_rank


def get_opt_rank(rank_list, cv_scores):
    """
    Calculate the optimal rank from cross-validation scores
    using the method in Semedo 2019

    "To find the optimal dimensionality for the RRR model (the value of m),
    we used 10-fold cross-validation and found the smallest number of dimensions
    for which predictive performance was within one SEM of the peak performance."
        - Semedo 2019

    Parameters
    ----------
    rank_list : list or 1D array
        list of ranks that produced the cv_scores
    cv_scores : n_rank x n_folds matrix or list of 1D arrays of length n_folds
        cross-validation scores for the different ranks

    Returns
    -------
    optimal rank
    """
    if isinstance(cv_scores, list):
        cv_scores = np.stack(cv_scores)

    assert cv_scores.ndim == 2
    assert np.shape(cv_scores)[0] == len(rank_list)

    cv_means = cv_scores.mean(axis=1)
    max_ind = np.argmax(cv_means)
    max_val = np.max(cv_means)
    max_sem = scipy.stats.sem(cv_scores[max_ind, :])

    # see which elements are within 1 SEM of the max score
    mask = cv_means > (max_val - max_sem)

    # Pick the smallest rank within 1 SEM of the best score.
    return np.min(rank_list[mask])


def variance_in_subspace_df(df, signal, W):
    """Compute variance captured by ``W`` for a trial-data signal column."""
    return variance_in_subspace(np.concatenate(df[signal].values), W)


def variance_in_subspace(X, W):
    """
    Variance in a given subspace

    Parameters
    ----------
    X : 2D np.ndarray
        n_samples x n_features data array
    W : 2D np.ndarray
        n_features x n_components projection matrix

    Returns
    -------
    variance in the subspace
    """
    # Assume W is orthogonal
    W_norm = W / np.linalg.norm(W, axis=0)
    return np.trace(W_norm.T @ np.cov(X.T) @ W_norm)


def compute_embedding_on_arrs(arr_a, arr_b, model, null=False):
    """
    Fit a communication model and return potent or null basis for ``arr_a``.

    Returns an orthonormal basis spanning either:
    - potent space (``null=False``): orth(model.coef_.T)
    - null space (``null=True``): null_space(model.coef_.T)
    """

    model.fit(arr_a, arr_b)
    if null:
        W = scipy.linalg.null_space(model.coef_.T)
    else:
        W = scipy.linalg.orth(model.coef_.T)

    return W


def compute_embedding_on_td(
    td,
    signal_x,
    signal_y,
    model,
    origin_rank: int = 30,
    target_rank: int = 30,
    null: bool = False,
):
    """
    Concatenate trial arrays, fit embedding model, and return basis + variance.

    Returns
    -------
    emb : np.ndarray
        Potent or null basis in source space.
    var_emb : float
        Variance of ``signal_x`` captured by ``emb``.
    """
    arr_a = np.concatenate(td[signal_x].values)[:, :origin_rank]
    arr_b = np.concatenate(td[signal_y].values)[:, :target_rank]
    emb = compute_embedding_on_arrs(arr_a, arr_b, model, null)
    return emb, variance_in_subspace_df(td, signal_x, emb)


def project_signal(trial_data_, W, signal, out_fieldname, rank=None):
    """
    Project one trial-data signal field into a low-dimensional subspace.

    Parameters
    ----------
    trial_data_ : pd.DataFrame
        data in trial_data format
    W : np.array
        projection matrix
        shape: N x D
    signal : str
        signal to project
    out_fieldname : str
        name of the field in which to store the projections
    rank : int or None, optional
        Number of source dimensions from ``signal`` to use before projection.
        If None, all dimensions of ``signal`` are used.

    Returns
    -------
    pd.DataFrame
        Copy of ``trial_data_`` with ``out_fieldname`` added.
    """
    trial_data = trial_data_.copy()
    if rank is None:
        rank = trial_data[signal].values[0].shape[-1]

    trial_data[out_fieldname] = [s[:, :rank] @ W for s in trial_data[signal].values]
    return trial_data


class ReducedRankCommSubspace:
    """
    Reduced-rank communication subspace model.

    Fits a regularized linear map from source to target and stores the rank-k
    orthogonal projector onto source directions most predictive of target
    activity.

    Constructor parameters
    ----------------------
    rank : int
        rank constraint.
    reg : float (optional)
        regularization parameter
        (alpha in sklearn.linear_model.Ridge)
    """

    def __init__(self, rank, reg=None):
        self.rank = rank
        self.reg = reg if reg is not None else 0

    def __str__(self):
        return "Reduced Rank Regressor (rank = {})".format(self.rank)

    def fit(self, _X, _Y):
        """
        Fit reduced-rank communication projector from source to target.

        The model is fit on mean-centered data and stores an orthogonal
        projector ``projector_mx`` with rank ``self.rank``.

        Parameters
        ----------
        _X : ndarray
            matrix of features with shape (n_samples x n_features)
        _Y : ndarray
            matrix of targets with shape (n_samples x n_target_features)

        Returns
        -------
        self : ReducedRankCommSubspace
            Fitted instance.
        """
        _X = _X[:, np.newaxis] if _X.ndim == 1 else _X
        _Y = _Y[:, np.newaxis] if _Y.ndim == 1 else _Y

        mean_input = _X.mean(axis=0)
        mean_output = _Y.mean(axis=0)

        X = _X - mean_input
        Y = _Y - mean_output

        CXX_inv = np.linalg.pinv((X.T @ X) + self.reg * scipy.sparse.eye(X.shape[1]))
        CXY = X.T @ Y
        W = CXX_inv @ CXY
        U, *_ = np.linalg.svd(W)

        Uw = U[:, : self.rank]
        self.projector_mx = Uw @ Uw.T

        return self

    @property
    def coef_(self):
        return self.projector_mx.T
