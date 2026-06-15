"""
Martin's Module about communication subspaces
"""

import numpy as np
from collections.abc import Callable
from tqdm import tqdm, trange
import scipy
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.metrics import r2_score, explained_variance_score, make_scorer
from .similarity import ReducedRankRegressorCUPY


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
    cv=GroupKFold(n_splits=10),
    reg=None,
    err_th=0.01,
    verbose=True,
):
    """
    Decompose source activity into potent and null subspaces vs a target area.

    Parameters
    ----------
    td : pd.DataFrame
        Trial data in pyaldata format. Each row is a trial; time-varying
        signals are stored as 2-D arrays of shape (n_time, n_features).
    signal_x : str
        Column name of the source area signal (area A), shape (n_time, n_x).
    signal_y : str
        Target signal column (n_time, n_y).
    target_rank : int, optional
        Use first target_rank target dimensions.
    origin_rank : int, optional
        Use first origin_rank source dimensions.
    ranks : array-like, optional
        Candidate ranks to search over when fit_rank=True.
    rank : int, optional
        Initial rank (and fixed rank if fit_rank=False).
    fit_rank : bool, optional
        Whether to select the optimal rank by cross-validation on the first
        iteration. Subsequent null-space iterations always use fit_rank=False.
    n_iter : int, optional
        Max null-refinement iterations.
    default_scorer : str, optional
        Scoring metric passed to ``sklearn.model_selection.cross_val_score``.
        Use ``"explained_variance"`` (default) or any other sklearn scorer
        string (e.g. ``"r2"``).
    alpha : float, optional
        RRR regularization.
    cv : cross-validation splitter, optional
        CV splitter.
    reg : float or None, optional
        Regularization for ReducedRankCommSubspace.
    err_th : float, optional
        Stop when mean(cv_score) - std(cv_score) <= err_th.
    verbose : bool, optional
        If True, print final diagnostics and variance fractions.

    Returns
    -------
    td : pd.DataFrame
        Copy with added null and potent projected columns.
    emb_null : np.ndarray, shape (origin_rank, n_private_dims)
        Composite source->null projection in truncated source space.
    emb_potent : np.ndarray, shape (origin_rank, n_shared_dims)
        Potent basis in truncated source space.
    opt_rank : int
        Rank used in the final RRR step.
    """
    if default_scorer == "explained_variance":
        default_scorer = make_scorer(
            explained_variance_score, multioutput="variance_weighted"
        )
    elif default_scorer == "r2" or default_scorer == "r2_score":
        default_scorer = make_scorer(r2_score, multioutput="variance_weighted")

    null_field = f"{signal_x}_null_{signal_y}"
    potent_field = f"{signal_x}_potent_{signal_y}"

    # Initial potent/null split.
    r2_init, opt_rank = cross_val_semedo_rrr_td(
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
    var_null = var_null_init
    emb_potent, var_potent = compute_embedding_on_td(
        td,
        signal_x,
        signal_y,
        comm_model,
        origin_rank=origin_rank,
        target_rank=target_rank,
        null=False,
    )
    composite_null = emb_null
    td = project_signal(td, emb_null, signal_x, null_field, rank=origin_rank)
    td = project_signal(
        td, emb_potent, signal_x, potent_field, rank=origin_rank
    )

    # Iteratively remove residual target-predictive structure from null signal.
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
            tqdm.write(f"Iteration {i + 1}: score below threshold, stopping refinement.")
            break
        comm_model = ReducedRankCommSubspace(rank=opt_rank, reg=reg)
        emb_null, var_null = compute_embedding_on_td(
            td, current_null, signal_y, comm_model, target_rank=target_rank, null=True
        )
        composite_null = composite_null @ emb_null  # chain projections
        td = project_signal(td, emb_null, current_null, current_null)

    if verbose:
        print("\n\n==========Diagnostics:==========")
        try:
            r2, opt_rank = cross_val_semedo_rrr_td(
                td=td,
                signal_x=signal_x,
                signal_y=signal_y,
                target_rank=target_rank,
                origin_rank=origin_rank,
                alpha=alpha,
                cv=cv,
                rank=opt_rank,
                fit_rank=False,
                default_scorer=default_scorer,
            )
            print(f"{signal_x} -> {signal_y} prediction, CV scores: {r2_init}")
            print(f"prediction, after refinement @rank {opt_rank}: {r2.mean():.4f}")
            input_data_conc = np.concatenate(td[signal_x].values)
            total_var = variance_in_subspace(
                input_data_conc,
                np.eye(input_data_conc.shape[-1]),
            )
            total_var_origin_rank = variance_in_subspace(
                input_data_conc[:, :origin_rank],
                np.eye(origin_rank)
            )
            n_total_dims = input_data_conc.shape[-1]
            n_null_dims = td[null_field].iloc[0].shape[-1]
            print(f"Total {signal_x} variance (all {n_total_dims} dims): {total_var:.2f}")
            print(f"Frac. of {signal_x} variance in the potent subspace, {opt_rank} dims): "
                f"{var_potent / total_var:.3f}")
            print(f"Frac. of {signal_x} variance in the null subspace, {n_null_dims} dims, after refinement): "
                f"{var_null / total_var:.3f}")
            print(f"Frac. of {signal_x} variance in the null subspace "
                f"(before refinement): {var_null_init / total_var:.3f}")
            print(f"Frac. of {signal_x} variance retained in the first {origin_rank} "
                f"dims analyzed: {total_var_origin_rank / total_var:.3f}")
        except Exception as e:
            print(f"error: {str(e)}")
        finally:
            return td, composite_null, emb_potent, opt_rank


def cross_val_semedo_rrr_td(
    td,
    signal_x,
    signal_y,
    target_rank,
    origin_rank=None,
    alpha=100,
    cv=GroupKFold(n_splits=10),
    fit_rank=False,
    rank=10,
    ranks=np.arange(2, 40, step=2),
    default_scorer: str | Callable = "explained_variance",
):
    """
    Cross-validate RRR between two trial-data fields.

    Parameters
    ----------
    td : pd.DataFrame
        Trial-data DataFrame with array-valued signals.
    signal_x : str
        Source signal column name.
    signal_y : str
        Target signal column name.
    target_rank : int
        Number of target dimensions to keep from ``signal_y``.
    origin_rank : int or None, optional
        Number of source dimensions to keep. None means all.
    alpha : float, optional
        RRR regularization.
    cv : cross-validation splitter, optional
        CV splitter. With a group-aware splitter (e.g. ``GroupKFold``, the
        default) folds are split by trial so every time bin of a trial stays
        in a single fold, measuring across-trial generalization rather than
        leaking within-session drift across contiguous time blocks.
    fit_rank : bool, optional
        If True, choose rank from ranks via 1-SEM rule.
    rank : int, optional
        Default rank used when ``fit_rank=False``.
    ranks : array-like, optional
        Candidate ranks for rank search.
    default_scorer : str or Callable, optional
        Scorer for cross_val_score.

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
    # Group label per time bin = its trial index, so group-aware CV splitters
    # keep each trial intact within a fold.
    groups = np.concatenate(
        [np.full(len(arr), i) for i, arr in enumerate(td[signal_x].values)]
    )
    r2, opt_rank = cross_val_semedo_rrr(
        X,
        y,
        alpha,
        fit_rank=fit_rank,
        default_rank=rank,
        ranks=ranks,
        cv=cv,
        default_scorer=default_scorer,
        groups=groups,
    )
    return r2, opt_rank


def cross_val_semedo_rrr(
    X,
    y,
    alpha=0,
    cv=GroupKFold(n_splits=5),
    fit_rank=False,
    ranks=np.arange(2, 40, step=2),
    default_rank=10,
    default_scorer: str | Callable = "explained_variance",
    groups=None,
):
    """
    Run cross-validated RRR with optional rank search.

    Rows with NaNs in X or y are removed before fitting.

    Parameters
    ----------
    groups : array-like or None, optional
        Per-row group labels passed to ``cross_val_score`` for group-aware CV
        splitters (e.g. trial index for ``GroupKFold``). Masked alongside X/y.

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
    if groups is not None:
        groups = np.asarray(groups)[mask]
    if fit_rank:
        cv_scores = [
            cross_val_score(
                ReducedRankRegressorCUPY(rank, alpha),
                X,
                y,
                groups=groups,
                cv=cv,
                scoring=default_scorer,
            )
            for rank in ranks
        ]

        opt_rank = get_opt_rank(ranks, cv_scores)
    else:
        opt_rank = default_rank

    r2 = cross_val_score(
        ReducedRankRegressorCUPY(rank=opt_rank, reg=alpha),
        X,
        y,
        groups=groups,
        cv=cv,
        scoring=default_scorer,
    )

    return r2, opt_rank


def get_opt_rank(rank_list, cv_scores):
    """
    Select rank using the Semedo 2019 1-SEM rule.

    Returns the smallest rank within one SEM of the best mean CV score.
    """
    if isinstance(cv_scores, list):
        cv_scores = np.stack(cv_scores)

    assert cv_scores.ndim == 2
    assert np.shape(cv_scores)[0] == len(rank_list)

    cv_means = cv_scores.mean(axis=1)
    max_ind = np.argmax(cv_means)
    max_val = np.max(cv_means)
    max_sem = scipy.stats.sem(cv_scores[max_ind, :])

    # Ranks within one SEM of the maximum mean score.
    mask = cv_means > (max_val - max_sem)

    # Pick the smallest rank within 1 SEM of the best score.
    return np.min(rank_list[mask])


def variance_in_subspace(X, W):
    """
    Return variance captured by projection basis W.

    Parameters
    ----------
    X : 2D np.ndarray
        n_samples x n_features data array
    W : 2D np.ndarray
        n_features x n_components projection matrix

    Returns
    -------
    float
        Variance in the subspace spanned by W.
    """
    # Assume W is orthogonal
    W_norm = W / np.linalg.norm(W, axis=0)
    return np.trace(W_norm.T @ np.cov(X.T) @ W_norm)


def compute_embedding_on_arrs(arr_a, arr_b, model, null=False):
    """
    Fit model on arrays and return potent basis or its null space.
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
    Concatenate trials, fit embedding model, and return basis plus variance.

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
    return emb, variance_in_subspace(arr_a, emb)


def project_signal(trial_data_, W, signal, out_fieldname, rank=None):
    """
    Project one trial-data signal field into a low-dimensional subspace.

    Parameters
    ----------
    trial_data_ : pd.DataFrame
        Trial-data DataFrame.
    W : np.array
        Projection matrix of shape (N, D).
    signal : str
        Signal column to project.
    out_fieldname : str
        Output column name.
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
    Reduced-rank communication projector from source to target.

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

        Uses mean-centered data and stores orthogonal projector_mx.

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
