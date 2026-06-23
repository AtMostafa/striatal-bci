import numpy as np
import cupy as cp
import pyaldata as pyal
import pandas as pd
from sklearn.decomposition import PCA
from scipy.linalg import qr, svd, inv
from sklearn.base import BaseEstimator
from scipy.spatial import procrustes
import logging

from ..config import defs



def cca(X: np.ndarray, Y: np.ndarray, fullReturn: bool = False) -> np.ndarray:
    """
    Canonical Correlation Analysis (CCA)
    line-by-line port from Matlab implementation of `canoncorr`
    X,Y: (samples/observations) x (features) matrix, for both: X.shape[0] >> X.shape[1]
    fullReturn: whether all outputs should be returned or just `r` be returned (not in Matlab)

    returns: A,B,r,U,V
    A,B: Canonical coefficients for X and Y
    U,V: Canonical scores for the variables X and Y
    r:   Canonical correlations

    Signature:
    A,B,r,U,V = canoncorr(X, Y)
    """
    n, p1 = X.shape
    p2 = Y.shape[1]
    if p1 >= n or p2 >= n:
        logging.warning("Not enough samples, might cause problems")

    # Center the variables
    X = X - np.mean(X, 0)
    Y = Y - np.mean(Y, 0)

    # Factor the inputs, and find a full rank set of columns if necessary
    Q1, T11, perm1 = qr(X, mode="economic", pivoting=True, check_finite=True)

    rankX = sum(
        np.abs(np.diagonal(T11))
        > np.finfo(type((np.abs(T11[0, 0])))).eps * max([n, p1])
    )

    if rankX == 0:
        logging.error("stats:canoncorr:BadData = X")
    elif rankX < p1:
        logging.warning("stats:canoncorr:NotFullRank = X")
        Q1 = Q1[:, :rankX]
        T11 = T11[:rankX, :rankX]

    Q2, T22, perm2 = qr(Y, mode="economic", pivoting=True, check_finite=True)
    rankY = sum(
        np.abs(np.diagonal(T22))
        > np.finfo(type((np.abs(T22[0, 0])))).eps * max([n, p2])
    )

    if rankY == 0:
        logging.error("stats:canoncorr:BadData = Y")
    elif rankY < p2:
        logging.warning("stats:canoncorr:NotFullRank = Y")
        Q2 = Q2[:, :rankY]
        T22 = T22[:rankY, :rankY]

    # Compute canonical coefficients and canonical correlations.  For rankX >
    # rankY, the economy-size version ignores the extra columns in L and rows
    # in D. For rankX < rankY, need to ignore extra columns in M and D
    # explicitly. Normalize A and B to give U and V unit variance.
    d = min(rankX, rankY)
    L, D, M = svd(
        Q1.T @ Q2, full_matrices=True, check_finite=True, lapack_driver="gesdd"
    )
    M = M.T

    A = inv(T11) @ L[:, :d] * np.sqrt(n - 1)
    B = inv(T22) @ M[:, :d] * np.sqrt(n - 1)
    r = D[:d]
    # remove roundoff errs
    r[r >= 1] = 1
    r[r <= 0] = 0

    if not fullReturn:
        return r

    # Put coefficients back to their full size and their correct order
    A[perm1, :] = np.vstack((A, np.zeros((p1 - rankX, d))))
    B[perm2, :] = np.vstack((B, np.zeros((p2 - rankY, d))))

    # Compute the canonical variates
    U = X @ A
    V = Y @ B

    return A, B, r, U, V


def rrr(
    X: np.ndarray,
    Y: np.ndarray,
    rank: int = 2,
    alpha: float = 0,
    fullReturn: bool = False,
) -> tuple[np.ndarray,]:
    """Reduced Rank Regression
    Based on https://rss.onlinelibrary.wiley.com/doi/10.1111/rssc.12494
    Predictions of Y from X: Y* = X @ w @ v.T

    Args:
        X , Y (np.ndarray): Data matrices, of the same first dimension
        rank (int): Number of bottleneck dimensions
        alpha (float): controls the trade-off between the lasso (alpha = 1) and the ridge (alpha = 0). Leave at 0
        fullReturn (bool): If True, returns the full projection matrices, otherwise only the R2

    Returns:
        r2 (float): R2 value, explained variance through the bottleneck dimensions
        w, v (np.ndarray): Projection matrices for X and Y to the bottleneck space
        Zx, Zy (np.ndarray): Projected data in the bottleneck space

    Signature:
        r2 = rrr(X, Y, rank=2)
        w, v, r2, Zx, Zy = rrr(X, Y, rank=2, alpha=0, fullReturn=True)
    """
    assert X.shape[0] == Y.shape[0], "Number of samples must match between X and Y"

    # Center the variables
    X = X - np.mean(X, 0)
    Y = Y - np.mean(Y, 0)

    U, s, V = np.linalg.svd(X, full_matrices=False)
    B = V.T @ np.diag(s / (s**2 + alpha * X.shape[0])) @ U.T @ Y
    U, s, V = np.linalg.svd(X @ B, full_matrices=False)
    w = B @ V.T[:, :rank]
    v = V.T[:, :rank]

    pos = np.argmax(np.abs(v), axis=0)
    flips = np.sign(v[pos, range(v.shape[1])])

    v = v * flips
    w = w * flips
    r2 = 1 - np.sum((Y - X @ w @ v.T) ** 2) / np.sum(Y**2)

    if not fullReturn:
        return r2

    # Project
    Zx = X @ w
    Zy = Y @ v

    return w, v, r2, Zx, Zy


class ReducedRankRegressor(BaseEstimator):
    """
    Reduced Rank Regressor (linear 'bottlenecking' or 'multitask learning')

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
        Fit reduced rank regressor to data.

        Parameters
        ----------
        _X : ndarray
            matrix of features with shape (n_samples x n_features)
        _Y : ndarray
            matrix of targets with shape (n_samples x n_target_features)

        Returns
        -------
        Sets attributes needed for prediction and returns None
        """

        if np.ndim(_X) == 1:
            _X = np.reshape(_X, (-1, 1))
        if np.ndim(_Y) == 1:
            _Y = np.reshape(_Y, (-1, 1))

        self.mean_input = _X.mean(axis=0)
        self.mean_output = _Y.mean(axis=0)

        X = _X - self.mean_input
        Y = _Y - self.mean_output

        w, v, *_ = rrr(X, Y, rank=self.rank, alpha=self.reg, fullReturn=True)
        self.projector_mx = w @ v.T

        return self

    def predict(self, X):
        """
        Predict using a low-rank regressor

        Parameters
        ----------
        X : ndarray
            input matrix of features with shape (n_samples x n_features)

        Returns
        -------
        matrix of predictions with shape (n_samples x n_target_features)
        """
        if np.size(np.shape(X)) == 1:
            X = np.reshape(X, (-1, 1))
        return np.array(((X - self.mean_input) @ self.projector_mx) + self.mean_output)

    @property
    def coef_(self):
        """Coefficient matrix of shape (n_target_features, n_features).
        Transpose of projector_mx, which is (n_features, n_target_features) = w @ v.T
        where w is (n_features, rank) and v is (n_target_features, rank).
        """
        return self.projector_mx.T


class ReducedRankRegressorCUPY(BaseEstimator):
    """
    Reduced Rank Regressor (linear 'bottlenecking' or 'multitask learning')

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
        Fit reduced rank regressor to data.

        Parameters
        ----------
        _X : ndarray
            matrix of features with shape (n_samples x n_features)
        _Y : ndarray
            matrix of targets with shape (n_samples x n_target_features)

        Returns
        -------
        Sets attributes needed for prediction and returns None
        """
        _X = cp.asarray(_X)
        _Y = cp.asarray(_Y)

        if cp.ndim(_X) == 1:
            _X = cp.reshape(_X, (-1, 1))
        if cp.ndim(_Y) == 1:
            _Y = cp.reshape(_Y, (-1, 1))

        self.mean_input = _X.mean(axis=0)
        self.mean_output = _Y.mean(axis=0)

        X = _X - self.mean_input
        Y = _Y - self.mean_output

        CXX_inv = cp.linalg.pinv((X.T @ X))
        CXY = X.T @ Y
        _U, _S, V = cp.linalg.svd(CXY.T @ (CXX_inv @ CXY), full_matrices=False)
        self.W = V[0 : self.rank, :].T
        self.A = (CXX_inv @ (CXY @ self.W)).T

        self.projector_mx = self.A.T @ self.W.T

        return self

    def predict(self, X):
        """
        Predict using a low-rank regressor

        Parameters
        ----------
        X : ndarray
            input matrix of features with shape (n_samples x n_features)

        Returns
        -------
        matrix of predictions with shape (n_samples x n_target_features)
        """
        X = cp.asarray(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return cp.array(((X - self.mean_input) @ self.projector_mx) + self.mean_output).get()

    @property
    def coef_(self):
        return self.projector_mx.T


def procrustes_wrapper(A: np.ndarray, B: np.ndarray, fullReturn=False):
    """Procrustes alignment wrapper based on `scipy.spatial.procrustes`.
    A, B: (samples/observations) x (features) matrix, for both: A.shape[0] >> A.shape[1]
    fullReturn: whether all outputs should be returned or just `CCs` be returned

    returns: U, V, CCs
    U, V: transformed matrice from A, B
    CCs: Correlations between transfomed signals, equivalent to Canonical correlations
    """
    assert A.shape == B.shape

    U, V, _ = procrustes(A, B)
    CCs = np.array([np.corrcoef(U[:, j], V[:, j])[0, 1] for j in range(A.shape[1])])

    if not fullReturn:
        return CCs
    return U, V, CCs


def bures_wasserstein_distance(A: np.ndarray, B: np.ndarray, normalize: bool =True) -> float:
    """
    Closed-form 2-Wasserstein (Bures) distance between two covariance matrices, i.e. the
    Wasserstein-2 distance between the zero-mean Gaussians N(0, A) and N(0, B):

        d(A, B)^2 = tr(A) + tr(B) - 2 * tr( (A^{1/2} B A^{1/2})^{1/2} )

    `A` and `B` must be symmetric positive-semidefinite (e.g. neural covariance matrices) and
    of the same shape. The distance is symmetric, zero iff A == B, and is well defined for
    rank-deficient (PSD) inputs (no matrix inversion required).

    The raw distance is unbounded above and scales with the overall variance (trace) of the
    matrices, so values are not comparable across populations of different size/firing level.
    With ``normalize='unit_trace'`` each matrix is rescaled to unit trace first, which removes
    the gain difference and bounds the result to ``[0, sqrt(2)]`` (the quantum Bures distance:
    0 = identical shape, sqrt(2) = orthogonal supports). See `bures_wasserstein_bounds` for the
    trace-based bounds on the un-normalized distance.

    Parameters
    ----------
    A, B : np.ndarray
        (n_features x n_features) symmetric PSD covariance matrices.
    normalize : {None, 'unit_trace'}, optional
        If 'unit_trace', rescale each matrix to unit trace before computing the distance,
        giving a result in [0, sqrt(2)] that is comparable across areas/sessions.

    Returns
    -------
    float
        The (optionally normalized) Bures-Wasserstein distance between `A` and `B`.
    """
    assert A.shape == B.shape, "A and B must have the same shape"

    if normalize is True:
        A, B = A / np.trace(A), B / np.trace(B)

    def _spd_sqrt(A: np.ndarray) -> np.ndarray:
        """Symmetric positive-semidefinite square root of `A` via eigendecomposition.
        Stable and real-valued (unlike `scipy.linalg.sqrtm`): `A` is symmetrized against
        round-off and negative eigenvalues are clipped to 0.
        """
        w, V = np.linalg.eigh((A + A.T) / 2)
        return (V * np.sqrt(np.clip(w, 0, None))) @ V.T

    sA = _spd_sqrt(A)
    middle = _spd_sqrt(sA @ B @ sA)
    d2 = np.trace(A) + np.trace(B) - 2.0 * np.trace(middle)
    return float(np.sqrt(max(d2, 0.0)))


def bures_wasserstein_bounds(A: np.ndarray, B: np.ndarray) -> tuple[float, float]:
    """
    Tight lower/upper bounds on the (un-normalized) `bures_wasserstein_distance(A, B)`,
    determined entirely by the traces (total variance) of the two covariance matrices:

        |sqrt(tr A) - sqrt(tr B)|  <=  d_BW(A, B)  <=  sqrt(tr A + tr B)

    The lower bound (the "gain floor") is attained when B is proportional to A (same
    orientation, only rescaled); the upper bound when their supports are orthogonal (AB = 0).
    Comparing the actual distance to these tells you how much is forced purely by the change in
    total variance versus a genuine change in covariance structure.

    Parameters
    ----------
    A, B : np.ndarray
        (n_features x n_features) symmetric PSD covariance matrices.

    Returns
    -------
    tuple[float, float]
        (lower_bound, upper_bound).
    """
    trA, trB = float(np.trace(A)), float(np.trace(B))
    return abs(np.sqrt(trA) - np.sqrt(trB)), float(np.sqrt(trA + trB))


def VAF_pc_cc(X: np.ndarray, C: np.ndarray, A: np.ndarray) -> np.ndarray:
    """
    Calculate Variance Accounted For (VAF) for a double projection (as in from PCA --> to CCA) using the method in Gallego, NatComm, 2018

    Parameters
    ----------
    `X`: the data matrix, T x n with _T_ time points and _n_ neurons, and each neuron is **zero mean**.

    `C`: the first projection matrix, usually it is the `PCA_model.components_`, but in principle could be any projection matrix with orthogonal bases.

    `A` : is the CCA canonical axes, the output of the `canoncorr` function, in principle could be any projection matrix, not necessarily orthogonal.

    Returns
    -------
    `VAFs`: np.array with VAF for each axes of `C`, normalised between 0<VAF<1 for each axis, `sum(VAFs)` equals to total VAF.
    """
    # following the notation in Gallego 2018
    D = inv(A.T @ A) @ A.T @ C
    E = C.T @ A
    norm = lambda m: np.sum(m**2)

    VAFs = np.empty((C.shape[0],))
    for comp in range(1, C.shape[0] + 1):
        VAF = norm(X - X @ E[:, :comp] @ D[:comp, :]) / norm(X)
        VAFs[comp - 1] = 1 - VAF

    VAFs = np.array([VAFs[0], *np.diff(VAFs)])
    return VAFs


def VAF_pyal(
    df1: pd.DataFrame,
    field1: str,
    epoch1,
    df2: pd.DataFrame,
    field2: str,
    epoch2,
    n_components: int = 10,
) -> (np.ndarray, np.ndarray):
    """
    Measure VAF for each CCA axis, between 2 DataFrames, fields, time epochs.
    epoch1, epoch2: an instance of the `pyal.generate_epoch_fun` function.
    """

    df1 = pyal.restrict_to_interval(df1, epoch_fun=epoch1)
    rates_1 = np.concatenate(df1[field1].values, axis=0)
    rates_1_model = PCA(n_components=n_components, svd_solver="full").fit(rates_1)
    rates_1_C = rates_1_model.components_
    df1 = pyal.apply_dim_reduce_model(df1, rates_1_model, field1, "_pca")
    pca_1_data = np.concatenate(df1["_pca"].values, axis=0)

    df2 = pyal.restrict_to_interval(df2, epoch_fun=epoch2)
    rates_2 = np.concatenate(df2[field2].values, axis=0)
    rates_2_model = PCA(n_components=n_components, svd_solver="full").fit(rates_2)
    rates_2_C = rates_2_model.components_
    df2 = pyal.apply_dim_reduce_model(df2, rates_2_model, field2, "_pca")
    pca_2_data = np.concatenate(df2["_pca"].values, axis=0)

    # same number of timepoints in both matrices
    n_samples = min([pca_1_data.shape[0], pca_2_data.shape[0]])
    pca_1_data = pca_1_data[:n_samples, :]
    pca_2_data = pca_2_data[:n_samples, :]

    A, B, *_ = canoncorr(pca_1_data, pca_2_data, fullReturn=True)
    VAFs1 = VAF_pc_cc(rates_1, rates_1_C, A)
    VAFs2 = VAF_pc_cc(rates_2, rates_2_C, B)

    return VAFs1, VAFs2


def VAF_pc_cc_pyal(
    df1: pd.DataFrame,
    field1: str,
    epoch1,
    target1: int,
    df2: pd.DataFrame,
    field2: str,
    epoch2,
    target2: int,
    n_components: int = 10,
) -> (np.ndarray, np.ndarray):
    """
    Measure VAF for each CCA axis, between 2 DataFrames, fields, time epochs, and targets.
    epoch1, epoch2: an instance of the `pyal.generate_epoch_fun` function.
    """
    if "target_id" not in df1.columns:
        df1["target_id"] = df1.apply(get_target_id, axis=1)
    if "target_id" not in df2.columns:
        df2["target_id"] = df2.apply(get_target_id, axis=1)

    df1 = pyal.restrict_to_interval(df1, epoch_fun=epoch1)
    rates_1 = np.concatenate(df1[field1].values, axis=0)
    rates_1_model = PCA(n_components=n_components, svd_solver="full").fit(rates_1)
    rates_1_C = rates_1_model.components_
    df1 = pyal.apply_dim_reduce_model(df1, rates_1_model, field1, "_pca")
    df1 = pyal.select_trials(df1, df1.target_id == target1)
    pca_1_target = np.concatenate(df1["_pca"].values, axis=0)

    df2 = pyal.restrict_to_interval(df2, epoch_fun=epoch2)
    rates_2 = np.concatenate(df2[field2].values, axis=0)
    rates_2_model = PCA(n_components=n_components, svd_solver="full").fit(rates_2)
    rates_2_C = rates_2_model.components_
    df2 = pyal.apply_dim_reduce_model(df2, rates_2_model, field2, "_pca")
    df2 = pyal.select_trials(df2, df2.target_id == target2)
    pca_2_target = np.concatenate(df2["_pca"].values, axis=0)

    # same number of timepoints in both matrices
    n_samples = min([pca_1_target.shape[0], pca_2_target.shape[0]])
    pca_1_target = pca_1_target[:n_samples, :]
    pca_2_target = pca_2_target[:n_samples, :]

    A, B, r, _, _ = canoncorr(pca_1_target, pca_2_target, fullReturn=True)
    VAFs1 = VAF_pc_cc(rates_1, rates_1_C, A)
    VAFs2 = VAF_pc_cc(rates_2, rates_2_C, B)

    return VAFs1, VAFs2, r


def VAF_pc_cc_pyal2(
    df1: pd.DataFrame,
    field1: str,
    epoch1,
    target1: int,
    df2: pd.DataFrame,
    field2: str,
    epoch2,
    target2: int,
    n_components: int = 10,
    n_iter: int = 20,
):
    """
    Identical to `VAF_pc_cc_pyal`, ...
    except that it  tries to correct for _very_ different number of units by...
    subsampling the larger population `n_iter` times and averaging over the results.
    """
    if "target_id" not in df1.columns:
        df1["target_id"] = df1.apply(get_target_id, axis=1)
    if "target_id" not in df2.columns:
        df2["target_id"] = df2.apply(get_target_id, axis=1)

    df1_ = pyal.restrict_to_interval(df1, epoch_fun=epoch1)
    rates_1 = np.concatenate(df1_[field1].values, axis=0)

    df2_ = pyal.restrict_to_interval(df2, epoch_fun=epoch2)
    rates_2 = np.concatenate(df2_[field2].values, axis=0)

    # PCA
    ## check for `n`
    n1 = rates_1.shape[1]
    n2 = rates_2.shape[1]
    n_s, n_l = min(n1, n2), max(n1, n2)

    if n1 >= n2:
        array1Bigger = True
    else:
        array1Bigger = False
    diffTooBig = (abs(n1 - n2) / min(n1, n2) >= 2) or (abs(n1 - n2) > 100)  # boolean

    rng = defs.rng
    VAFs1, VAFs2, R = [], [], []
    if diffTooBig:
        #         print(f'correcting for numbesr of units: {n1, n2}')
        for i in range(n_iter):
            idx = rng.choice(n_l, n_s)
            array_new = rates_1 if array1Bigger else rates_2
            array_new = array_new[:, idx]
            array_new_model = PCA(n_components=n_components, svd_solver="full").fit(
                array_new
            )

            if array1Bigger:
                PCA_model = PCA(n_components=n_components, svd_solver="full").fit(
                    rates_2
                )
            else:
                PCA_model = PCA(n_components=n_components, svd_solver="full").fit(
                    rates_1
                )

            rates_1_model = array_new_model if array1Bigger else PCA_model
            rates_1_C = rates_1_model.components_
            df1__ = pyal.select_trials(df1_, df1_.target_id == target1)
            rates_1_target = np.concatenate(df1__[field1].values, axis=0)
            pca_1_target = (
                rates_1_model.transform(rates_1_target[:, idx])
                if array1Bigger
                else rates_1_model.transform(rates_1_target)
            )

            rates_2_model = PCA_model if array1Bigger else array_new_model
            rates_2_C = rates_2_model.components_
            df2__ = pyal.select_trials(df2_, df2_.target_id == target2)
            rates_2_target = np.concatenate(df2__[field2].values, axis=0)
            pca_2_target = (
                rates_2_model.transform(rates_2_target)
                if array1Bigger
                else rates_2_model.transform(rates_2_target[:, idx])
            )

            # same number of timepoints in both matrices
            n_samples = min([pca_1_target.shape[0], pca_2_target.shape[0]])
            pca_1_target = pca_1_target[:n_samples, :]
            pca_2_target = pca_2_target[:n_samples, :]

            A, B, r, _, _ = canoncorr(pca_1_target, pca_2_target, fullReturn=True)
            V1 = VAF_pc_cc(array_new if array1Bigger else rates_1, rates_1_C, A)
            V2 = VAF_pc_cc(rates_2 if array1Bigger else array_new, rates_2_C, B)
            VAFs1.append(V1)
            VAFs2.append(V2)
            R.append(r)

        VAFs1 = np.mean(np.array(VAFs1), axis=0)
        VAFs2 = np.mean(np.array(VAFs2), axis=0)
        R = np.mean(np.array(R), axis=0)
    else:
        VAFs1, VAFs2, R = VAF_pc_cc_pyal(
            df1, field1, epoch1, target1, df2, field2, epoch2, target2, n_components
        )

    return VAFs1, VAFs2, R


if "__name__" == "__main__":
    "rrr test"
    df = pyal.mat2dataframe(
        r"C:\data\monkey-data\Chewie_CO_FF_2016-10-13.mat", shift_idx_fields=True
    )

    df = pyal.add_firing_rates(df, method="bin")
    df = pyal.restrict_to_interval(
        df, start_point_name="idx_movement_on", end_point_name="idx_trial_end"
    )
    X = df["M1_rates"][100]
    Y = df["PMd_rates"][100]
    w, v, r2, Zx, Zy = rrr(X, Y, rank=10, alpha=0, fullReturn=True)

    print(df["M1_rates"][0].shape, df["PMd_rates"][0].shape)
    plt.plot(Zx, label="M1")
    plt.plot(Zy, label="PMd")
    plt.legend()
    print(f"R^2={r2}")
    plt.show()
