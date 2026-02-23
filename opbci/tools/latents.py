"Tools for working with latents, such as PCA and t-SNE."

import pandas as pd
import pyaldata as pyal
from sklearn.decomposition import PCA

from opbci import params
from . import dataTools, frbciTools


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