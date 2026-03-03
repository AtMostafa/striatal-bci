import marimo

__generated_with = "0.20.2"
app = marimo.App()


@app.cell
def _():
    import warnings
    warnings.filterwarnings("ignore")

    from importlib import reload
    from tqdm import tqdm, trange

    import pandas as pd
    import numpy as np
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.model_selection import cross_val_score, StratifiedKFold
    from sklearn.metrics import explained_variance_score, root_mean_squared_error, make_scorer, r2_score
    from sklearn.dummy import DummyClassifier
    import scipy
    from scipy.stats import pearsonr

    from IPython.display import clear_output
    import matplotlib.pyplot as plt

    from pathlib import Path

    import pyaldata as pyal
    import opbci
    from opbci import defs, params, similarity, fileTools, utilityTools, dataTools, pyalTools, spike, behavTools, frbciTools, profileTools, latents

    profile = profileTools.profile()
    return (
        DummyClassifier,
        LogisticRegression,
        StratifiedKFold,
        cross_val_score,
        dataTools,
        defs,
        frbciTools,
        np,
        params,
        plt,
        profile,
        pyal,
        tqdm,
        trange,
        warnings,
    )


@app.cell
def _(dataTools):
    session = dataTools.bci_session('M079_2025_09_30_11_30')    #good str bci
    # session = dataTools.bci_session('M084_2025_10_22_10_00')    #str bci: bigger str modulation
    # session = dataTools.bci_session('M098_2026_01_17_10_30')    # good m1 bci
    return (session,)


@app.cell
def _(mo):
    mo.md(r"""
    problem with the above is that FR during cursor match is only few data points

    ## Classifying cusrsor match events from the rest of the population

    first test on a single session
    """)
    return


@app.cell
def _(
    LogisticRegression,
    StratifiedKFold,
    cross_val_score,
    defs,
    frbciTools,
    np,
    pyal,
    session,
    warnings,
):
    warnings.filterwarnings("ignore")

    df_class = frbciTools.frbci_preprocess(session)
    df_class = pyal.select_trials(df_class, query="catch == False")
    df_class['is_cm'] = df_class.apply(defs.cm_timeseries, axis=1)

    input_signal = 'notbci_pca'
    win_sample = int(0.5 / defs.BIN_SIZE)   # 0.5 s classification window

    X = pyal.concat_trials(df_class, input_signal)
    Y = pyal.concat_trials(df_class, 'is_cm')

    n_full = Y.shape[0] // win_sample
    X = X[: n_full * win_sample].reshape(n_full, -1)
    Y = (Y[: n_full * win_sample].reshape(n_full, win_sample).any(axis=1)).astype(np.uint8)

    model = LogisticRegression(class_weight='balanced')
    cv = StratifiedKFold(n_splits=10)
    _scores = cross_val_score(model, X, Y, scoring='average_precision', cv=cv)
    model.fit(X, Y)

    print(f"Classifying Cursor Match from {input_signal} \nAccuracy: {_scores.mean():.4f}")

    return X, Y, model


@app.cell
def _(mo):
    mo.md(r"""
    Establishing a chance level of classification
    """)
    return


@app.cell
def _(
    DummyClassifier,
    StratifiedKFold,
    X,
    Y,
    cross_val_score,
    model,
    np,
    params,
    plt,
    trange,
):
    # Chance-level estimation: prevalence, dummy baselines, permutation null
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    prevalence = Y.mean()

    mf = DummyClassifier(strategy='most_frequent')
    strat = DummyClassifier(strategy='stratified')
    mf_score = cross_val_score(mf, X, Y, scoring='average_precision', cv=cv, n_jobs=-1).mean()
    strat_score = cross_val_score(strat, X, Y, scoring='average_precision', cv=cv, n_jobs=-1).mean()
    print(f"Dummy most_frequent AP: {mf_score:.4f}, Dummy stratified AP: {strat_score:.4f}")

    def permutation_null(model, X, y, scoring='average_precision', cv=cv, n_permutations=500, random_state=0):
        rng = params.rng
        obs = cross_val_score(model, X, y, scoring=scoring, cv=cv, n_jobs=-1).mean()
        null = np.zeros(n_permutations)
        for i in trange(n_permutations):
            y_perm = rng.permutation(y)
            null[i] = cross_val_score(model, X, y_perm, scoring=scoring, cv=cv, n_jobs=-1).mean()
        p = (null >= obs).sum() / float(n_permutations)
        return obs, null, p

    # quick permutation run (reduce n_permutations for fast testing)
    obs, null_dist, pval = permutation_null(model, X, Y, n_permutations=200, random_state=0)
    print(f"Observed AP: {obs:.4f}, permutation p-value: {pval:.4f}")

    plt.figure(figsize=(6,3))
    plt.hist(null_dist, bins=40, alpha=0.7)
    plt.axvline(obs, color='r', linestyle='--', label=f'Observed {obs:.3f}')
    plt.axvline(prevalence, color='k', linestyle=':', label=f'Prevalence {prevalence:.3f}')
    plt.legend()
    plt.title('Permutation null distribution (average_precision)')
    plt.show()

    return


@app.cell
def _(mo):
    mo.md(r"""
    Running this on all _good_ sessions
    """)
    return


@app.cell
def _(profile):
    data_dict = {}
    for animal in profile.get_animals():
        session_list = profile.get_filt_sessions(
            animal =animal,
            has_feedback=True,
            spikeglx_crashed= False,
            good_lickometer=True,
            is_bad=False,
            # has_prelick=True
        )
        data_dict[animal] = session_list
    session_all = [s for sl in data_dict.values() for s in sl if 'rrr' not in profile.get_session(s)['task']]
    print(f"number of sessions: {len(session_all)}")
    return (session_all,)


@app.cell
def _(
    LogisticRegression,
    StratifiedKFold,
    cross_val_score,
    dataTools,
    defs,
    frbciTools,
    np,
    pyal,
    session_all,
    tqdm,
    warnings,
):
    warnings.filterwarnings("ignore")

    input_signal = 'notbci_pca'
    model = LogisticRegression(class_weight='balanced')
    cv = StratifiedKFold(n_splits=10)

    m1_bci_cm = []
    str_bci_cm = []

    for i, session_name in enumerate(tqdm(session_all)):
        try:
            session = dataTools.bci_session(session_name)

            df_class = frbciTools.frbci_preprocess(session, pca_dims=5)
            df_class = pyal.select_trials(df_class, query="catch == False")
            df_class['is_cm'] = df_class.apply(defs.cm_timeseries, axis=1)
            win_sample = int(0.5 / df_class['bin_size'][0])
        
            bci_area = frbciTools.get_bci_area(df_class, session.chmap['BCI'])
            X = pyal.concat_trials(df_class, input_signal)
            Y = pyal.concat_trials(df_class, 'is_cm')

            n_full = Y.shape[0] // win_sample
            X = X[: n_full * win_sample].reshape(n_full, -1)
            Y = (Y[: n_full * win_sample].reshape(n_full, win_sample).any(axis=1)).astype(np.uint8)

            _scores = cross_val_score(model, X, Y, scoring='average_precision', cv=cv)

            if 'cp' in bci_area.lower():
                str_bci_cm.append(_scores.mean())
            elif 'm' in bci_area.lower():
                m1_bci_cm.append(_scores.mean())
            else:
                raise ValueError(f"Unknown BCI area: {bci_area!r}")
        except Exception as e:
            tqdm.write(f"Error processing session {session_name}: {e}")
            continue

    return X, Y, m1_bci_cm, model, session, str_bci_cm


app._unparsable_cell(
    r"""
    %matplotlib inline

    plt.close()
    fig, ax = plt.subplots(1, 1, )

    ax.violinplot([m1_bci_cm, str_bci_cm], showmeans=True, showextrema=True)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(['M1 BCI', 'CP BCI'])
    ax.set_xlim(0,3)
    ax.set_title('Cursor match classifying from non-BCI channels latents')
    ax.set_xlabel('session #')
    ax.set_ylabel('average_precision')

    ax.legend()
    # Show the plot
    plt.tight_layout()
    plt.show()
    """,
    name="_"
)


@app.cell
def _(mo):
    mo.md(r"""
    ## Classify cursor match events across areas
    """)
    return


@app.cell
def _(
    LogisticRegression,
    StratifiedKFold,
    cross_val_score,
    defs,
    frbciTools,
    np,
    pyal,
    session,
    warnings,
):
    warnings.filterwarnings("ignore")

    df_class = frbciTools.frbci_preprocess(session)
    df_class = pyal.select_trials(df_class, query="catch == False")
    df_class['is_cm'] = df_class.apply(defs.cm_timeseries, axis=1)

    bci_area = frbciTools.get_bci_area(df_class, session.chmap['BCI'])
    not_bci_area = 'cp' if 'm' in bci_area.lower() else 'mop'
    input_signal = f'{not_bci_area}_pca'

    win_sample = int(0.5 / defs.BIN_SIZE)   # 0.5 s classification window

    X = pyal.concat_trials(df_class, input_signal)
    Y = pyal.concat_trials(df_class, 'is_cm')

    n_full = Y.shape[0] // win_sample
    X = X[: n_full * win_sample].reshape(n_full, -1)
    Y = (Y[: n_full * win_sample].reshape(n_full, win_sample).any(axis=1)).astype(np.uint8)

    model = LogisticRegression(class_weight='balanced')
    cv = StratifiedKFold(n_splits=10)
    _scores = cross_val_score(model, X, Y, scoring='average_precision', cv=cv)
    model.fit(X, Y)

    print(f"Classifying Cursor Match from {input_signal} \nAccuracy: {_scores.mean():.4f}")

    return X, Y, model


@app.cell
def _(mo):
    mo.md(r"""
    loop over all sessions
    """)
    return


@app.cell
def _(profile):
    data_dict = {}
    for animal in profile.get_animals():
        session_list = profile.get_filt_sessions(
            animal =animal,
            has_feedback=True,
            spikeglx_crashed= False,
            good_lickometer=True,
            is_bad=False,
            # has_prelick=True
        )
        data_dict[animal] = session_list
    session_all = [s for sl in data_dict.values() for s in sl if 'rrr' not in profile.get_session(s)['task']]
    print(f"number of sessions: {len(session_all)}")
    return (session_all,)


@app.cell
def _(
    LogisticRegression,
    StratifiedKFold,
    cross_val_score,
    dataTools,
    defs,
    frbciTools,
    np,
    pyal,
    session_all,
    tqdm,
    warnings,
):
    warnings.filterwarnings("ignore")

    win_sample = int(0.5 / defs.BIN_SIZE)   # 0.5 s classification window
    model = LogisticRegression(class_weight='balanced')
    cv = StratifiedKFold(n_splits=10)

    m1_bci_cm = []
    str_bci_cm = []

    for session_name in tqdm(session_all):
        try:
            session = dataTools.bci_session(session_name)

            df_class = frbciTools.frbci_preprocess(session, pca_dims=5)
            df_class = pyal.select_trials(df_class, query="catch == False")
            df_class['is_cm'] = df_class.apply(defs.cm_timeseries, axis=1)

            bci_area = frbciTools.get_bci_area(df_class, session.chmap['BCI'])
            not_bci_area = 'cp' if 'm' in bci_area.lower() else 'mop'
            input_signal = f'{not_bci_area}_pca'

            X = pyal.concat_trials(df_class, input_signal)
            Y = pyal.concat_trials(df_class, 'is_cm')

            n_full = Y.shape[0] // win_sample
            X = X[: n_full * win_sample].reshape(n_full, -1)
            Y = (Y[: n_full * win_sample].reshape(n_full, win_sample).any(axis=1)).astype(np.uint8)

            _scores = cross_val_score(model, X, Y, scoring='average_precision', cv=cv)

            if 'cp' in bci_area.lower():
                str_bci_cm.append(_scores.mean())
            elif 'm' in bci_area.lower():
                m1_bci_cm.append(_scores.mean())
            else:
                raise ValueError(f"Unknown BCI area: {bci_area!r}")
        except Exception as e:
            tqdm.write(f"Error processing session {session_name}: {e}")
            continue

    return X, Y, m1_bci_cm, model, session, str_bci_cm


@app.cell
def _(m1_bci_cm, plt, str_bci_cm):
    plt.close()
    fig, ax = plt.subplots(1, 1, )

    ax.violinplot([m1_bci_cm, str_bci_cm], showmeans=True, showextrema=True)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(['M1 BCI', 'CP BCI'])
    ax.set_xlim(0,3)
    ax.set_title('Cursor match classifying from non-BCI channels latents')
    ax.set_xlabel('session #')
    ax.set_ylabel('average_precision')

    ax.legend()
    # Show the plot
    plt.tight_layout()
    plt.show()
    return


if __name__ == "__main__":
    app.run()
