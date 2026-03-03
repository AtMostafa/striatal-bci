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
        LinearRegression,
        cross_val_score,
        dataTools,
        defs,
        frbciTools,
        make_scorer,
        params,
        plt,
        profile,
        pyal,
        root_mean_squared_error,
        tqdm,
    )


@app.cell
def _(mo):
    mo.md(r"""
    Decoding BCI FR of sorted units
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
    LinearRegression,
    cross_val_score,
    dataTools,
    defs,
    frbciTools,
    make_scorer,
    pyal,
    root_mean_squared_error,
    session_all,
    tqdm,
):
    m1_bci_cm=[]
    m1_bci_bl = []
    str_bci_cm=[]
    str_bci_bl = []

    for session_name in tqdm(session_all):
        try:
            session = dataTools.bci_session(session_name)
            df = frbciTools.frbci_preprocess(session)
            bci_area = frbciTools.get_bci_area(df,session.chmap['BCI'])

            df_trial = pyal.restrict_to_interval(df, epoch_fun=defs.trial_epoch)
            df_cm = pyal.restrict_to_interval(
                df,
                start_point_name="idx_cursor_match", 
                rel_start = - int(1 / df["bin_size"][0]), 
                rel_end = int(0.1 / df["bin_size"][0])
            )
            input_signal = 'notbci_rates'
            scorer_func = root_mean_squared_error # r2_score explained_variance_score

            X = pyal.concat_trials(df_trial, input_signal)
            Y = pyal.concat_trials(df_trial, 'bci_rate')
            model = LinearRegression()
            bl_scores = cross_val_score(model, X, Y, scoring=make_scorer(scorer_func, greater_is_better=True), cv=10)

            # Decoding during Cursor Match
            baseline_model = LinearRegression().fit(X, Y)
            X2 = pyal.concat_trials(df_cm, input_signal)
            Y2 = pyal.concat_trials(df_cm, 'bci_rate')
            Y_pred = baseline_model.predict(X2)
            cm_score = scorer_func(Y2, Y_pred)

            if 'cp' in bci_area.lower():
                str_bci_cm.append(cm_score)
                str_bci_bl.append(bl_scores.mean())
            elif 'm' in bci_area.lower():
                m1_bci_cm.append(cm_score)
                m1_bci_bl.append(bl_scores.mean())
            else:
                raise ValueError("Unknown BCI area")
        except Exception as e:
            tqdm.write(f"Error processing session {session_name}: {e}")
            continue
    return m1_bci_bl, m1_bci_cm, scorer_func, str_bci_bl, str_bci_cm


@app.cell
def _(m1_bci_bl, m1_bci_cm, params, plt, scorer_func, str_bci_bl, str_bci_cm):
    plt.close()
    fig, ax = plt.subplots(1, 1)

    ax.scatter(m1_bci_cm, m1_bci_bl, label='M1 BCI')
    ax.scatter(str_bci_cm, str_bci_bl, label='CP BCI')
    ax.plot([ax.get_xlim()[0], ax.get_xlim()[1]],
            [ax.get_ylim()[0], ax.get_ylim()[1]],
            color=params.colors.color_cycle[3])  # y=x line
    ax.set_title(f'BCI FR Decoding. Metric: {scorer_func.__name__}')
    ax.set_xlabel('cursor match')
    ax.set_ylabel('baseline')
    ax.set_aspect('equal', adjustable='box')

    ax.legend()
    plt.savefig(params.figPath / "bci rate decoding.pdf", dpi=600)
    # Show the plot
    plt.show()
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
