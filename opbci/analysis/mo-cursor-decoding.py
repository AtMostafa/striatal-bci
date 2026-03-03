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
        pyalTools,
        root_mean_squared_error,
        tqdm,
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
    # Decode BCI activity

    Decode the BCI ch
    """)
    return


@app.cell
def _(LinearRegression, cross_val_score, frbciTools, pyal, session, warnings):
    warnings.filterwarnings("ignore")

    df_ = frbciTools.frbci_preprocess(session)

    X = pyal.concat_trials(df_, 'notbci_rates')
    # X = pyal.concat_trials(df_, 'mop_rates')
    # X = pyal.concat_trials(df_, 'dls_notbci_rates')
    # X = pyal.concat_trials(df_, 'cp_rates')
    # X = pyal.concat_trials(df_, 'dls_rates')
    # X = pyal.concat_trials(df_, 'vs_rates')


    Y = pyal.concat_trials(df_, 'bci_rate')
    # Y = pyalTools.resample_log_to_pyal(session, df_,  "cursor_value")
    model = LinearRegression()

    cross_val_score(model, X, Y, scoring='explained_variance', cv=10).mean()
    return


@app.cell
def _(mo):
    mo.md(r"""
    ok, prediction accuracy for CP and MOp FR BCI:

        cp = dls = 0.5
        m1 = 0.3
        vs= 0.2

    let's train models on trial and test on cursor-match
    """)
    return


@app.cell
def _(
    LinearRegression,
    bci_area,
    cross_val_score,
    df_cm,
    df_trial,
    make_scorer,
    pyal,
    root_mean_squared_error,
):
    # Baseline decoding during TRIAL

    input_signal = 'notbci_rates'
    # input_signal = 'mop_rates'
    # input_signal = 'dls_notbci_rates'
    # input_signal = 'cp_rates'
    # input_signal = 'dls_rates'
    # input_signal = 'vs_rates'


    X = pyal.concat_trials(df_trial, input_signal)
    Y = pyal.concat_trials(df_trial, 'bci_rate')
    model = LinearRegression()
    bl_scores = cross_val_score(model, X, Y, scoring=make_scorer(root_mean_squared_error, greater_is_better=True), cv=10)

    # Decoding during Cursor Match
    baseline_model = LinearRegression().fit(X, Y)

    X2 = pyal.concat_trials(df_cm, input_signal)
    Y2 = pyal.concat_trials(df_cm, 'bci_rate')
    Y_pred = baseline_model.predict(X2)

    cm_score = root_mean_squared_error(Y2, Y_pred)

    print(f"Decoding error ({input_signal} -> {bci_area}-BCI): \nBaseline: {bl_scores.mean():.4f} \nCursor Match: {cm_score:.4f}")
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
def _(mo):
    mo.md(r"""
    ## Decoding CM in M1 and Str
    """)
    return


@app.cell
def _(
    LinearRegression,
    cross_val_score,
    dataTools,
    frbciTools,
    make_scorer,
    pyal,
    pyalTools,
    root_mean_squared_error,
    session_all,
    tqdm,
    warnings,
):
    warnings.filterwarnings("ignore")

    m1_cm = []
    str_cm = []
    predictor_signal = 'notbci_pca'
    cursor_model = LinearRegression()

    for session_name in tqdm(session_all):
        try:
            session = dataTools.bci_session(session_name)
            df = frbciTools.frbci_preprocess(session)
            bci_area = frbciTools.get_bci_area(df, session.chmap['BCI'])

            df_cursor = pyal.restrict_to_interval(
                df,
                start_point_name="idx_cursor_match",
                rel_start=-int(1 / df["bin_size"][0]),
                rel_end=int(0.1 / df["bin_size"][0])
            )

            X = pyal.concat_trials(df_cursor, predictor_signal)
            Y = pyalTools.resample_log_to_pyal(session, df_cursor, "cursor_value")
        
            cursor_scores = cross_val_score(cursor_model, X, Y, scoring=make_scorer(root_mean_squared_error, greater_is_better=True), cv=10)

            if 'cp' in bci_area.lower():
                str_cm.append(cursor_scores.median())
            elif 'm' in bci_area.lower():
                m1_cm.append(cursor_scores.median())
            else:
                raise ValueError("Unknown BCI area")
        except Exception as e:
            tqdm.write(f"Error processing session {session_name}: {e}")
            continue
    return bci_area, m1_cm, predictor_signal, session, str_cm


@app.cell
def _(m1_cm, params, plt, predictor_signal, str_cm):
    plt.close()

    fig, ax = plt.subplots()
    c_m1, c_str = params.colors.color_cycle[0], params.colors.color_cycle[1]
    jitter_width = 0.1

    vp = ax.violinplot([m1_cm, str_cm], positions=[1, 2], showmeans=True, showextrema=True)
    for body, color in zip(vp['bodies'], [c_m1, c_str]):
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.3)
    vp['cmeans'].set_colors([c_m1, c_str])
    vp['cmins'].set_colors([c_m1, c_str])
    vp['cmaxes'].set_colors([c_m1, c_str])
    vp['cbars'].set_colors([c_m1, c_str])

    jit_m1 = 1 + params.rng.uniform(-jitter_width, jitter_width, len(m1_cm))
    jit_str = 2 + params.rng.uniform(-jitter_width, jitter_width, len(str_cm))
    ax.scatter(jit_m1, m1_cm, color=c_m1, zorder=3, label=f'M1 BCI (n={len(m1_cm)})')
    ax.scatter(jit_str, str_cm, color=c_str, zorder=3, label=f'Str BCI (n={len(str_cm)})')

    ax.set_xticks([1, 2])
    ax.set_xticklabels(['M1 BCI', 'Striatum BCI'])
    ax.set_ylabel('RMSE')
    ax.set_title(f'Cursor value decoding: {predictor_signal} → cursor_value')
    ax.legend()

    plt.tight_layout()
    plt.savefig(params.figPath / "cursor value decoding - m1 vs str cursor match data.pdf", dpi=600)
    plt.show()
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Decoding cursor CM from baseline decoder

    Decoding online cursor value, correcting for similar trial and CM data
    """)
    return


@app.cell
def _(
    LinearRegression,
    cross_val_score,
    dataTools,
    defs,
    frbciTools,
    make_scorer,
    params,
    pyal,
    pyalTools,
    root_mean_squared_error,
    session_all,
    tqdm,
    warnings,
):
    warnings.filterwarnings("ignore")

    m1_bci_cm = []
    m1_bci_bl = []
    str_bci_cm = []
    str_bci_bl = []
    predictor_signal = 'notbci_pca'

    for session_name in tqdm(session_all):
        try:
            session = dataTools.bci_session(session_name)
            df = frbciTools.frbci_preprocess(session)
            bci_area = frbciTools.get_bci_area(df, session.chmap['BCI'])

            df_trial = pyal.restrict_to_interval(df, epoch_fun=defs.trial_epoch)
            df_cm = pyal.restrict_to_interval(
                df,
                start_point_name="idx_cursor_match",
                rel_start=-int(1 / df["bin_size"][0]),
                rel_end=int(0.1 / df["bin_size"][0])
            )

            # Match df_trial to df_cm in number of trials and trial length
            cm_win_len = df_cm['trial_length'].iloc[0]
            n_cm = len(df_cm)

            # Keep only trials long enough and subsample to match cm count
            df_trial = df_trial[df_trial['trial_length'] >= cm_win_len].reset_index(drop=True)
            if len(df_trial) > n_cm:
                idx = params.rng.choice(len(df_trial), size=n_cm, replace=False)
                df_trial = df_trial.iloc[sorted(idx)].reset_index(drop=True)

            # Truncate each trial to a random window of cm_win_len
            df_trial = pyal.restrict_to_interval(df_trial, epoch_fun=defs.random_epoch(cm_win_len), ignore_warnings=True)

            X = pyal.concat_trials(df_trial, predictor_signal)
            Y = pyalTools.resample_log_to_pyal(session, df_trial, "cursor_value")

            model = LinearRegression()
            bl_scores = cross_val_score(model, X, Y, scoring=make_scorer(root_mean_squared_error, greater_is_better=True), cv=10)

            baseline_model = LinearRegression().fit(X, Y)
            X2 = pyal.concat_trials(df_cm, predictor_signal)
            Y2 = pyalTools.resample_log_to_pyal(session, df_cm, "cursor_value")
            Y_pred = baseline_model.predict(X2)
            cm_score = root_mean_squared_error(Y2, Y_pred)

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
    return (
        bci_area,
        df_cm,
        df_trial,
        m1_bci_bl,
        m1_bci_cm,
        predictor_signal,
        session,
        str_bci_bl,
        str_bci_cm,
    )


@app.cell
def _(
    m1_bci_bl,
    m1_bci_cm,
    params,
    plt,
    predictor_signal,
    str_bci_bl,
    str_bci_cm,
):
    plt.close()

    fig, (ax1, ax2) = plt.subplots(1, 2, sharey=True)
    c_bl, c_cm = params.colors.color_cycle[0], params.colors.color_cycle[1]
    jitter_width = 0.1

    for ax, bl_data, cm_data, title in [
        (ax1, m1_bci_bl, m1_bci_cm, 'M1 BCI'),
        (ax2, str_bci_bl, str_bci_cm, 'Striatum BCI'),
    ]:
        n = len(bl_data)
        vp = ax.violinplot([bl_data, cm_data], showmeans=True, showextrema=True)
        for body, color in zip(vp['bodies'], [c_bl, c_cm]):
            body.set_facecolor(color)
            body.set_edgecolor(color)
            body.set_alpha(0.3)
        vp['cmeans'].set_colors([c_bl, c_cm])
        vp['cmins'].set_colors([c_bl, c_cm])
        vp['cmaxes'].set_colors([c_bl, c_cm])
        vp['cbars'].set_colors([c_bl, c_cm])

        jit_bl = 1 + params.rng.uniform(-jitter_width, jitter_width, n)
        jit_cm = 2 + params.rng.uniform(-jitter_width, jitter_width, n)
        for bl, cm, x1, x2 in zip(bl_data, cm_data, jit_bl, jit_cm):
            ax.plot([x1, x2], [bl, cm], color='gray', alpha=0.4, linewidth=0.8)
        ax.scatter(jit_bl, bl_data, color=c_bl, zorder=3, label=f'Baseline (n={n})')
        ax.scatter(jit_cm, cm_data, color=c_cm, zorder=3, label=f'Cursor match (n={n})')
        ax.set_xticks([1, 2])
        ax.set_xticklabels(['Baseline', 'CM'])
        ax.set_title(title)
        ax.legend()

    ax1.set_ylabel('RMSE')
    fig.suptitle(f'Cursor value decoding: {predictor_signal} → cursor_value')
    plt.tight_layout()
    plt.savefig(params.figPath / "cursor value decoding - mop vs cp.pdf", dpi=600)
    plt.show()
    return


if __name__ == "__main__":
    app.run()
