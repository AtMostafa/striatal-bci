
from tqdm import tqdm
import numpy as np
import pandas as pd
import bnd
import matplotlib.pyplot as plt

from pathlib import Path
import pyaldata as pyal
import opbci
from opbci import params, similarity, fileTools, utilityTools, dataTools, pyalTools, spike, behavTools, profileTools, frbciTools

profile = profileTools.profile()


session_list, data_dict = profile.get_session_list(
    task='fr-bci',
    has_feedback=True,
    spikeglx_crashed=False,
    # good_lickometer=True,
    is_bad=False,
    # has_prelick=False,
)
print(f"number of sessions: {len(session_list)}")

for session_name in tqdm(session_list):
    try:
        session = dataTools.bci_session(session_name)
        frbciTools.frbci_preprocess(session, force_recompute=True)
        behavTools.prelick_score(session, force_recompute=True)
        frbciTools.fr_ramping_score(session, force_recompute=True)
    except Exception as e:
        print(f"error session {session.session}:", e)
