import pathlib
import string
import platform
import matplotlib
import numpy as np
import os

from .tools.utilityTools import get_repo_root

# Global params
repoPath = get_repo_root()
root = pathlib.Path(r"C:\data") if platform.system() == 'Windows' else pathlib.Path('/data')
rds = pathlib.Path(r"X:\live") if platform.system() == 'Windows' else pathlib.Path('/rds')
# brain12 override (branch cwert): OPBCI_ROOT=/data/bci_tmp holds per-session dirs of symlinks into the
# read-only share, so caches land locally; OPBCI_RDS=/mnt/rds/live is only read (profile xlsx, raw .bin)
root = pathlib.Path(os.environ.get('OPBCI_ROOT', root))
rds = pathlib.Path(os.environ.get('OPBCI_RDS', rds))
figPath = repoPath / 'opbci' / 'pdfs'
profilePath = repoPath / 'opbci' / 'config' / 'opbci-profile.xlsx'

LargeFig = (7,8)
MedFig = (4.3,4.3)

rng = np.random.default_rng(np.random.SeedSequence(54321))

n_iter = 100


def add_panel_caption(axes: tuple, offsetX: tuple, offsetY: tuple, **kwargs):
    """
    This function adds letter captions (a,b,c,d) to Axes in axes
    at top left, with the specified offset, in RELATIVE figure coordinates
    """
    assert len(axes)==len(offsetX)==len(offsetY), 'Bad input!'

    fig=axes[0].get_figure()
    fbox=fig.bbox
    for ax,dx,dy,s in zip(axes,offsetX,offsetY,string.ascii_uppercase):
        axbox=ax.get_window_extent()
        try:
            ax.text(x=(axbox.x0/fbox.xmax)-abs(dx), y=(axbox.y1/fbox.ymax)+abs(dy),
                    s=s, fontweight='extra bold', fontsize=10, ha='left', va='center',
                    transform=fig.transFigure,**kwargs)
        except: #to cover 3D axes
            ax.text2D(x=(axbox.x0/fbox.xmax)-abs(dx), y=(axbox.y1/fbox.ymax)+abs(dy),
                    s=s, fontweight='extra bold', fontsize=10, ha='left', va='center',
                    transform=fig.transFigure,**kwargs)

class panels:
    "sizes of different panels in the paper"
    TinyH = 0.5
    SmallH = 1.2
    MedH = SmallH + TinyH
    BigH = 3
    
    schmatic = (2,MedH)
    raster = (2.4,SmallH)
    velocity = (LargeFig[0]-schmatic[0],TinyH)
    proj_3d_align = (LargeFig[0],SmallH)
    cca = (1.5, SmallH)
    cca_hist = (2,SmallH)

    rnn_raster = (2,SmallH)
    rnn_velocity = (2, TinyH)
    rnn_cca = (1.5 , MedH -0.2)
    rnn_cca_hist = (2 ,MedH-0.2)

class colors:
    "colors for different data types in the paper"
    color_cycle = matplotlib.rcParams['axes.prop_cycle'].by_key()['color']

    MouseM1 = color_cycle[0]
    MouseStr = color_cycle[1]
    MainCC = 'r'
    LowerCC = 'k'
    UpperCC = 'cornflowerblue'
    Sim1CC ='cornflowerblue'
    Sim2CC = 'palevioletred'
    SimAcrossCC = 'indigo'
    MonkeyPts = 'xkcd:brown'
    MousePts = 'xkcd:violet'
    LeftTrial = (0,1,0,1)
    RightTrial = (1,0,0,1)
