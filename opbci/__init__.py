from .config import defs
from . import params
from .tools import (
    profileTools, 
    pyalTools,
    fileTools,
    dataTools, 
    utilityTools,
    similarity,
    logTools,
    spike,
    behavTools,
    read_npx,
    motionTools,
    bciSimTools,
    frbciTools,
    latents,
    subspaces,
    perfTools,
    cellTypes
)
from .tools.cacheTools import session_cache

__all__ = [
    "params",
    "profileTools",
    "pyalTools",
    "fileTools",
    "dataTools",
    "utilityTools",
    "similarity",
    "logTools",
    "spike",
    "behavTools",
    "read_npx",
    "defs",
    "motionTools",
    "bciSimTools",
    "frbciTools",
    "latents",
    "subspaces",
    "perfTools",
    "cellTypes",
    "session_cache"
]

from cycler import cycler
import matplotlib as mpl

mpl.rcParams['lines.markersize'] = 4
mpl.rcParams['xtick.major.pad']  = 1
mpl.rcParams['ytick.major.pad']  = 1
mpl.rcParams['axes.labelpad']    = 2
mpl.rcParams['axes.titlepad']    = 5
mpl.rcParams['font.size']        = 10
mpl.rcParams['axes.titlesize']   = 'large'
mpl.rcParams['axes.labelsize']   = 'medium'
mpl.rcParams['xtick.labelsize']  = 'small'
mpl.rcParams['ytick.labelsize']  = 'small'
mpl.rcParams['legend.fontsize']  = 'small'
mpl.rcParams['legend.title_fontsize']   = 'medium'
mpl.rcParams['ytick.minor.visible'] = True
mpl.rcParams['xtick.minor.visible'] = True
mpl.rcParams['xtick.major.size']  = 6
mpl.rcParams['xtick.minor.size']  = 3
mpl.rcParams['ytick.major.size']  = 6
mpl.rcParams['ytick.minor.size']  = 3
# mpl.rcParams['text.usetex']      = True
mpl.rcParams['font.family']      = 'sans-serif'
mpl.rcParams['font.sans-serif']  = ['Imperial Sans Text', 'Arial', 'DejaVu Sans', 'Liberation Sans', 'Nimbus Sans', 'FreeSans']
mpl.rcParams['legend.frameon']   = False
mpl.rcParams['legend.fancybox']  = False
# mpl.rcParams['figure.dpi']       = 600

mpl.rcParams['patch.linewidth']  = 0.5
mpl.rcParams['patch.facecolor']  = '#348ABD'  # blue
mpl.rcParams['patch.edgecolor']  = '#EEEEEE'
mpl.rcParams['patch.antialiased'] = True

mpl.rcParams['axes.facecolor']   = '#E5E5E5'
mpl.rcParams['axes.edgecolor']   = 'white'
mpl.rcParams['axes.linewidth']   = 1
mpl.rcParams['axes.grid']        = True
mpl.rcParams['axes.labelcolor']  = '#555555'
mpl.rcParams['axes.axisbelow']   = True       # grid/ticks are below elements

mpl.rcParams['axes.prop_cycle']  = cycler('color', ['#E24A33', '#348ABD', '#988ED5', '#777777', '#FBC15E', '#8EBA42', '#FFB5B8'])
mpl.rcParams['xtick.color']      = '#555555'
mpl.rcParams['xtick.direction']  = 'out'
mpl.rcParams['ytick.color']      = '#555555'
mpl.rcParams['ytick.direction']  = 'out'
mpl.rcParams['grid.color']       = 'white'
mpl.rcParams['grid.linestyle']   = '-'    # solid line
mpl.rcParams['figure.facecolor'] = 'white'
mpl.rcParams['figure.edgecolor'] = '0.50'
