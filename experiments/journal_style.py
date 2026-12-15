"""Shared journal-style matplotlib settings (serif text, boxed axes, inward ticks).

Line conventions used in every figure:
    exact chemistry            black, solid
    constrained NN / hybrid    red, dashed
    plain NN / neural only     grey, dash-dot
"""
import matplotlib as mpl

EXACT = dict(color="black", ls="-", lw=1.2)
OURS = dict(color="#c0282d", ls=(0, (5, 2)), lw=1.3)
OTHER = dict(color="#7a7a7a", ls=(0, (6, 2, 1, 2)), lw=1.0)


def apply():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIX Two Text", "STIXGeneral", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.linewidth": 0.7,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.grid": False,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.minor.size": 2,
        "ytick.minor.size": 2,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "legend.handlelength": 2.8,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "figure.facecolor": "white",
    })


def panel(ax, s, x=0.025, y=0.95):
    ax.text(x, y, s, transform=ax.transAxes, ha="left", va="top", fontsize=9.5)
