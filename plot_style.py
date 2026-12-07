from pathlib import Path
from types import SimpleNamespace
import textwrap
import warnings
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter
from matplotlib.ft2font import FT2Font
from pyproj import Geod
from PIL import Image

ROOT = Path(__file__).resolve().parent
DPI = 900

# ============================================================
# RELIABLE BUILT-IN TYPOGRAPHY
# ============================================================

FONT = "DejaVu Sans"

FONT_DIR = Path(
    matplotlib.get_data_path()
) / "fonts/ttf"

regular_path = FONT_DIR / "DejaVuSans.ttf"
bold_path = FONT_DIR / "DejaVuSans-Bold.ttf"

assert regular_path.exists()
assert bold_path.exists()

REGULAR = SimpleNamespace(fname=str(regular_path))
BOLD = SimpleNamespace(fname=str(bold_path))

fm.fontManager.addfont(REGULAR.fname)
fm.fontManager.addfont(BOLD.fname)

required = (
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "abcdefghijklmnopqrstuvwxyz"
    "0123456789°²³¹−–—%()"
)

for path in [regular_path,bold_path]:

    glyphs = FT2Font(str(path)).get_charmap()

    missing = [
        c for c in required
        if ord(c) not in glyphs
    ]

    assert not missing, f"Missing glyphs: {missing}"

print("PASS | DejaVu Sans Regular and Bold verified")
print("PASS | Required font characters supported")

# Allow large, locally generated publication images.
Image.MAX_IMAGE_PIXELS = 200_000_000

warnings.filterwarnings(
    "error",
    message=r"Glyph .* missing from font"
)

# ============================================================
# COLOUR SYSTEM
# ============================================================

GREEN = "#16864B"
BLUE = "#1769D2"
ORANGE = "#F28E2B"
RED = "#D32F2F"
PURPLE = "#8055B5"
TEAL = "#0097A7"
GREY = "#BDBDBD"
DARK = "#202B35"
NODATA = "#D4D4D4"

PALETTE = [
    GREEN,BLUE,ORANGE,RED,PURPLE,
    TEAL,"#D4A017","#E76F91",
    "#52796F","#607D8B"
]

SUS_COLORS = [
    "#1A9850",
    "#91CF60",
    "#FEE08B",
    "#FC8D59",
    "#D73027"
]

plt.rcParams.update({
    "font.family": FONT,
    "font.sans-serif": [FONT],
    "font.size": 12,
    "font.weight": "normal",

    "axes.titlesize": 19,
    "axes.titleweight": "bold",
    "axes.titlepad": 18,

    "axes.labelsize": 14,
    "axes.labelweight": "bold",
    "axes.linewidth": 1.5,
    "axes.edgecolor": DARK,
    "axes.labelcolor": DARK,

    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "xtick.major.width": 1.3,
    "ytick.major.width": 1.3,
    "xtick.major.size": 5,
    "ytick.major.size": 5,
    "xtick.color": DARK,
    "ytick.color": DARK,

    "legend.fontsize": 11,
    "legend.title_fontsize": 12,
    "legend.frameon": True,
    "legend.framealpha": 1,
    "legend.edgecolor": "#CCCCCC",

    "lines.linewidth": 2.2,
    "lines.markersize": 6,

    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.bbox": None,
    "figure.autolayout": False,
    "figure.constrained_layout.use": False,

    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "text.usetex": False,
    "axes.unicode_minus": True
})

GEOD = Geod(ellps="WGS84")

# ============================================================
# FIGURE CREATION
# ============================================================

def figure(figsize=(12,8)):

    fig,ax = plt.subplots(figsize=figsize)

    return fig,ax

# ============================================================
# STATISTICAL CHARTS
# ============================================================

def chart_style(ax,xlabel,ylabel,title):

    ax.set_title(
        textwrap.fill(title,58),
        fontweight="bold",
        pad=18
    )

    ax.set_xlabel(
        textwrap.fill(xlabel,65),
        labelpad=12
    )

    ax.set_ylabel(
        textwrap.fill(ylabel,55),
        labelpad=12
    )

    ax.grid(
        axis="y",
        linestyle="--",
        linewidth=0.65,
        alpha=0.22
    )

    ax.set_axisbelow(True)

    for spine in ax.spines.values():
        spine.set_linewidth(1.4)

# ============================================================
# GEOSPATIAL MAP STYLING
# ============================================================

def map_style(ax,bounds,title):

    west,south,east,north = bounds

    dx = (east-west)*0.055
    dy = (north-south)*0.055

    ax.set_xlim(west-dx,east+dx)
    ax.set_ylim(south-dy,north+dy)

    ax.set_aspect(
        1/np.cos(np.radians((south+north)/2)),
        adjustable="box"
    )

    ax.set_title(
        textwrap.fill(title,52),
        fontsize=18,
        fontweight="bold",
        pad=18
    )

    ax.set_xlabel("Longitude",labelpad=10)
    ax.set_ylabel("Latitude",labelpad=10)

    ax.set_xticks(
        np.arange(
            np.ceil(west/0.05)*0.05,
            east+0.001,0.05
        )
    )

    ax.set_yticks(
        np.arange(
            np.ceil(south/0.025)*0.025,
            north+0.001,0.025
        )
    )

    ax.xaxis.set_major_formatter(
        FuncFormatter(
            lambda x,p: f"{x:.2f}°E"
        )
    )

    ax.yaxis.set_major_formatter(
        FuncFormatter(
            lambda y,p: f"{y:.3f}°N"
        )
    )

    ax.tick_params(
        axis="both",
        labelsize=11,
        pad=7
    )

    ax.grid(
        color="#777777",
        linestyle="--",
        linewidth=0.5,
        alpha=0.25
    )

    ax.set_axisbelow(False)

    for spine in ax.spines.values():
        spine.set_linewidth(1.4)

    # TRUE NORTH ARROW

    ax.annotate(
        "",
        xy=(0.95,0.93),
        xytext=(0.95,0.83),
        xycoords="axes fraction",
        arrowprops=dict(
            facecolor=DARK,
            edgecolor=DARK,
            width=2.5,
            headwidth=10
        ),
        zorder=30
    )

    ax.text(
        0.95,0.945,"N",
        transform=ax.transAxes,
        ha="center",
        fontsize=13,
        fontweight="bold",
        zorder=31
    )

    # GEODESIC SCALE BAR

    x0 = west+(east-west)*0.035
    y0 = south+(north-south)*0.035

    x1,y1,_ = GEOD.fwd(x0,y0,90,1000)
    x2,y2,_ = GEOD.fwd(x0,y0,90,2000)

    ax.plot(
        [x0,x2],[y0,y2],
        color=DARK,
        linewidth=6,
        solid_capstyle="butt",
        zorder=20
    )

    ax.plot(
        [x1,x2],[y1,y2],
        color="white",
        linewidth=3,
        solid_capstyle="butt",
        zorder=21
    )

    for x,y,label in [
        (x0,y0,"0"),
        (x1,y1,"1"),
        (x2,y2,"2 km")
    ]:

        ax.text(
            x,y+(north-south)*0.018,
            label,
            fontsize=9,
            fontweight="bold",
            ha="center",
            zorder=22,
            bbox=dict(
                facecolor="white",
                edgecolor="none",
                alpha=0.9,
                pad=1
            )
        )

    # COMPACT MAP LEGENDS

    legend = ax.get_legend()

    if legend is not None:

        handles = legend.legend_handles

        labels = [
            textwrap.fill(t.get_text(),34)
            for t in legend.get_texts()
        ]

        legend.remove()

        ax.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5,-0.18),
            ncol=2 if len(labels)>1 else 1,
            fontsize=10,
            frameon=True,
            columnspacing=1.4,
            handlelength=1.8,
            borderpad=0.8
        )

    ax._floodwatch_map = True

# ============================================================
# EXPLICIT FONT ENFORCEMENT
# ============================================================

def enforce_font(fig):

    for artist in fig.findobj(match=Text):

        weight = artist.get_fontweight()

        if isinstance(weight,str):
            weight = fm.weight_dict.get(weight,400)

        path = (
            BOLD.fname
            if weight>=600
            else REGULAR.fname
        )

        artist.set_fontproperties(
            fm.FontProperties(
                fname=path,
                size=artist.get_fontsize()
            )
        )

    for ax in fig.axes:

        artists = (
            [ax.title,ax.xaxis.label,ax.yaxis.label]
            + ax.get_xticklabels()
            + ax.get_yticklabels()
        )

        for artist in artists:

            artist.set_fontproperties(
                fm.FontProperties(
                    fname=BOLD.fname,
                    size=artist.get_fontsize()
                )
            )

# ============================================================
# PUBLICATION EXPORT
# ============================================================

def save(fig,directory,name,source,note=""):

    directory = Path(directory)

    jpg_dir = (
        directory.parent/"JPG"/directory.name
    )

    pdf_dir = (
        directory.parent/"PDF"/directory.name
    )

    jpg_dir.mkdir(parents=True,exist_ok=True)
    pdf_dir.mkdir(parents=True,exist_ok=True)

    is_map = any(
        getattr(ax,"_floodwatch_map",False)
        for ax in fig.axes
    )

    if is_map:
        fig.set_size_inches(12,10)

    footer = textwrap.fill(source,width=110)

    if note:
        footer += "\n"+textwrap.fill(
            note,width=110
        )

    lines = footer.count("\n")+1

    footer_height = (
        lines*12/72+0.35
    )/fig.get_figheight()

    fig.text(
        0.045,0.025,
        footer,
        fontsize=9,
        color="#555555",
        fontweight="normal",
        va="bottom",
        linespacing=1.35
    )

    enforce_font(fig)

    fig.set_layout_engine(None)

    fig.tight_layout(
        rect=[
            0.035,
            max(0.075,footer_height),
            0.975,
            0.965
        ],
        pad=1.3
    )

    enforce_font(fig)

    # Catch missing characters before high-resolution export.

    fig.canvas.draw()

    jpg = jpg_dir/f"{name}.jpg"
    pdf = pdf_dir/f"{name}.pdf"

    try:

        fig.savefig(
            jpg,
            format="jpeg",
            dpi=DPI,
            bbox_inches="tight",
            pad_inches=0.18,
            facecolor="white",
            pil_kwargs={
                "quality":100,
                "subsampling":0,
                "optimize":True
            }
        )

        fig.savefig(
            pdf,
            format="pdf",
            dpi=DPI,
            bbox_inches="tight",
            pad_inches=0.18,
            facecolor="white"
        )

    finally:

        plt.close(fig)
