"""
Journal-ready figures and graphical abstract for the LEC-CSLM paper
(Nonlinear Dynamics, Springer Nature).

Place this file in the root of the LEC-based-image-encryption repository
(next to src/ and data/) and run:

    python make_journal_figures.py

Everything is computed from the repository code with the same test key used
in the paper, so every number on the figures is reproducible.

Output (folder paper_figures/):
    fig1_geometry.pdf / .tif / .png            single column, 84 mm wide
    fig2_bifurcation_lyapunov.pdf / .tif / .png double column, 174 mm wide
    fig3_dynamics.pdf / .tif / .png             double column, 174 mm wide
    fig4_<image>.pdf / .tif / .png              double column, 174 mm wide
    graphical_abstract.pdf / .tif / .png        1:2 ratio, 174 x 87 mm
    graphical_abstract_400x200.png              the journal's preferred pixel size
    figure_values.txt                           every computed number, checked
                                                against the values in the paper

Journal artwork rules followed: sans-serif lettering (Arial / Helvetica /
Liberation Sans) at 9 pt, lines >= 0.5 pt, RGB colour, vector PDF plus TIFF
(1200 dpi for line art, 600 dpi for figures that contain photographs), no
titles inside the figures, parts labelled (a), (b), (c).
"""
from __future__ import annotations

import io
import os
import sys
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image
from scipy.spatial import Voronoi, voronoi_plot_2d

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2  # noqa: E402
from skimage import data, img_as_ubyte  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
import lec_cslm_phase02 as p02  # noqa: E402
import lec_cslm_phase34 as p34  # noqa: E402
import lec_cslm_final_results as fr  # noqa: E402  (needs numba)

# ----------------------------------------------------------------------
# Settings you may change
# ----------------------------------------------------------------------
KEY = ("3f7a1c9e5b2d8f04a6c3e1795d0b8e2f"
       "c4a7d19b6e3f8c25a09d7b4e1f6c3a58")   # test key used in the paper
FIG4_IMAGE = "lena"        # "lena", "baboon" or "peppers"
GA_IMAGE = "peppers"       # image shown in the graphical abstract
OUT_DIR = os.path.join(ROOT, "paper_figures")
DATA_DIR = os.path.join(ROOT, "data")
CHECK_REFERENCE = True     # assert the fast cipher equals the reference one

# ----------------------------------------------------------------------
# Journal geometry and style
# ----------------------------------------------------------------------
MM = 1 / 25.4
COL1 = 84 * MM             # single-column figure width (Springer)
COL2 = 174 * MM            # double-column figure width (Springer)
FS = 9                     # lettering size in pt (journal: 8-12 pt)

# Colours: validated categorical palette (colour-vision-deficiency safe);
# every colour is paired with a line style or a direct label as well.
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"
CH_COLOURS = ("#e34948", "#008300", "#2a78d6")        # R, G, B channels
CH_STYLES = ("-", "--", ":")
INK, MUTED, SHADE = "#1a1a19", "#6b6a66", "#e6e5e1"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans",
                        "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS,
    "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "lines.linewidth": 0.9,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK,
    "axes.titlelocation": "left", "axes.titlepad": 3,
    "legend.frameon": False, "legend.handlelength": 1.8,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 600, "figure.dpi": 100,
})

LOG: list[str] = []


def log(msg: str) -> None:
    print(msg)
    LOG.append(msg)


def check(label: str, value: float, expected: float, tol: float) -> None:
    ok = abs(value - expected) <= tol
    log(f"  {label:<44} {value:>12.6f}   paper {expected:<10}"
        f" {'MATCH' if ok else 'CHECK'}")


def despine(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save(fig, name: str, tif_dpi: int) -> None:
    """Vector PDF + RGB TIFF (LZW) at the journal resolution + PNG preview."""
    os.makedirs(OUT_DIR, exist_ok=True)
    base = os.path.join(OUT_DIR, name)
    fig.savefig(base + ".pdf")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=tif_dpi, facecolor="white")
    buf.seek(0)
    img = Image.open(buf).convert("RGB")
    img.save(base + ".tif", compression="tiff_lzw", dpi=(tif_dpi, tif_dpi))
    prev = img.copy()
    prev.thumbnail((1800, 1800))
    prev.save(base + ".png")
    w_mm = fig.get_figwidth() / MM
    h_mm = fig.get_figheight() / MM
    log(f"  saved {name}: {w_mm:.0f} x {h_mm:.0f} mm, TIFF {tif_dpi} dpi")
    plt.close(fig)


def load_rgb(name: str) -> np.ndarray:
    path = os.path.join(DATA_DIR, f"{name}.tif")
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"{path} not found; download the USC-SIPI "
                                "images into data/ first")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ----------------------------------------------------------------------
# Data: the same pipeline as src/lec_cslm_phase02.py (Figs 1-3)
# ----------------------------------------------------------------------

def map_setup(plain: np.ndarray):
    m, n = plain.shape[:2]
    ks = p02.derive_key_schedule(KEY, plain)
    points = p02.generate_points(ks.k1_point_seed, 30, width=n, height=m)
    circles, _ = p02.k_largest_empty_circles(points, width=n, height=m, k=4)
    params = p02.derive_map_parameters(circles, ks, m, n)
    return points, circles, params, m, n


def lyapunov_sweep(params):
    mus = np.linspace(0.0, 2.0, 400)
    le1 = np.empty(mus.size)
    le2 = np.empty(mus.size)
    for i, mu in enumerate(mus):
        le1[i], le2[i] = p02.lyapunov_spectrum(
            mu, params.gamma, params.beta_x, params.beta_y,
            n_iter=1500, burn_in=300)
    return mus, le1, le2


# ----------------------------------------------------------------------
# Figure 1: Voronoi diagram and the four largest empty circles
# ----------------------------------------------------------------------

def _label_spot(xc, yc, circles, points, m, n, dist=30.0):
    """Pick a label position near a circle centre that stays inside the
    image and keeps clear of the circle outlines and the feature points."""
    best, best_score = (xc, yc), -np.inf
    for ang in np.linspace(0, 2 * np.pi, 16, endpoint=False):
        tx, ty = xc + dist * np.cos(ang), yc + dist * np.sin(ang)
        if not (18 <= tx <= n - 18 and 14 <= ty <= m - 14):
            continue
        ring = min(abs(np.hypot(tx - cx, ty - cy) - r)
                   for cx, cy, r in circles)
        pts = np.min(np.hypot(points[:, 0] - tx, points[:, 1] - ty))
        score = min(ring, 1.5 * pts)
        if score > best_score:
            best, best_score = (tx, ty), score
    return best


def draw_geometry(ax, points, circles, m, n, labels=True, lw=1.1):
    vor = Voronoi(points)
    voronoi_plot_2d(vor, ax=ax, show_vertices=False, show_points=False,
                    line_colors=MUTED, line_width=0.5, line_alpha=1.0)
    ax.scatter(points[:, 0], points[:, 1], s=5, color=INK, zorder=3,
               linewidths=0)
    colours = (BLUE, ORANGE, AQUA, VIOLET)
    styles = ("-", "--", "-.", ":")
    handles = []
    for i, (xc, yc, r) in enumerate(circles):
        ax.add_patch(plt.Circle((xc, yc), r, fill=False, color=colours[i],
                                lw=lw, ls=styles[i], zorder=4))
        ax.plot(xc, yc, "+", color=colours[i], ms=5, mew=1.0, zorder=5)
        if labels:
            tx, ty = _label_spot(xc, yc, circles, points, m, n)
            ax.text(tx, ty, f"C{i + 1}", color=INK, fontsize=FS,
                    fontweight="bold",
                    ha="center", va="center", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white",
                              ec="none", alpha=0.85))
        handles.append(Line2D([], [], color=colours[i], ls=styles[i], lw=lw,
                              label=f"C{i + 1}: R = {r:.1f} px"))
    ax.set_xlim(0, n)
    ax.set_ylim(m, 0)
    ax.set_aspect("equal")
    return handles


def figure1(points, circles, m, n):
    fig = plt.figure(figsize=(COL1, COL1 * 1.13), layout="constrained")
    ax = fig.add_subplot()
    handles = draw_geometry(ax, points, circles, m, n)
    ticks = [0, 128, 256, 384, 512]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlabel("x (pixels)")
    ax.set_ylabel("y (pixels)")
    fig.legend(handles=handles, loc="outside lower center", ncol=2,
               columnspacing=1.2, handlelength=2.2)
    save(fig, "fig1_geometry", 1200)


# ----------------------------------------------------------------------
# Figure 2: bifurcation diagrams and Lyapunov exponents
# ----------------------------------------------------------------------

def figure2(params, mus, le1, le2):
    g, bx, by = params.gamma, params.beta_x, params.beta_y
    fig, axs = plt.subplots(2, 2, figsize=(COL2, 108 * MM),
                            layout="constrained")

    # (a) LEC-CSLM bifurcation diagram, x versus mu
    ax = axs[0, 0]
    px, py = [], []
    for mu in mus:
        xs, _ = p02.iterate_lec_cslm(
            p02.LecCslmParams(0.31, 0.62, mu, g, bx, by), 60, burn_in=400)
        px.append(np.full(60, mu))
        py.append(xs)
    ax.scatter(np.concatenate(px), np.concatenate(py), s=0.25,
               color=INK, linewidths=0, rasterized=True)
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 1)
    ax.set_xlabel(r"$\mu$")
    ax.set_ylabel(r"$x_n$")
    ax.set_title("(a) LEC-CSLM bifurcation diagram")
    despine(ax)

    # (b) logistic map bifurcation diagram, reference
    ax = axs[0, 1]
    rs = np.linspace(2.8, 4.0, 400)
    rx, ry = [], []
    for r in rs:
        rx.append(np.full(60, r))
        ry.append(p02.classic_logistic(0.31, r, 60, burn_in=400))
    ax.scatter(np.concatenate(rx), np.concatenate(ry), s=0.25, color=INK,
               linewidths=0, rasterized=True)
    ax.set_xlim(2.8, 4.0)
    ax.set_ylim(0, 1)
    ax.set_xlabel(r"$r$")
    ax.set_ylabel(r"$x_n$")
    ax.set_title("(b) Logistic map bifurcation diagram")
    despine(ax)

    # (c) Lyapunov spectrum of the LEC-CSLM
    ax = axs[1, 0]
    bound = p02.analytic_le_bound()
    ax.axvspan(p02.MU_MIN, p02.MU_MAX, color=SHADE, lw=0, zorder=0)
    ax.text(0.5 * (p02.MU_MIN + p02.MU_MAX), 3.42, "working range",
            ha="center", va="top", color=MUTED)
    ax.plot(mus, le1, color=BLUE, lw=1.0, label=r"$\mathrm{LE}_1$")
    ax.plot(mus, le2, color=ORANGE, lw=1.0, ls="--",
            label=r"$\mathrm{LE}_2$")
    ax.axhline(bound, color=INK, lw=0.8, ls=(0, (1.5, 1.5)))
    ax.text(1.98, bound - 0.08,
            r"analytic bound $\ln(21-1.9-3\pi)\approx 2.27$",
            ha="right", va="top")
    ax.axhline(0, color=MUTED, lw=0.5)
    ax.set_xlim(0, 2)
    ax.set_ylim(-0.1, 3.45)
    ax.set_xlabel(r"$\mu$")
    ax.set_ylabel("Lyapunov exponent")
    ax.set_title("(c) LEC-CSLM Lyapunov spectrum")
    ax.legend(loc="lower left", ncol=2)
    despine(ax)

    # (d) logistic map Lyapunov exponent, reference
    ax = axs[1, 1]
    lel = np.array([p02.logistic_lyapunov(r, n_iter=1500, burn_in=300)
                    for r in rs])
    ax.axhline(0, color=MUTED, lw=0.5)
    ax.plot(rs, lel, color=BLUE, lw=0.8)
    ax.set_xlim(2.8, 4.0)
    ax.set_xlabel(r"$r$")
    ax.set_ylabel("Lyapunov exponent")
    ax.set_title("(d) Logistic map Lyapunov exponent")
    despine(ax)

    save(fig, "fig2_bifurcation_lyapunov", 1200)


# ----------------------------------------------------------------------
# Figure 3: LEC-CSLM dynamics and keystream histogram
# ----------------------------------------------------------------------

def figure3(params, keystream):
    fig, axs = plt.subplots(2, 2, figsize=(COL2, 108 * MM),
                            layout="constrained")
    xs, ys = p02.iterate_lec_cslm(params, 8000)

    ax = axs[0, 0]
    ax.scatter(xs, ys, s=0.4, color=INK, linewidths=0, rasterized=True)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel(r"$x_n$")
    ax.set_ylabel(r"$y_n$")
    ax.set_title("(a) Phase portrait")
    despine(ax)

    ax = axs[0, 1]
    base = p02.LecCslmParams(params.x0, params.y0, params.mu, params.gamma,
                             params.beta_x, params.beta_y)
    pert = p02.LecCslmParams(params.x0 + 1e-12, params.y0, params.mu,
                             params.gamma, params.beta_x, params.beta_y)
    x1, _ = p02.iterate_lec_cslm(base, 120, burn_in=0)
    x2, _ = p02.iterate_lec_cslm(pert, 120, burn_in=0)
    ax.plot(x1, color=BLUE, lw=0.8, label=r"$x_0$")
    ax.plot(x2, color=ORANGE, lw=0.8, ls="--", label=r"$x_0+10^{-12}$")
    ax.set_xlim(0, 119)
    ax.set_ylim(0, 1.34)
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel(r"$n$")
    ax.set_ylabel(r"$x_n$")
    ax.set_title("(b) Sensitive dependence on initial conditions")
    ax.legend(loc="upper right", ncol=2)
    despine(ax)

    ax = axs[1, 0]
    ax.plot(xs[:400], color=BLUE, lw=0.5)
    ax.set_xlim(0, 399)
    ax.set_ylim(0, 1)
    ax.set_xlabel(r"$n$")
    ax.set_ylabel(r"$x_n$")
    ax.set_title("(c) Sample trajectory")
    despine(ax)

    ax = axs[1, 1]
    counts = np.bincount(keystream, minlength=256)
    ax.bar(np.arange(256), counts, width=1.0, color=BLUE, lw=0)
    expected = keystream.size / 256
    ax.axhline(expected, color=INK, lw=0.8, ls="--")
    ax.text(250, expected + 180, f"uniform expectation ({expected:.0f})",
            ha="right", va="bottom")
    ax.set_xlim(-1, 256)
    ax.set_ylim(0, expected * 1.3)
    ax.set_xticks([0, 64, 128, 192, 255])
    ax.set_xlabel("Byte value")
    ax.set_ylabel("Count")
    ax.set_title(f"(d) Keystream histogram ({keystream.size:,} bytes)")
    despine(ax)

    save(fig, "fig3_dynamics", 1200)


# ----------------------------------------------------------------------
# Figure 4: cipher results on one USC-SIPI image
# ----------------------------------------------------------------------

def encrypt_all(img: np.ndarray):
    cipher, header = fr.fast_encrypt(img, KEY)
    recovered = fr.fast_decrypt(cipher, KEY, header)
    wrong_key = KEY[:-1] + ("9" if KEY[-1] != "9" else "8")
    wrong = fr.fast_decrypt(cipher, wrong_key, header)
    return cipher, recovered, wrong


def figure4(name: str, img, cipher, recovered, wrong):
    fig, axs = plt.subplots(2, 4, figsize=(COL2, 88 * MM),
                            layout="constrained")
    panels = ((img, "(a) Original"), (cipher, "(b) Encrypted"),
              (recovered, "(c) Decrypted"), (wrong, "(d) Wrong key"))
    for ax, (im, title) in zip(axs[0], panels):
        ax.imshow(im, interpolation="nearest")
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.5)

    # (e), (f): per-channel histograms, counts in thousands
    for k, (im, title) in enumerate(((img, "(e) Original"),
                                     (cipher, "(f) Encrypted"))):
        ax = axs[1, k]
        for c in range(3):
            h = np.bincount(im[:, :, c].ravel(), minlength=256) / 1000.0
            ax.plot(np.arange(256), h, color=CH_COLOURS[c],
                    ls=CH_STYLES[c], lw=0.7, label="RGB"[c])
        ax.set_xlim(0, 255)
        ax.set_xticks([0, 128, 255])
        ax.set_xlabel("Intensity")
        ax.set_title(title)
        ax.set_box_aspect(1)
        despine(ax)
        if k == 0:
            ax.set_ylabel(r"Count ($\times 10^3$)")
        else:
            ax.set_ylim(0, 2.0)
            ax.legend(loc="upper center", ncol=3, handlelength=1.4,
                      columnspacing=0.8)

    # (g), (h): horizontally adjacent pixel pairs, red channel
    rng = np.random.default_rng(3)
    ii = rng.integers(0, img.shape[0], 3000)
    jj = rng.integers(0, img.shape[1] - 1, 3000)
    for k, (im, title) in enumerate(((img, "(g) Original"),
                                     (cipher, "(h) Encrypted"))):
        ax = axs[1, 2 + k]
        ch = im[:, :, 0]
        ax.scatter(ch[ii, jj], ch[ii, jj + 1], s=0.8, color=BLUE,
                   linewidths=0, rasterized=True)
        ax.set_xlim(0, 255)
        ax.set_ylim(0, 255)
        ax.set_xticks([0, 128, 255])
        ax.set_yticks([0, 128, 255])
        ax.set_box_aspect(1)
        ax.set_xlabel(r"$p(i,j)$")
        if k == 0:
            ax.set_ylabel(r"$p(i,j+1)$")
        ax.set_title(title)
        despine(ax)

    save(fig, f"fig4_{name}", 600)


# ----------------------------------------------------------------------
# Graphical abstract (1:2), required by Nonlinear Dynamics
# ----------------------------------------------------------------------

def graphical_abstract(plain, cipher, points, circles, m, n, mus, le1, le2,
                       metrics):
    W, H = 174 * MM, 87 * MM                 # 1:2 as the journal asks
    fig = plt.figure(figsize=(W, H))
    fig.patch.set_facecolor("white")
    fig.text(0.5, 0.955, "Provably hyperchaotic image encryption with "
             "Voronoi largest-empty-circle parameters",
             ha="center", va="top", fontsize=10.5, fontweight="bold")

    w, gap = 0.172, 0.027                    # stage width and gap
    xs = [0.0125 + i * (w + gap) for i in range(5)]
    y0, h = 0.12, 0.74
    heads = ["Plain image + key", "Key schedule", "Voronoi geometry",
             "LEC-CSLM core", "Cipher image"]
    subs = ["512 x 512 RGB image $P$", "SHA-256, plaintext-bound", "4 largest empty circles",
            "uniformly expanding map", "permutation + diffusion"]
    notes = ["256-bit secret key $K$",
             "one keystream\nper image",
             "circles $\\rightarrow$ map\nparameters",
             "$\\sigma_{\\min}(J) > 9.67$\n"
             "$\\Rightarrow \\mathrm{LE}_{1,2} > 2.27$",
             f"entropy {metrics['entropy']:.4f}\n"
             f"NPCR {metrics['npcr']:.2f}%\nUACI {metrics['uaci']:.2f}%"]
    for x, head, sub, note in zip(xs, heads, subs, notes):
        fig.patches.append(FancyBboxPatch(
            (x, y0), w, h, boxstyle="round,pad=0,rounding_size=0.015",
            transform=fig.transFigure, fc="#f3f2ef", ec="none",
            zorder=-5))
        fig.text(x + w / 2, y0 + h - 0.035, head, ha="center", va="top",
                 fontsize=9.5, fontweight="bold")
        if sub:
            fig.text(x + w / 2, y0 + h - 0.115, sub, ha="center",
                     va="top", fontsize=8, color=MUTED)
        fig.text(x + w / 2, y0 + 0.035, note, ha="center", va="bottom",
                 fontsize=8.5, linespacing=1.3)

    vis_y, vis_h = 0.385, 0.315              # visual band inside stages
    side = vis_h * H / W                     # square panel width (fig frac)

    def square(x):
        return fig.add_axes([x + (w - side) / 2, vis_y, side, vis_h])

    ax = square(xs[0])
    ax.imshow(plain)
    ax.axis("off")

    ax = fig.add_axes([xs[1] + 0.008, vis_y, w - 0.016, vis_h])
    ax.axis("off")
    ax.text(0.5, 0.78, r"$h_P=\mathrm{SHA256}(P)$", ha="center",
            va="center", fontsize=9)
    ax.text(0.5, 0.45, r"$H=\mathrm{SHA256}(K\,\|\,h_P)$",
            ha="center", va="center", fontsize=8.5)
    ax.text(0.5, 0.12, r"$h_P$ = public header", ha="center",
            va="center", fontsize=8.5, color=MUTED)

    ax = square(xs[2])
    draw_geometry(ax, points, circles, m, n, labels=False, lw=0.9)
    ax.set_xticks([])
    ax.set_yticks([])

    ax = fig.add_axes([xs[3] + 0.058, vis_y + 0.03, w - 0.07,
                       vis_h - 0.03])
    ax.axvspan(p02.MU_MIN, p02.MU_MAX, color="#dcdbd6", lw=0)
    ax.plot(mus, le1, color=BLUE, lw=1.0)
    ax.plot(mus, le2, color=ORANGE, lw=1.0, ls="--")
    ax.axhline(p02.analytic_le_bound(), color=INK, lw=0.8,
               ls=(0, (1.5, 1.5)))
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 3.5)
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 2.27, 3.0])
    ax.set_yticklabels(["0", "2.27", "3"])
    ax.set_xlabel(r"$\mu$", fontsize=8.5, labelpad=0)
    ax.set_ylabel("LE", fontsize=8.5, labelpad=1)
    ax.tick_params(labelsize=8, length=2, pad=1)
    ax.set_facecolor("none")
    despine(ax)

    ax = square(xs[4])
    ax.imshow(cipher)
    ax.axis("off")

    arrow_y = vis_y + vis_h / 2
    for i in range(4):
        fig.patches.append(FancyArrowPatch(
            (xs[i] + w - 0.006, arrow_y), (xs[i + 1] + 0.006, arrow_y),
            transform=fig.transFigure, arrowstyle="-|>", mutation_scale=10,
            lw=1.3, color=INK, zorder=10))

    fig.text(0.5, 0.055, "Exact decryption (MSE = 0)   |   periodic "
             "windows excluded by theorem   |   code openly available",
             ha="center", va="center", fontsize=8.5, color=MUTED)

    os.makedirs(OUT_DIR, exist_ok=True)
    base = os.path.join(OUT_DIR, "graphical_abstract")
    fig.savefig(base + ".pdf")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=600, facecolor="white")
    buf.seek(0)
    img = Image.open(buf).convert("RGB")
    img.save(base + ".tif", compression="tiff_lzw", dpi=(600, 600))
    img.resize((2400, 1200), Image.LANCZOS).save(base + ".png")
    img.resize((400, 200), Image.LANCZOS).save(base + "_400x200.png")
    log("  saved graphical_abstract: 174 x 87 mm (1:2), PNG 2400x1200 "
        "and 400x200")
    plt.close(fig)


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main() -> None:
    t0 = time.perf_counter()
    os.makedirs(OUT_DIR, exist_ok=True)
    log("LEC-CSLM journal figures")
    log("=" * 72)

    # Figures 1-3 use the same plaintext as src/lec_cslm_phase02.py
    camera = img_as_ubyte(data.camera())
    points, circles, params, m, n = map_setup(camera)
    log("Map set-up (test key, 512 x 512 cameraman image as plaintext)")
    for i, (xc, yc, r) in enumerate(circles):
        log(f"  C{i + 1}: centre ({xc:.1f}, {yc:.1f})  R = {r:.1f}")
    log("  parameters: x0={:.6f} y0={:.6f} mu={:.6f} gamma={:.6f} "
        "beta_x={:.6f} beta_y={:.6f}".format(*params.as_tuple()))

    log("\nFigure 1")
    figure1(points, circles, m, n)

    log("\nFigure 2 (Lyapunov sweep, about 30 s)")
    mus, le1, le2 = lyapunov_sweep(params)
    work = (mus >= p02.MU_MIN) & (mus <= p02.MU_MAX)
    check("min LE2 in working range", le2[work].min(), 3.012, 0.0005)
    check("max LE1 in working range", le1[work].max(), 3.069, 0.0005)
    check("analytic bound ln(21 - 1.9 - 3 pi)", p02.analytic_le_bound(),
          2.27, 0.005)
    figure2(params, mus, le1, le2)

    log("\nFigure 3")
    keystream = p02.generate_keystream(params, 1_000_000)
    chi2, _ = p02.chi_square_uniformity(keystream)
    check("keystream byte entropy", p02.byte_entropy(keystream),
          7.999778, 0.0000005)
    check("keystream chi-square", chi2, 308.0, 0.05)
    figure3(params, keystream)

    log(f"\nFigure 4 ({FIG4_IMAGE})")
    img = load_rgb(FIG4_IMAGE)
    cipher, recovered, wrong = encrypt_all(img)
    if CHECK_REFERENCE:
        ref_c, _ = p34.encrypt(img, KEY)
        assert np.array_equal(ref_c, cipher), "fast path differs"
        log("  fast (numba) cipher is bit-exact with the reference cipher")
    mod = img.copy()
    mod[37, 91, 1] ^= 1
    cmod, _ = fr.fast_encrypt(mod, KEY)
    npcr, uaci = p34.npcr_uaci(cipher, cmod)
    paper = {"lena": (7.999774, 99.6145, 33.4597),
             "baboon": (7.999817, 99.6128, 33.5043),
             "peppers": (7.999778, 99.6115, 33.4652)}[FIG4_IMAGE]
    check("cipher entropy", p34.shannon_entropy(cipher), paper[0], 5e-7)
    check("NPCR (%)", npcr, paper[1], 0.00005)
    check("UACI (%)", uaci, paper[2], 0.00005)
    log(f"  exact recovery: {np.array_equal(recovered, img)}")
    log(f"  wrong-key output entropy: {p34.shannon_entropy(wrong):.4f} "
        f"(paper: at least 7.9997)")
    figure4(FIG4_IMAGE, img, cipher, recovered, wrong)

    log(f"\nGraphical abstract ({GA_IMAGE})")
    ga_img = load_rgb(GA_IMAGE)
    ga_cipher, ga_rec, _ = encrypt_all(ga_img)
    gmod = ga_img.copy()
    gmod[37, 91, 1] ^= 1
    gcm, _ = fr.fast_encrypt(gmod, KEY)
    g_npcr, g_uaci = p34.npcr_uaci(ga_cipher, gcm)
    metrics = {"entropy": p34.shannon_entropy(ga_cipher), "npcr": g_npcr,
               "uaci": g_uaci}
    log(f"  entropy {metrics['entropy']:.6f}, NPCR {g_npcr:.4f} %, "
        f"UACI {g_uaci:.4f} %, exact recovery "
        f"{np.array_equal(ga_rec, ga_img)}")
    ga_points, ga_circles, _, gm, gn = map_setup(ga_img)
    graphical_abstract(ga_img, ga_cipher, ga_points, ga_circles, gm, gn,
                       mus, le1, le2, metrics)

    log(f"\nDone in {time.perf_counter() - t0:.0f} s. Files are in {OUT_DIR}")
    with open(os.path.join(OUT_DIR, "figure_values.txt"), "w") as fh:
        fh.write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
