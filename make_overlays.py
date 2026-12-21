"""Draw the generated values of Supplementary Figure 8b and 8c on the published dots.

The article is licensed CC BY-NC-ND 4.0, which does not allow sharing adapted material, so the
committed image (overlays/figure_S8_overlay.png) contains no pixels of the published figure. It is a
replot of the dot positions and colours measured in the PDF (the CSV written by
extract_figure_points.py), in the figure's own axis units:
  - left column: the measured dots in their published colours, nothing added;
  - right column: the same dots, with a red ring on every dot that replay.py reproduces, a black +
    at the generated value, and a grey ring on any dot that is not reproduced.

If sources/41746_2026_2565_MOESM1_ESM.pdf is present, the same markers are also drawn on a render of
the published page, for local inspection only: sources/overlays_local/figure_S8_overlay_published.png
(not committed). Run replay.py first: it writes compare.csv.
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
POINTS = HERE / "NPJ-Digital-Medicine-2026-PMC13187286-10.1038--s41746-026-02565-x-shap-interaction-scatter.csv"
PDF = HERE / "sources" / "41746_2026_2565_MOESM1_ESM.pdf"
TOL_PT = 0.01
ZOOM = 6

PANELS = {
    "b": {"title": "Heart Rate Variability & Lactate Clearance Interaction", "xlabel": "Heart Rate Variability",
          "ylabel": "SHAP value for Heart Rate Variability", "xlim": (-3, 36), "ylim": (0.2, 5.6),
          "label": "x: draws 0-999, 15 + 5 z\ny: draws 9000-9999,\n0.1 x + 0.05 lactate + 0.1 z"},
    "c": {"title": "SOFA Score Trend & Vasopressor Dose Interaction", "xlabel": "SOFA Score Trend",
          "ylabel": "SHAP value for SOFA Score Trend", "xlim": (-16, 17), "ylim": (-0.85, 2.05),
          "label": "x: draws 2000-2999,\n-0.4 hrv + 0.3 lactate + 3 z\ny: draws 10000-10999,\n"
                   "-0.08 x - 0.04 vasopressor + 0.1 z"},
}


def load():
    cal = {}
    for r in csv.DictReader(open(HERE / "axes.csv")):
        cal.setdefault((r["panel"], r["axis"]), []).append((float(r["label"]), float(r["position_pt"])))
    cal = {k: np.polyfit(*zip(*v), 1) for k, v in cal.items()}          # pt = slope * value + offset
    gen = {(r["panel"], r["dot"]): r for r in csv.DictReader(open(HERE / "compare.csv"))}
    dots = []
    for r in csv.DictReader(open(POINTS)):
        g = gen[(r["panel"], r["dot"])]
        d = {"panel": r["panel"], "x_pt": float(r["x_pt"]), "y_pt": float(r["y_pt"]),
             "x": float(r["x_value"]), "y": float(r["y_value"]),
             "fill": (float(r["fill_r"]), float(r["fill_g"]), float(r["fill_b"])),
             "xg": float(g["x_generated"]), "yg": float(g["y_generated"])}
        sx, ox = cal[(r["panel"], "x")]
        sy, oy = cal[(r["panel"], "y")]
        d["xg_pt"], d["yg_pt"] = sx * d["xg"] + ox, sy * d["yg"] + oy
        d["miss_pt"] = max(abs(d["xg_pt"] - d["x_pt"]), abs(d["yg_pt"] - d["y_pt"]))
        d["ok"] = d["miss_pt"] <= TOL_PT
        dots.append(d)
    return dots


def legend_and_note(fig, dots, y_text):
    handles = [Line2D([], [], ls="", marker="o", mfc="none", mec="#d62728", label="published dot, reproduced"),
               Line2D([], [], ls="", marker="+", color="black", label="generated value"),
               Line2D([], [], ls="", marker="o", mfc="none", mec="0.55", label="published dot, not reproduced")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.text(0.5, y_text, f"largest |published - generated| in this figure: {max(d['miss_pt'] for d in dots):.4f} pt "
             f"(reproduced = within {TOL_PT} pt)", ha="center", fontsize=7.5, color="0.3")


def replot(dots):
    n_ok = sum(d["ok"] for d in dots)
    fig, axes = plt.subplots(2, 2, figsize=(11, 9.6), dpi=150)
    for row, (p, spec) in enumerate(PANELS.items()):
        f = [d for d in dots if d["panel"] == p]
        ok = [d for d in f if d["ok"]]
        bad = [d for d in f if not d["ok"]]
        for ax in axes[row]:
            ax.scatter([d["x"] for d in f], [d["y"] for d in f], s=9, c=[d["fill"] for d in f], alpha=0.8,
                       linewidths=0)
            ax.set_xlim(*spec["xlim"]); ax.set_ylim(*spec["ylim"])
            ax.set_xlabel(spec["xlabel"], fontsize=8); ax.set_ylabel(spec["ylabel"], fontsize=8)
            ax.tick_params(labelsize=7); ax.grid(color="0.9", lw=0.5)
        axes[row][0].set_title(f"Fig. S8{p}: {spec['title']}\ndots as measured in the PDF (replotted)", fontsize=8.5)
        ax = axes[row][1]
        ax.scatter([d["x"] for d in ok], [d["y"] for d in ok], s=16, facecolors="none", edgecolors="#d62728",
                   linewidths=0.45)
        ax.scatter([d["x"] for d in bad], [d["y"] for d in bad], s=16, facecolors="none", edgecolors="0.55",
                   linewidths=0.45)
        ax.scatter([d["xg"] for d in f], [d["yg"] for d in f], s=6, marker="+", color="black", linewidths=0.35)
        ax.set_title(f"Fig. S8{p}: {len(ok)} of {len(f)} dots reproduced by\nnp.random.seed(42); np.random.normal()",
                     fontsize=8.5)
        ax.text(0.02, 0.98, spec["label"], transform=ax.transAxes, va="top", ha="left", fontsize=6.5,
                color="#d62728", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#d62728", lw=0.4, alpha=0.9))
    fig.suptitle(f"Supplementary Figure 8b and 8c: {n_ok} of {len(dots)} dots reproduced "
                 f"(replotted from the dot positions and colours measured in the PDF)", fontsize=10)
    legend_and_note(fig, dots, 0.035)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.9, bottom=0.1, hspace=0.35, wspace=0.18)
    out = HERE / "overlays" / "figure_S8_overlay.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def published_overlay(dots):
    import fitz
    page = fitz.open(PDF)[8]
    clip = fitz.Rect(60, 560, 560, 765)
    pix = page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM), clip=clip)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]
    ext = [clip.x0, clip.x1, clip.y1, clip.y0]
    fig, axes = plt.subplots(2, 1, figsize=(10, 9), dpi=200)
    for ax in axes:
        ax.imshow(img, extent=ext, interpolation="lanczos")
        ax.set_xlim(clip.x0, clip.x1); ax.set_ylim(clip.y1, clip.y0); ax.axis("off")
    axes[0].set_title("Supplementary Figure 8b and 8c as published", fontsize=10)
    ok = [d for d in dots if d["ok"]]
    bad = [d for d in dots if not d["ok"]]
    axes[1].set_title(f"{len(ok)} of {len(dots)} dots reproduced by np.random.seed(42); np.random.normal()",
                      fontsize=10)
    ax = axes[1]
    ax.scatter([d["x_pt"] for d in ok], [d["y_pt"] for d in ok], s=7, facecolors="none", edgecolors="#d62728",
               linewidths=0.35)
    ax.scatter([d["x_pt"] for d in bad], [d["y_pt"] for d in bad], s=7, facecolors="none", edgecolors="0.55",
               linewidths=0.35)
    ax.scatter([d["xg_pt"] for d in dots], [d["yg_pt"] for d in dots], s=3, marker="+", color="black",
               linewidths=0.3)
    legend_and_note(fig, dots, 0.03)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.07, hspace=0.12)
    out = HERE / "sources" / "overlays_local" / "figure_S8_overlay_published.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def main():
    dots = load()
    written = [replot(dots)]
    if PDF.exists():
        written.append(published_overlay(dots))
    print("wrote", ", ".join(str(p.relative_to(HERE)) for p in written))


if __name__ == "__main__":
    main()
