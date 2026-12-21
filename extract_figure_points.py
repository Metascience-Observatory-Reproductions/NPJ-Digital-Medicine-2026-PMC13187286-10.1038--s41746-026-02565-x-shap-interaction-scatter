"""Read the plotted points of Supplementary Figure 8 (page 9 of the supplementary PDF).

Supplementary Figure 8 is a vector drawing. Panels b and c each hold 1000 scatter dots, drawn as
filled circles (eight Bezier curves each). This script reads, in drawing order:
  - each dot's centre (x_pt, y_pt, in PDF points; y grows downwards) and fill colour;
  - the grid lines of panels b and c, which sit at the labelled ticks;
  - the tick marks of the three colour bars;
  - the fill colour of the cells of the panel a heat map.

The tick labels are drawn as glyph outlines, not text, so their values are written below as
constants, read from the rendered page. Each axis is calibrated from its own grid lines and labels
only (a straight-line fit through the labelled ticks); nothing is fitted to the dots.

Writes:
  NPJ-...-shap-interaction-scatter.csv   one row per dot: panel, dot, x_pt, y_pt, fill, axis values
  axes.csv                               every labelled tick used for calibration
  heatmap_cells.csv                      panel a cells and their fill colours

Needs sources/41746_2026_2565_MOESM1_ESM.pdf (Supplementary Information of the article).
"""
import csv
from pathlib import Path

import fitz
import numpy as np

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "41746_2026_2565_MOESM1_ESM.pdf"
OUT = HERE / "NPJ-Digital-Medicine-2026-PMC13187286-10.1038--s41746-026-02565-x-shap-interaction-scatter.csv"
PAGE = 9

# Tick labels as printed (read from the rendered page), from the lowest value up.
LABELS = {
    ("b", "x"): [0, 5, 10, 15, 20, 25, 30, 35],             # Heart Rate Variability
    ("b", "y"): [1, 2, 3, 4, 5],                            # SHAP value for Heart Rate Variability
    ("c", "x"): [-15, -10, -5, 0, 5, 10, 15],               # SOFA Score Trend
    ("c", "y"): [-0.5, 0.0, 0.5, 1.0, 1.5, 2.0],            # SHAP value for SOFA Score Trend
    ("b", "colour"): [0, 10, 20, 30, 40, 50],               # Lactate Clearance Rate colour bar
    ("c", "colour"): [-30, -25, -20, -15, -10, -5],         # Vasopressor Dose Changes colour bar
    ("a", "colour"): [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40],   # SHAP Interaction Value
}
# x range (pt) of each panel's plot area
PANEL_X = {"b": (101.0, 270.0), "c": (346.0, 515.0)}


def main():
    page = fitz.open(PDF)[PAGE - 1]
    drawings = page.get_drawings()

    # thin grid lines (width < 0.6 pt; the frame is 0.85 pt) in the lower half of the page
    vgrid, hgrid = {"b": [], "c": []}, {"b": [], "c": []}
    for d in drawings:
        if d["type"] != "s" or len(d["items"]) != 1 or d["width"] > 0.6 or d["rect"].y0 < 560:
            continue
        p0, p1 = d["items"][0][1], d["items"][0][2]
        for panel, (lo, hi) in PANEL_X.items():
            if p0.x == p1.x and lo < p0.x < hi:
                vgrid[panel].append(p0.x)
            elif p0.y == p1.y and lo < p0.x + 1 < hi:
                hgrid[panel].append(p0.y)

    # colour bar tick marks: short horizontal strokes just right of each bar
    def bar_ticks(x_lo, x_hi, y_lo, y_hi):
        out = []
        for d in drawings:
            it = d["items"]
            if len(it) == 1 and it[0][0] == "l" and x_lo < it[0][1].x < x_hi and it[0][1].y == it[0][2].y \
                    and y_lo < it[0][1].y < y_hi and 3 < it[0][2].x - it[0][1].x < 5:
                out.append(it[0][1].y)
        return sorted(out, reverse=True)   # lowest value (largest y) first

    ticks = {
        ("b", "x"): sorted(vgrid["b"]), ("c", "x"): sorted(vgrid["c"]),
        ("b", "y"): sorted(hgrid["b"], reverse=True), ("c", "y"): sorted(hgrid["c"], reverse=True),
        ("b", "colour"): bar_ticks(288, 289, 570, 750),
        ("c", "colour"): bar_ticks(533, 534, 570, 750),
        ("a", "colour"): bar_ticks(536, 537, 200, 460),
    }
    with open(HERE / "axes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["panel", "axis", "label", "position_pt"])
        for key, pos in ticks.items():
            assert len(pos) == len(LABELS[key]), (key, pos)
            for lab, p in zip(LABELS[key], pos):
                w.writerow([key[0], key[1], lab, repr(p)])
    cal = {key: np.polyfit(LABELS[key], pos, 1) for key, pos in ticks.items()}   # pt = slope * value + offset

    def value(key, pt):
        slope, offset = cal[key]
        return (pt - offset) / slope

    dots = [d for d in drawings if d["type"] == "fs" and len(d["items"]) == 8 and d["rect"].y0 > 560]
    rows, count = [], {"b": 0, "c": 0}
    for d in dots:
        r = d["rect"]
        x, y = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
        panel = "b" if x < 300 else "c"
        count[panel] += 1
        rows.append({"panel": panel, "dot": count[panel], "x_pt": repr(x), "y_pt": repr(y),
                     "fill_r": repr(d["fill"][0]), "fill_g": repr(d["fill"][1]), "fill_b": repr(d["fill"][2]),
                     "x_value": repr(float(value((panel, "x"), x))), "y_value": repr(float(value((panel, "y"), y)))})
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # panel a: the heat map cells (filled squares, about 60 pt wide) of the lower triangle
    rows_a, cols_a = [], []
    cells = [d for d in drawings if d["type"] == "f" and d["rect"].y1 < 560 and 50 < d["rect"].width < 70
             and 50 < d["rect"].height < 70]
    names = ["Heart Rate Variability", "Lactate Clearance Rate", "SOFA Score Trend", "Vasopressor Dose Changes",
             "MAP Variability"]
    x_edges = sorted({round(c["rect"].x0, 2) for c in cells})
    y_edges = sorted({round(c["rect"].y0, 2) for c in cells})
    with open(HERE / "heatmap_cells.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row_feature", "column_feature", "fill_r", "fill_g", "fill_b"])
        for c in cells:
            i = y_edges.index(round(c["rect"].y0, 2)) + 1          # row 0 (Heart Rate Variability) has no cell
            j = x_edges.index(round(c["rect"].x0, 2))
            w.writerow([names[i], names[j]] + [repr(v) for v in c["fill"]])
    print(f"{len(rows)} dots (panel b {count['b']}, panel c {count['c']}), {len(cells)} heat-map cells; "
          f"wrote {OUT.name}, axes.csv, heatmap_cells.csv")


if __name__ == "__main__":
    main()
