"""Consistency checks on Supplementary Figure 8 that need no fitting to the generated values.

1. Which stretches of the seed-42 stream each plotted coordinate uses: a least-squares fit of the
   published values on eleven consecutive 1000-draw blocks of the stream.
2. The dot colours of panels b and c: the viridis colour of the generated lactate and vasopressor
   values, scaled between their own minimum and maximum (matplotlib's default).
3. The values shown by the panel a heat map, read from its cell colours and colour bar, compared with
   the sentence of the Results that cites Supplementary Figure 8.
Needs NumPy and matplotlib (for the viridis colour map). Run extract_figure_points.py first if the
CSV files are missing (they are committed).
"""
import csv
from pathlib import Path

import matplotlib
import numpy as np

HERE = Path(__file__).resolve().parent
POINTS = HERE / "NPJ-Digital-Medicine-2026-PMC13187286-10.1038--s41746-026-02565-x-shap-interaction-scatter.csv"
rows = list(csv.DictReader(open(POINTS)))
viridis = matplotlib.colormaps["viridis"]


def col(panel, key):
    return np.array([float(r[key]) for r in rows if r["panel"] == panel])


# the stream, in 1000-draw blocks
rs = np.random.RandomState(42)
z = rs.standard_normal(11000).reshape(11, 1000)

print("1. Least-squares fit of each published coordinate on [1, draws 0-999, 1000-1999, ..., 10000-10999]")
print("   of np.random.seed(42) standard normal draws (coefficients rounded to 4 decimals; blocks with")
print("   |coefficient| < 0.001 are left out):")
A = np.column_stack([np.ones(1000)] + list(z))
names = {("b", "x_value"): "S8b x (Heart Rate Variability)", ("b", "y_value"): "S8b y (SHAP value for HRV)",
         ("c", "x_value"): "S8c x (SOFA Score Trend)", ("c", "y_value"): "S8c y (SHAP value for SOFA)"}
for (p, k), name in names.items():
    v = col(p, k)
    c, *_ = np.linalg.lstsq(A, v, rcond=None)
    terms = [f"{c[0]:+.4f}"] + [f"{c[i + 1]:+.4f} z[{1000 * i}-{1000 * i + 999}]"
                                 for i in range(11) if abs(c[i + 1]) >= 0.001]
    resid = np.abs(v - A @ c).max()
    print(f"   {name:32s} = {' '.join(terms)}   (largest residual {resid:.1e})")
unused = [i for i in range(11) if all(abs(np.linalg.lstsq(A, col(p, k), rcond=None)[0][i + 1]) < 0.001
                                       for (p, k) in names)]
print(f"   Blocks no plotted coordinate uses: {', '.join(f'{1000 * i}-{1000 * i + 999}' for i in unused)}")

# regenerate the colour variables
np.random.seed(42)
hrv = np.random.normal(15, 5, 1000)
lactate = np.random.normal(20, 10, 1000)
np.random.normal(0, 3, 1000)
vaso = -0.5 * hrv - 0.4 * lactate + np.random.normal(0, 2, 1000)

print("\n2. Dot colours: viridis(Normalize(min, max)(value)), compared with each dot's fill colour")
for p, v, name in (("b", lactate, "S8b colour (Lactate Clearance Rate) = 20 + 10 z[1000-1999]"),
                   ("c", vaso, "S8c colour (Vasopressor Dose Changes) = -0.5 hrv - 0.4 lactate + 2 z[3000-3999]")):
    fill = np.column_stack([col(p, "fill_r"), col(p, "fill_g"), col(p, "fill_b")])
    rgb = viridis((v - v.min()) / (v.max() - v.min()))[:, :3]
    d = np.abs(fill - rgb).max(1)
    print(f"   {name}: {np.sum(d < 1e-3)} of 1000 fills equal the colour of the generated value "
          f"(largest RGB difference {d.max():.1e}); colour scale runs from {v.min():.3f} to {v.max():.3f}")

print("\n3. Panel a heat map ('SHAP Interaction Values Between Key Predictive Features'): each cell's")
print("   colour matched to the nearest of viridis's 256 colours, scaled 0.00-0.40 as on its colour bar")
print("   (one colour step = 0.0016; 0.000 is the colour at the lower end of the scale, 0.00 or below):")
lut = viridis(np.linspace(0, 1, 256))[:, :3]
cells = list(csv.DictReader(open(HERE / "heatmap_cells.csv")))
for c in cells:
    f = np.array([float(c["fill_r"]), float(c["fill_g"]), float(c["fill_b"])])
    i = int(np.argmin(((lut - f) ** 2).sum(1)))
    c["value"] = i / 255 * 0.40
    print(f"   {c['row_feature']:25s} x {c['column_feature']:25s} {c['value']:.3f}")
cell = {(c["row_feature"], c["column_feature"]): c["value"] for c in cells}
print("   Results: \"SHAP interaction analysis further identified SOFA slope x lactate (dAUC + 0.07) and HR")
print("   variability x vasopressor use (dAUC + 0.05) as the most synergistic feature pairs (Supplementary")
print("   Fig. 7, Supplementary Fig. 8).\"")
print(f"   In panel a, SOFA Score Trend x Lactate Clearance Rate = {cell[('SOFA Score Trend', 'Lactate Clearance Rate')]:.3f}"
      f" and Vasopressor Dose Changes x Heart Rate Variability = "
      f"{cell[('Vasopressor Dose Changes', 'Heart Rate Variability')]:.3f}; the largest cell is "
      f"{max(cell.values()):.3f} ({' x '.join(max(cell, key=cell.get))}).")
print(f"   {sum(abs(v - round(v * 20) / 20) <= 0.4 / 255 for v in cell.values())} of {len(cell)} cell values "
      f"are within one colour step of a multiple of 0.05.")
