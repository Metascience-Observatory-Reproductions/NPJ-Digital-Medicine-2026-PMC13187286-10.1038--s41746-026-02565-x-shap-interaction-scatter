"""Regenerate the 2000 scatter dots of Supplementary Figure 8b and 8c with NumPy and compare them
with the dot positions read from the PDF (extract_figure_points.py).

Recipe: np.random.seed(42), then 1000 draws each, in this order (NumPy's legacy RandomState):
  hrv        = normal(15, 5)                                   draws     0-999
  lactate    = normal(20, 10)                                  draws  1000-1999
  sofa       = -0.4 * hrv + 0.3 * lactate + normal(0, 3)       draws  2000-2999
  vasopressor = -0.5 * hrv - 0.4 * lactate + normal(0, 2)      draws  3000-3999
  (5000 draws not used in any plotted value)                   draws  4000-8999
  shap_hrv   = 0.1 * hrv + 0.05 * lactate + normal(0, 0.1)     draws  9000-9999
  shap_sofa  = -0.08 * sofa - 0.04 * vasopressor + normal(0, 0.1)    draws 10000-10999
Panel b plots (hrv, shap_hrv) coloured by lactate; panel c plots (sofa, shap_sofa) coloured by
vasopressor.

A coordinate counts as reproduced when the generated value, placed with the axis calibration from
the figure's own ticks, lies within 0.01 pt of the published dot centre. Writes compare.csv and exits
non-zero unless all 4000 coordinates are reproduced.
"""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
POINTS = HERE / "NPJ-Digital-Medicine-2026-PMC13187286-10.1038--s41746-026-02565-x-shap-interaction-scatter.csv"
TOL_PT = 0.01

np.random.seed(42)
n = 1000
hrv = np.random.normal(15, 5, n)
lactate = np.random.normal(20, 10, n)
sofa = -0.4 * hrv + 0.3 * lactate + np.random.normal(0, 3, n)
vasopressor = -0.5 * hrv - 0.4 * lactate + np.random.normal(0, 2, n)
np.random.normal(0, 1, 5000)
shap_hrv = 0.1 * hrv + 0.05 * lactate + np.random.normal(0, 0.1, n)
shap_sofa = -0.08 * sofa - 0.04 * vasopressor + np.random.normal(0, 0.1, n)
GEN = {("b", "x"): hrv, ("b", "y"): shap_hrv, ("c", "x"): sofa, ("c", "y"): shap_sofa}

# axis calibration (pt per axis unit) from the labelled ticks
ticks = {}
for r in csv.DictReader(open(HERE / "axes.csv")):
    ticks.setdefault((r["panel"], r["axis"]), []).append((float(r["label"]), float(r["position_pt"])))
slope = {k: np.polyfit(*zip(*v), 1)[0] for k, v in ticks.items()}

rows = list(csv.DictReader(open(POINTS)))
out, ok, worst = [], {}, {}
for r in rows:
    p, i = r["panel"], int(r["dot"]) - 1
    rec = {"panel": p, "dot": r["dot"]}
    for ax in ("x", "y"):
        pub, gen = float(r[f"{ax}_value"]), float(GEN[(p, ax)][i])
        d = pub - gen
        miss_pt = abs(d * slope[(p, ax)])
        ok.setdefault((p, ax), [0, 0])
        ok[(p, ax)][0] += miss_pt <= TOL_PT
        ok[(p, ax)][1] += 1
        worst[(p, ax)] = max(worst.get((p, ax), 0), miss_pt)
        rec[f"{ax}_published"] = r[f"{ax}_value"]
        rec[f"{ax}_generated"] = repr(gen)
        rec[f"{ax}_diff"] = "0" if d == 0 else f"{d:.2e}"
    out.append(rec)

with open(HERE / "compare.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(out[0]))
    w.writeheader()
    w.writerows(out)

names = {("b", "x"): "Fig. S8b x, Heart Rate Variability          ",
         ("b", "y"): "Fig. S8b y, SHAP value for Heart Rate Var.",
         ("c", "x"): "Fig. S8c x, SOFA Score Trend               ",
         ("c", "y"): "Fig. S8c y, SHAP value for SOFA Score Trend"}
for k in GEN:
    print(f"{names[k]}  {ok[k][0]:4d} of {ok[k][1]} reproduced (largest miss {worst[k]:.5f} pt)")
n_ok, n_all = sum(v[0] for v in ok.values()), sum(v[1] for v in ok.values())
print(f"{n_ok} of {n_all} plotted coordinates (2000 dots) reproduced within {TOL_PT} pt "
      f"by np.random.seed(42) normal draws.")
sys.exit(0 if n_ok == n_all else 1)
