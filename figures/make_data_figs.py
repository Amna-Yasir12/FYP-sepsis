"""Figure 4 (missingness per variable, raw data) and Figure 5 (padding leakage evidence)."""
import os, sys, glob, pickle
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from figstyle import *
RC = "/home/amna/fyp/reference_code"
MISS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "missingness.csv")

if not os.path.exists(MISS):
    files = sorted(glob.glob(os.path.join(RC, "run_debugged_transformer/physionet_psv/*.psv")))
    nan = None; rows = 0
    for f in files:
        df = pd.read_csv(f, sep="|")
        c = df.isna().sum()
        nan = c if nan is None else nan.add(c, fill_value=0)
        rows += len(df)
    out = (nan / rows * 100).rename("pct_missing").to_frame()
    out["rows"] = rows; out["files"] = len(files)
    out.to_csv(MISS)
m = pd.read_csv(MISS, index_col=0)
print("rows", int(m.rows.iloc[0]), "files", int(m.files.iloc[0]))
m = m.drop(index=[i for i in ("SepsisLabel",) if i in m.index])
dropped = ['TroponinI', 'EtCO2', 'Bilirubin_direct', 'Bilirubin_total', 'Fibrinogen', 'Alkalinephos', 'Calcium',
           'Phosphate', 'SaO2', 'PaCO2', 'HCO3', 'Magnesium', 'Chloride']
m = m.sort_values("pct_missing")
fig, ax = plt.subplots(figsize=(6.6, 7.4))
cols = [ORANGE if i in dropped else BLUE for i in m.index]
ax.barh(range(len(m)), m.pct_missing, color=cols, height=0.72)
ax.set_yticks(range(len(m))); ax.set_yticklabels(m.index, fontsize=8)
ax.set_xlabel("Hourly records with a missing value (%)"); ax.set_xlim(0, 108)
ax.grid(axis="y", visible=False); ax.set_ylim(-0.7, len(m) - 0.3)
for i, v in enumerate(m.pct_missing):
    ax.text(v + 1, i, f"{v:.1f}", va="center", fontsize=7, color=INK2)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=BLUE, label="retained as model input"), Patch(color=ORANGE, label="excluded variable")],
          loc="lower right")
save(fig, "fig_missingness")

# ---- Figure 5 ----
C = os.path.join(RC, "run_debugged_transformer/cache/")
P = os.path.join(RC, "extensions/outputs/preds/")
w = np.load(P + "transformer_gat_seed30.npz"); pad = np.load(P + "test_window_padded.npy")
y, p = w["test_window_y"].astype(int), w["test_window_p"]
rates = {"Train": (0.910, 0.132), "Test": (y[pad].mean(), y[~pad].mean())}   # train values from the full-cache audit
print("test positive rate padded/unpadded", rates["Test"])
fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.3), gridspec_kw=dict(width_ratios=[1, 1.35], wspace=0.32))
x = np.arange(2); wd = 0.36
b1 = a.bar(x - wd / 2 - 0.01, [rates["Train"][0] * 100, rates["Test"][0] * 100], wd, color=ORANGE, label="zero-padded windows")
b2 = a.bar(x + wd / 2 + 0.01, [rates["Train"][1] * 100, rates["Test"][1] * 100], wd, color=BLUE, label="complete windows")
for bars in (b1, b2):
    for r in bars:
        a.text(r.get_x() + r.get_width() / 2, r.get_height() + 1.5, f"{r.get_height():.1f}", ha="center", fontsize=8.5)
a.set_xticks(x); a.set_xticklabels(["Training set", "Test set"]); a.set_ylim(0, 108)
a.set_ylabel("Windows labelled positive (%)"); a.grid(axis="x", visible=False)
a.legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=1)
a.set_title("(a)", loc="left", fontweight="bold")
bins = np.linspace(0, 1, 26)
groups = [("complete, negative", (~pad) & (y == 0), BLUE, "-"), ("complete, positive", (~pad) & (y == 1), AQUA, "--"),
          ("zero-padded (all)", pad, ORANGE, "-")]
for lab, msk, col, ls in groups:
    h, _ = np.histogram(p[msk], bins=bins)
    b.step(bins, np.r_[h, h[-1]] / h.sum() * 100, where="post", color=col, lw=2, ls=ls, label=f"{lab} (n = {msk.sum():,})")
b.set_xlabel("Predicted sepsis probability (Transformer-GAT, original protocol)")
b.set_ylabel("Share of windows (%)"); b.set_xlim(0, 1)
b.legend(loc="upper center", bbox_to_anchor=(0.5, 1.32), ncol=1)
b.set_title("(b)", loc="left", fontweight="bold")
save(fig, "fig_leakage")
