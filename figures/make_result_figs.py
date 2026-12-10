"""Figures 6-12 from saved predictions (extensions/outputs/preds) and analysis JSON.
Every number shown is read from those files; nothing is typed in by hand.

Corrected protocol = models retrained with zero-padded windows removed (nopad_*),
evaluated on the 29,829 complete test windows / all test ICU hours.
"""
import os, json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score
from figstyle import *
import sys
sys.path.insert(0, "/home/amna/fyp/reference_code/extensions")
import physionet_utility as pu

EXT = "/home/amna/fyp/reference_code/extensions/outputs"
P = os.path.join(EXT, "preds")
SEEDS = [30, 42, 123]
PAD = np.load(os.path.join(P, "test_window_padded.npy"))
orig = json.load(open(os.path.join(EXT, "results_summary.json")))
corr = json.load(open(os.path.join(EXT, "results_summary_unpadded_retrained.json")))

MAIN = [("lstm_gat", "LSTM-GAT", BLUE, "-", "o"),
        ("transformer_gat", "Transformer-GAT", ORANGE, "--", "s"),
        ("transformer_mlp", "Transformer, no graph (MLP)", AQUA, "-.", "^"),
        ("ensemble", "Ensemble", MAGENTA, ":", "D")]


def load(name, seed, prefix="nopad_"):
    if name == "ensemble":
        a, b = load("transformer_gat", seed), load("transformer_gat_robust", seed)
        d = dict(a)
        for k in ("valid_window_p", "test_window_p", "valid_hourly_p", "test_hourly_p"):
            d[k] = (a[k] + b[k]) / 2
        vm = ~a["valid_window_pad"]
        fpr, tpr, thr = roc_curve(d["valid_window_y"][vm], d["valid_window_p"][vm])
        d["threshold"] = float(thr[np.argmax(tpr - fpr)])
        return d
    return dict(np.load(os.path.join(P, f"{prefix}{name}_seed{seed}.npz")))


def median_seed(name):
    per = corr["summary"][name]["AUROC"]["per_seed"]
    order = np.argsort(per)
    return SEEDS[order[1]]


MED = {n: median_seed(n) for n, *_ in MAIN}
print("median-AUROC seed per model:", MED)


def check_threshold(name, d, seed):
    """Ensemble threshold here must equal the one used in analyze.py."""
    if name in corr["summary"]:
        assert abs(corr["summary"][name]["_youden_threshold"]["per_seed"][SEEDS.index(seed)] - d["threshold"]) < 1e-9


# ---------------- Figure 6: original vs corrected protocol ----------------
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4), gridspec_kw=dict(wspace=0.3))
names = [m for m in MAIN]
for ax, metric in zip(axes, ["AUROC", "AUPRC"]):
    x = np.arange(len(names)); w = 0.36
    o = [orig["summary"][n][metric] for n, *_ in names]
    c = [corr["summary"][n][metric] for n, *_ in names]
    b1 = ax.bar(x - w / 2 - 0.01, [v["mean"] for v in o], w, yerr=[v["sd"] for v in o], color=LIGHT_GREY,
                edgecolor=INK2, hatch="///", lw=0.8, capsize=2.5, error_kw=dict(lw=0.8, ecolor=INK2),
                label="original protocol (leaky)")
    b2 = ax.bar(x + w / 2 + 0.01, [v["mean"] for v in c], w, yerr=[v["sd"] for v in c], color=BLUE,
                capsize=2.5, error_kw=dict(lw=0.8, ecolor=INK), label="corrected protocol")
    for bars, vals in ((b1, o), (b2, c)):
        for r, v in zip(bars, vals):
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + v["sd"] + 0.015, f"{r.get_height():.3f}",
                    ha="center", va="bottom", fontsize=7, rotation=90, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(["LSTM-\nGAT", "Transformer-\nGAT", "Transformer,\nno graph", "Ensemble"], fontsize=8)
    ax.set_ylim(0, 1.08); ax.set_ylabel(f"Test {metric} (mean ± SD, 3 seeds)"); ax.grid(axis="x", visible=False)
    ax.set_title(f"({'a' if metric == 'AUROC' else 'b'}) {metric}", loc="left", fontweight="bold")
axes[0].legend(loc="upper center", bbox_to_anchor=(1.12, 1.25), ncol=2)
save(fig, "fig_before_after")

# ---------------- Figures 7 & 8: ROC and PR curves (seed 30, corrected) ----------------
for kind in ("roc", "pr"):
    fig, ax = plt.subplots(figsize=(4.6, 4.3))
    for n, lab, col, ls, mk in MAIN:
        d = load(n, MED[n]); check_threshold(n, d, MED[n])
        y, p = d["test_window_y"][~PAD].astype(int), d["test_window_p"][~PAD]
        if kind == "roc":
            fx, fy, _ = roc_curve(y, p); score = roc_auc_score(y, p); tag = "AUROC"
        else:
            fy, fx, _ = precision_recall_curve(y, p); score = average_precision_score(y, p); tag = "AUPRC"
        ax.plot(fx, fy, color=col, ls=ls, lw=1.8, label=f"{lab} ({tag} = {score:.3f}, seed {MED[n]})")
    if kind == "roc":
        ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls=(0, (2, 2)), label="chance")
        ax.set_xlabel("False positive rate (1 − specificity)"); ax.set_ylabel("True positive rate (sensitivity)")
    else:
        prev = load("lstm_gat", MED["lstm_gat"])["test_window_y"][~PAD].mean()
        ax.axhline(prev, color=AXIS, lw=1, ls=(0, (2, 2)), label=f"chance (prevalence = {prev:.3f})")
        ax.set_xlabel("Recall (sensitivity)"); ax.set_ylabel("Precision (positive predictive value)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.0 if kind == "roc" else 1.02); ax.set_aspect("equal")
    ax.legend(loc="lower right" if kind == "roc" else "upper right", fontsize=8)
    save(fig, f"fig_{kind}")

# ---------------- Figure 9: ablation forest plot ----------------
PAIRS = [("transformer_gat", "transformer_mlp", "Transformer: GAT vs no graph (MLP)"),
         ("transformer_gat", "transformer_selfloop", "Transformer: GAT vs GAT without feature edges"),
         ("lstm_gat", "lstm_mlp", "LSTM: GAT vs no graph (MLP)"),
         ("lstm_gat", "lstm_selfloop", "LSTM: GAT vs GAT without feature edges"),
         ("transformer_gat", "lstm_gat", "Transformer-GAT vs LSTM-GAT"),
         ("ensemble", "transformer_gat", "Ensemble vs Transformer-GAT")]
METS = [("AUROC", BLUE, "o"), ("AUPRC", ORANGE, "s"), ("F1", AQUA, "^"),
        ("Utility (val-optimised thr.)", MAGENTA, "D")]
METLAB = {"Utility (val-optimised thr.)": "Utility"}
comp = {(c["a"], c["b"], c["metric"]): c for c in corr["comparisons"]}
fig, ax = plt.subplots(figsize=(7.2, 5.6))
for i, (a, b, lab) in enumerate(PAIRS):
    for j, (m, col, mk) in enumerate(METS):
        c = comp[(a, b, m)]
        yv = i + (j - 1.5) * 0.19
        ax.plot(c["ci"], [yv, yv], color=col, lw=1.6)
        ax.plot(c["diff"], yv, marker=mk, color=col, ms=7, mec="white", mew=1, ls="none",
                label=METLAB.get(m, m) if i == 0 else None)
        star = "*" if c["ci"][0] > 0 or c["ci"][1] < 0 else ""
        if star:
            ax.text(c["ci"][1] + 0.0008, yv, star, va="center", ha="left", fontsize=10, color=INK)
ax.axvline(0, color=INK2, lw=1)
ax.set_yticks(range(len(PAIRS))); ax.set_yticklabels([p[2] for p in PAIRS], fontsize=8.5)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Difference A − B in test metric (3-seed mean) with 95% bootstrap CI")
ax.set_ylim(len(PAIRS) - 0.5, -0.5)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4)
ax.text(0.0, -0.13, "Negative values favour model B. * 95% CI excludes zero.", transform=ax.transAxes,
        ha="left", fontsize=8, color=INK2)
save(fig, "fig_ablation")

# ---------------- Figure 10: calibration ----------------
fig, ax = plt.subplots(figsize=(4.6, 4.3))
edges = np.linspace(0, 1, 11)
for n, lab, col, ls, mk in MAIN:
    d = load(n, MED[n])
    y, p = d["test_window_y"][~PAD].astype(int), d["test_window_p"][~PAD]
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, 9)
    xs, ys = [], []
    for k in range(10):
        msk = idx == k
        if msk.sum() >= 20:          # bins with fewer than 20 windows are not drawn
            xs.append(p[msk].mean()); ys.append(y[msk].mean())
    ax.plot(xs, ys, color=col, ls=ls, marker=mk, ms=5, lw=1.5, mec="white", mew=0.8, label=lab)
ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls=(0, (2, 2)), label="perfect calibration")
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
ax.set_xlabel("Mean predicted probability (10 equal-width bins)"); ax.set_ylabel("Observed fraction positive")
ax.legend(loc="upper left", fontsize=8)
save(fig, "fig_calibration")

# ---------------- Figure 11: utility vs threshold (test hours, seed 30) ----------------
L = np.load(os.path.join(P, "hourly_labels_test.npz"))
tables = pu.fast_utility_tables(np.split(L["labels"], np.cumsum(L["lengths"])[:-1]))
fig, ax = plt.subplots(figsize=(6.0, 3.8))
grid = np.linspace(0.02, 0.98, 97)
for n, lab, col, ls, mk in MAIN:
    d = load(n, MED[n])
    ph = d["test_hourly_p"]
    u = [pu.normalized_utility_fast(tables, ph >= t) for t in grid]
    ax.plot(grid, u, color=col, ls=ls, lw=1.7, label=lab)
    th = corr["summary"][n]["_utility_threshold"]["per_seed"][SEEDS.index(MED[n])]   # chosen on validation hours
    ax.plot(th, pu.normalized_utility_fast(tables, ph >= th), marker=mk, color=col, ms=7, mec="white", mew=1, ls="none")
ax.axhline(0, color=INK2, lw=0.9)
ax.set_xlabel("Decision threshold on hourly sepsis probability"); ax.set_ylabel("Normalized utility (test set)")
ax.set_xlim(0, 1)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.04), fontsize=8)
ax.text(0.99, 0.97, "markers: threshold chosen on validation hours", transform=ax.transAxes, ha="right",
        va="top", fontsize=8, color=INK2)
save(fig, "fig_utility")

# ---------------- Figure 12: predicted risk relative to onset ----------------
segs = np.split(L["labels"], np.cumsum(L["lengths"])[:-1])
t_in = np.concatenate([np.arange(len(s)) for s in segs])
rel = np.concatenate([np.arange(len(s)) - (np.argmax(s) + 6) if s.any() else np.full(len(s), np.nan) for s in segs])
septic = ~np.isnan(rel)
valid_h = t_in >= 9                               # hours with a full 10-hour window
fig, ax = plt.subplots(figsize=(6.4, 3.8))
R = np.arange(-36, 4)
for n, lab, col, ls, mk in MAIN:
    ph = np.mean([load(n, s)["test_hourly_p"] for s in SEEDS], axis=0)      # 3-seed average
    m = [ph[septic & valid_h & (rel == r)].mean() for r in R]
    base = ph[(~septic) & valid_h].mean()
    ax.plot(R, m, color=col, ls=ls, lw=1.7, label=lab)
    ax.axhline(base, color=col, ls=ls, lw=0.8, alpha=0.6)
ax.axvline(0, color=INK, lw=1, ls="--"); ax.text(0.3, 0.98, "onset", transform=ax.get_xaxis_transform(),
                                                 va="top", fontsize=8.5)
ax.axvspan(-12, 0, color=LIGHT_ORANGE, alpha=0.5, lw=0)
ax.text(-6, 0.98, "prediction horizon", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8.5)
ax.set_xlabel("Hours relative to sepsis onset (t$_{sepsis}$)")
ax.set_ylabel("Mean predicted probability")
ax.set_xlim(-36, 3); ax.set_ylim(0, 0.6)
ax.legend(loc="center left", fontsize=8, bbox_to_anchor=(0.01, 0.47))
ax.text(-35.5, 0.165, "thin lines: mean for patients who never develop sepsis",
        ha="left", va="bottom", fontsize=8, color=INK2)
save(fig, "fig_risk_onset")
n_hours = {r: int((septic & valid_h & (rel == r)).sum()) for r in (-36, -12, 0, 3)}
print("hours per point (septic, t>=9):", n_hours)
