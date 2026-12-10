"""Figures 1-3: workflow, architecture, windowing/labelling schematic."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from figstyle import *


def box(ax, x, y, w, h, text, fc=LIGHT_GREY, ec=AXIS, fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color=INK, linespacing=1.25)


def arrow(ax, p, q, color=INK2, style="-|>"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=11, lw=1.1, color=color,
                                 shrinkA=0, shrinkB=0))


def blank(figsize, xlim, ylim):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.axis("off")
    return fig, ax


# ---------------- Figure 1: workflow ----------------
fig, ax = blank((7.2, 6.4), (0, 10), (0, 11.4))
W, X = 6.4, 1.8
steps = [
    ("Data: PhysioNet/CinC Challenge 2019\n40,336 ICU patients, hourly records, two hospitals", LIGHT_BLUE),
    ("Preprocessing\nforward-fill · drop sparse variables · Shock Index\nscaling · MICE imputation (fitted on training set)", LIGHT_GREY),
    ("Patient-level split (70 / 15 / 15 %)\n10-hour windows · label = onset within next 0–12 h", LIGHT_GREY),
    ("Audit of the reference implementation\nthree code defects fixed · zero-padding label leakage removed", LIGHT_ORANGE),
    ("Models (3 random seeds each)\nLSTM-GAT · Transformer-GAT · ensemble\nablations: no graph (MLP head) · no feature edges", LIGHT_BLUE),
    ("Evaluation\nAUROC · AUPRC · F1 · calibration · PhysioNet utility\npatient-level bootstrap 95% CI · paired comparisons", LIGHT_GREY),
]
h, gap = 1.35, 0.5
y = 11.4 - h - 0.1
for i, (t, c) in enumerate(steps):
    box(ax, X, y, W, h, t, fc=c)
    if i < len(steps) - 1:
        arrow(ax, (X + W / 2, y), (X + W / 2, y - gap))
    y -= h + gap
save(fig, "fig_workflow")

# ---------------- Figure 2: architecture ----------------
fig, ax = blank((7.4, 3.9), (0, 15), (0, 7.2))
box(ax, 0.1, 2.5, 2.2, 2.2, "Input window\n10 hours ×\n28 features", fc=LIGHT_BLUE)
box(ax, 3.1, 4.1, 3.0, 1.9, "Transformer encoder\n2 layers, 4 heads,\nposition embedding", fc=LIGHT_GREY)
box(ax, 3.1, 1.2, 3.0, 1.9, "LSTM encoder\n2 layers, 64 units\n(baseline)", fc=LIGHT_GREY)
ax.text(4.6, 3.6, "or", ha="center", va="center", fontsize=9, color=INK2, style="italic")
box(ax, 6.9, 2.7, 1.9, 1.8, "Linear\n64 → 28\nnode values", fc=LIGHT_GREY)
box(ax, 9.6, 2.2, 2.7, 2.8, "Feature graph\n28 nodes\n2 GAT layers\n(attention between\nfeatures)", fc=LIGHT_ORANGE)
box(ax, 13.0, 2.7, 1.9, 1.8, "Mean pool\n→ linear\n→ sigmoid", fc=LIGHT_GREY)
arrow(ax, (2.3, 4.0), (3.1, 5.0)); arrow(ax, (2.3, 3.2), (3.1, 2.2))
arrow(ax, (6.1, 5.0), (6.9, 3.9)); arrow(ax, (6.1, 2.2), (6.9, 3.3))
arrow(ax, (8.8, 3.6), (9.6, 3.6)); arrow(ax, (12.3, 3.6), (13.0, 3.6))
ax.text(13.95, 2.3, "P(sepsis within 12 h)", ha="center", va="top", fontsize=9, color=INK)
ax.text(10.95, 1.85, "ablations: MLP head (no graph),\nGAT with no feature edges", ha="center", va="top",
        fontsize=8.5, color=INK2, style="italic")
ax.text(4.6, 6.45, "Temporal encoder", ha="center", fontsize=9.5, fontweight="bold")
ax.text(10.95, 6.45, "Feature-interaction head", ha="center", fontsize=9.5, fontweight="bold")
save(fig, "fig_architecture")

# ---------------- Figure 3: windowing and labelling ----------------
fig, ax = blank((7.4, 5.8), (-3, 46), (-1.0, 14.0))
T0 = 0


def timeline(y, label, end, title_dy=1.55):
    ax.plot([T0, end], [y, y], color=AXIS, lw=1.2)
    for t in range(0, end + 1, 2):
        ax.plot([t, t], [y - 0.12, y + 0.12], color=AXIS, lw=0.8)
    ax.text(-2.6, y + title_dy, label, ha="left", va="center", fontsize=9.5, fontweight="bold")


def win(y, s, e, fc, ec, lab=None, dy=0.0):
    ax.add_patch(Rectangle((s, y + 0.3 + dy), e - s, 0.5, fc=fc, ec=ec, lw=0.9))
    if lab:
        ax.text((s + e) / 2, y + 0.55 + dy, lab, ha="center", va="center", fontsize=7.5, color=INK)


# (a) non-septic
ya = 11.7
timeline(ya, "(a) Patient without sepsis: non-overlapping 10-hour windows, all negative", 40)
for s in (0, 10, 20, 30):
    win(ya, s, s + 10, LIGHT_GREY, INK2, "negative")
ax.text(41, ya, "time (h)", ha="left", va="center", fontsize=8, color=INK2)
# (b) septic: exact output of the windowing code for a 36-hour stay with onset at hour 33
yb = 4.3
ONSET, END = 33, 36
timeline(yb, "(b) Patient who develops sepsis (onset at hour 33): sliding windows near onset", END, title_dy=5.75)
for s in (0, 10):
    win(yb, s, s + 10, LIGHT_GREY, INK2, "negative")
for k, e in enumerate(range(21, 34, 3)):          # windows ending at hours 21, 24, 27, 30, 33
    win(yb, e - 10, e, LIGHT_ORANGE, ORANGE, "positive" if k == 4 else None, dy=0.66 * (k + 1))
win(yb, 26, 36, LIGHT_GREY, INK2, "negative", dy=0.66 * 6)   # one of the 3 windows ending after onset
ax.text(10.5, yb + 2.75, "13 windows ending 0–12 h before\nonset are positive (one per hour;\nevery third window drawn)",
        ha="right", va="center", fontsize=8, color=INK)
ax.text(36.6, yb + 0.66 * 6 + 0.55, "3 windows ending\nafter onset: negative", ha="left", va="center", fontsize=8, color=INK)
ax.plot([ONSET, ONSET], [yb - 1.0, yb + 5.0], color=ORANGE, lw=1.4, ls="--")
ax.text(ONSET + 0.6, yb - 0.75, "sepsis onset (t$_{sepsis}$)", ha="left", va="center", fontsize=8.5, color=INK)
ax.annotate("", xy=(21, yb - 0.5), xytext=(33, yb - 0.5), arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.9))
ax.text(27, yb - 0.95, "12-hour prediction horizon", ha="center", va="center", fontsize=8, color=INK2)
# (c) padding
yc = 0.2
timeline(yc, "(c) Early onset in the reference code: missing hours zero-padded (source of leakage)", 14)
ax.add_patch(Rectangle((0, yc + 0.3), 4, 0.5, fc="white", ec=INK2, lw=0.9, hatch="////"))
ax.add_patch(Rectangle((4, yc + 0.3), 6, 0.5, fc=LIGHT_ORANGE, ec=ORANGE, lw=0.9))
ax.text(2, yc + 0.55, "zeros", ha="center", va="center", fontsize=7.5, bbox=dict(fc="white", ec="none", pad=0.6))
ax.text(7, yc + 0.55, "6 real hours", ha="center", va="center", fontsize=7.5)
ax.text(15, yc + 0.5, "91% of padded training windows are positive; such windows are\n"
        "excluded from training and evaluation in the corrected protocol",
        ha="left", va="center", fontsize=8, color=INK)
save(fig, "fig_windowing")
