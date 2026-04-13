#!/usr/bin/env python3
"""
Comprehensive BTC-USD comparison:
  Zero-shot | LoRA | ICF Base noPE | ICF Base RoPE | ICF Trained noPE | ICF Trained RoPE
"""
import json, sys, os, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
from pathlib import Path

ROOT    = Path(__file__).parent.parent
RESULTS = ROOT / "results"
OUT     = RESULTS / "slides"
OUT.mkdir(exist_ok=True)

# ── load results ──────────────────────────────────────────────────────────────
c4  = json.loads((RESULTS / "comparison_four/comparison_results.json").read_text())
ra  = json.loads((RESULTS / "rope_ablation_full/results.json").read_text())
det = json.loads((RESULTS / "rope_ablation_full/runs_detail.json").read_text())

# directional accuracy from detail (first-step direction vs last context point)
def dir_acc_from_detail(run_dict):
    wins = run_dict["windows"]
    correct = sum(
        1 for w in wins
        if (np.array(w["pred"])[0] > np.array(w["context"])[-1])
        == (np.array(w["actual"])[0] > np.array(w["context"])[-1])
    )
    return correct / len(wins) if wins else float("nan")

icf_dir = {r["label"]: dir_acc_from_detail(r) for r in det}

# ── consolidated methods table ────────────────────────────────────────────────
#  (Zero-shot & LoRA from comparison_four — same test windows, ~12 windows)
#  (ICF variants from rope_ablation_full — 12 windows, same 80/20 BTC split)
methods = [
    {
        "label":    "Zero-Shot\n(TimesFM)",
        "short":    "Zero-Shot",
        "group":    "baseline",
        "mse":      c4["methods"]["zero_shot"]["mse"] / 1e6,
        "mae":      c4["methods"]["zero_shot"]["mae"],
        "dir_acc":  c4["methods"]["zero_shot"]["dir_acc"] * 100,
        "params":   "0% (frozen)",
        "color":    "#7f7f7f",
    },
    {
        "label":    "LoRA\nFine-Tuned",
        "short":    "LoRA",
        "group":    "lora",
        "mse":      c4["methods"]["lora"]["mse"] / 1e6,
        "mae":      c4["methods"]["lora"]["mae"],
        "dir_acc":  c4["methods"]["lora"]["dir_acc"] * 100,
        "params":   "0.53%",
        "color":    "#9467bd",
    },
    {
        "label":    "ICF Base\n(noPE)",
        "short":    "ICF Base noPE",
        "group":    "icf_base",
        "mse":      ra["ICF Base (noPE)"]["mse"] / 1e6,
        "mae":      ra["ICF Base (noPE)"]["mae"],
        "dir_acc":  icf_dir["ICF Base (noPE)"] * 100,
        "params":   "0% (frozen)",
        "color":    "#d62728",
    },
    {
        "label":    "ICF Base\n(RoPE)",
        "short":    "ICF Base RoPE",
        "group":    "icf_base",
        "mse":      ra["ICF Base (RoPE)"]["mse"] / 1e6,
        "mae":      ra["ICF Base (RoPE)"]["mae"],
        "dir_acc":  icf_dir["ICF Base (RoPE)"] * 100,
        "params":   "0% (frozen)",
        "color":    "#2ca02c",
    },
    {
        "label":    "ICF Trained\n(noPE)",
        "short":    "ICF Tr. noPE",
        "group":    "icf_trained",
        "mse":      ra["ICF Trained (noPE)"]["mse"] / 1e6,
        "mae":      ra["ICF Trained (noPE)"]["mae"],
        "dir_acc":  icf_dir["ICF Trained (noPE)"] * 100,
        "params":   "100% (full FT)",
        "color":    "#ff7f0e",
    },
    {
        "label":    "ICF Trained\n(RoPE)",
        "short":    "ICF Tr. RoPE",
        "group":    "icf_trained",
        "mse":      ra["ICF Trained (RoPE)"]["mse"] / 1e6,
        "mae":      ra["ICF Trained (RoPE)"]["mae"],
        "dir_acc":  icf_dir["ICF Trained (RoPE)"] * 100,
        "params":   "100% (full FT)",
        "color":    "#1f77b4",
    },
]

zs_mse = methods[0]["mse"]
zs_mae = methods[0]["mae"]
for m in methods:
    m["mse_imp"] = (zs_mse - m["mse"]) / zs_mse * 100
    m["mae_imp"] = (zs_mae - m["mae"]) / zs_mae * 100

# ── figure ────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor': 'white', 'axes.facecolor': '#fafafa',
    'axes.edgecolor': '#ccc', 'grid.color': '#e5e5e5',
    'text.color': '#222', 'font.size': 10,
})

fig = plt.figure(figsize=(18, 10), facecolor='white')
fig.suptitle(
    "BTC-USD Comprehensive Forecast Comparison — All Methods\n"
    "TimesFM 2.5 200M  ·  30-day horizon  ·  5-year daily data  ·  80/20 split",
    fontsize=15, fontweight='bold', y=0.99, color='#111',
)

gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.52, wspace=0.38,
                       left=0.06, right=0.97, top=0.90, bottom=0.13)

labels = [m["label"]  for m in methods]
colors = [m["color"]  for m in methods]
x      = np.arange(len(methods))

# ── 1. MSE bar ────────────────────────────────────────────────────────────────
ax0 = fig.add_subplot(gs[0, 0])
bars = ax0.bar(x, [m["mse"] for m in methods], color=colors,
               alpha=0.88, edgecolor='#444', linewidth=0.9, width=0.62)
best_mse = min(methods, key=lambda m: m["mse"])
for bar, m in zip(bars, methods):
    h = bar.get_height()
    star = " ★" if m is best_mse else ""
    col  = "#006400" if m["mse_imp"] > 0 else ("#c00" if m["mse_imp"] < -1 else "#555")
    ax0.text(bar.get_x() + bar.get_width()/2, h + 0.8,
             f"{h:.0f}M{star}", ha='center', va='bottom', fontsize=8, fontweight='bold')
    if m["mse_imp"] != 0:
        ax0.text(bar.get_x() + bar.get_width()/2, h/2,
                 f"{m['mse_imp']:+.1f}%", ha='center', va='center',
                 fontsize=8, color='white', fontweight='bold')
ax0.set_xticks(x); ax0.set_xticklabels(labels, fontsize=8)
ax0.set_ylabel("MSE (millions USD²)"); ax0.set_title("Mean Squared Error ↓", fontweight='bold')
ax0.grid(axis='y', alpha=0.4)

# ── 2. MAE bar ────────────────────────────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, 1])
bars2 = ax1.bar(x, [m["mae"] for m in methods], color=colors,
                alpha=0.88, edgecolor='#444', linewidth=0.9, width=0.62)
best_mae = min(methods, key=lambda m: m["mae"])
for bar, m in zip(bars2, methods):
    h = bar.get_height()
    star = " ★" if m is best_mae else ""
    ax1.text(bar.get_x() + bar.get_width()/2, h + 30,
             f"{h:,.0f}{star}", ha='center', va='bottom', fontsize=8, fontweight='bold')
    if m["mae_imp"] != 0:
        ax1.text(bar.get_x() + bar.get_width()/2, h/2,
                 f"{m['mae_imp']:+.1f}%", ha='center', va='center',
                 fontsize=8, color='white', fontweight='bold')
ax1.set_xticks(x); ax1.set_xticklabels(labels, fontsize=8)
ax1.set_ylabel("MAE (USD)"); ax1.set_title("Mean Absolute Error ↓", fontweight='bold')
ax1.grid(axis='y', alpha=0.4)

# ── 3. % improvement over zero-shot ───────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 2])
imps = [m["mse_imp"] for m in methods]
bar_colors = ["#2ca02c" if v > 0 else "#d62728" if v < -1 else "#aaa" for v in imps]
bars3 = ax2.bar(x, imps, color=bar_colors, alpha=0.85, edgecolor='#444',
                linewidth=0.9, width=0.62)
ax2.axhline(0, color='#555', linewidth=1.2, linestyle='--')
for bar, v in zip(bars3, imps):
    va = 'bottom' if v >= 0 else 'top'
    offset = 0.3 if v >= 0 else -0.3
    ax2.text(bar.get_x() + bar.get_width()/2, v + offset,
             f"{v:+.1f}%", ha='center', va=va, fontsize=9, fontweight='bold')
ax2.set_xticks(x); ax2.set_xticklabels(labels, fontsize=8)
ax2.set_ylabel("MSE Improvement vs Zero-Shot (%)")
ax2.set_title("MSE Δ vs Zero-Shot Baseline ↑", fontweight='bold')
ax2.grid(axis='y', alpha=0.4)

# ── 4. Dir accuracy ───────────────────────────────────────────────────────────
ax3 = fig.add_subplot(gs[1, 0])
dir_vals = [m["dir_acc"] for m in methods]
bars4 = ax3.bar(x, dir_vals, color=colors, alpha=0.85, edgecolor='#444',
                linewidth=0.9, width=0.62)
ax3.axhline(50, color='#888', linestyle='--', linewidth=1.3, label='Random (50%)')
ax3.set_ylim(0, 70)
for bar, v in zip(bars4, dir_vals):
    ax3.text(bar.get_x() + bar.get_width()/2, v + 0.5,
             f"{v:.0f}%", ha='center', va='bottom', fontsize=9, fontweight='bold')
ax3.set_xticks(x); ax3.set_xticklabels(labels, fontsize=8)
ax3.set_ylabel("Directional Accuracy (%)")
ax3.set_title("Directional Accuracy\n(next-step direction, ★ note: ICF = 12 windows)",
              fontweight='bold', fontsize=10)
ax3.legend(fontsize=9); ax3.grid(axis='y', alpha=0.4)

# ── 5. Radar / spider chart ───────────────────────────────────────────────────
ax4 = fig.add_subplot(gs[1, 1], polar=True)
cats      = ["Low MSE", "Low MAE", "Dir Acc", "Param\nEfficiency"]
n_cats    = len(cats)
angles    = np.linspace(0, 2 * np.pi, n_cats, endpoint=False).tolist()
angles   += angles[:1]

# Normalize each metric to 0-1 (1 = best)
all_mse  = [m["mse"]     for m in methods]
all_mae  = [m["mae"]     for m in methods]
all_dir  = [m["dir_acc"] for m in methods]
# param efficiency: 0%=best for base models, 0.53%=middle, 100%=worst
param_eff = {"0% (frozen)": 1.0, "0.53%": 0.75, "100% (full FT)": 0.4}

def norm_inv(vals):   # lower is better → invert
    mn, mx = min(vals), max(vals)
    return [(mx - v) / (mx - mn + 1e-9) for v in vals]
def norm_fwd(vals):   # higher is better
    mn, mx = min(vals), max(vals)
    return [(v - mn) / (mx - mn + 1e-9) for v in vals]

scores_mse  = norm_inv(all_mse)
scores_mae  = norm_inv(all_mae)
scores_dir  = norm_fwd(all_dir)
scores_par  = [param_eff[m["params"]] for m in methods]

for i, m in enumerate(methods):
    vals = [scores_mse[i], scores_mae[i], scores_dir[i], scores_par[i]]
    vals += vals[:1]
    ax4.plot(angles, vals, color=m["color"], linewidth=2, alpha=0.85, label=m["short"])
    ax4.fill(angles, vals, color=m["color"], alpha=0.07)

ax4.set_xticks(angles[:-1])
ax4.set_xticklabels(cats, fontsize=9)
ax4.set_ylim(0, 1)
ax4.set_yticks([0.25, 0.5, 0.75, 1.0])
ax4.set_yticklabels(["0.25","0.5","0.75","1.0"], fontsize=7)
ax4.set_title("Normalised Score Radar\n(outer = better)", fontweight='bold',
              pad=15, fontsize=10)
ax4.legend(fontsize=7.5, loc='upper right', bbox_to_anchor=(1.35, 1.15),
           frameon=True, edgecolor='#ccc')

# ── 6. Summary table ─────────────────────────────────────────────────────────
ax5 = fig.add_subplot(gs[1, 2])
ax5.axis('off')

col_labels = ["Method", "MSE (M)", "MAE", "Dir%", "vs ZS", "Params"]
rows = []
for m in methods:
    rows.append([
        m["short"],
        f"{m['mse']:.0f}",
        f"{m['mae']:,.0f}",
        f"{m['dir_acc']:.0f}%",
        f"{m['mse_imp']:+.1f}%",
        m["params"],
    ])

tbl = ax5.table(
    cellText=rows, colLabels=col_labels,
    cellLoc='center', loc='center',
    bbox=[0, 0, 1, 1],
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(9)

# Style header
for j in range(len(col_labels)):
    tbl[(0, j)].set_facecolor('#333')
    tbl[(0, j)].set_text_props(color='white', fontweight='bold')

# Color rows by group + highlight best
for i, m in enumerate(methods):
    row_idx = i + 1
    bg = {'baseline': '#f5f5f5', 'lora': '#ede7f6',
          'icf_base': '#e8f5e9', 'icf_trained': '#e3f2fd'}[m['group']]
    for j in range(len(col_labels)):
        tbl[(row_idx, j)].set_facecolor(bg)

# Best MSE row bold
best_row = methods.index(min(methods, key=lambda m: m["mse"])) + 1
for j in range(len(col_labels)):
    tbl[(best_row, j)].set_text_props(fontweight='bold')
    tbl[(best_row, 1)].set_text_props(color='#006400', fontweight='bold')

ax5.set_title("Summary Table  (★ = best MSE)", fontweight='bold', fontsize=11, pad=10)

out = OUT / "crypto_big_comparison.png"
plt.savefig(out, dpi=210, bbox_inches='tight')
plt.close()
print(f"Saved: {out}")
