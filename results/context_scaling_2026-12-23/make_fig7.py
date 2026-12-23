#!/usr/bin/env python3
"""fig7 (v2): DSP-side growth vs context and the sparse/dense split of target FlashAttention."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = Path(__file__).resolve().parent
OUT = D.parents[0] / "figures" / "fig7_context_scaling.png"
tags = ["1k", "2k", "4k", "8k", "16k", "32k"]
x = ["1K", "2K", "4K", "8K", "16K", "32K"]
b = {r["bucket"]: [float(r[t]) for t in tags] for r in csv.DictReader(open(D / "scaling_buckets.csv")) if r["bucket"] != "n_decode_graphs"}
fa = {r["tag"]: r for r in csv.DictReader(open(D / "fa_sparse_fallback.csv"))}

plt.rcParams.update({"font.size": 10, "figure.dpi": 150, "axes.grid": True, "grid.alpha": 0.3})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.4, 4.2))

sparse_part = [float(fa[t]["fa_ms_per_step_if_no_fallback"]) for t in tags]
fallback_part = [float(fa[t]["saving_ms_per_step"]) for t in tags]
stack = [
    ("FA (10 target layers), sparse-path share", [v - sparse_part[0] for v in sparse_part], "#2563eb", None),
    ("FA extra cost of dense fallback", fallback_part, "#93c5fd", "//"),
    ("QSA TOP_K+CONT", [v - b["qsa_topk"][0] for v in b["qsa_topk"]], "#f59e0b", None),
    ("QSA mask build / score / TOP_K_MASK / idx", [sum(b[k][i] - b[k][0] for k in ("qsa_mask_build", "qsa_score", "qsa_mask", "qsa_idx_write", "qsa_idx_norm")) for i in range(6)], "#10b981", None),
]
bot = [0.0] * 6
for label, v, color, hatch in stack:
    a1.bar(x, v, bottom=bot, label=label, color=color, hatch=hatch, edgecolor="#1e3a8a" if hatch else None, linewidth=0.3, width=0.62)
    bot = [bot[i] + v[i] for i in range(6)]
tot = [b["DSP_TOTAL"][i] - b["DSP_TOTAL"][0] for i in range(6)]
for i, t in enumerate(tot):
    a1.text(i, bot[i] + 0.25, "%+.1f" % t, ha="center", fontsize=8.5)
a1.set_ylabel("ms / verify step above 1K")
a1.set_title("DSP-side growth vs 1K (all decode graphs)", fontsize=10.5)
a1.legend(fontsize=7.4, loc="upper left")
a1.set_ylim(0, 18)

sp = [float(fa[t]["sparse_ms_mean"]) for t in tags]
fb = [float(fa[t]["fallback_ms_mean"]) if fa[t]["fallback_ms_mean"] else None for t in tags]
mixed = [float(fa[t]["fa_ms_per_step_now"]) / 10 for t in tags]
a2.plot(x, sp, "o-", color="#2563eb", label="sparse path (per layer call)")
xi = [i for i, v in enumerate(fb) if v is not None]
a2.plot([x[i] for i in xi], [fb[i] for i in xi], "s-", color="#dc2626", label="dense fallback (per layer call)")
a2.plot(x, mixed, "^--", color="#7c3aed", label="observed mean")
for i in xi:
    a2.annotate("%.0f%%" % float(fa[tags[i]]["fallback_pct"]), (i, fb[i]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color="#dc2626")
a2.set_ylabel("ms per FA layer call (6 query rows)")
a2.set_title("Target FA: bimodal sparse vs dense fallback (% = fallback rate)", fontsize=10.5)
a2.legend(fontsize=8, loc="upper left")
a2.set_ylim(0, 2.5)
fig.suptitle("Qwen4-35B-A3B Q2_K on SM8975, decode-verify (6 rows, n_max=5): per-op DSP profile 1K..32K", fontsize=10)
fig.tight_layout()
fig.savefig(OUT)
print("wrote", OUT)
