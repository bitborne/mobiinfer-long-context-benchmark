import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = "/root/.codebuddy/artifact/2f8a7d30-9c21-4f0b-1da1-dd727aef1000/s6"
tags = ["1k", "2k", "4k", "8k", "16k", "32k"]
x = ["1K", "2K", "4K", "8K", "16K", "32K"]

rows = list(csv.DictReader(open(f"{D}/scaling_buckets.csv")))
b = {r["bucket"]: [float(r[t]) for t in tags] for r in rows}

plt.rcParams.update({"font.size": 10, "figure.dpi": 150, "axes.grid": True, "grid.alpha": 0.3})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.2, 4.1))

# panel 1: growth vs 1K, stacked
buckets = [
    ("fa_256_full", "FullAttention 256-dim over full KV (10 layers)", "#2563eb"),
    ("qsa_topk", "QSA indexer TOP_K+CONT (10 layers)", "#f59e0b"),
    ("qsa_mask_build", "QSA mask build ADD+GET_ROWS...", "#10b981"),
    ("qsa_score", "QSA indexer score q·k RELU", "#ef4444"),
    ("qsa_mask", "QSA TOP_K_MASK", "#8b5cf6"),
    ("qsa_idx_write", "indexer k norm/ROPE/write", "#64748b"),
    ("qsa_idx_norm", "indexer cache read/norm", "#94a3b8"),
    ("kv_write", "KV cache SET_ROWS", "#0ea5e9"),
]
bot = [0.0] * len(tags)
for key, label, color in buckets:
    v = [b[key][i] - b[key][0] for i in range(len(tags))]
    a1.bar(x, v, bottom=bot, label=label, color=color, width=0.62)
    bot = [bot[i] + v[i] for i in range(len(tags))]
for i, tot in enumerate(bot):
    a1.text(i, tot + 0.15, "%.1f" % tot, ha="center", fontsize=8.5)

a2.plot(x, b["fa_256_full"], "o-", label="FA 256-dim (10 layers, full KV)", color="#2563eb")
a2.plot(x, b["fa_128_topk"], "s-", label="FA 128-dim (5 layers, 2304 top-k)", color="#0ea5e9")
a2.plot(x, b["qsa_topk"], "^-", label="QSA top-k", color="#f59e0b")
a2.plot(x, [b["fa_256_full"][i] + b["qsa_topk"][i] for i in range(len(tags))], "o--", label="FA256 + top-k", color="#7c3aed")
for i in (0, 5):
    a2.annotate("%.2f" % b["fa_256_full"][i], (i, b["fa_256_full"][i]), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8)
    a2.annotate("%.2f" % b["fa_128_topk"][i], (i, b["fa_128_topk"][i]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)

a1.set_ylabel("ms / verify step above 1K baseline")
a1.set_title("DSP-side growth vs context (ms per verify step)", fontsize=10.5)
a1.legend(fontsize=6.9, loc="upper left", framealpha=0.92)
a1.set_ylim(0, 13.2)
a2.set_ylabel("ms / verify step")
a2.set_title("Two FA regimes: 10 layers scan full KV, 5 stay at 2304", fontsize=10.5)
a2.legend(fontsize=7.6, loc="upper left")
a2.set_ylim(0, 13.2)
fig.suptitle("Qwen4-35B-A3B Q2_K on SM8975, decode-verify (6 rows): per-op DSP profile at 1K..32K (same build, n_max=5)", fontsize=10)
fig.tight_layout()
fig.savefig(f"{D}/fig7_context_scaling.png")
print("ok")
