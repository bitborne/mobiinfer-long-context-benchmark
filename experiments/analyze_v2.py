#!/usr/bin/env python3
"""Derive summary CSV/JSON and figures from raw QDC measurements."""
import collections, csv, json, os, statistics
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = str(Path(__file__).resolve().parents[1] / "results")
os.makedirs(f"{BASE}/figures", exist_ok=True)
TAGS = ["1k", "2k", "4k", "8k", "16k", "32k"]
LABEL = {"1k": "~1K", "2k": "~2K", "4k": "~4K", "8k": "~8K", "16k": "~16K", "32k": "~32K"}
COLORS = ["#2563eb", "#0ea5e9", "#10b981", "#f59e0b", "#ef4444", "#7c3aed"]

# ---------- baseline summary ----------
rows = [json.loads(l) for l in open(f"{BASE}/baseline_v2.jsonl") if l.strip()]
by_tag = collections.defaultdict(list)
for r in rows:
    if r.get("rep", 0) >= 0:
        by_tag[r["tag"]].append(r)
ttft = collections.defaultdict(list)
if os.path.exists(f"{BASE}/ttft_v2.jsonl"):
    for l in open(f"{BASE}/ttft_v2.jsonl"):
        r = json.loads(l); ttft[r["tag"]].append(r["ttft_s"])

summary = []
for tag in TAGS:
    rs = by_tag[tag]
    if not rs: continue
    def med(k):
        v = [r[k] for r in rs if r.get(k) is not None]
        return statistics.median(v) if v else None
    summary.append({
        "tag": tag, "prompt_n": rs[0]["prompt_n"], "n_reps": len(rs),
        "ttft_s_measured": round(statistics.mean(ttft[tag]), 3) if ttft.get(tag) else None,
        "prefill_ms": round(med("prompt_ms"), 1),
        "prefill_tps": round(med("prefill_tps"), 1),
        "decode_tps": round(med("decode_tps"), 2),
        "draft_accept": round(med("draft_accept"), 3),
        "ms_per_step": round(med("ms_per_step"), 1),
        "predicted_ms": round(med("predicted_ms"), 1),
        "draft_n": med("draft_n"),
    })
with open(f"{BASE}/summary_baseline_v2.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0].keys())); w.writeheader(); w.writerows(summary)
print("BASELINE SUMMARY")
for s in summary: print(s)

# ---------- profile breakdown ----------
PROF = {
    "1k":  ("prof_1k.txt", 2482.3, 17, 976),
    "2k":  ("prof_2k.txt", 3623.2, 10, 2024),
    "4k":  ("prof_4k.txt", 6585.5, 13, 4124),
    "16k": ("prof_16k.txt", 22016.5, 20, 15834),
    "32k": ("prof_32k.txt", 83894.8, 16, 33727),
}
CATS = {
    "MoE_expert": ["MUL_MAT_ID_SLAB_NX","SWIGLU+MUL_MAT_ID_SLAB_N","MUL_MAT_ID_CHUNKS","MUL_MAT_ID_CHUNKS_NX","MUL_MAT_ID_SLAB_N","SWIGLU"],
    "FullAttn_FA": ["FLASH_ATTN_EXT"],
    "QSA_indexer_topk_mask": ["TOP_K+CONT","TOP_K_MASK","ADD+GET_ROWS+CONT+CPY+ADD","ADD+CONT+MUL_MAT+RELU+CONT+ADD","SOFT_MAX+TOP_K+GET_ROWS+SUM_ROWS+CLAMP+DIV","TOP_K"],
    "GDN_linear_attn": ["GATED_DELTA_NET+L2_NORM+L2_NORM+CPY+CPY","GATED_DELTA_NET+L2_NORM+L2_NORM+CPY","CONCAT+SSM_CONV+SILU+CONT+CPY+CONT+CPY+CONT+CPY+CONT+CPY+CONT+CPY+CONT+CPY+CONT+CPY","CONCAT+SSM_CONV+SILU+CONT+CPY+CONT+CPY+CONT+CPY+CONT+CPY+CONT+CPY","CONCAT+SSM_CONV+SILU","GDN_GATE_PREP"],
    "KV_Q8_hadamard": ["MUL_MAT_HADAMARD"],
}
prof_rows = []
ops_cache = {}
for tag, (fn, pms, steps, ptoks) in PROF.items():
    import gzip
    src = next((c for c in (f"{BASE}/traces/{fn}", f"{BASE}/{fn}") if os.path.exists(c)), None)
    if src is None and os.path.exists(f"{BASE}/traces/{fn}.gz"):
        lines = gzip.open(f"{BASE}/traces/{fn}.gz", "rt").read().splitlines()
    else:
        lines = open(src).read().splitlines()
    ops = []
    for ln in lines:
        p = ln.split("\t")
        if len(p) < 3: continue
        f = p[2].split("|")
        ops.append((int(p[0]), int(p[1]), f[0], f[2] if len(f) > 2 else ""))
    ops_cache[tag] = (ops, pms, steps)
    t0 = ops[0][0]; dec = [o for o in ops if o[0] >= t0 + pms]
    agg = collections.defaultdict(int)
    for ms, u, n, d in dec: agg[n] += u
    row = {"tag": tag, "context_tokens": ptoks, "profile_steps": steps}
    used = 0
    for c, names in CATS.items():
        v = sum(agg.get(n, 0) for n in names) / 1000.0 / steps
        row[c] = round(v, 3); used += v
    total = sum(o[1] for o in dec) / 1000.0 / steps
    row["Dense_HC_norm_misc"] = round(total - used, 3)
    row["DSP_total_ms_per_step"] = round(total, 2)
    # attention dims and fa time
    fa = [o for o in dec if o[2] == "FLASH_ATTN_EXT"]
    row["FA_op_count_per_step"] = round(len(fa) / steps, 2)
    row["FA_dims_sample"] = fa[0][3][:120] if fa else ""
    row["FA_ms_per_step"] = round(sum(o[1] for o in fa) / 1000.0 / steps, 3)
    row["QSA_topk_ms_per_step"] = round(agg.get("TOP_K+CONT", 0) / 1000.0 / steps, 3)
    prof_rows.append(row)
with open(f"{BASE}/profile_breakdown.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(prof_rows[0].keys())); w.writeheader(); w.writerows(prof_rows)
print("\nPROFILE BREAKDOWN")
for r in prof_rows: print(r)

# ---------- ATTENTION scaling / KV math ----------
# Model: 10 full-attn layers, head_count_kv=2, key/value len=256 => 1024 elems K + 1024 elems V / token / layer
KV_F16_B_PER_TOK = 10 * (2 * 256 + 2 * 256) * 2   # 20480
KV_Q8_B_PER_TOK  = 10 * 2 * ((512 // 32) * 34)  # 10 layers * (544B K + 544B V) = 10880 B/token
IDX_F16_B_PER_TOK = 10 * 128 * 2
IDX_Q8_B_PER_TOK  = 10 * (128 // 32) * 34
dims = {"1k": 1024, "2k": 2048, "4k": 4352, "16k": 15872, "32k": 33792}
att = []
for r in prof_rows:
    tag = r["tag"]; n_kv = dims[tag]
    q8 = tag in ("16k", "32k")
    kv_b = KV_Q8_B_PER_TOK if q8 else KV_F16_B_PER_TOK
    idx_b = IDX_Q8_B_PER_TOK if q8 else IDX_F16_B_PER_TOK
    fa_ms = r["FA_ms_per_step"]
    att.append({
        "tag": tag, "context_tokens": r["context_tokens"], "n_kv_dim": n_kv,
        "kv_type": "Q8_0" if q8 else "F16",
        "kv_cache_MiB_at_request": round(n_kv * (kv_b + idx_b) / 1048576.0, 1),
        "FA_ms_per_step": fa_ms,
        "FA_dense_equiv_KV_MiB_per_step": round(n_kv * kv_b / 1048576.0, 1),
        "FA_dense_equiv_GBps": round(n_kv * kv_b / (fa_ms * 1e6), 1),
        "QSA_topk_mask_ms": round(r["QSA_indexer_topk_mask"], 3),
        "QSA_topk_cont_ms": round(r["QSA_topk_ms_per_step"], 3),
    })
with open(f"{BASE}/attention_scaling.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(att[0].keys())); w.writeheader(); w.writerows(att)
print("\nATTENTION SCALING")
for a in att: print(a)

# ---------- figures ----------
plt.rcParams.update({"font.size": 10, "figure.dpi": 150, "axes.grid": True, "grid.alpha": 0.3})
xs = list(range(len(TAGS)))
labels = [LABEL[t] for t in TAGS]

# Fig 1: TTFT / prefill / decode (two panels)
fig, (axa, axb) = plt.subplots(1, 2, figsize=(10.5, 4.0))
smap = {s["tag"]: s for s in summary}
pref = [smap[t]["prefill_tps"] for t in TAGS]
dec = [smap[t]["decode_tps"] for t in TAGS]
ms = [smap[t]["ms_per_step"] for t in TAGS]
axa.plot(xs, pref, "o-", color="#2563eb", label="Prefill tok/s")
axa.set_xticks(xs); axa.set_xticklabels(labels); axa.set_ylabel("Prefill tok/s"); axa.set_ylim(0, 950)
axa2 = axa.twinx()
tt_x = [i for i, t in enumerate(TAGS) if smap[t]["ttft_s_measured"]]
tt_v = [smap[t]["ttft_s_measured"] for t in TAGS if smap[t]["ttft_s_measured"]]
axa2.plot(tt_x, tt_v, "s--", color="#7c3aed", label="TTFT (s, measured 1K-4K)")
axa2.set_ylabel("TTFT (s)"); axa2.set_ylim(0, 7); axa2.grid(False)
h1, l1 = axa.get_legend_handles_labels(); h2, l2 = axa2.get_legend_handles_labels()
axa.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="lower left")
axa.set_title("Prefill throughput & TTFT")
axb.plot(xs, dec, "o-", color="#10b981", label="Decode tok/s (128-tok request avg)")
axb.set_xticks(xs); axb.set_xticklabels(labels); axb.set_ylabel("Decode tok/s"); axb.set_ylim(0, 40)
axb2 = axb.twinx(); axb2.plot(xs, ms, "^--", color="#ef4444", label="Avg ms per verify step")
axb2.set_ylabel("ms per verify step"); axb2.set_ylim(60, 120); axb2.grid(False)
h1, l1 = axb.get_legend_handles_labels(); h2, l2 = axb2.get_legend_handles_labels()
axb.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="lower left")
axb.set_title("Decode throughput & avg step cost")
fig.suptitle("Qwen4-35B-A3B Q2_K on SM8975 (16GB, Hexagon v85): baseline vs context length", fontsize=10)
fig.tight_layout(); fig.savefig(f"{BASE}/figures/fig1_baseline.png"); plt.close(fig)

# Fig 2: stacked DSP breakdown per step
fig, ax = plt.subplots(figsize=(7.2, 4.2))
keys = ["MoE_expert", "Dense_HC_norm_misc", "GDN_linear_attn", "FullAttn_FA", "QSA_indexer_topk_mask", "KV_Q8_hadamard"]
nice = ["MoE expert compute (DSP)", "Dense / HC / norm / misc", "GDN linear-attn", "Full-attn FA (KV scan)", "QSA indexer/top-k/mask", "Q8 KV Hadamard"]
ptags = [r["tag"] for r in prof_rows]
px = list(range(len(ptags)))
bottom = [0] * len(ptags)
cmap = ["#94a3b8", "#60a5fa", "#34d399", "#f97316", "#dc2626", "#a855f7"]
for k, name, c in zip(keys, nice, cmap):
    vals = [next(r[k] for r in prof_rows if r["tag"] == t) for t in ptags]
    ax.bar(px, vals, bottom=bottom, label=name, color=c, width=0.62)
    bottom = [a + b for a, b in zip(bottom, vals)]
for i, t in enumerate(ptags):
    ax.text(i, bottom[i] + 1.2, f"{bottom[i]:.1f} ms", ha="center", fontsize=8)
ax.set_xticks(px); ax.set_xticklabels([LABEL[t] for t in ptags])
ax.set_ylabel("HTP DSP op time per decode step (ms)")
ax.set_title("Per-decode-step DSP breakdown (profile-op aggregation, 32-token runs)")
ax.legend(fontsize=7, ncol=2, loc="upper left")
ax.set_ylim(0, max(bottom) + 12)
fig.tight_layout(); fig.savefig(f"{BASE}/figures/fig2_step_breakdown.png"); plt.close(fig)

# Fig 3: attention scaling
fig, ax = plt.subplots(figsize=(7.2, 3.8))
atags = [a["tag"] for a in att]
ax.plot([a["n_kv_dim"] / 1024 for a in att], [a["FA_ms_per_step"] for a in att], "o-", color="#dc2626", label="FLASH_ATTN_EXT ms/step")
ax.plot([a["n_kv_dim"] / 1024 for a in att], [a["QSA_topk_mask_ms"] for a in att], "s-", color="#f97316", label="QSA indexer/top-k/mask total ms/step")
for a in att:
    ax.annotate(f"{LABEL[a['tag']]}", (a["n_kv_dim"] / 1024, a["FA_ms_per_step"]), textcoords="offset points",
                xytext=(-12, 4), ha="center", fontsize=8)
ax.set_xlabel("KV length scanned by attention (k tokens, padded cells)")
ax.set_ylabel("ms per decode step")
ax.set_title("Attention KV scan and QSA indexer cost vs context length", fontsize=10)
ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{BASE}/figures/fig3_attention_scaling.png"); plt.close(fig)

# Fig 4: decode speed vs acceptance & ms/step
fig, ax = plt.subplots(figsize=(7.2, 3.8))
acc = [smap[t]["draft_accept"] * 100 for t in TAGS]
tps_step = [1 + 5 * (smap[t]["draft_accept"]) for t in TAGS]
ax.plot(xs, dec, "o-", color="#10b981", label="Decode tok/s (measured)")
ax.plot(xs, tps_step, "d-", color="#0ea5e9", label="Tokens per verify step = 1 + 5*p_acc")
ax.set_xticks(xs); ax.set_xticklabels(labels); ax.set_ylabel("Decode tok/s / tokens per step"); ax.set_ylim(0, 40)
ax2 = ax.twinx(); ax2.plot(xs, ms, "^--", color="#ef4444", label="Avg ms per step"); ax2.set_ylabel("ms / step"); ax2.set_ylim(60, 120); ax2.grid(False)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="center left")
ax.set_title("Decode speed: DFlash2 acceptance (tokens/step) vs context-dependent step cost", fontsize=10)
fig.tight_layout(); fig.savefig(f"{BASE}/figures/fig4_acceptance_vs_step.png"); plt.close(fig)
print("figures written")
