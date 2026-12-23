import json, statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

R = Path("/workspace/mobiinfer-long-context-benchmark/results")
plt.rcParams.update({"font.size": 10, "figure.dpi": 150, "axes.grid": True, "grid.alpha": 0.3})

# ---------- fig5: DDTree vs chain ----------
def rd(fn, keep):
    rows=[json.loads(l) for l in open(fn) if l.strip()]
    return [r for r in rows if r.get("rep",0)>=0 and keep(r)]
c32 = rd(R/"followup_2026-12-23/ab_ddtree_32k.jsonl", lambda r: r["mode"]=="chain_n5")
d32 = rd(R/"followup_2026-12-23/ab_ddtree_32k.jsonl", lambda r: r["mode"]=="ddtree_n8")
c16 = rd(R/"followup_2026-12-23/ab_ddtree_16k.jsonl", lambda r: r["mode"]=="chain_n5")
d16 = rd(R/"followup_2026-12-23/ab_ddtree_16k.jsonl", lambda r: r["mode"].startswith("ddtree"))
d4  = rd(R/"followup_2026-12-23/sweep_4k_ddtree.jsonl", lambda r: r["mode"]=="ddtree" and r["n_max"]==8)
c4n = rd(R/"followup_2026-12-23/sweep_4k_nmax.jsonl", lambda r: r["tag"]=="4k_n5")

def ms(v): return st.mean(x["ms_per_step"] for x in v)
def tps(v): return st.median(x["decode_tps"] for x in v)
def tks(v): return st.median(x["tokens_per_step"] for x in v)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
labels = ["32K", "16K", "4K"]
chain_tps = [tps(c32), tps(c16), tps(c4n)]
dd_tps    = [tps(d32), tps(d16), tps(d4)]
chain_tks = [tks(c32), tks(c16), tks(c4n)]
dd_tks    = [tks(d32), tks(d16), tks(d4)]
x = range(len(labels)); w = 0.36
for ax, cv, dv, ylab, fmt in ((a1, chain_tps, dd_tps, "Decode tok/s", "%.1f"),
                              (a2, chain_tks, dd_tks, "tokens / verify step", "%.2f")):
    b1 = ax.bar([i-w/2 for i in x], cv, w, label="chain n_max=5", color="#94a3b8")
    b2 = ax.bar([i+w/2 for i in x], dv, w, label="DDTree n_max=8", color="#2563eb")
    ax.set_xticks(list(x)); ax.set_xticklabels(labels)
    ax.set_ylabel(ylab)
    top = max(max(cv), max(dv))
    ax.set_ylim(0, top*1.18)
    for b, v in list(zip(b1, cv)) + list(zip(b2, dv)):
        ax.text(b.get_x()+b.get_width()/2, v+top*0.02, fmt % v, ha="center", fontsize=8)
    for i in range(len(labels)):
        pct = 100*(dv[i]/cv[i]-1)
        ax.text(i, max(cv[i], dv[i])+top*0.11, f"{pct:+.0f}%", ha="center", fontsize=8.5,
                color="#15803d" if pct>3 else "#b45309")
    ax.legend(fontsize=8, loc="upper right")
a1.set_title("Decode speed", fontsize=10)
a2.set_title("Output per verify step", fontsize=10)
fig.suptitle("Qwen4-35B-A3B Q2_K on SM8975: chain vs DDTree verification (interleaved runs, median)", fontsize=10)
fig.tight_layout(); fig.savefig(R/"figures/fig5_ddtree.png"); plt.close(fig)

# ---------- fig6: adaptive-lookahead saved-share PR ----------
def load(fn):
    return [json.loads(l) for l in open(R/"lookahead_pr_2026-12-23"/fn) if l.strip() and json.loads(l).get("rep",0)>=0]
pairs = {}
for ctx in ("32k","4k"):
    rows = load(f"ab_final_{ctx}.jsonl")
    b = sorted([r for r in rows if r["mode"]=="base"], key=lambda r: r["rep"])
    p = sorted([r for r in rows if r["mode"]=="pr"], key=lambda r: r["rep"])
    pairs[ctx] = (b, p)

fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(11.5, 3.9),
                                 gridspec_kw={"width_ratios":[1.15, 1.0, 1.0]})
# panel 1: paired ms/step
for xi, ctx in enumerate(("32k","4k")):
    b, p = pairs[ctx]
    for i,(rb,rp) in enumerate(zip(b,p)):
        off = (i - (len(b)-1)/2)*0.16
        a1.plot([xi-0.18+off*0.5, xi+0.18+off*0.5], [rb["ms_per_step"], rp["ms_per_step"]],
                color="#94a3b8", lw=1.2, zorder=1)
        a1.scatter([xi-0.18+off*0.5], [rb["ms_per_step"]], color="#64748b", s=22, zorder=2)
        a1.scatter([xi+0.18+off*0.5], [rp["ms_per_step"]], color="#2563eb", s=22, zorder=2)
    a1.hlines(ms(b), xi-0.32, xi, color="#64748b", lw=2)
    a1.hlines(ms(p), xi, xi+0.32, color="#2563eb", lw=2)
    a1.text(xi, max(ms(b), ms(p))+3.2, f"{100*(ms(b)/ms(p)-1):+.1f}%", ha="center", fontsize=9, color="#15803d")
a1.set_xticks([0,1]); a1.set_xticklabels(["32K","4K"])
a1.set_ylabel("ms / verify step"); a1.set_ylim(66, 86)
a1.scatter([], [], color="#64748b", label="stock v0.5.7"); a1.scatter([], [], color="#2563eb", label="patched policy")
a1.legend(fontsize=8, loc="lower left"); a1.set_title("Paired step time (bars = group mean)", fontsize=10)

# panel 2/3: per-step MoE counters from sw_fin logs
import re
def moe_mean(path, n=48):
    rows=[]
    for line in open(path, errors="ignore"):
        m = re.search(r"\[moe-ssd\] (prefill|decode) #(\d+) tok=(\d+)", line)
        if not m or int(m.group(3)) != 6: continue
        ks = dict(re.findall(r"(\w+)=(-?[\d.]+)", line))
        if ks.get("span") == "1": rows.append(ks)
    seg = rows[-n:]
    return {k: st.mean(float(x.get(k, 0)) for x in seg) for k in ("miss","pmgmt","pfread")}
for ctx, fn_b, fn_p in (("32k","sw_fin_32k_base_0.log","sw_fin_32k_pr_0.log"),
                        ("4k","sw_fin_4k_base_0.log","sw_fin_4k_pr_0.log")):
    mb = moe_mean(R/"lookahead_pr_2026-12-23"/fn_b); mp = moe_mean(R/"lookahead_pr_2026-12-23"/fn_p)
    xi = 0 if ctx=="32k" else 1
    a2.bar([xi-0.18],[mb["miss"]],0.34,color="#64748b"); a2.bar([xi+0.18],[mp["miss"]],0.34,color="#2563eb")
    a3.bar([xi-0.18],[mb["pmgmt"]],0.34,color="#64748b"); a3.bar([xi+0.18],[mp["pmgmt"]],0.34,color="#2563eb")
    a2.text(xi-0.18, mb["miss"]+1, "%.1f"%mb["miss"], ha="center", fontsize=8)
    a2.text(xi+0.18, mp["miss"]+1, "%.1f"%mp["miss"], ha="center", fontsize=8)
    a3.text(xi-0.18, mb["pmgmt"]+0.3, "%.1f"%mb["pmgmt"], ha="center", fontsize=8)
    a3.text(xi+0.18, mp["pmgmt"]+0.3, "%.1f"%mp["pmgmt"], ha="center", fontsize=8)
a2.set_xticks([0,1]); a2.set_xticklabels(["32K","4K"]); a2.set_ylim(0,34)
a2.set_ylabel("expert misses / step"); a2.set_title("Prefetch misses", fontsize=10)
a3.set_xticks([0,1]); a3.set_xticklabels(["32K","4K"]); a3.set_ylim(0,14)
a3.set_ylabel("pmgmt ms / step"); a3.set_title("Slot-install wait", fontsize=10)
a3.scatter([], [], color="#64748b", label="stock"); a3.scatter([], [], color="#2563eb", label="patched")
a3.legend(fontsize=8, loc="upper right")
fig.suptitle("Adaptive lookahead: keep depth 4 when pf_saved is meaningful (per-step MoE log, last 48 steps)", fontsize=10)
fig.tight_layout(); fig.savefig(R/"figures/fig6_lookahead.png"); plt.close(fig)
print("figs written")
