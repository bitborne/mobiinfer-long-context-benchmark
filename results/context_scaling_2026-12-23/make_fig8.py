#!/usr/bin/env python3
"""fig8: evidence for the next improvement directions (2026-12-24 offline analysis).

(a) per decode step: how many of the 10 target FA layers fell back to the dense path (16K / 32K)
(b) 32K decode step budget (unprofiled step time, DSP buckets from the profile) and the
    projection if no FA layer fell back
(c) 32K prefill time per request split into compute and thermal-guard pauses
Also writes prefill_thermal_guard.csv.
"""
import csv, gzip, re, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import analyze_scaling as A

D = Path(__file__).resolve().parent
OUT = D.parents[0] / "figures" / "fig8_directions.png"


def fallback_timeline(tag):
    runs, cur = [], []
    for g in A.graphs(tag):
        if A.DEC_SIG in g[0][2]:
            cur.append(g)
        elif cur:
            runs.append(cur); cur = []
    if cur:
        runs.append(cur)
    run = [r for r in runs if len(r) >= 10][-1]
    v = [d / 1000 for g in run for t, d, f in A.split_draft(g)[0] if f.startswith("FLASH_ATTN_EXT")]
    thr = 1.6 * min(v)
    out = []
    for g in run:
        fa = [d / 1000 for t, d, f in A.split_draft(g)[0] if f.startswith("FLASH_ATTN_EXT")]
        out.append(sum(1 for x in fa if x >= thr))
    return out


def thermal(fn):
    op = gzip.open if fn.suffix == ".gz" else open
    pend, res, pause = 0, {}, {}
    for l in op(fn, "rt", errors="ignore"):
        m = re.search(r"thermal-guard\].*paused=(\d+)ms", l)
        if m:
            pend += int(m.group(1)); continue
        m = re.search(r"task (\d+) \| prompt processing", l)
        if m:
            t = int(m.group(1)); pause[t] = pause.get(t, 0) + pend; pend = 0
        m = re.search(r"task (\d+) \|\s+prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens", l)
        if m:
            res[int(m.group(1))] = (float(m.group(2)), int(m.group(3)))
    rows = []
    for t in sorted(res):
        ms, n = res[t]
        rows.append((fn.name, t, n, round(ms / 1000, 2), round(pause.get(t, 0) / 1000, 2), round((ms - pause.get(t, 0)) / 1000, 2),
                     round(n / ((ms - pause.get(t, 0)) / 1000), 0)))
    return rows


def main():
    t32, t16 = fallback_timeline("32k"), fallback_timeline("16k")
    rows = []
    for fn in ("sw_p2_32k.log.gz", "sw_fb_32k.log.gz", "sw_p2_16k.log.gz", "sw_fb_16k.log.gz"):
        rows += thermal(D / fn)
    with open(D / "prefill_thermal_guard.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["log", "task", "prompt_tokens", "prompt_s", "thermal_pause_s", "compute_only_s", "compute_only_tok_s"])
        w.writerows(rows)

    b = {r["bucket"]: r for r in csv.DictReader(open(D / "scaling_buckets.csv"))}
    fa = {r["tag"]: r for r in csv.DictReader(open(D / "fa_sparse_fallback.csv"))}
    fresh = [json.loads(l)["ms_per_step"] for l in open(D / "fresh_baseline.jsonl") if '"fb_32k"' in l and json.loads(l)["rep"] >= 0]
    step = min(fresh)
    g = lambda k: float(b[k]["32k"])
    qsa = sum(g(k) for k in A.QSA)
    segs_now = [
        ("Dense/HC/Norm/head", g("dense_other"), "#94a3b8", None),
        ("MoE experts", g("moe"), "#64748b", None),
        ("GDN", g("gdn"), "#a3a3a3", None),
        ("Draft model", g("draft_fa_128") + g("draft_other"), "#d4d4d8", None),
        ("FA sparse share", float(fa["32k"]["fa_ms_per_step_if_no_fallback"]), "#2563eb", None),
        ("FA dense-fallback excess", float(fa["32k"]["saving_ms_per_step"]), "#93c5fd", "//"),
        ("QSA indexer/top-k/mask", qsa, "#f59e0b", None),
        ("KV write", g("kv_write"), "#e5e7eb", None),
    ]
    dsp = sum(s[1] for s in segs_now)
    segs_now.append(("Host / sync (step - DSP)", step - dsp, "#fde68a", ".."))

    plt.rcParams.update({"font.size": 9.5, "figure.dpi": 150, "axes.grid": True, "grid.alpha": 0.3})
    fig = plt.figure(figsize=(13.0, 4.3))
    ax1 = fig.add_subplot(1, 3, 1)
    ax2 = fig.add_subplot(1, 3, 2)
    ax3 = fig.add_subplot(1, 3, 3)

    ax1.step(range(len(t32)), t32, where="mid", color="#dc2626", label="32K (measured run, %d steps)" % len(t32))
    ax1.step(range(len(t16)), t16, where="mid", color="#2563eb", label="16K (measured run, %d steps)" % len(t16), alpha=0.8)
    ax1.set_ylim(-0.3, 10.5)
    ax1.set_xlabel("decode step")
    ax1.set_ylabel("FA layers on dense fallback (of 10)")
    ax1.set_title("(a) Sparse-FA fallbacks per step", fontsize=10)
    ax1.legend(fontsize=8, loc="upper right")

    for yi, (label, segs) in enumerate((("now", segs_now), ("no FA fallback\n(projection)", [s for s in segs_now if not s[0].startswith("FA dense")]))):
        left = 0.0
        for name, v, color, hatch in segs:
            ax2.barh(yi, v, left=left, color=color, hatch=hatch, edgecolor="#334155", linewidth=0.3,
                     label=name if yi == 0 else None)
            if v >= 7:
                ax2.text(left + v / 2, yi, "%.1f" % v, ha="center", va="center", fontsize=7.5)
            left += v
        ax2.text(left + 0.8, yi, "%.1f ms" % left, va="center", fontsize=8.5)
    ax2.set_yticks([0, 1]); ax2.set_yticklabels(["now", "no FA fallback\n(projection)"])
    ax2.set_xlim(0, 95)
    ax2.set_xlabel("ms per verify step (32K, unprofiled best %.1f ms)" % step)
    ax2.set_title("(b) 32K decode step budget", fontsize=10)
    ax2.legend(fontsize=6.6, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False)

    r32 = [r for r in rows if r[2] > 30000]
    names = ["%s#%d" % ("prof" if r[0].startswith("sw_p2") else "plain", i) for i, r in enumerate(r32)]
    comp = [r[5] for r in r32]; pause = [r[4] for r in r32]
    ax3.bar(names, comp, color="#2563eb", label="compute")
    ax3.bar(names, pause, bottom=comp, color="#fca5a5", hatch="//", edgecolor="#991b1b", linewidth=0.3, label="thermal-guard pause")
    for i in range(len(r32)):
        ax3.text(i, comp[i] + pause[i] + 1, "%.0f s" % (comp[i] + pause[i]), ha="center", fontsize=8)
        ax3.text(i, comp[i] / 2, "%.0f" % comp[i], ha="center", fontsize=7.5, color="white")
    ax3.set_ylabel("prefill time for 33,727 tokens (s)")
    ax3.set_ylim(0, 90)
    ax3.set_title("(c) 32K TTFT: compute vs thermal pause", fontsize=10)
    ax3.legend(fontsize=8, loc="upper left")
    ax3.tick_params(axis="x", labelsize=7.5)
    fig.suptitle("Where the remaining long-context time goes (Qwen4-35B-A3B Q2_K, SM8975, MobiInfer v0.5.7)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT, bbox_inches="tight")
    print("wrote", OUT, "and prefill_thermal_guard.csv")


if __name__ == "__main__":
    main()
