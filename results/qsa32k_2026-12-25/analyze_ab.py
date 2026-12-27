#!/usr/bin/env python3
"""Reproduce the 2026-12-25 QSA 32K mask-retention A/B summary tables.

Reads ab_qsa.jsonl (measured rows rep >= 0) and writes ab_summary.csv.
Also prints the paired statistics used in reports/qsa32k-pr-2026-12-25.md.
"""
import csv
import json
import math
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_rows(name):
    return [json.loads(l) for l in (HERE / name).read_text().splitlines() if l.strip()]


def paired_stats(ctx):
    rows = [r for r in load_rows("ab_qsa.jsonl")
            if r["tag"].startswith(f"qsa_{ctx}_") and r["rep"] >= 0]
    by_rep = {}
    for r in rows:
        by_rep.setdefault(r["rep"], {})[r["mode"]] = r
    pairs = [(k, v["stock"], v["ours"]) for k, v in sorted(by_rep.items())
             if "stock" in v and "ours" in v]
    diffs = [o["ms_per_step"] - s["ms_per_step"] for _, s, o in pairs]
    out = {
        "ctx": ctx,
        "n_pairs": len(pairs),
        "stock_mean_ms": st.mean(s["ms_per_step"] for _, s, _ in pairs),
        "ours_mean_ms": st.mean(o["ms_per_step"] for _, _, o in pairs),
        "paired_mean_diff_ms": st.mean(diffs),
        "paired_median_diff_ms": st.median(diffs),
        "paired_sd_ms": st.stdev(diffs) if len(diffs) > 1 else 0.0,
        "faster_rounds": sum(d < 0 for d in diffs),
        "stock_md5": sorted({s["content_md5"] for _, s, _ in pairs}),
        "ours_md5": sorted({o["content_md5"] for _, _, o in pairs}),
    }
    if len(diffs) > 1:
        se = st.stdev(diffs) / math.sqrt(len(diffs))
        tcrit = 2.306  # two-sided 95%, df=8
        out["se_ms"] = se
        out["ci95_lo"] = st.mean(diffs) - tcrit * se
        out["ci95_hi"] = st.mean(diffs) + tcrit * se
    return out


def main():
    rows = []
    for ctx in ("32k", "16k", "4k"):
        out = paired_stats(ctx)
        rows.append({
            "context": ctx,
            "n_pairs": out["n_pairs"],
            "stock_mean_ms_per_step": round(out["stock_mean_ms"], 2),
            "ours_mean_ms_per_step": round(out["ours_mean_ms"], 2),
            "paired_mean_diff_ms": round(out["paired_mean_diff_ms"], 2),
            "paired_median_diff_ms": round(out["paired_median_diff_ms"], 2),
            "paired_sd_ms": round(out["paired_sd_ms"], 2),
            "faster_rounds": out["faster_rounds"],
            "ci95_lo_ms": round(out.get("ci95_lo", float("nan")), 2),
            "ci95_hi_ms": round(out.get("ci95_hi", float("nan")), 2),
            "stock_md5": "".join(m[:8] for m in out["stock_md5"]),
            "ours_md5": "".join(m[:8] for m in out["ours_md5"]),
        })
    with (HERE / "ab_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)

    # cache_prompt diagnostic (ab_cache.jsonl) -- stopped early, not a result
    cache = load_rows("ab_cache.jsonl")
    print("\nab_cache.jsonl: rows=%d, prompt_n values=%s" % (
        len(cache), sorted({r["prompt_n"] for r in cache})))


if __name__ == "__main__":
    main()
