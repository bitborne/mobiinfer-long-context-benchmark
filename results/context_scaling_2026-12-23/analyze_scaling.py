#!/usr/bin/env python3
"""Per-context per-op scaling analysis for the 2026-12-23 context-scaling sweep.

Inputs:  prof_p2_<tag>.txt.gz  (GGML_HEXAGON_PROFILE=1, LLAMA_Q4_DSP_PROFILE_PATH)
         capture.jsonl / fresh_baseline.jsonl / spot_check.jsonl
Outputs: scaling_by_op.csv, scaling_buckets.csv, scaling_summary.csv, fig7_context_scaling.png
"""
import collections, csv, gzip, json, os, re, statistics as st, sys
from pathlib import Path

D = Path(__file__).resolve().parent
TAGS = ["1k", "2k", "4k", "8k", "16k", "32k"]

def open_text(tag):
    gz = D / f"prof_p2_{tag}.txt.gz"
    if gz.exists():
        return gzip.open(gz, "rt", errors="ignore")
    return open(D / f"prof_p2_{tag}.txt", errors="ignore")

def decode_graphs(tag, k=15):
    rows = []
    for line in open_text(tag):
        p = line.rstrip("\n").split("\t")
        if len(p) < 3:
            continue
        try:
            t, d = int(p[0]), int(p[1])
        except ValueError:
            continue
        rows.append((t, d, p[2]))
    b = [i for i, r in enumerate(rows) if "model.input_embed" in r[2]]
    steps = [rows[b[i]:b[i + 1]] for i in range(len(b) - 1)]
    dec = [s for s in steps if "2048:1:6:1 -> 2048:4:6:1" in s[0][2]]
    return dec[-k:]

def bucket(f):
    op = f[0]
    names = f[1] if len(f) > 1 else ""
    dims = f[2] if len(f) > 2 else ""
    if op == "FLASH_ATTN_EXT":
        return "fa_256_full" if dims.startswith("256") else "fa_128_topk"
    if op.startswith("TOP_K+CONT") or op == "TOP_K":
        return "qsa_topk"
    if op.startswith("TOP_K_MASK"):
        return "qsa_mask"
    if op.startswith("ADD+GET_ROWS"):
        return "qsa_mask_build"
    if "indexer_k-" in names or op.startswith("ADD+CONT+MUL_MAT+RELU") or op.startswith("SUM_ROWS+CONT+MUL_MAT"):
        return "qsa_score"
    if op == "RMS_NORM+MUL+ROPE+SET_ROWS" and "cache_idx" in names:
        return "qsa_idx_write"
    if op.startswith("SCALE+CONT") and "cache_idx" in names:
        return "qsa_idx_norm"
    if op == "SET_ROWS" and "cache_idx" in names:
        return "qsa_idx_cache_write"
    if op == "SET_ROWS" and ("cache_k" in names or "cache_v" in names):
        return "kv_write"
    if "MUL_MAT_ID" in op:
        return "moe"
    if op.startswith("GATED_DELTA_NET"):
        return "gdn"
    return "dense_other"

BUCKETS = ["fa_256_full", "fa_128_topk", "qsa_topk", "qsa_mask_build", "qsa_score",
           "qsa_mask", "qsa_idx_write", "qsa_idx_norm", "qsa_idx_cache_write", "kv_write",
           "moe", "gdn", "dense_other"]

def main():
    per_tag_bucket = {}
    per_tag_op = {}
    for tag in TAGS:
        dec = decode_graphs(tag)
        bsum = collections.defaultdict(float)
        osum = collections.defaultdict(lambda: [0.0, 0.0])
        for s in dec:
            b_one = collections.defaultdict(float)
            o_one = collections.defaultdict(lambda: [0.0, 0.0])
            for t, d, full in s:
                f = full.split("|")
                b_one[bucket(f)] += d / 1000.0
                key = (f[0], f[2] if len(f) > 2 else "")
                o_one[key][0] += d / 1000.0
                o_one[key][1] += 1
            for k, v in b_one.items():
                bsum[k] += v / len(dec)
            for k, v in o_one.items():
                osum[k][0] += v[0] / len(dec)
                osum[k][1] += v[1] / len(dec)
        per_tag_bucket[tag] = bsum
        per_tag_op[tag] = osum

    # buckets csv
    with open(D / "scaling_buckets.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["bucket"] + TAGS + ["delta_32k_1k"])
        for b in BUCKETS:
            v = [per_tag_bucket[t].get(b, 0.0) for t in TAGS]
            w.writerow([b] + [round(x, 3) for x in v] + [round(v[-1] - v[0], 3)])
        tot = [sum(per_tag_bucket[t].values()) for t in TAGS]
        w.writerow(["DSP_TOTAL"] + [round(x, 3) for x in tot] + [round(tot[-1] - tot[0], 3)])

    # by-op csv
    keys = set()
    for t in TAGS:
        keys |= set(per_tag_op[t])
    rows = []
    for k in keys:
        v = [per_tag_op[t].get(k, [0.0, 0.0])[0] for t in TAGS]
        c = [per_tag_op[t].get(k, [0.0, 0.0])[1] for t in TAGS]
        rows.append((v[-1] - v[0], k, v, c))
    rows.sort(key=lambda x: -x[0])
    with open(D / "scaling_by_op.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["op", "dims", "bucket"] + [f"ms_{t}" for t in TAGS] + ["delta_32k_1k", "cnt_32k"])
        for dv, k, v, c in rows:
            b = bucket([k[0], "", k[1]])
            w.writerow([k[0], k[1], b] + [round(x, 3) for x in v] + [round(dv, 3), round(c[-1], 1)])

    # summary: DSP total, measured step time (fresh / baseline / spot), host gap
    profile = {}
    for fn in ("capture.jsonl", "fresh_baseline.jsonl", "spot_check.jsonl"):
        p = D / fn
        if not p.exists():
            continue
        for line in open(p):
            r = json.loads(line)
            profile.setdefault(fn.split(".")[0], []).append(r)
    def ctx_of(r):
        return r["tag"].split("_")[1]
    fresh = collections.defaultdict(list)
    for r in profile.get("fresh_baseline", []):
        if r.get("rep", 0) >= 0 and r.get("rep", 0) <= 1:
            fresh[ctx_of(r)].append(r["ms_per_step"])
    spot = collections.defaultdict(list)
    for r in profile.get("spot_check", []):
        if r.get("rep", 0) >= 0:
            spot[ctx_of(r)].append(r["ms_per_step"])
    base_med = {"1k": 74.7, "2k": 77.0, "4k": 80.3, "8k": 79.0, "16k": 88.2, "32k": 109.5}
    with open(D / "scaling_summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["tag", "dsp_total_ms", "fa_256_ms", "fa_128_ms", "qsa_total_ms", "kv_write_ms",
                    "moe_ms", "gdn_ms", "dense_other_ms", "fresh_ms_per_step_mean",
                    "baseline_v2_median_ms_per_step", "host_gap_vs_baseline_ms"])
        for t in TAGS:
            b = per_tag_bucket[t]
            dsp = sum(b.values())
            qsa = sum(b.get(x, 0.0) for x in ["qsa_topk", "qsa_mask_build", "qsa_score", "qsa_mask",
                                               "qsa_idx_write", "qsa_idx_norm", "qsa_idx_cache_write"])
            fr = round(st.mean(fresh[t]), 1) if fresh.get(t) else ""
            hs = round(base_med[t] - dsp, 1)
            w.writerow([t, round(dsp, 2), round(b.get("fa_256_full", 0.0), 2), round(b.get("fa_128_topk", 0.0), 2),
                        round(qsa, 2), round(b.get("kv_write", 0.0), 2), round(b.get("moe", 0.0), 2),
                        round(b.get("gdn", 0.0), 2), round(b.get("dense_other", 0.0), 2),
                        fr, base_med[t], hs])
    print("wrote scaling_buckets.csv scaling_by_op.csv scaling_summary.csv")

if __name__ == "__main__":
    main()
