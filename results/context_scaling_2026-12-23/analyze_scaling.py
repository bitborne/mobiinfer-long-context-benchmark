#!/usr/bin/env python3
"""Per-context per-op scaling analysis for the 2026-12-23 context-scaling sweep (v2, 2026-12-24).

v2 changes (see README "勘误"):
  * average over ALL decode-verify graphs of every decode run (skipping the first 2 graphs of each
    run), not just the last 15 graphs -- the tail of a run is biased towards the sparse FA path;
  * split the DFlash2 draft-model ops (from the first `inp_noise_embd` op of a step) into their own
    buckets -- the 5 head-dim-128 FlashAttention layers with a 2304-cell cache belong to the drafter,
    they are NOT QSA-compressed target layers;
  * classify every target FA layer call as "sparse" (block-4 compacted path) or "dense fallback"
    and write fa_sparse_fallback.csv / fa_fallback_by_layer.csv.

Inputs:  prof_p2_<tag>.txt(.gz)  (GGML_HEXAGON_PROFILE=1, LLAMA_Q4_DSP_PROFILE_PATH)
         fresh_baseline.jsonl
Outputs: scaling_buckets.csv, scaling_by_op.csv, scaling_summary.csv,
         fa_sparse_fallback.csv, fa_fallback_by_layer.csv
"""
import collections, csv, gzip, json, re, statistics as st
from pathlib import Path

D = Path(__file__).resolve().parent
TAGS = ["1k", "2k", "4k", "8k", "16k", "32k"]
DEC_SIG = "2048:1:6:1 -> 2048:4:6:1"   # first op of a 6-row decode-verify graph


def open_text(tag):
    p = D / f"prof_p2_{tag}.txt"
    if p.exists():
        return open(p, errors="ignore")
    return gzip.open(D / f"prof_p2_{tag}.txt.gz", "rt", errors="ignore")


def graphs(tag):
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
    return [rows[b[i]:b[i + 1]] for i in range(len(b) - 1)]


def decode_graphs(tag, skip=2, min_run=10):
    runs, cur = [], []
    for g in graphs(tag):
        if DEC_SIG in g[0][2]:
            cur.append(g)
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    out = []
    for r in runs:
        if len(r) >= min_run:
            out += r[skip:]
    return out


def split_draft(g):
    k = next((i for i, (t, d, f) in enumerate(g) if "inp_noise_embd" in f), len(g))
    return g[:k], g[k:]


def bucket(f):
    op = f[0]
    names = f[1] if len(f) > 1 else ""
    if op == "FLASH_ATTN_EXT":
        return "fa_256_full"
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


BUCKETS = ["fa_256_full", "qsa_topk", "qsa_mask_build", "qsa_score", "qsa_mask", "qsa_idx_write",
           "qsa_idx_norm", "qsa_idx_cache_write", "kv_write", "moe", "gdn", "dense_other",
           "draft_fa_128", "draft_other"]
QSA = ["qsa_topk", "qsa_mask_build", "qsa_score", "qsa_mask", "qsa_idx_write", "qsa_idx_norm", "qsa_idx_cache_write"]


def main():
    per_bucket, per_op, fa_calls, n_graphs = {}, {}, {}, {}
    for tag in TAGS:
        dec = decode_graphs(tag)
        n_graphs[tag] = len(dec)
        bsum = collections.defaultdict(float)
        osum = collections.defaultdict(lambda: [0.0, 0.0])
        calls = []
        for g in dec:
            tgt, dr = split_draft(g)
            for t, d, full in tgt:
                f = full.split("|")
                bsum[bucket(f)] += d / 1000.0 / len(dec)
                key = (f[0], f[2] if len(f) > 2 else "")
                osum[key][0] += d / 1000.0 / len(dec)
                osum[key][1] += 1.0 / len(dec)
                if f[0] == "FLASH_ATTN_EXT":
                    m = re.search(r"cache_k_(l\d+)", f[1])
                    calls.append((m.group(1) if m else "?", d / 1000.0))
            for t, d, full in dr:
                f = full.split("|")
                bsum["draft_fa_128" if f[0] == "FLASH_ATTN_EXT" else "draft_other"] += d / 1000.0 / len(dec)
        per_bucket[tag], per_op[tag], fa_calls[tag] = bsum, osum, calls

    with open(D / "scaling_buckets.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["bucket"] + TAGS + ["delta_32k_1k"])
        for b in BUCKETS:
            v = [per_bucket[t].get(b, 0.0) for t in TAGS]
            w.writerow([b] + [round(x, 3) for x in v] + [round(v[-1] - v[0], 3)])
        tot = [sum(per_bucket[t].values()) for t in TAGS]
        w.writerow(["DSP_TOTAL"] + [round(x, 3) for x in tot] + [round(tot[-1] - tot[0], 3)])
        w.writerow(["n_decode_graphs"] + [n_graphs[t] for t in TAGS] + [""])

    keys = set()
    for t in TAGS:
        keys |= set(per_op[t])
    rows = []
    for k in keys:
        v = [per_op[t].get(k, [0.0, 0.0])[0] for t in TAGS]
        c = [per_op[t].get(k, [0.0, 0.0])[1] for t in TAGS]
        rows.append((v[-1] - v[0], k, v, c))
    rows.sort(key=lambda x: -x[0])
    with open(D / "scaling_by_op.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["op", "dims", "bucket"] + [f"ms_{t}" for t in TAGS] + ["delta_32k_1k", "cnt_32k"])
        for dv, k, v, c in rows:
            w.writerow([k[0], k[1], bucket([k[0], "", k[1]])] + [round(x, 3) for x in v] + [round(dv, 3), round(c[-1], 1)])

    # sparse vs dense-fallback classification of target FA layer calls
    with open(D / "fa_sparse_fallback.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["tag", "layer_calls", "sparse_calls", "sparse_ms_mean", "fallback_calls", "fallback_ms_mean",
                    "fallback_pct", "fa_ms_per_step_now", "fa_ms_per_step_if_no_fallback", "saving_ms_per_step"])
        for t in TAGS:
            v = [x for _, x in fa_calls[t]]
            lo = min(v)
            fast = [x for x in v if x < 1.6 * lo]
            slow = [x for x in v if x >= 1.6 * lo]
            now = sum(v) / n_graphs[t]
            proj = st.mean(fast) * len(v) / n_graphs[t]
            w.writerow([t, len(v), len(fast), round(st.mean(fast), 3), len(slow),
                        round(st.mean(slow), 3) if slow else "", round(100.0 * len(slow) / len(v), 1),
                        round(now, 2), round(proj, 2), round(now - proj, 2)])
    with open(D / "fa_fallback_by_layer.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["tag", "layer", "calls", "fallback_pct", "mean_ms"])
        for t in ("16k", "32k"):
            v = [x for _, x in fa_calls[t]]
            thr = 1.6 * min(v)
            by = collections.defaultdict(list)
            for l, x in fa_calls[t]:
                by[l].append(x)
            for l in sorted(by, key=lambda s: int(s[1:])):
                xs = by[l]
                w.writerow([t, l, len(xs), round(100.0 * sum(1 for x in xs if x >= thr) / len(xs), 1), round(st.mean(xs), 3)])

    fresh = collections.defaultdict(list)
    for line in open(D / "fresh_baseline.jsonl"):
        r = json.loads(line)
        if r.get("rep", -1) >= 0:
            fresh[r["tag"].split("_")[1]].append(r["ms_per_step"])
    with open(D / "scaling_summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["tag", "dsp_total_ms", "target_fa_ms", "qsa_total_ms", "moe_ms", "gdn_ms", "dense_other_ms",
                    "draft_ms", "kv_write_ms", "fresh_ms_per_step_min", "fresh_ms_per_step_max", "host_gap_est_ms"])
        for t in TAGS:
            b = per_bucket[t]
            dsp = sum(b.values())
            fmin, fmax = min(fresh[t]), max(fresh[t])
            w.writerow([t, round(dsp, 2), round(b.get("fa_256_full", 0.0), 2),
                        round(sum(b.get(x, 0.0) for x in QSA), 2), round(b.get("moe", 0.0), 2),
                        round(b.get("gdn", 0.0), 2), round(b.get("dense_other", 0.0), 2),
                        round(b.get("draft_fa_128", 0.0) + b.get("draft_other", 0.0), 2),
                        round(b.get("kv_write", 0.0), 2), fmin, fmax, round(fmin - dsp, 1)])
    print("wrote scaling_buckets.csv scaling_by_op.csv scaling_summary.csv fa_sparse_fallback.csv fa_fallback_by_layer.csv")


if __name__ == "__main__":
    main()
