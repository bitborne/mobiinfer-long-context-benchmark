#!/usr/bin/env python3
"""Project the decode-speedup of skipping unselected KV blocks in full attention.

Model (from measured profile dims + GGUF metadata):
  - 10 full-attention layers, 2 KV heads x 256 dims for K and V
  - Q8_0 KV: 10 * 2 * (512/32*34) = 10880 B per token
  - QSA selects top_k=2048 cells per query row (r=4 compression)
Baseline: measured FA_ms per step at 16K/32K; slope extrapolated to 64K/128K.
Optimized: 2048 selected cells + gather; floor = measured 2K dense FA (2048 cells) 2.31 ms + 1 ms gather.
"""
import csv
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "results" / "improvement_qsa_projection.csv"
SEL_MIB = 2048 * 10880 / 1048576           # 21.2 MiB per step across 10 layers
OPT_MS = 2.3 + 1.0                         # 2K dense FA lower bound + gather
rows = []
data = [("16K", 15872, 5.047, 79), ("32K", 33792, 15.45, 89)]
slope = (15.45 - 5.047) / (33792 - 15872) * 1000  # ms per 1K KV tokens
for name, nkv, fa, step in data:
    save = round(fa - OPT_MS, 1)
    opt_step = round(step - save, 1)
    rows.append((name, nkv, round(nkv * 10880 / 1048576, 1), round(SEL_MIB, 1),
                 fa, round(OPT_MS, 2), save, step, opt_step,
                 round((step / opt_step - 1) * 100, 1)))
for name, nkv in (("64K*", 67584), ("128K*", 135168)):
    fa = round(15.45 + slope * (nkv - 33792) / 1000, 1)
    step = round(74 + fa, 1)              # steady non-attention floor ~74 ms
    save = round(fa - OPT_MS, 1)
    opt_step = round(step - save, 1)
    rows.append((name, nkv, round(nkv * 10880 / 1048576, 1), round(SEL_MIB, 1),
                 fa, round(OPT_MS, 2), save, step, opt_step,
                 round((step / opt_step - 1) * 100, 1)))
cols = ["context", "n_kv_dim", "dense_kv_MiB_per_step", "sparse_selected_KV_MiB_per_step",
        "FA_ms_per_step", "optimized_FA_plus_gather_ms", "saved_ms_per_step",
        "steady_step_ms", "optimized_step_ms", "decode_speedup_pct"]
with open(OUT, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(cols)
    w.writerows(rows)
print(OUT.read_text())
