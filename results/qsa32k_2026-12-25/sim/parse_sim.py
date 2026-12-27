#!/usr/bin/env python3
"""Parse the archived [4] multi-stripe retention sim log into CSV."""
import csv
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
arch = None
rows = []
for line in (HERE / "sim_parity_v75_v79_v81_v85.log").read_text(errors="ignore").splitlines():
    m = re.search(r"Testing Qwen4 Sparse FA DMA/Blk4 on (v\d+)", line)
    if m:
        arch = m.group(1)
        continue
    m = re.match(r"\s*(\S+)\s+\|\s+nek1=(\d+).*?maskDMA=\s*(\d+) B \| cyc=\s*(\d+) \|\s*mism=(\d+).*?retained=(\d+).*?dense=(\d+)", line)
    if m and arch:
        rows.append({
            "arch": arch,
            "case": m.group(1),
            "nek1": int(m.group(2)),
            "mask_dma_bytes": int(m.group(3)),
            "pcycles": int(m.group(4)),
            "mismatches": int(m.group(5)),
            "retained": int(m.group(6)),
            "dense": int(m.group(7)),
        })

out = HERE / "sim_results.csv"
with out.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print("wrote", out, len(rows), "rows; arches:", sorted({r["arch"] for r in rows}))
for r in rows:
    if r["case"] == "32K-33792-legacy" or r["case"] == "32K-33792-retain":
        print(r)
