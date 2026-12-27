#!/usr/bin/env python3
"""Parse the archived [5] prefill mask-retention sim log into CSV."""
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
    m = re.search(
        r"prefill-(\d+) \(Br=(\d+) Bc=(\d+)\).*?old: cyc=\s*(\d+) d=\s*(\d+) \| new: cyc=\s*(\d+) ch=\s*(\d+) d=\s*(\d+) mism=(\d+) \| retain=(\d+) vg=(\d+)",
        line)
    if m and arch:
        rows.append({
            "arch": arch,
            "nek1": int(m.group(1)),
            "Br": int(m.group(2)),
            "Bc": int(m.group(3)),
            "old_pcycles": int(m.group(4)),
            "old_descs": int(m.group(5)),
            "new_pcycles": int(m.group(6)),
            "new_chunks": int(m.group(7)),
            "new_descs": int(m.group(8)),
            "mismatches": int(m.group(9)),
            "retained": int(m.group(10)),
            "vgather": int(m.group(11)),
        })

out = HERE / "sim_results.csv"
with out.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print("wrote", out, len(rows), "rows; arches:", sorted({r["arch"] for r in rows}))
for r in rows:
    print(r["arch"], r["nek1"], r["old_pcycles"], r["new_pcycles"], f"{r['old_pcycles']/r['new_pcycles']:.2f}x", "vg" if r["vgather"] else ("L1" if r["retained"] else "not-retained"))
