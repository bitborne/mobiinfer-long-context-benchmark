#!/usr/bin/env python3
"""Rebuild the v2 prompt set: fixed header, variable number of archive sections,
fixed closing question. Section paragraphs are taken from the upstream
MobiInfer benchmark prompt builder (Apache-2.0) and inlined here so this
repository is self-contained.
"""
import json, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "prompts"

SECTION_PARAS = (
    (
        "Modern mobile inference engines for Mixture-of-Experts (MoE) large language models must balance "
        "limited DRAM bandwidth, UFS flash read latency, and Hexagon HTP VTCM capacity across 40 transformer layers. "
        "When experts are streamed dynamically from flash storage into a bounded slot bank, non-uniform per-layer "
        "chunk paging allocates extra resident slots to high-entropy layers while keeping low-entropy layers compact. "
        "Combined with speculative decoding via lightweight DFlash2 or DSpark drafters, multi-token verification "
        "amortizes both dense weight DMA and routed expert reads across four to six tokens per target forward pass. "
        "Meanwhile, Gated Delta Net linear attention layers maintain fixed-size 128x128 recurrent states per head, "
        "enabling bounded memory usage at long context lengths with fast FP16 rollback snapshots during speculative verify."
    ),
    (
        "Under concurrent foreground pressure from mobile browsers, social feeds, or 3D games, Android LMKD "
        "evaluates process PSS and available system memory continuously. Shrinking MoE expert cache slots "
        "first increases expert miss rates on every decode step, amplifying UFS read traffic and stretching "
        "inter-token latency. In contrast, Qwen4's 3:1 GDN-to-Full-Attention layer ratio isolates full KV "
        "caches to only 10 of 40 layers, allowing a KV-first pressure ladder to trim unused KV pages, stream "
        "inactive full-attention layers from flash in a two-slot double buffer behind three GDN layers, or "
        "perform QSA top-2048 block-sparse gather before touching hot MoE expert slots."
    ),
)

HEADER = ("You are given a technical specification archive. Read all sections carefully, then answer the "
          "question at the end using only the archive.\n\n")
TAIL = ("\nQuestion: In no more than 4 short sentences, state the exact calibration constant CAL-0001 "
        "from the first section and summarize the main theme of the archive. Answer concisely.\n")


def make(nsec: int) -> str:
    lines = [HEADER]
    for i in range(1, nsec + 1):
        para = SECTION_PARAS[(i - 1) % len(SECTION_PARAS)]
        lines.append(f"Section {i} [CAL-{i:04d}={(i * 73 + 19) % 997}]: {para}\n")
    lines.append(TAIL)
    return "".join(lines)


# section counts chosen so llama-tokenize yields ~945/1991/4090/7937/15983/33727 tokens
N = {"1k": 5, "2k": 11, "4k": 23, "8k": 45, "16k": 91, "32k": 192}

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for tag, n in N.items():
        p = make(n)
        (OUT / f"prompt2_{tag}.txt").write_text(p)
        base = {"prompt": p, "temperature": 0, "seed": 42, "cache_prompt": False,
                "ignore_eos": True, "stream": False}
        for npred in (32, 128):
            (OUT / f"req2_{tag}_{npred}.json").write_text(json.dumps(dict(base, n_predict=npred)))
        (OUT / f"req2_{tag}_stream.json").write_text(json.dumps(dict(base, n_predict=8, stream=True)))
    print("written:", ", ".join(N))
