# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""Write tests/loader/muse_fq4_fixture.safetensors: muse_ref.py's own quantisers on hash-seeded inputs, which
common/fq4.h has to reproduce bit for bit (tests/loader/muse_fq4_fixture_test.cc). No checkpoint, seconds.

    python -m tools.oracle.muse_fixture [OUT]

  w.codes / w.scale / w.offset / w.dequant  a [64][512] linear packed by the release's formula (quant_fq4), with a
      group 8x wider than the rest, a constant one (span 0: the |max| step), an all-zero one (the 2^-24 floor) and one
      tiny enough that its scale is an fp16 subnormal; dequant_fq4 of it
  act.x / act.codes / act.scale / act.value  rows of 300 bf16 values through quant_act_int8: random rows of several
      magnitudes, an all-zero row and a row whose amax makes the scale subnormal; value = bf16(codes * scale)
  kv.k / kv.k_qdq / kv.v / kv.v_qdq  [8][128] heads in the release's order: qdq_k_interleaved and qdq_fq4 (groups of 32)
"""
import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file

from .muse_ref import dequant_fq4, qdq_fq4, qdq_k_interleaved, quant_act_int8, quant_fq4

OUT = Path(__file__).resolve().parents[2] / "tests" / "loader" / "muse_fq4_fixture.safetensors"


def tensors(seed: int = 1515) -> dict:
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(64, 512, generator=g) * 0.05
    w[1, :256] *= 8
    w[2, 256:] = 0.0123
    w[3, :256] = 0
    w[4, 256:] = torch.randn(256, generator=g) * 1e-6
    p, s, o = quant_fq4(w, 256)
    out = {"w.codes": p, "w.scale": s, "w.offset": o, "w.dequant": dequant_fq4(p, s, o, 256)}

    x = torch.cat([torch.randn(4, 300, generator=g) * m for m in (1.0, 30.0)], 0)
    x = torch.cat([x, torch.zeros(1, 300), torch.randn(1, 300, generator=g) * 1e-4], 0).bfloat16()
    c, sc = quant_act_int8(x)
    out.update({"act.x": x, "act.codes": c.to(torch.int8), "act.scale": sc.half()[:, 0],
                "act.value": (c * sc).bfloat16()})

    k = (torch.randn(8, 128, generator=g) * 3).bfloat16()
    k[1, 0] = 40.0                       # one outlier: its interleaved group is dims 0..15 and 64..79
    k[2, :] = 0.5                        # constant groups
    k[3, :] = 0.0
    v = (torch.randn(8, 128, generator=g) * 0.7).bfloat16()
    v[2, 32:64] = -0.25
    out.update({"kv.k": k, "kv.k_qdq": qdq_k_interleaved(k, 32), "kv.v": v, "kv.v_qdq": qdq_fq4(v, 32)})
    return {n: t.contiguous() for n, t in out.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", nargs="?", type=Path, default=OUT)
    a = ap.parse_args()
    save_file(tensors(), str(a.out), metadata={"writer": "tools/oracle/muse_fixture.py"})
    print(f"wrote {a.out}")
