"""Exercise the OpenCL helpers on a CPU with clang, without a GPU driver."""
import subprocess
import tempfile
from pathlib import Path

KERNELS = Path(__file__).resolve().parents[2] / "src" / "kernels"
SOURCE = """
#define KV4 1
#include "kv4.h"
__kernel void expand(__global const char* in, __global char* out) {
  for (uint i = 0; i < 256; ++i) {
    const uint w = (uint)(uchar)in[i] | ((uint)(uchar)in[i+1] << 8) |
                   ((uint)(uchar)in[i+2] << 16) | ((uint)(uchar)in[i+3] << 24);
    *(__global uint2*)(out + i * 8) = kv4_expand(w);
    out[2048 + i * 2] = kv4_at(in, 2 * i);
    out[2048 + i * 2 + 1] = kv4_at(in, 2 * i + 1);
  }
}
"""
DRIVER = """
#include <stdint.h>
void expand(void*, void*);
int main(void) {
  uint8_t in[259];
  _Alignas(16) int8_t out[2560];
  for (int i = 0; i < 259; ++i) in[i] = (uint8_t)(i * 137);
  expand(in, out);
  for (int i = 0; i < 256; ++i) {
    for (int j = 0; j < 8; ++j) {
      int n = (in[i + j / 2] >> (4 * (j % 2))) & 15;
      if (n >= 8) n -= 16;
      if (out[8 * i + j] != n || (j < 2 && out[2048 + i * 2 + j] != n)) return 1;
    }
  }
  return 0;
}
"""


def test_unpack():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "expand.cl").write_text(SOURCE)
        (root / "driver.c").write_text(DRIVER)
        subprocess.run(["clang", "-O2", "-cl-std=CL3.0", "-I", KERNELS, "-c", "expand.cl"], cwd=root, check=True)
        subprocess.run(["clang", "driver.c", "expand.o", "-o", "test"], cwd=root, check=True)
        subprocess.run([root / "test"], check=True)


if __name__ == "__main__":
    test_unpack()
