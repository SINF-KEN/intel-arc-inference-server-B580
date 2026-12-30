# Arc B580 on Linux

This page covers building the server for the Arc B580, planning a single-card run and comparing Qwen4 builds.
Support is experimental. The B580 (PCI device ID `0xE20B`) uses the Battlemage G21 kernel target.
Build from this checkout with GCC 16, Level Zero and the Intel offline compiler (`ocloc`).

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=g++ -DB70_OCLOC_DEVICE=bmg-g21
cmake --build build --target b70-serve b70-decode
```

## Memory and models

Use one request and a short context first. For Qwen4, point the server at a local GPTQ checkpoint with its
n-gram table. The GPU can read experts from host memory over PCIe. The lossless prompt pass is the default.

```sh
build/src/cli/b70-serve "$QWEN4" --parallel 1 --max-num-seqs 1 \
  --max-len 4096 --n-gram-location ssd --host-experts gpu --spec off
```

Mistral 5 Nano needs substantially more host RAM. The simulated 12 GiB card test at 16,384 positions with
one request and no drafter places about 46 GB of experts in host memory, plus the embedding. A 32 GB host
cannot hold those weights. The server also reserves a host margin, by default 16 GiB.
Use `--ram-gb` to bound pinned weights per copy. A plan above the limit is refused. There is no disk spill for experts.

```sh
build/src/cli/b70-decode "$MISTRAL5" --parallel 1 --spec off --host-experts auto \
  --max-len 16384 --bench --prefill-length 512 --tg 32
```

## Benchmarks and traces

On an idle Linux host with the B580 at DRM card 0, the benchmark runs fresh servers in alternating order,
checks the generated token IDs and excludes throttled rounds or rounds with GPU contention. It expects the
Qwen4 checkpoint in the Hugging Face cache. Give it a new results directory.

```sh
python3 tools/bench/q4_b580.py results --revision "$(git rev-parse HEAD)" --spec off \
  --server build/src/cli/b70-serve --variant build-other/src/cli/b70-serve
python3 tools/bench/q4_b580.py results --summary
```

For kernel timings, use a short profile. Open the JSON in Perfetto or use the analyzer to inspect GPU idle time.

```sh
B70_CHROME_TRACE=profile.json build/src/cli/b70-decode "$QWEN4" --parallel 1 \
  --profile --depth 512 --steps 16 --spec off
python3 tools/bench/chrome_trace_analyze.py profile.json
```
