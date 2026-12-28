# Hardware

This page covers the graphics cards the engine supports, what two and four cards need, the driver versions, and the card
properties that matter to inference: memory bandwidth and the rate of the matrix engine per data type.

## Supported cards

| Card | device id | die | build |
|---|---|---|---|
| Intel Arc Pro B70 | `0xE223` | `bmg-g31`, 32 Xe-cores, 32 GB | the default image and tarball |
| Intel Arc Pro B65 | `0xE222` | `bmg-g31`, 32 GB | the default image and tarball |
| Intel Arc Pro B60 | `0xE211` | `bmg-g21`, 20 Xe-cores, 24 GB | the `-bmg-g21` image and tarball |

One, two or four cards of the same model work together. With three cards visible the engine uses the two with the fastest
link between them. A mix of models is refused at startup; to use one card of a mixed system, select it with
`ZE_AFFINITY_MASK`.

The kernels are compiled ahead of time for one die. A build started on a card of another die is refused at the first
module load, and the message names the build the card takes. The memory plan uses the memory the card reports.

## Arc Pro B70

| Property | Value |
|---|---|
| Xe-cores | 32 |
| EUs (execution units, 8 per Xe-core) | 256 |
| Maximum clock | 2.8 GHz |
| Memory | 32 GB GDDR6, 32,656 MB reported by the driver |
| Memory bandwidth, peak | 638 GB/s |
| L2 cache | 24 MB |
| SLM (shared local memory, the scratch a work-group shares) | 128 KB |
| Sub-group sizes | 16, 32 |

## Arc Pro B65

The Arc Pro B65 runs the same build as the B70.

## Arc Pro B60

The Arc Pro B60 has 20 Xe-cores, 160 EUs and 24 GB of GDDR6, of which Level Zero reports 25.2 GB (decimal). It takes the
image `urakozz/intel-arc-inference-server:<version>-bmg-g21` or the tarball
`intel-inference-server-<version>-bmg-g21-linux-x86_64.tar.gz`. To build the image from source:

```sh
docker build --target runtime --build-arg B70_OCLOC_DEVICE=bmg-g21 -t b70-serve:bmg-g21 .
```

One B60 serves Qwen4-35B-A3B with its DFlash 2 drafter at 131,072 tokens of context:

```sh
docker run --rm --device /dev/dri --group-add $(getent group render | cut -d: -f3) \
    -v ~/.cache/huggingface:/root/.cache/huggingface -p 8000:8000 \
    b70-serve:bmg-g21 urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ \
    --parallel 1 --n-gram-location ram --prefill-chunk 2048 --kv-cache int8 --prefix-split-last
```

- `--prefill-backend l0-int8` reads prompts faster, 17 % at 4k ([16-int8-prefill.md](16-int8-prefill.md)).
- `--n-gram-location ram` pins the 20.8 GB n-gram table in host memory. On a 64 GB host that runs other work, lower the
  16 GiB the engine keeps free, for example with `B70_HOST_MARGIN_GB=4`

The setup uses 21.05 of the card's 23.91 GiB. Speeds: [benchmarks.md](benchmarks.md#arc-pro-b60)

## Arc B580

The Intel Arc B580 (`0xE20B`, Battlemage G21) is recognized as an untested card. Because the default CMake
kernel target is `bmg-g31`, build with `-DB70_OCLOC_DEVICE=bmg-g21` when targeting a B580 directly.

## Intel D270

The Intel D270 (Crescent Island) has experimental support.

It needs Linux 7.5 or newer and the GuC firmware 70.86.0, 70.83.0 at least ([guc-firmware.md](guc-firmware.md)). It takes
the image `urakozz/intel-arc-inference-server:<version>-cri` or the tarball
`intel-inference-server-<version>-cri-linux-x86_64.tar.gz`. To build the image from source:

```sh
docker build --target runtime --build-arg B70_OCLOC_DEVICE=cri -t b70-serve:cri .
```

## Two and four cards

Two cards need peer access: each card reads and writes the other's memory over PCIe without a copy through host memory.
It needs Linux 7.4 or newer and both cards under one PCIe root complex. When two visible cards cannot reach each other's
memory in both directions, the engine runs on one of them and says so at startup, and `--parallel tp` is refused. Four
cards run as two such pairs, and the engine picks the pairing with the fastest links.

Tensor parallel (`--parallel tp`, every layer split across two cards) exchanges partial results over this link in every
layer, so PCIe bandwidth sets part of its speed.

Resizable BAR, the window through which the host and the other card reach a card's memory, should cover the whole 32 GB.
The `xe` kernel driver resizes it when it loads.

Two-card mode also needs GuC firmware 70.83.0 or newer: [guc-firmware.md](guc-firmware.md)

### Device selection

The engine uses every card the driver shows. `ZE_AFFINITY_MASK` limits which: `ZE_AFFINITY_MASK=1` runs on the second
card alone. The startup log lists each card with its name, device id, Xe-cores, clock and memory.

### Driver versions

| | version |
|---|---|
| Linux kernel | with the `xe` driver; 7.4 or newer for two cards |
| compute runtime (`libze-intel-gpu1`, `intel-opencl-icd`, `intel-ocloc`) | 26.44.40734.11 |
| IGC (Intel Graphics Compiler) | 2.43.10 |
| Level Zero loader | 1.34 |
| GuC firmware (`xe/bmg_guc_70.bin`) | 70.83.0 or newer for two cards |

The Docker image carries every version in this table except the kernel and the firmware, which are the host's.

## Memory bandwidth

Generating one token reads every active weight once, so memory bandwidth sets the decode speed. The peak is 638 GB/s. A
kernel that only reads memory sustains 590 GB/s through Level Zero, and the project's performance figures are stated
against that value. `tools/probe/probe_bw` measures it.

The card compresses device memory losslessly. A bandwidth test must fill its buffers with incompressible data, or it
reports more than the memory can carry.

## The matrix engine

The matrix engine runs one instruction, DPAS (dot-product accumulate systolic), which multiplies a tile of one matrix by
a tile of another and accumulates the result. K is the number of elements summed per output.

| operands | K | rate | relative to bf16 |
|---|---:|---:|---:|
| bf16 x bf16 | 16 | 183 TFLOP/s | 1x |
| fp16 x fp16 | 16 | 183 TFLOP/s | 1x |
| int8 x int8 | 32 | 367 TOP/s | 2x |
| int8 x int4 | 32 | 367 TOP/s | 2x |
| int4 x int4 | 64 | 734 TOP/s | 4x |
| int2 x int2 | 64 | 734 TOP/s | 4x |

The bf16 peak is 32 Xe-cores x 2,048 operations per clock x 2.8 GHz. `tools/probe/probe_dpas_rate` measures the table.

FP4 (`e2m1`), FP8 and the block-scaled MX forms have no matrix-engine path on these cards. The engine serves weights
released in NVFP4 and MXFP8 by decoding them in the kernels ([02-formats.md](02-formats.md)).
