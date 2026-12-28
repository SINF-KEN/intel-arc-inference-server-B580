# Documentation

Documentation of the Intel Arc Pro inference server. The project [README](../README.md) has the overview, the current
speeds and the quick start.

## Install and run

| | |
|---|---|
| [01-hardware.md](01-hardware.md) | supported cards, two and four cards, driver versions, memory and compute rates |
| [guc-firmware.md](guc-firmware.md) | the GuC firmware that two or more cards need, how to check it and how to update it |
| [17-running-models.md](17-running-models.md) | download and serve each model; flags, API, metrics, container images, prefix cache, speculative decoding |
| [kubernetes.md](kubernetes.md) | the Helm chart: the GPU device plugin, cards per pod, probes, the model volume |
| [benchmarks.md](benchmarks.md) | measured speeds per model and setup, and how to measure them |
| [19-reproducibility.md](19-reproducibility.md) | which outputs are identical from run to run, per model and mode, and `--deterministic` |
| [20-vision-sidecar.md](20-vision-sidecar.md) | the vision encoder in a process of its own: the Unix-socket protocol, its own view of the cards (the sidecar can sit on a different one), and what each failure looks like |

## How it works

| | |
|---|---|
| [04-architecture.md](04-architecture.md) | the engine as a whole: decode, the prompt pass, several cards, several requests, the prefix cache, the server |
| [03-models.md](03-models.md) | the supported models: shapes, layers, memory |
| [02-formats.md](02-formats.md) | the number formats of weights, activations and the KV cache |
| [11-tokenizer-and-chat-template.md](11-tokenizer-and-chat-template.md) | the tokenizer, chat templates, tool calls and reasoning, streaming |
| [13-loader.md](13-loader.md) | what a checkpoint must contain, the checks at load, the layout on the card |
| [12-kernels.md](12-kernels.md) | reference of the GPU kernels |
| [16-int8-prefill.md](16-int8-prefill.md) | the opt-in int8 prompt pass |

## Develop and verify

| | |
|---|---|
| [18-development.md](18-development.md) | `b70-decode`: reproducible runs, benchmarks and profiles; the host tests |
| [14-golden-gate.md](14-golden-gate.md) | how the engine's output is verified against reference implementations |
| [environment-variables.md](environment-variables.md) | the environment variables of the programs, tests and scripts |
