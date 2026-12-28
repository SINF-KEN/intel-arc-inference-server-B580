# intel-inference-server (Linux tarball)

An LLM inference server for Intel Arc Pro B70, B65 and B60 cards, without Docker. Extract it anywhere and run
`bin/b70-serve`, a server with OpenAI- and Anthropic-compatible APIs, or `bin/b70-decode`, a command-line decoder and
benchmark.

Each release has three tarballs, one per GPU type the kernels are compiled for:

| Card | Tarball |
|---|---|
| Arc Pro B70, B65 | `intel-inference-server-<version>-linux-x86_64.tar.gz` |
| Arc Pro B60 | `intel-inference-server-<version>-bmg-g21-linux-x86_64.tar.gz` |
| Intel D270 (experimental support) | `intel-inference-server-<version>-cri-linux-x86_64.tar.gz` |

A card refuses the other type's kernels at start, and the message names the right tarball.

```sh
tar -xzf intel-inference-server-1.15.0-linux-x86_64.tar.gz
cd intel-inference-server-1.15.0
```

## What is inside

```
intel-inference-server-1.15.0/
├── bin/
│   ├── b70-serve     # the server, port 8000 by default
│   ├── b70-decode    # greedy decoding from token ids, benchmarks and profiles
│   └── b70-visiond   # the image encoder b70-serve starts with --vision-sidecar on
├── kernels/          # the compiled GPU kernels
├── lib/              # GCC 16's libstdc++ and libgcc_s, found through the binaries' rpath
├── README.md
├── LICENSE
├── LICENSING.md
├── ADDITIONAL-PERMISSIONS.md
├── THIRD-PARTY-NOTICES
├── LicenseRef-Proprietary-Components.txt
└── SOURCE            # the repository URL and the matching tag
```

## Host requirements

| Component | Version |
|---|---|
| Linux kernel with the `xe` driver | 7.4 or newer for two or more cards, 7.5 or newer for the D270 |
| Intel compute runtime (`libze-intel-gpu1`) | 26.44.40734 or newer; tested with 26.44.40734.11, IGC 2.43.10 and gmmlib 22.10.2 |
| Level Zero loader (`libze1`) | tested with 1.34.0 |
| glibc | 2.43 or newer |
| OpenSSL | 3 (`libssl.so.3`) |
| libwebp | 7 (`libwebp.so.7`), for WebP image input only |

On Ubuntu 26.04:

```sh
sudo add-apt-repository -y ppa:kobuk-team/intel-graphics
sudo apt install libze1=1.34.0-1~26.04~ppa1 libze-intel-gpu1=26.44.40734.11-1~26.04~ppa1 \
  libigc2=2.43.10-1~26.04 libigdfcl2=2.43.10-1~26.04 libigdgmm12=22.10.2-1~26.04~ppa1 libwebp7
```

The user that runs the server needs access to the render nodes, usually through the `render` group
(`stat -c %G /dev/dri/renderD128` names it). Two or more cards also need GuC firmware 70.83.0 or newer. The hardware
requirements are in `docs/01-hardware.md` and `docs/guc-firmware.md` of the
[repository](https://github.com/urakozz/intel-arc-inference-server).

## Running

The engine never downloads a model. Put it in the Hugging Face cache first, then start the server:

```sh
hf download urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ --exclude "*-of-00004.safetensors"
./bin/b70-serve urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ
```

`HF_HOME` names another cache directory, and `ZE_AFFINITY_MASK` selects the cards (`ZE_AFFINITY_MASK=0,1`). `--help` lists
every flag of each program. The documentation of every model and flag is in the
[repository](https://github.com/urakozz/intel-arc-inference-server/blob/main/docs/17-running-models.md).
