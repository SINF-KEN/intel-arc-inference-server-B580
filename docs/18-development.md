# Development: b70-decode

This page covers `b70-decode`, the engine without the server, and the host tests. `b70-decode` reads prompt token ids from a
file, runs one request on the same copy of the model, prompt pass and rounds as `b70-serve`, and writes the generated ids to
stdout. Decoding is greedy, so a run is reproducible. Use it to compare outputs, to measure speed (`--bench`) and to time each
GPU launch of a decode step (`--profile`).

```sh
# 128 ids after a prompt, with the MTP drafter
b70-decode <snapshot-or-repo> --ids prompt.ids --n 128 --spec mtp

# speed: 256 ids generated after a prompt of 4,096
b70-decode <snapshot-or-repo> --bench --prefill-length 4096 --tg 256
```

The binary is in the release tarball and the Docker image, and at `build/src/cli/b70-decode` in a source build.
`tools/oracle/tokenize.py` turns text into an `--ids` file.

## Flags

| flag | default | what it does |
|---|---|---|
| `--ids FILE` | - | prompt token ids, separated by whitespace; the generated ids go to stdout, one a line |
| `--n N` | - | how many ids to generate |
| `--spec auto\|off\|mtp\|dflash`, `--spec-max K` | `off` | the drafter and its most tokens a round, as in the server ([17-running-models.md](17-running-models.md#b70-serve-flags)) |
| `--draft-model PATH` | the model's downloaded drafter | the drafter for `--spec dflash`: DFlash 2, or DSpine for Qwen3.8-27B |
| `--max-len L\|auto` | `16384` | the context length, prompt plus output; `auto` is the largest that fits |
| `--parallel auto\|1\|tp` | `auto` | `tp`, tensor parallel over two cards, where two are there; `1`: one card ([17-running-models.md](17-running-models.md#two-cards)) |
| `--kv-cache bf16\|int8` | `bf16` | the format of the KV cache |
| `--prefill-backend l0\|l0-int8` | `l0` | the format of the prompt pass ([16-int8-prefill.md](16-int8-prefill.md)) |
| `--ram-gb G` | `0` | Mistral 5 only. Limit the embedding and experts pinned in host RAM to G decimal GB per copy. Zero leaves the cap unset. The available-memory check and host margin still apply |
| `--host-experts auto\|gpu\|cpu` | `auto` | how experts held in host memory are computed |
| `--n-gram-location ssd\|ram\|auto` | `auto` | where the n-gram table is read from; `auto`: host memory on two cards where it holds the table, the experts there and a 16 GiB margin, else the drive |
| `--weights-cache DIR` | off | every chat model: keep the converted weights in DIR and read them at the next start |

Developer flags:

| flag | default | what it does |
|---|---|---|
| `--bench` | off | time `--tg` generated ids behind a prompt of `--prefill-length`, or of `--depth` ids, and print Markdown rows for decode and for the prompt pass. With `--ids` and `--n` the greedy ids are printed first, then the bench runs on the same load |
| `--depth D` | `4096` | the prompt's length for `--bench` without `--prefill-length`, and for `--profile` |
| `--prefill-length N[,N...]` | - | `--bench`: the prompts' lengths. Several run on one load, in order, after one untimed warm-up pass |
| `--tg N` | `256` | ids to generate in `--bench` |
| `--audio-seconds S[,S...]` | - | d1-Omni-2B, `--bench`: encode a noise clip of S seconds, then run the pass over it with 1 and 16 questions |
| `--prefill-chunk auto\|4k\|8k\|16k\|N` | `auto` | positions per prompt chunk. A width that does not fit the memory plan is refused |
| `--profile`, `--steps N` | off, `32` | time every launch of a prompt of `--depth` ids and of N rounds behind it |
| `--requests N` | `1` | `--profile`: so many requests write at once, each behind `--depth` ids of its own |
| `--dump-taps FILE` | - | with `--ids` and `--n`: write what the model's block drafter reads of each position, the top 64 logits and their log-sum-exp, for offline analysis of a drafter. Several prompts: comma-separated lists of equal length |

d1-Omni-2B and d1-2B support `--bench` only. Environment variables are in
[environment-variables.md](environment-variables.md).

## Profiling

`--profile` times each launch with Level Zero timestamps and prints, for each card, the totals per kernel and per layer:
first of the prompt pass, then of each list the rounds ran, then every launch of a step's list. For the prompt pass it
also prints every launch with its start, and the time in which nothing ran on the card ahead of each kernel: there its
list waited, on two cards mostly for the other card's rows. The rounds are the server's:
with `--spec` they draft, and with `--requests` several requests share them. The drafter's own launches are not among them.
Timestamps add overhead: the round's time in the line above the lists is that of rounds without them, and other speeds
come from `--bench`

`tools/probe/step_budget.py` holds that output against the time each kernel's bytes or arithmetic need at least; `--prompt`
does so for the prompt pass. `B70_PREFILL_PROFILE=1` prints the time of each phase of a prompt pass, `2` that of every
kernel ([environment-variables.md](environment-variables.md#diagnostics))

## Comparing speeds

`b70-serve` picks the drafts of a round from their odds and from the time each step takes, so two builds can draft
different counts for the same text. The line `drafts: ...` behind each request's line in the log says what was drafted:
the steps, how many of them had no drafts, and for each source (the drafter, the request's own text) its steps, how many
verified a tree, the drafts kept and the steps by depth.

## The kernels a build holds

A build of everything writes the names of its device binaries beside them (`kernels/kernels.list`, the `kernel_list`
target), and a start refuses a kernel directory that lacks one of them, by name. A
build of a few targets writes no list and keeps the one that is there, less the names no CMake line declares any more.

The `kernels` tests hold the names the engine asks for against the build. They start every model of their list on a
stand-in for the Level Zero driver that needs no card, on one card and two, with both prompt passes, both K/V forms and
every drafter, walk the prompt pass and every list, and fail with the name of any binary that is asked for and not there.
They need the models' checkpoints and every kernel built, and run at night:

```sh
cmake --build build --target host_tests
ctest --test-dir build -L '^kernels$'
```

A short set of them is part of the host tests (label `kernels_short`, a few minutes): every model on one card and on two,
the lossless pass with one drafter and the int8 pass with the drafting head where it has one, without the long prompt's
positions. A model is added to both by its name in the list at the end of `tests/CMakeLists.txt`

## Host tests

Tests with the CTest label `host` need no GPU, no model files and no `ocloc`:

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DB70_DEVICE_KERNELS=OFF
cmake --build build --target host_tests
ctest --test-dir build -L host --output-on-failure
```

A source build needs Python 3 beside CMake and Ninja: `third_party/httplib/split.py` cuts the vendored cpp-httplib header
into its declarations and one file of implementation, which is compiled once.

`.github/workflows/host-tests.yml` runs them on every push to `main` and every pull request, in the Dockerfile's
`toolchain` stage. The tests that decode WebP need libwebp 7 and are reported as skipped without it. A new test that needs
no device carries the label `host`: by the `B70_HOST_TESTS` list at the end of `tests/CMakeLists.txt`, or where it is added.
`host_tests` then builds the programs it runs, and the configuration stops at one that is no target of the build.

The components a model plugs into are tested on a small model of two layers whose kernels are host functions, on a
stand-in for the Level Zero driver that needs no card ([21-adding-a-model.md](21-adding-a-model.md)).

Tests that need a GPU fail on a machine without one, and are reported as skipped when `CI` was set at configure time.
Tests that need model files or reference data are skipped when those are absent (`B70_DATA`,
[environment-variables.md](environment-variables.md)).
