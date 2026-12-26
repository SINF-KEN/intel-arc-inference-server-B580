# Development: b70-decode

`b70-decode` is the engine without the server. It reads prompt token ids from a file, runs them through the same
prompt pass and decode step as `b70-serve`, and writes the generated ids to stdout, greedy. That makes a run exactly
reproducible: the tests and the reference comparisons use it, `--bench` prints a speed row, and `--profile` times
every launch of the decode step.

```
# 128 ids after a prompt, MTP on
./build/src/cli/b70-decode <snapshot-or-repo> --ids prompt.ids --prefill --n 128 --spec mtp

# a speed row: 256 ids generated after 4,096 ids of context
./build/src/cli/b70-decode <snapshot-or-repo> --bench --depth 4096 --tg 256
```

## Flags

The usual flags:

| flag | default | what it does |
|---|---|---|
| `--ids FILE` | - | prompt ids, whitespace-separated; generated ids go to stdout |
| `--n N` | - | ids to generate |
| `--prefill` | off | run the prompt through the chunked prefill |
| `--spec auto\|off\|mtp\|dflash`, `--spec-max K` | `off` | as for `b70-serve` ([17-running-models.md](17-running-models.md#b70-serve-flags)) |
| `--max-len L\|auto`, `--parallel auto\|1\|tp`, `--kv-cache`, `--prefill-backend` | `16384`, ... | as for `b70-serve` ([17-running-models.md](17-running-models.md#b70-serve-flags)) |
| `--layers N\|auto` | - | load only the first N layers (Kolibri-1, Qwen3.8-Flash-Next on `tp`) |
| `--host-experts auto\|gpu\|cpu` | `auto` | as for `b70-serve` ([17-running-models.md](17-running-models.md#b70-serve-flags)) |
| `--draft-model PATH` | - | `--spec dflash`'s drafter: Qwen3.8's (required; DFlash 2 or DSpine) or Inkling 2 Mini's DFlash 2 (packed int4 g64 export or bf16 release, loaded as int8) |
| `--max-num-seqs N` | `1` | Qwen3.8-Flash-Next: the engine `b70-serve --max-num-seqs N` runs (N requests' state on one KV page pool), request 0 timed alone |
| `--n-gram-location ssd\|ram\|auto` | `ssd` | as for `b70-serve`; with `ssd`, `--ids` also checks every step's n-gram table row ids against the card's |
| `--dense-weights int8\|int4` | `int8` | Mistral 5 non-expert dense weights form (`int8` default; `int4` leaves more VRAM for hot experts) |

Developer flags:

| flag | default | what it does |
|---|---|---|
| `--bench` | - | time `--tg` generated ids after `--depth` ids of context (or a `--prefill-length N` prompt); prints a markdown row. d1-Omni-2B runs only this, with `--prefill-length a,b,...`: one pass a length at 1 and 16 questions |
| `--depth D` | `4096` | context before decoding, for `--bench` / `--profile` |
| `--prefill-length N` | - | `--bench`, exclusive with `--depth`: prefill N ids and print the prefill row too. A comma list (`4096,32768`): each length on one load, in that order, from the loaded state; one untimed pass of the first length and its `--tg` ids run before them (a 4k pass timed first in a fresh process reads lower) |
| `--audio-seconds S` | - | d1-Omni-2B, `--bench` only: a seeded noise clip of S seconds (a comma list: `10,60,600`), its log-mel features on the host and its encode on the card (a warm-up and the median of five), then the pass with the clip heading the state at 1 and 16 questions; with `B70_PREFILL_PROFILE=2` one more encode and pass a length print their launches by stage |
| `--tg N` | `256` | ids to generate in `--bench` |
| `--prefill-chunk auto\|4k\|8k\|16k\|N` | `auto` | positions per prefill chunk: `auto` is the planner's pick, a width plans its scratch and is refused when the binaries are not built that wide or it does not fit (how it trades memory for speed: [17-running-models.md](17-running-models.md)) |
| `--profile`, `--steps N`, `--repeats R` | -, `32`, `1` | per-launch timing of the decode step |
| `--dump-taps FILE` | - | Inkling 2 Mini or Qwen4-35B-A3B (one card; Qwen4-35B-A3B's `--ids` and `--dump-taps` take comma lists, one output a prompt): write the drafter's tap rows (the prompt's last 2048 positions and each generated one), the head's top 64 logits and their log-sum-exp, for an offline drafter acceptance measurement |
| `--spec-fixed-k` | off | `b70-serve`, MTP and DFlash: draft `--spec-max` ids every round and verify them all, instead of the count the measured round costs pick. The adaptive count follows timings, so two builds with different round costs can draft different counts; a verify row's bits do not depend on the list width, so the text matches, but the accepted counts and the speed reading do not compare. With the count fixed both sides of a served A/B draft alike. For A/B ratios only - a served number for the README or the benchmarks comes from a default run, and a change that works by moving the adaptive count's choice does not show under it |
| `--prefill-chunk auto\|4k\|8k\|16k\|N` | `auto` | `b70-serve`: the same width as `b70-decode`'s; with several requests (`--max-num-seqs` above 1, `--parallel replica`) also the most prompt ids one request gets in a prefill call and the rows of a prompt pass, a multiple of 64 up to the width the engine planned. For A/Bs of the width, also switched in place (`POST /v1/control/reconfigure`) |
| `--plan` | off | Inkling 2 Mini: print the memory plan from the checkpoint's headers (both cards' with `--parallel tp`; with `--max-len`, `--spec`), then exit |

Environment variables (test switches, tool settings, the Hugging Face cache): [environment-variables.md](environment-variables.md).

## Host tests

Tests labelled `host` need neither a GPU nor `B70_DATA`. They build and run without any device binary: configure with
`-DB70_DEVICE_KERNELS=OFF` (default `ON`), which skips the ocloc compile and keeps every kernel name declared, then
`cmake --build build --target host_tests` and `ctest --test-dir build -L host`. The workflow `.github/workflows/host-tests.yml`
does exactly that on every push to `main` and every pull request, inside the Dockerfile's `toolchain` stage (GCC 16.2,
CMake, the Intel compute stack), with the toolchain and a ccache directory kept in the GitHub Actions cache. A new test
that needs no device joins the `B70_HOST_TESTS` list at the end of `tests/CMakeLists.txt`. With `CI` set at configure time (GitHub Actions sets it) a test that finds no Level Zero GPU is reported skipped; without it, as on the box, it fails. The image tests decode WebP through libwebp 7 (`libwebp7`, which the `toolchain`
stage installs); on a machine without it they are reported skipped.
