# Reference implementations

The tools in this directory compute reference outputs for the engine's tests: the original models in Hugging Face
`transformers`, and drafters in plain PyTorch, run on the CPU. The tests compare the engine with these files
([docs/14-golden-gate.md](../../docs/14-golden-gate.md)). Nothing here is needed to run the engine.

## The container

`tools/oracle/Dockerfile` builds the reference environment: Ubuntu 26.04, Python 3.14, CPU PyTorch 2.15.0 and the packages
of `requirements.txt` (`transformers` 5.24.1). It has no GPU software.

```sh
docker build -f tools/oracle/Dockerfile -t b70-oracle:2 -t b70-oracle:latest tools/oracle
```

`tools/oracle/run_in_container.sh '<command>'` runs a command in it, with the repository at `/ws`, the Hugging Face cache
read-only at `/hf`, `$B70_DATA/oracle-out` at its own path, and `$SNAP` set to the checkpoint's snapshot directory. Its
settings (`ORACLE_MODEL`, `ORACLE_SNAP`, `ORACLE_THREADS`, `ORACLE_MEMORY` and others) are listed in
[docs/environment-variables.md](../../docs/environment-variables.md).

Some references need another version of `transformers` and run in their own Python environment:

| Reference | `transformers` | Packages |
|---|---|---|
| Qwen4-35B-A3B, Qwen3.8-Flash-Next (`qwen4exp_ref.py`), image fixtures and vision towers | 5.26 | `torchvision` and `pillow` for images |
| Inkling 2 Mini (`inkling_ref.py`) | the commit in its requirements file | `inkling2_requirements.txt` |
| d1-Omni-2B, d1-2B (`d1_ref.py`) | 5.19.0 | `d1_requirements.txt` |
| Muse Glimmer 1.5 (`muse_ref.py`) | 5.27.1 | `muse_requirements.txt` |

## Running it

Run the commands on the machine that holds the checkpoint, from the repository root, with `B70_DATA` set. A golden set
belongs to one checkpoint.

```sh
# the three standard prompts, one after another; about 17 minutes and 62 GiB of memory for Qwen3.8-27B
tools/oracle/golden.sh

# read the files back in a separate process: lengths, finite values, the decoded text
tools/oracle/check.sh

# another checkpoint, to another directory
OUT_DIR=$B70_DATA/oracle-out/qwen38/my-export ORACLE_SNAP=/path/to/snapshot tools/oracle/golden.sh
```

One prompt by hand:

```sh
tools/oracle/run_in_container.sh 'python3 tools/oracle/tokenize.py "$SNAP" encode prompt.txt > prompt.ids'
tools/oracle/run_in_container.sh 'python3 tools/oracle/dump.py "$SNAP" \
  --prompt prompt.ids --out $B70_DATA/oracle-out/qwen38/golden/prompt.golden.safetensors --gen 32'
```

`run_in_container.sh` limits the memory to 64 GB; a run that needs more sets `ORACLE_MEMORY`. With less memory than the
dequantised model needs, `dump.py --stream` holds one decoder layer at a time and gives the same bits.

Outputs go to `$B70_DATA/oracle-out/<model>/<set>/`. A test whose set is missing is skipped.

The prompts are in `tests/golden/prompts/`: `prose` (42 ids), `code` (61), `cjk` (38) and `long` (2,820).

## What is in a golden file

One `safetensors` file per prompt, batch size 1. For Qwen3.8-27B:

| Name | dtype | shape | Meaning |
|---|---|---|---|
| `resid.L{0..63}` | bf16 | `[T, 5120]` | output of each decoder layer |
| `mixer.L{0..63}` | bf16 | `[T, 5120]` | output of the attention or delta-net block, before the residual add |
| `mlp.L{0..63}` | bf16 | `[T, 5120]` | output of the MLP, before the residual add |
| `gdn_state.L{i}` | f32 | `[48, 128, 128]` | the recurrent state after the prompt, delta-net layers only |
| `conv_state.L{i}` | bf16 | `[10240, 4]` | the convolution window after the prompt, delta-net layers only |
| `logits` | f32 | `[T + gen, 248320]` | every prompt position, then one row per generated step |
| `tokens` | i32 | `[gen]` | the greedy continuation |

`tokens[0]` is the argmax of `logits[T-1]`, and `tokens[j+1]` the argmax of `logits[T+j]`. The metadata names the snapshot,
the prompt ids, the attention implementation and the group size. The logits come from a bf16 model, so every value lies on
the bf16 grid and two candidates can tie exactly.

`dump.py` writes no file when a tensor of the checkpoint is missing or unexpected, a layer contributes no state, or a value
is not finite.

## How the reference is built

- The model is built from its config, and the weights are loaded from a state dict that `dequant.py` converts:
  `w = bf16((q − 8) · scale)`, the product in fp32 with one rounding. `tests/golden/dequant_fixture.safetensors` holds the
  C++ loader to the same convention bit for bit.
- Attention is `eager`, with the softmax in fp32. The delta-net layers run the pure-PyTorch code of `transformers`.
- The engine keeps int4 weights as they are and applies the scale to the sum of a group, so its activations differ from the
  reference's in the last bits. The gate therefore compares tokens; tensor similarities are diagnostics.
- Scripts in this directory must not import the standard library's `tokenize` by accident, because `tokenize.py` shadows
  it: remove the script's directory from `sys.path` first, or run Python with `-P`.

## Tools

Each tool's docstring holds its full usage.

### Text references

| File | What it does |
|---|---|
| `dequant.py` | the int4 GPTQ conversion, and the fixture the C++ loader is tested with |
| `tokenize.py` | encodes text to ids and decodes ids, without a chat template |
| `dump.py` | the Qwen3.8-27B reference for one prompt |
| `golden.sh`, `check.sh` | the standard golden set, and its check |
| `make_long_prompt.sh` | builds the `long` prompt from the three short ones |
| `last_logits.py` | the last row's scores at several lengths of a long prompt |
| `stream.py` | layer-streamed weights for the other tools |
| `qwen_forced.py` | the fp32 judge's reference for Qwen3.8-27B: scores along a given continuation |
| `qwen4exp_ref.py` | Qwen4-35B-A3B and Qwen3.8-Flash-Next: `run`, `forced`, `ppl`, `image`, `trace` (expert routing) and `facts` |
| `qwen4exp_mtp.py`, `mtp_ref.py` | the MTP heads of the Qwen4 family and of Qwen3.8-27B |
| `inkling_ref.py` | Inkling 2 Mini: `run`, `forced`, `acceptance` |
| `d1_ref.py`, `d1_golden.py` | d1-Omni-2B and d1-2B: one pass over a request, and the golden request set |
| `muse_ref.py`, `muse_golden.sh` | Muse Glimmer 1.5: `run`, `facts`, `weights`, `hfcheck`, and the golden set ([below](#muse-glimmer-15-text-reference)) |
| `d1_serve_check.py` | the decision API of a running `b70-serve` against the model's own runner |
| `device.py` | runs the fp32 references on a GPU (`--device xpu`), after checking the GPU's fp32 precision |
| `ref_compare.py` | compares two reference sets of the same contexts |

### Drafters

| File | What it does |
|---|---|
| `dflash_ref.py` | the DFlash and DFlash 2 drafters in fp32 |
| `dspine_ref.py`, `inkling_dspark_ref.py` | the DSpine drafter, and Inkling's built-in drafter head |
| `dump_taps.py` | the target model's hidden states that a drafter reads, over a prompt and its continuation |
| `dflash_accept.py`, `mtp_accept.py` | how many drafts the target accepts on recorded text |
| `dflash_d1.py`, `dflash_engine_accept.py` | the engine's drafts against the reference's on the same inputs |
| `drafter_replay.py` | tokens per round of a drafter on recorded text, as chains and as trees |
| `gen_dflash2_seed.py` | writes a drafter's acceptance table into the engine's source |

### Vision and audio

| File | What it does |
|---|---|
| `qwen4_vision_ref.py`, `inkling2_vision_ref.py` | the vision towers in bf16 and fp32, on synthetic or given images |
| `qwen4_image_fixtures.py`, `inkling2_image_fixtures.py` | the image preprocessing fixtures of `tests/vision/` |
| `hostile_image_corpus.py` | malformed and oversized images for `hostile_image_test` |
| `audio_fixtures.py` | the audio decoding fixtures of `tests/audio/` |

### Quantisation studies

| File | What it does |
|---|---|
| `int8_sim.py` | the int8 prompt pass's and int8 head's roundings in fp32 |
| `kv_int8_probe.py`, `inkling_kv8_kld.py` | the effect of the int8 KV cache on the scores |
| `lm_head_probe.py` | the effect of the int8 output head |
| `offload_curve.py` | from routing traces: how often the experts on the card are used, and the routing profile the engine loads |

## Fixtures

Several C++ tests read small committed fixtures that these tools write: `qwen4exp_fixture.py`, `qwen4exp_ple_fixture.py`,
`qwen4exp_mtp_fixture.py`, `qwen4_mrope_fixture.py`, `dflash_fixture.py`, `kv8_sim_fixture.py`, `d1_decide_fixture.py`,
`muse_fixture.py`. Each docstring holds the command and the target file. For example:

```sh
tools/oracle/run_in_container.sh 'python3 tools/oracle/qwen4exp_ple_fixture.py \
  "$SNAP/config.json" tests/loader/qwen4exp_ple_fixture.h'
```

`*_make_tiny.py` write small random checkpoints, so that the references and loaders can be tested without a model.

## Tests of the references

The `test_*.py` files check the references against `transformers` or against an independent implementation, mostly on tiny
models:

```sh
tools/oracle/run_in_container.sh 'python3 tools/oracle/test_dflash_ref.py'
python -m pytest -q tools/oracle/test_inkling_ref.py
python -m pytest -q tools/oracle/test_d1_ref.py
```

## Muse Glimmer 1.5 text reference

`muse_ref.py` restates two implementations and is held to each bitwise on a tiny checkpoint in the release's own
packed form: `--recipe hf` is transformers 5.27.1's `modeling_muse_glimmer.py` on the dequantised weights (W4A16), and
`--recipe qat` (the default) is the recipe the INT4 release was trained for (`qat_quantization_spec.json`: per-token int8
activations into every linear and the head, 4-bit K/V on the 13 global layers) with the roundings of Meta's ExecuTorch
port (`pytorch/executorch` `examples/models/muse-glimmer`, what `muse-inference` serves). The docstring lists every
rounding. Two facts the spec does not say and the port does: the activation's `codes * scale` is rounded to bf16 before
the GEMM, and K's 4-bit groups of 32 run in the port's interleaved head_dim order (its converter interleaves the q/k rows
the release stores half-split), so in the release's order group j of K holds dims 16j..16j+15 and 64+16j..64+16j+15.
The tiny model's query scale is the port's `43.7840518911 / sqrt(head_dim)`, which is the 30B's 3.87.

Set up a CPU venv from `tools/oracle/muse_requirements.txt` (torch 2.16 from PyTorch's CPU index first, pinned
`transformers==5.27.1`). Then, from the repository root:

```sh
MUSE_ET=<executorch checkout>/examples/models/muse-glimmer python -m pytest -q tools/oracle/test_muse_ref.py
python -m tools.oracle.muse_make_tiny $B70_DATA/oracle-out/muse/tiny --layers 2 --real-widths
S=<snapshot of meta-models/Muse-Glimmer-1.5-30B-INT4>
BF16=<snapshot of meta-models/Muse-Glimmer-1.5-30B>
python tools/oracle/muse_ref.py facts $S
python tools/oracle/muse_ref.py weights $S $BF16
python tools/oracle/muse_ref.py hfcheck $S --layers 4 --gen 4
python tools/oracle/muse_ref.py hfcheck $BF16 --layers 4 --gen 4
PYTHON=<venv>/bin/python SNAP=$S tools/oracle/muse_golden.sh
```

`muse_ref.py weights` checks all 627 language-model tensors between `Muse-Glimmer-1.5-30B-INT4` (`a40eef96`) and the
BF16 release (`4bc2b405`): 0/627 are byte-exact because the INT4 release is QAT-trained from BF16 (unquantised norms
match to cos 0.999999 / max abs 0.03125; quantized linears match within ~0.5 quantization step, worst cos 0.977729 on
`layers.51.self_attn.v_proj`). Both checkpoints pass `muse_ref.py hfcheck` bitwise against `transformers==5.27.1` on
4 real layers (3 sliding + 1 global, 16 prompt ids + 4 cached decode steps).

Without `MUSE_ET`, or without torchao, the two ExecuTorch tests skip and the other nine run (including `dequant.py`
parity, window boundaries 6/8/12, and high start position `pos0 = 1,000,000`). The tokenizer prepends BOS `200000`, so
the committed prompt id files live at `tests/golden/prompts/muse_{prose,code,cjk,long,4k,agentic}.ids` and
`muse_golden.sh` regenerates `$B70_DATA/oracle-out/muse/qat-{bf16,f32}/{prose,code,cjk}.golden.safetensors` (`--gen
32`). The golden file holds `embed`, `mixer.L*`, `mlp.L*`, `resid.L*` (prompt rows), `logits` (every row), `tokens`
and `nll`.

`run` takes several `--prompt` / `--out` pairs and loads each layer once a pass for all of them, so a greedy step
costs one dequant of the model whatever the number of prompts. For the long prompts: `--chunk 1024` cuts the prompt
pass into 1024-row passes through the cache, `--taps resid` keeps `resid.L*` only (`none`: no taps), and the file is
written in place, so memory does not grow with the prompt. The bf16 twin of a judge is `--mode bf16 --force
<f32 golden>`: the judge's tokens run inside the prompt passes, so its rows are in the judge's context. `--device xpu`
runs the f32 mode on a GPU (`device.py`). `--split-scale 2` is a variant, not the recipe: the inputs of o_proj and
down_proj take one int8 scale for each half of their columns in place of one scale a row, as two cards that each hold
half of the heads and of the SwiGLU intermediate compute without an exchange; run it forced with the judge's tokens
and compare the logits with the judge's.

```sh
P=tests/golden/prompts; O=$B70_DATA/oracle-out/muse
python tools/oracle/muse_ref.py run $S --mode f32 --chunk 1024 --taps resid --max-prompt 16384 \
  --prompt $P/muse_long.ids --out $O/qat-f32/long.golden.safetensors \
  --prompt $P/muse_4k.ids --out $O/qat-f32/4k.golden.safetensors
python tools/oracle/muse_ref.py run $S --mode bf16 --chunk 1024 --taps resid --max-prompt 16384 \
  --prompt $P/muse_long.ids --out $O/qat-bf16/long.golden.safetensors --force $O/qat-f32/long.golden.safetensors
python tools/oracle/muse_vision_ref.py --weights $S --image tests/vision/fixtures/rgba_alpha_ramp.png
```

The fp32 judge does not reproduce itself row for row: its int8 activation codes still round, so one code that falls
the other way (the order of an fp32 sum is enough: a prompt in one pass or in 16-row passes) moves every later row,
and the recipe in another pass shape, the bf16 twin and the two-scale variant all sit at the same distance from the
judge - on the 30B's prose prompt mean KL 0.034 to 0.047, another top id in 9 to 13 of 75 rows and a row cosine
median of 0.9983 to 0.9986, on code mean KL 0.004 to 0.007 and no row; the residual of the twin is 2 % from the
judge's after layer 0 and 20 % after the last. `muse_golden_test` therefore holds the engine to that spread
(`spread:` the set `qat-f32-reorder`, `baseline:` the twin) and not to a row cosine.
