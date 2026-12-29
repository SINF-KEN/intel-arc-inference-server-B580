# Benchmarks

For the single-card Qwen4-35B-A3B offload experiments, see [Arc B580 placement and routing](qwen4-b580.md).

See [Mistral 5 Nano](#mistral-5-nano-on-arc-b580), [Qwen3-8B](#qwen3-8b-on-arc-b580) and
[commit benchmarks](commit-benchmarks.md) for the fork's B580 measurements.

The test system is a PCIe 3.0 workstation with DDR4-2133 memory and two Intel Arc Pro B70 cards with peer-to-peer
between them; the Arc Pro B60 has [its own table](#arc-pro-b60).

**Prefill** is the model reading the prompt; **decode** is the model writing its answer. All figures are tokens per
second (t/s) unless a table says otherwise. `tp` splits every layer over two cards, `replica` runs one copy of the model
per card ([running on two cards](17-running-models.md#two-cards)).

- [Served decode, one request](#served-decode-one-request)
- [Served decode, several requests](#served-decode-several-requests)
- [The prompt pass](#the-prompt-pass)
- [Decode without a drafter](#decode-without-a-drafter)
- [d1-Omni-2B](#d1-omni-2b)
- [Arc Pro B60](#arc-pro-b60)
- [Reproducing these numbers](#reproducing-these-numbers)

## Served decode, one request

Measured through `b70-serve` with [BetterBench](https://github.com/GGZ14/BetterBench) 0.6.1 (corpus v1: 29 chat prompts
in 8 categories, up to 800 tokens each), its **standard** profile: sampled at temperature 0.7, top-p 0.95, top-k 20.
Thinking is off and the drafter is on (`--spec auto`). A category's figure is the median of its 20 measured requests
(100 for code on Qwen4-35B-A3B W4A16, Qwen3.8-Flash-Next, Muse Glimmer 1.5 and Qwen3.8-27B with DFlash 2; 40, and 200
for code, on Qwen4-35B-A3B W4A16 on one card), decode only: the tokens after the first, over the time from the first
to the last. **Score** is BetterBench's weighted mix (code 0.3, reasoning 0.2, prose 0.15, JSON 0.15, file edits 0.1,
summaries 0.1).

### Qwen4-35B-A3B

| Setup | Score | Code | File edits | JSON | Reasoning | Summaries | Prose | Chat | Math |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| One card | 335 | 393 | 369 | 511 | 237 | 280 | 187 | 316 | 442 |
| Two cards, `tp` | 409 | 459 | 446 | 681 | 284 | 365 | 208 | 364 | 523 |
| Two cards, `tp`, W8A16 | 311 | 347 | 337 | 478 | 240 | 282 | 168 | 279 | 407 |

W8A16 is the high-precision export `urakozz/Qwen4-35B-A3B-W8A16-g64-AutoRound-GPTQ`: every quantised linear is int8,
the routed experts included. It is 61 GB and runs on two cards, with the same int4 drafter. Its distance to the bf16
original, over 46 agentic contexts in fp32:

| Export | KL divergence | Same top token |
|---|---:|---:|
| W4A16 | 0.083 | 93.7 % |
| W8A16 | 0.020 | 97.0 % |

### Qwen3.8-Flash-Next

| Setup | Score | Code | File edits | JSON | Reasoning | Summaries | Prose | Chat | Math |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Two cards, `tp` | 271 | 335 | 335 | 349 | 198 | 228 | 151 | 211 | 332 |

At the model's own sampling settings (temperature 1.0, top-p 0.95, top-k 20) with `--kv-cache int8`:

| Setup | Score | Code | File edits | JSON | Reasoning | Summaries | Prose | Chat | Math |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Two cards, `tp` | 236 | 262 | 284 | 337 | 179 | 209 | 143 | 186 | 304 |

### Inkling 2 Mini

| Setup | Score | Code | File edits | JSON | Reasoning | Summaries | Prose | Chat | Math |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| One card | 191 | 216 | 216 | 247 | 140 | 195 | 131 | 133 | 220 |
| Two cards, `tp` | 249 | 276 | 259 | 325 | 193 | 273 | 171 | 171 | 296 |
| One card, DSpark drafter | 141 | 152 | 201 | 183 | 94 | 153 | 93 | 106 | 140 |
| Two cards, `tp`, DSpark drafter | 187 | 207 | 252 | 253 | 127 | 192 | 115 | 129 | 210 |

The DSpark rows run `--spec mtp`, the drafter inside the model's own release; the others run DFlash 2.

### Muse Glimmer 1.5 30B

| Setup | Score | Code | File edits | JSON | Reasoning | Summaries | Prose | Chat | Math |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| One card | 174 | 201 | 237 | 247 | 95 | 235 | 69 | 89 | 230 |
| Two cards, `tp` | 261 | 300 | 362 | 366 | 137 | 372 | 106 | 134 | 333 |

### Qwen3.8-27B

| Setup | Score | Code | File edits | JSON | Reasoning | Summaries | Prose | Chat | Math |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| One card | 136 | 162 | 150 | 180 | 106 | 129 | 78 | 132 | 177 |
| One card, DSpine drafter | 142 | 168 | 212 | 230 | 87 | 102 | 58 | 123 | 170 |
| Two cards, `tp` | 210 | 256 | 244 | 283 | 153 | 188 | 112 | 188 | 272 |

The DSpine row runs `--spec dflash --draft-model urakozz/Qwen3.8-27B-DSpine-b16-W4A16-g64-AutoRound`, up to 15 drafts a
step; the others run DFlash 2.

## Served decode, several requests

BetterBench's concurrency sweep, greedy (temperature 0): 48 requests a level over the whole corpus, at most N at a time.
The figure is the total of all requests' tokens over the level's wall time. The server runs `--max-num-seqs 16` in the
rows with a 16-request cell and 8 in the others.

| Model | Setup | 1 request | 2 | 4 | 8 | 16 |
|---|---|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B | One card | 309 | 414 | 503 | 617 | - |
| Qwen4-35B-A3B | Two cards, `tp` | 375 | - | - | 774 | 830 |
| Qwen4-35B-A3B | Two cards, `replica` | 277 | 506 | 643 | 802 | - |
| Qwen4-35B-A3B W8A16 | Two cards, `tp` | 276 | 353 | 440 | 520 | - |
| Qwen3.8-Flash-Next | Two cards, `tp` | 232 | 281 | 346 | 420 | 460 |
| Qwen3.8-27B | One card | 130 | - | - | 335 | - |
| Qwen3.8-27B | Two cards, `tp` | 183 | - | - | 438 | 484 |
| Qwen3.8-27B | Two cards, `replica` | - | - | - | - | 452 |
| Muse Glimmer 1.5 30B | One card | 127 | - | - | 315 | - |
| Muse Glimmer 1.5 30B | Two cards, `tp` | 185 | - | - | 477 | 536 |
| Inkling 2 Mini | One card | 164 | - | - | 236 | - |
| Inkling 2 Mini | Two cards, `tp` | 219 | - | - | 357 | 394 |
| Inkling 2 Mini | Two cards, `replica` | - | - | - | - | 395 |

What one request sees, as medians at each level:

| Model | Setup | Decode per request at 1 / 8 / 16 | First token at 1 / 8 / 16, ms |
|---|---|---:|---:|
| Qwen4-35B-A3B, int8 KV cache | One card | 392 / 95 / - | 66 / 92 / - |
| Qwen4-35B-A3B | Two cards, `tp` | 480 / 126 / 75 | 48 / 66 / 81 |
| Qwen4-35B-A3B W8A16, int8 KV cache | Two cards, `tp` | 383 / 88 / - | 123 / 150 / - |
| Qwen3.8-Flash-Next | Two cards, `tp` | 289 / 65 / 36 | 128 / 158 / 200 |
| Qwen3.8-27B | One card | 168 / 57 / - | 138 / 181 / - |
| Qwen3.8-27B | Two cards, `tp` | 246 / 72 / 35 | 154 / 190 / 204 |
| Qwen3.8-27B | Two cards, `replica` | - / - / 48 | - / - / 433 |
| Inkling 2 Mini | One card | 224 / 40 / - | 216 / 315 / - |
| Inkling 2 Mini | Two cards, `tp` | 295 / 58 / 28 | 151 / 229 / 209 |
| Inkling 2 Mini | Two cards, `replica` | - / - / 30 | - / - / 477 |
| Muse Glimmer 1.5 30B | One card | 201 / 62 / - | 97 / 139 / - |
| Muse Glimmer 1.5 30B | Two cards, `tp` | 319 / 91 / 46 | 64 / 99 / 97 |

## The prompt pass

The prompt pass alone (`b70-decode --bench`: no drafter, no prefix cache). **int8** is the opt-in
`--prefill-backend l0-int8` pass with `--kv-cache int8` (Muse Glimmer 1.5 keeps its own cache format and takes the first
flag alone); **bf16** is the default pass.

| Model | Setup | Pass | 4k prompt | 32k prompt |
|---|---|---|---:|---:|
| Qwen4-35B-A3B | One card | bf16 | 11,041 | 9,861 |
| Qwen4-35B-A3B | One card | int8 | 12,891 | 11,964 |
| Qwen4-35B-A3B | Two cards, `tp` | bf16 | 15,770 | 18,002 |
| Qwen4-35B-A3B | Two cards, `tp` | int8 | 18,621 | 20,797 |
| Qwen4-35B-A3B W8A16 | Two cards, `tp` | bf16 | 12,616 | 14,568 |
| Qwen4-35B-A3B W8A16 | Two cards, `tp` | int8 | 13,654 | 16,746 |
| Qwen3.8-Flash-Next | Two cards, `tp` | bf16 | 6,417 | 7,006 |
| Qwen3.8-Flash-Next | Two cards, `tp` | int8 | 7,707 | 8,705 |
| Inkling 2 Mini | One card | bf16 | 5,752 | 5,000 |
| Inkling 2 Mini | One card | int8 | 6,068 | 5,146 |
| Inkling 2 Mini | Two cards, `tp` | bf16 | 7,969 | 7,774 |
| Inkling 2 Mini | Two cards, `tp` | int8 | 10,732 | 9,870 |
| Muse Glimmer 1.5 30B | One card | bf16 | 1,998 | 1,885 |
| Muse Glimmer 1.5 30B | One card | int8 | 3,805 | 3,057 |
| Muse Glimmer 1.5 30B | Two cards, `tp` | bf16 | 3,693 | 3,661 |
| Muse Glimmer 1.5 30B | Two cards, `tp` | int8 | 5,976 | 5,318 |
| Qwen3.8-27B | One card | bf16 | 2,109 | 1,723 |
| Qwen3.8-27B | One card | int8 | 3,415 | 2,862 |
| Qwen3.8-27B | Two cards, `tp` | bf16 | 3,743 | 3,230 |
| Qwen3.8-27B | Two cards, `tp` | int8 | 6,517 | 5,327 |

The context is sized for the prompt: `--max-len 65536` for W8A16's bf16 row, `--max-len 33280` for the
others. A larger context can plan narrower prompt chunks and read a little slower: on two cards Qwen4-35B-A3B takes
8192-row chunks up to a 98k context and 4096-row chunks above it.

Longer prompts on Inkling 2 Mini:

| Setup | Pass | 16k prompt | 64k prompt |
|---|---|---:|---:|
| One card | bf16 | 4,808 | 3,838 |
| One card | int8 | 5,029 | 3,915 |
| Two cards, `tp` | int8 | 8,397 | 6,817 |

A 1,039,547-token prompt on Qwen4-35B-A3B (two cards `tp`, `--kv-cache int8`) reads at 5,980 t/s, and the answer after
it decodes at 113 t/s without a drafter.

A short prompt on Qwen4-35B-A3B passes in 38.6 ms at 103 tokens on one card and 33.4 ms on two; on Qwen3.8-Flash-Next in
69.7 ms on two.

## Decode without a drafter

The next tokens after a prompt of the given length, `b70-decode --bench`, one request:

| Model | Setup | KV cache | 4k | 32k | 128k | 512k |
|---|---|---|---:|---:|---:|---:|
| Qwen4-35B-A3B | One card | bf16 | 144 | - | 132 | - |
| Qwen4-35B-A3B | One card | int8 | 149 | - | - | 125 |
| Qwen4-35B-A3B | Two cards, `tp` | bf16 | 191 | 181 | - | - |
| Qwen4-35B-A3B W8A16 | Two cards, `tp` | bf16 | 152 | 146 | - | - |
| Inkling 2 Mini | Two cards, `tp` | bf16 | 116 | - | - | - |

## d1-Omni-2B

d1-Omni-2B generates nothing: a request is one prompt pass, and its answers are read at the question rows. The table is
the pass in milliseconds on one card, one question, the median of five passes:

| Pass | 200 tokens | 1k tokens | 4k tokens | 16k tokens |
|---|---:|---:|---:|---:|
| W8A8 (`--prefill-backend l0-int8`) | 7.1 | 17.9 | 89 | 577 |
| bf16 | 16.0 | 67.3 | 137 | 928 |

- With `head_ids` (scores for the options' tokens only), 200 tokens with 16 questions take 6.2 ms on the W8A8 pass.
- Requests that wait for the card share the next pass, up to 8 sequences. Each sequence's answers are bitwise those of a
  pass over it alone, on both passes.
- Agreement with an fp32 run of the model on 60 recorded requests (288 questions): 283 decisions are the same on the
  W8A8 pass, 285 on bf16.

## Arc Pro B60

One Arc Pro B60 in a host with 64 GB of RAM: Qwen4-35B-A3B with DFlash 2, a 131,072-token context, the int8 KV cache,
`--n-gram-location ram`, thinking off. The prompt pass is `--prefill-backend l0-int8` unless a row says `l0`.

| What | Result |
|---|---|
| Decode, prose | 126-160 t/s |
| Decode, code | 266-280 t/s |
| Decode at a 64k context | 112-175 t/s |
| Decode without a drafter | 116 t/s |
| Prompt, 4k (`b70-decode`) | 6,300 t/s, 0.65 s |
| Prompt, 16k | 5,500 t/s, 2.9 s |
| Prompt, 64k | 5,200 t/s, 12.3 s |
| Prompt, 110k, `l0` | 4,500 t/s, 24 s |
| Time to first token, short prompt | 0.07-0.12 s |
| VRAM in use | 21.05 of 23.91 GiB, every expert resident |

## Reproducing these numbers

Start the server for the row, wait until `GET /health` answers 200, then run the client with nothing else on the cards.

**Served decode** uses BetterBench (`pip install -e .` from its checkout, Python 3.10 or newer). BetterBench sends no
`chat_template_kwargs`, so a short wrapper turns thinking off on every request:

```sh
cat > bb_nothink.py <<'PY'
import sys
import betterbench.client as client
from betterbench.cli import main
_build = client._build_payload
def _payload(*args, **kwargs):
    p = _build(*args, **kwargs)
    p.setdefault("chat_template_kwargs", {"enable_thinking": False})
    return p
client._build_payload = _payload
sys.exit(main())
PY
M=$(curl -s localhost:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
# one request, the standard profile
python3 bb_nothink.py run --endpoint http://localhost:8000/v1 --model "$M" --decode --out std.json
# several requests, greedy: the levels go up to the server's --max-num-seqs
echo '{"concurrency_levels": [1, 2, 4, 8]}' > levels.json
python3 bb_nothink.py run --endpoint http://localhost:8000/v1 --model "$M" --concurrency --greedy --config levels.json --out all.json
```

The one-request figures are the combined decode and the categories of `std.json`; the several-request figures are the
aggregate t/s per level of `all.json`. Run the sweep once as a warm-up before the measured run, so that the first level
does not start on idle clocks.

**The prompt pass** takes one load for both lengths:

```sh
b70-decode <repo> --parallel 1 --bench --prefill-length 4096,32768 --tg 64 --max-len 33280
b70-decode <repo> --parallel 1 --bench --prefill-length 4096,32768 --tg 64 --max-len 33280 --prefill-backend l0-int8 --kv-cache int8
```

The Qwen4-35B-A3B rows take `--max-len 65536`

`b70-decode --bench --prefill-length` runs one untimed prompt pass of the first length and its `--tg` tokens before the
timed ones. d1-Omni-2B takes `--prefill-length 200,1024,4096,16384`

The arguments per setup (`b70-serve` as in the README's [Run](../README.md#run) section):

| Setup | `b70-serve` and `b70-decode` arguments |
|---|---|
| Qwen4-35B-A3B, one card | `urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ --parallel 1` |
| Qwen4-35B-A3B, two cards | the same with `--parallel tp` or `--parallel replica` |
| Qwen4-35B-A3B W8A16 | `urakozz/Qwen4-35B-A3B-W8A16-g64-AutoRound-GPTQ --parallel tp` |
| Qwen3.8-Flash-Next | `urakozz/Qwen3.8-Flash-Next-int3-experts-g64-GPTQ --parallel tp --weights-cache <DIR>` |
| Inkling 2 Mini, one card | `thinkingmachines/Inkling-2-Mini --parallel 1` |
| Inkling 2 Mini, two cards | the same with `--parallel tp` or `--parallel replica` |
| Qwen3.8-27B, one card | `urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ --parallel 1` |
| Qwen3.8-27B, two cards | the same with `--parallel tp` or `--parallel replica` |

Several requests add `--max-num-seqs 8` or `--max-num-seqs 16`. Everything else stays at its default: `--spec auto`
takes the DFlash 2 drafter when it is downloaded, and the server's `spec:` startup line names the drafter in use.

## Mistral 5 Nano on Arc B580

### Short requests and expert residency

The 95B Nano checkpoint ran on a 12 GB Arc B580 and a Ryzen 5 7600 with 30.5 GiB of usable RAM.
These comparisons use MXFP4 experts, INT4 dense weights, BF16 KV and router, 8,192 positions, a
32-row prompt chunk and the same routing profile. The baseline used the three-draft decoder before
adaptive drafting and the host expert changes. The updated CLI runs differ only in `--ram-gb`

Each cell is one fresh process with tracing off, 193 greedy output IDs and 192 timed decode steps.
All 193 IDs matched within each row. The optional funnel head can change the output, so it has its
own baseline. The two prompt backends use different questions.

| Request and prompt backend | Baseline at 24.85 GB (tok/s) | Updated at 24.85 GB (tok/s) | Updated at 27.5 GB (tok/s) | Baseline → 27.5 GB (ms/token) |
|---|---:|---:|---:|---:|
| Merge sorted lists, 36 tokens, l0 | 53.16 | 64.48 | 71.62 | 18.81 → 13.96 |
| Explain a sunset, 32 tokens, l0-int8 | 41.92 | 56.66 | 60.75 | 23.85 → 16.46 |
| Merge sorted lists, l0 with funnel | 62.93 | 72.48 | 80.71 | 15.89 → 12.39 |

The INT8 head left 2,352 GPU experts in all three runs. On the code request the target verified
156 drafts instead of 230. At the original budget, 6,916 warm experts gave 1,508 decode misses, down
from 1,645. At 27.5 GB, 7,700 warm experts cut this to 946. Model loading took 14.6, 15.8 and 16.8 s.
Prompt ingestion took 363.5, 266.5 and 187.6 ms. The funnel option held 2,548 experts on the GPU.

The streamed HTTP request asked about refrigeration, with 49 prompt tokens, seed 2117, temperature
0.7, top-p 0.95 and a fresh 1 GiB prefix cache. All three responses had identical text and 193 output
tokens, including 192 reasoning tokens. Automatic sizing depends on available RAM at load time.

| Server | Warm experts | Decode (tok/s) | First token on server (ms) | First streamed text (ms) |
|---|---:|---:|---:|---:|
| Baseline, automatic | 6,664 | 34.6 | 722.1 | 778.8 |
| Updated, automatic | 6,496 | 47.3 | 695.5 | 751.9 |
| Updated, 27.5 GB | 7,392 | 51.0 | 537.5 | 586.7 |

The explicit server budget left as little as 2.43 GiB available and recorded 0 MiB of process swap.
Keep automatic sizing unless the machine has [enough headroom](mistral5.md#reduce-expert-reads-on-new-prompts).
The host used transparent huge pages in `always` mode. A separate pair of 49-token server traces with
6,664 warm experts showed 1,557 MiB of peak process swap before requesting small pages for the expert
slabs and zero afterwards. The first streamed text took 843 and 687 ms in those traces.

### Hardware traces for the code request

Separate [hardware traces](mistral5.md#compare-hardware-traces) generated 49 IDs and skipped the first
burst. The comparison covers the same 46 verified tokens with zero dropped events. GPU busy time
counts the union of Level Zero operations. Worker time counts any active AVX-512 expert worker,
including barriers inside promotion. I/O time runs from submission until the host collects completions.

| Measure | Baseline at 24.85 GB | Updated at 24.85 GB | Updated at 27.5 GB |
|---|---:|---:|---:|
| Decode window (ms) | 766.40 | 667.61 | 616.03 |
| GPU busy (%) | 62.68 | 66.38 | 72.15 |
| GPU idle (ms) | 286.03 | 224.44 | 171.54 |
| Internal gaps over 5 µs | 544 | 414 | 381 |
| Time in those gaps (ms) | 279.09 | 217.02 | 164.14 |
| Longest gap (µs) | 3,193.6 | 3,479.2 | 2,233.8 |
| Worker busy (ms) | 383.08 | 259.68 | 243.73 |
| Six workers combined (thread-ms) | 2,201.17 | 1,475.07 | 1,397.39 |
| NVMe pending (ms) | 223.45 | 200.62 | 119.58 |
| NVMe reads (MB) | 937.0 | 840.0 | 508.7 |
| GPU ∩ CPU ∩ I/O (ms) | 72.24 | 55.22 | 34.31 |

Worker activity coincided with 171.35 ms of baseline GPU gaps over 5 µs and 76.66 ms at 27.5 GB.
Three-way overlap fell as fewer experts needed reads. The output projection ran 60 times instead
of 74, taking 110.74 ms instead of 137.09 ms.

### Long prompt and worker scheduling

A 2,037-token inventory of 110 rooms crossed the 2,048-position attention boundary during generation.
At 24.85 GB with `l0`, untraced prefill went from 129.91 to 170.31 tok/s (15.68 to 11.96 s).
Decode went from 43.62 to 55.22 tok/s (22.93 to 18.11 ms/token). All 193 output IDs matched.
The traces below cover the entire prompt and 46 verified tokens after the first burst. Both prompt
runs read 4,649 experts. The time reads stayed pending includes CPU work before collection.

| Measure | Original prefill | Updated prefill | Original decode | Updated decode |
|---|---:|---:|---:|---:|
| GPU busy (%) | 25.91 | 32.59 | 46.01 | 50.14 |
| GPU idle (ms) | 11,387.44 | 8,216.27 | 534.17 | 437.98 |
| Worker busy (ms) | 13,138.33 | 9,837.03 | 618.32 | 412.68 |
| NVMe pending (ms) | 9,884.08 | 7,708.35 | 429.05 | 399.21 |
| GPU ∩ CPU ∩ I/O (ms) | 1,840.81 | 1,853.03 | 117.25 | 100.98 |

Keeping each band of weights on one core across groups of four rows raised prefill from 157.82 to
163.88 tok/s in a separate pair. Repacking the first projection on reuse and widening its unpack
indices each slowed the earlier 161.52 tok/s prefill to 158.42 and 156.74 tok/s respectively.
Both experiments kept identical IDs and were discarded.

Without speculation, the short code prompt went from 53.56 to 58.29 tok/s. An intermediate build
gave 9.40 tok/s and then 59.72 on a diagnostic retry. The discarded repacking run also gave 8.23
tok/s on that prompt with speculation. The causes of these two slow runs are unknown.

A separate 49-ID diagnostic restricted the CLI caller to a worker's logical CPU. Giving job zero its
own worker reduced GPU idle time from 613.17 to 253.29 ms in the traces. Untraced plain decode then
rose from 40.28 to 58.92 tok/s with identical IDs. The server leaves the caller's affinity unchanged.

The Mistral 5 expert layout, cache and draft head are specific to the single-card BF16 KV engine.
Qwen4-35B-A3B uses a pinned caller, and Qwen3.8-Flash-Next uses a different expert path. Qwen3-8B
and Goedel-8B are dense. The trace analyzer also handles Qwen worker and single-card or tensor-parallel
GPU tracks. These runs establish no speedup for those models.

### Combined GPU/CPU/NVMe exact decode (`4c40eea5`)

Measured on the same 12 GiB Arc B580 and Ryzen 5 7600 (28 GiB available RAM, 0 swap) comparing `bccc21f4`
(v1.15.0 merge) against `4c40eea5` (FP16-subnormal E2M1 decode + UE8M0 scale block-read preloads, fused
2-row Step-A shortcut with `us8` block reads, 10-barrier GDP, lazy caller pinning + lock-free per-row
countdown reduction at 8 threads, `IORING_REGISTER_FILES` + QD 128 + `<=512 KiB` chunked cold reads,
zero-cost background promotion during `lm_head`, and deferred draft KV updates). All 193 greedy output IDs
and text matched byte for byte (`cmp -s`) against `bccc21f4`.

| Setup | 24.85 GB / Auto (tok/s) | 27.5 GB (tok/s) | Prefill 27.5 GB (tok/s) | ms/token (27.5 GB) |
|---|---:|---:|---:|---:|
| CLI code (`l0`, INT8 head, 192 steps) | 76.40 | 85.39 (mean of 2: 85.34 / 85.43) | 208.7 | 11.71 |
| CLI prose (`l0-int8`, INT8 head, 192 steps) | 64.06 | 69.46 (mean of 2: 69.43 / 69.49) | 131.6 | 14.40 |
| CLI code (`l0`, `--m5-funnel-head`, 192 steps) | 79.80 | 89.16 | 209.8 | 11.22 |
| `b70-serve` HTTP (sampled, 1 GiB prefix, 193 tok) | 55.13 (first tok 673.4 ms) | 61.09 (first tok 518.7 ms) | — | 16.37 |

Against `bccc21f4` on interleaved 2× runs at 27.5 GB, code (`l0`) rose from `81.66` (`81.33` / `81.99`) to
`85.39 tok/s` (`+4.56%`) and prose (`l0-int8`) rose from `66.86` (`66.62` / `67.09`) to `69.46 tok/s`
(`+3.90%`). In paired 46-verified-token Perfetto hardware traces on code (`l0`), window wall fell from
`515.48` to `492.25 ms` (`-4.5%`, `11.21 → 10.70 ms/tok`), GPU compute fell from `347.83` to `324.81 ms`
(`-6.6%`: `m5_mxfp4_expert_w1` `-18.9%`, `m5_mxfp4_expert_w2` `-20.6%`, fused Step-A `-17.6%`,
`m5_gdp_step` `-15.8%`, `gdp_w_decay_beta` `-22.1%`), `nvme_wait_async` fell `36.10 → 33.02 ms` (`-8.5%`),
and `gap_other` fell `29.99 → 25.56 ms` (`-14.8%`).

### Dynamic VRAM cache, MTP VRAM slots, and prefix/lookup fixes (`c67c7f06`)

Measured on the same 12 GiB Arc B580 and Ryzen 5 7600 (`--ram-gb 27.5`, exact INT8 `lm_head`, `--spec mtp --spec-max 3`,
8,192 positions, 0 swap) after PRs #64–#66:

- **PR #64 (`792a9db4`)**: Reclaimed double-counted VRAM reserve (`1,500 → 384 MiB`, adding ~350 VRAM experts),
  512B-aligned K-major INT4 dense tiles, and 4-row `m5_shortcut_gate_down`.
- **PR #65 (`cbb158b0`)**: Online dynamic VRAM hot-expert cache with full-duplex VRAM↔RAM swap over the
  dedicated PCIe copy engine (`QueueGroup 1`) plus on-GPU swizzle/unswizzle kernels (`m5_swizzle_expert_gpu` /
  `m5_unswizzle_expert_gpu`), with zero `userptr` mappings.
- **PR #66 (`c67c7f06`)**: Default `32` dynamic VRAM slots for the MTP draft MoE layer, `PrefixCache::ease()`
  non-swapping floor (`1.5 GiB`) so Mistral 5's 1 GiB prefix cache is not auto-evicted under `--ram-gb 27.5`,
  and Prompt Lookup drafting wired inside MTP (`Mistral5Engine::step_verify`).

| Metric | `7f6a08a7` | `4d306bfd` | **`c67c7f06`** | Delta vs `4d306bfd` |
|---|---:|---:|---:|---:|
| Code, 193 tok (untraced, `l0`) | 82.18 tok/s | 84.18 tok/s | **94.81 tok/s** | **+12.6%** (`VRAM 49.6→61.5%`, `NVMe 777→655`, `cpu_avx 6.41→5.37 ms/t`) |
| Sunset, 193 tok (untraced, `l0-int8`) | 64.82 tok/s | 65.37 tok/s | **79.97 tok/s** | **+22.3%** (`VRAM 31.5→57.3%`, `NVMe 1,047→879`, `cpu_avx 8.85→6.29 ms/t`) |
| Live server, matched 6×128 (visible) | 57.17 tok/s | 57.75 tok/s | **66.26 tok/s** | **+14.7%** (`0` swap, `7/8` exact, `5.1×` vs `xe-serve`) |
| Traced ms/token, INT8 dense (20-burst `skip_first`) | 13.43 | 12.24 | **11.73** | **−4.2%** (`84.96 t/s`, GPU busy `70.9%`, `297` misses) |
| Traced ms/token, INT4 dense (20-burst `skip_first`, chart) | — | 10.32 | **10.12** | **−1.9%** (`67.9%` GPU busy, `222` misses) |
| Steady-state 512-tok story (`l0-int8`) | — | 71.99 tok/s (static) | **86.56 tok/s** | **+20.2%** (`VRAM 70.5%`, `cpu_avx 4.60 ms/t`) |
| Cached repeat (742-tok prefix, live server) | — | 4,850 ms / 81.1 tok/s | **1.9 ms / 116.12 tok/s** | **2,550× faster TTFT** / **+43.2%** decode |

In the 45-verified-token hardware trace (`B70_CHROME_TRACE`, 20 decode bursts after skipping burst 0, INT4 dense,
29,318 hardware-timestamped events, 0 dropped), GPU busy time rose from `63.0%` (`292.4 ms`) to **`67.9%` (`309.2 ms`)**,
while NVMe stall dropped from `15.3%` (`70.9 ms`) to **`12.9%` (`58.8 ms`)** and CPU AVX-512 stall dropped from
`15.6%` (`72.6 ms`) to **`11.8%` (`53.5 ms`)**. All 357 host tests, `B70_CHECK_SPILL=error mistral5_gpu_test`,
and `mistral5_inference_test` (`l0` and `l0-int8`) pass with exact greedy parity.

![Hardware waterfall · main (c67c7f06)](assets/hardware_waterfall_c67c7f06.png)

### Mistral 5 routing and expert reads

On the Arc B580 and Ryzen 5 7600, both builds used a 27.5 GB host budget, INT4 dense weights,
the BF16 router, the INT8 output head and three adaptive drafts. Each timing covers 192 decode
steps in a fresh process with the same expert profile and tracing off. The updated build routes
experts in parallel, reduces four CPU dot products together and splits a lone disk miss into
four aligned reads.

| Request and prompt backend | Decode at `75d882bb` (tok/s) | Updated (tok/s) | GPU handoff wait (ms/token) | Host fetch wait (ms/token) |
|---|---:|---:|---:|---:|
| Merge sorted lists, 36 tokens, l0 | 80.18 | 82.18 | 1.51 → 1.31 | 1.64 → 1.54 |
| Explain a sunset, 32 tokens, l0-int8 | 63.43 | 64.82 | 1.35 → 1.13 | 2.13 → 2.03 |

Both builds had 902 disk misses on the code request and 1,174 on the sunset request. They accepted
107 of 161 and 82 of 136 drafts respectively. All 193 IDs matched for each prompt. All 262,144 FP32
logits matched byte for byte after ingestion and at the end of decoding. The sunset comparison
uses a fresh pair of runs after the CPU clock fell below 0.6 GHz during the first attempt.

### Short checkpoint and prefix checks

One Arc B580 and a Ryzen 5 7600, 8,192 positions, INT4 dense weights, a local routing profile and
32-row chunks. The [Mistral 5 checkpoint check](mistral5.md#check-a-checkpoint) used a 45-token Python prompt
and 24 greedy decode steps. The serial prompt ran before the chunked prompt and plain decoding ran before
speculation, warming the expert cache. These individual measurements include that ordering effect.

| Prompt backend, router, output head | Chunked prompt (tok/s) | Plain decode (tok/s) | Three drafts (tok/s) | Drafts accepted | Restore (ms) |
|---|---:|---:|---:|---:|---:|
| l0, BF16, INT8 | 119.19 | 31.94 | 45.00 | 15 of 26 | 2.26 |
| l0-int8, INT8, INT4 | 125.06 | 32.95 | 57.20 | 16 of 23 | 2.25 |

For both configurations the speculative run matched all 24 IDs and the final logits of its own plain run.
The optional formats can change the target's predictions. They freed space for 89 GPU experts per layer,
up from 84. The default prompt pass also matched the serial prompt logits.

A separate chat request to the default server used a 2,196-token room inventory, temperature 0.7, top-k 32,
seed 123 and a 10-token limit. The first token took 20.95 s (105 input tokens/s). Repeating the request
reused all 2,196 prompt tokens and produced the same output. Restore took 2.2 ms with the KV still on the
card and the first token arrived after 3.3 ms. A follow-up reused 2,206 of 2,215 tokens and took 171 ms to
the first token.

The single-card Mistral 5 path is the only engine here that combines these recurrent blocks, shortcut routing
and native MXFP4 expert layout. The other models use different kernels.

### Mistral 5 expert reads on new prompts

On a 12 GiB Arc B580 and Ryzen 5 7600 with 30.5 GiB of usable system RAM, raising the CLI host budget
from automatic to 27.5 GB increased the warm expert count from 7,252 to 7,980. The 2,072 GPU experts
stayed fixed. Both budgets used the [same quicksort preload profile](mistral5.md#reduce-expert-reads-on-new-prompts).
Neither test prompt contributed to that profile.

| Prompt | Host budget | Decode expert misses | Decode (tok/s) | ms/token | Prompt (ms) | Load (s) |
|---|---|---:|---:|---:|---:|---:|
| Merge sorted lists | Auto | 757 | 47.53 | 21.04 | 284.1 | 15.3 |
| Merge sorted lists | 27.5 GB | 472 | 49.75 | 20.10 | 288.5 | 16.0 |
| Explain sunset colors | Auto | 1,065 | 45.23 | 22.11 | 373.7 | 15.0 |
| Explain sunset colors | 27.5 GB | 773 | 46.47 | 21.52 | 398.0 | 15.8 |

Each row is one untraced process at `d6ac8fce` with INT8 dense weights, the funnel head, `l0-int8` prefill,
8,192 positions and speculation off. Decode covers 128 steps after the first token. The harness buffered
IDs until timing ended. All 129 IDs and all 14,336 expert counts matched within each pair. The second
prompt was “What causes the sky to turn red at sunset? Explain the physics in everyday language.”

In separate traces of the merge prompt, the first 23 steps after warm-up read 251.0 MB across 75 expert
misses with automatic sizing and 164.0 MB across 49 misses with the larger budget. GPU idle time fell
from 123.25 to 97.48 ms. The larger budget used up to 1.78 GiB of zram swap. Both requests finished
faster once the model was loaded, but the extra load time outweighed the savings for a single request.

## Qwen3-8B on Arc B580

One 12 GiB B580, Goedel Prover V2 8B W4G64 with the int4 head, Level Zero, bf16 KV, 12,288 positions per
slot. Release build with GCC 16.2.1, ocloc 26.44.40734 targeting `bmg-g21`. The control is `d69513d0`.
These are individual measurements on the B580. The other tables use different cards and models.

A local client warmed up the server, asked it to review `src/server/openai.cc`, retried the same question,
changed the last question and sampled from the edited prompt. It then ran the repository's LRU coding prompt
and repeated it with a presence penalty. Each answer had 16 tokens except the 128-token LRU answer.
The sampled requests used temperature 0.6, top-k 20, top-p 0.95 and seed 42. Each run matched its control's
208 output IDs exactly. Running the code and sampled review requests together also preserved all 144 IDs.

| Time to first token, ms | One slot before | One slot after | Two slots before | Two slots after | Reused / prompt tokens |
|---|---:|---:|---:|---:|---:|
| Source review | 2105.75 | 2103.50 | 2110.23 | 2110.31 | 3 / 5815 |
| Identical retry | 2103.59 | 14.39 | 2108.24 | 16.29 | 5814 / 5815 |
| Edited question | 2105.07 | 64.69 | 2107.86 | 64.55 | 5803 / 5815 |
| Seeded sample | 2103.13 | 37.84 | 2108.55 | 17.26 | 5814 / 5815 |
| LRU code | 96.95 | 75.83 | 97.31 | 75.69 | 3 / 161 |
| Presence penalty 0.5 | 96.88 | 12.01 | 97.47 | 12.05 | 160 / 161 |

The table uses the server's `timings.prompt_ms` for sequential requests. The control reported no cached tokens.
The one-slot retry took 2,327 ms end to end before and 239 ms after. The first sampled token included 23.4 ms
in the sampler on the first run, which loads the candidate kernel lazily. Long fresh prompts still cost about
2.1 seconds. LRU decode went from 88.3 to 88.1 tokens/s with one slot and from 87.6 to 86.9 with two.
The engine still reads about 4.02 GB of weights per single-row decode step.

| Process measurement | One slot before | One slot after | Two slots before | Two slots after |
|---|---:|---:|---:|---:|
| Six requests, total client wall time (s) | 11.130 | 4.834 | 11.171 | 4.852 |
| Six requests, server CPU time (ms) | 11130 | 90 | 11190 | 130 |
| Model load (s) | 3.4 | 2.5 | 3.3 | 2.5 |
| Peak RSS including startup (KiB) | 5774996 | 740880 | 5774840 | 740780 |
| RSS after six requests (KiB) | 191688 | 192652 | 192884 | 194168 |

CPU is the sum of user and system time from Linux `/proc/PID/stat` at 10 ms resolution, excluding startup
and warmup. The loader releases embedding pages as it goes, reads one layer ahead and stages the int4 output
head in 8.5 MiB slices. Peak host RSS fell 87.2%. Resident host memory after serving rose by about 1 MiB.
These figures exclude device memory. The bounded GPU waits trade some decode latency for CPU time.

**Concurrent streaming.** On a fresh two-slot process, the client submitted the 5,815-token sampled review
after the fourth content update of the LRU stream. With all other changes in place, switching from fixed
512-row prefill chunks to feedback from completed chunks reduced the nearest-rank p95 of 127 content gaps
from 232.1 to 120.0 ms. Both requests finished in 4.085 s versus 4.217 s. The review's first token took
2,816 ms versus 2,801 ms. The stream text hash and the review's output IDs matched. With a decoder active
the server starts at 256 rows and adjusts by 64 within 128–384 rows, aiming for 100 ms of prefill per turn.
A user-specified smaller cap still applies. Without contention the engine keeps its 2,048-row chunks.

**Bytes and launches.** The following counts are from buffer sizes, launch accounting and file sizes.

- Eligible sampling reads 512 bytes per logits row instead of 607,744 bytes, a 99.916% reduction in that
  GPU-to-host transfer. This excludes batch argmax, GPU weight reads and HTTP traffic. Penalties still use
  the full logits row.
- A reset skips 1,811,939,328 bytes of KV clears per slot at this context. Attention can only see positions
  already written. Short prefill chunks of up to 384 rows use the shared direct int4 kernels, reducing launch
  count from 2,990 to 398. Longer chunks keep the slab path.
- The clean `b70-serve` kernel directory went from 421,569,612 to 295,446,672 bytes of compiler outputs.
  SHA-256 matched all 4,722 existing native binaries. The new candidate binary adds 354,616 bytes. The savings
  come from omitting intermediate SPIR-V files, which the runtime image already discarded. Model size is unchanged.

The read buffer change applies to all loaders using `read_mapped`, and the AOT output change applies to every
model. Qwen3-8B uses the same prompt walk for every head and slot count. It has no int8 KV, int8 prefill or
two-card path. Its rewind relies on full attention with no recurrent or sliding state. Other engines retain their
own snapshot boundaries and scheduling. The top-k and direct int4 kernels are shared with other model families.

### Current B580 checkpoint (`4c40eea5`)

Re-measured on `4c40eea5` (`bmg-g21`, Goedel Prover V2 8B W4G64, INT4 head, `bf16` KV, 12,288 positions/slot)
using `tools/bench/qwen3_prefix.py` (standard and `--interrupted`) after `src/server/openai.cc` grew to
8,449 prompt tokens (`openai.cc` + `openai.h` = 10,657 tokens):

| Metric | 1 slot | 2 slots |
|---|---:|---:|
| Decode, LRU code, 128 tok (tok/s) | 91.67 | 90.66 |
| First token, cold 8,449-token review (ms) | 3,055.8 | 2,934.3 |
| First token, cached retry (8,448 reused, ms) | 15.66 | 15.91 |
| First token, return after title interruption (10,656 reused, ms) | 20.87 | 20.65 |
| Peak host RSS `VmHWM` / post-serving `VmRSS` (MiB) | 724.9 / 193.1 | 725.0 / 193.1 |

### Reproduce the comparison

Follow the [Qwen3-8B build instructions](17-running-models.md#qwen3-8b). Run the same client from
the same source tree for both binaries. Start each server fresh on loopback with `--max-len 12288` and
`--max-num-seqs 1` or `2`. Set `PID` to the server's process ID and use the matching port with `--url`.
Keep the model and slot count the same within each pair.

```sh
python3 tools/bench/qwen3_prefix.py --pid "$PID" > before.json
# After starting the updated server, use its PID.
python3 tools/bench/qwen3_prefix.py --pid "$PID" --reference before.json > after.json
```

Add `--concurrent` to the second command with two slots to compare simultaneous generation with sequential
generation. For the streaming measurement run `--stream-pair` on a fresh two-slot process for each build,
passing the first streaming JSON as `--reference` on the second. A reference mismatch fails the command.
Using the updated binary with `--prefix-cache-gb 0` provides a cold correctness control only. It retains the
new loader, kernels and waits.

### Interrupted reviews on the B580

Measured against `ce97e556` with Goedel Prover V2 8B W4G64 on one B580, bf16 KV, 12,288 positions
per slot and the prefix cache enabled. Each column is one run against a fresh server after a four-token
warmup. The client asked about request validation in `src/server/openai.cc` and its header, generated a title,
returned to the review, requested an LRU implementation, then changed the review question and sampled with
seed 42. A one-token classification and its retry finished the sequence. Each slot count reproduced all 122
control output IDs. These are individual timings, including request processing on loopback.

| First token (ms) | One slot before | One slot after | Two slots before | Two slots after |
|---|---:|---:|---:|---:|
| Initial review, 7,182 tokens | 2713.25 | 2516.94 | 2718.69 | 2519.30 |
| Title | 34.75 | 35.08 | 34.84 | 35.06 |
| Return after title | 2712.02 | 16.90 | 2720.53 | 17.99 |
| LRU code | 78.92 | 75.96 | 75.75 | 75.85 |
| Edited review after code | 2717.73 | 75.89 | 2720.13 | 75.05 |
| Classification | 73.02 | 74.42 | 74.67 | 71.91 |
| Classification retry | 15.21 | 15.04 | 20.02 | 18.18 |

With one slot the title needed room for 25 input and eight output tokens. Copying 33 rows to unused space
in that slot protected 7,181 reusable prompt rows. With two slots the title went to the idle slot. Previously
a three-token template match had displaced the review in both cases. The return's first token came 160×
and 151× faster respectively. The full 16-token return took 2951 → 241 ms and 2964 → 244 ms.

| Total client wall time (s) | Before | With KV reuse, fused SiLU and one-token shortcut | Skip the final prediction on longer answers too |
|---|---:|---:|---:|
| Seven requests, one slot | 9.910 | 4.339 | 4.279 |
| Seven requests, two slots | 9.946 | 4.371 | 4.294 |
| Original six requests, two slots | 4.859 | 4.711 | 4.636 |

The original workload above also matched all 208 IDs, plus 144 IDs checked against sequential generation
during simultaneous coding and sampled review. The final change saved another 1.4% and 1.8% of the
interrupted runs. It skips the prediction beyond the output limit when the server keeps only prompt KV.
The sustained cost of reading model weights for each required decode step remains.

For fresh prompts above 384 rows, Qwen3 now uses the shared gate/up GEMM's SiLU epilogue. A 2,048-row
chunk avoids writing and reading 192 MiB of fp32 gate/up results per layer. The largest partial buffer
falls from 192 to 48 MiB, plus a separate 128 KiB SiLU table. A slab chunk runs 2,954 launches after table
initialization. Short direct int4 chunks retain their 398 launches. All Qwen3 heads and slot counts use
this path. Qwen3.8 and Qwen4 already use fused SiLU for the corresponding slab work. Other models'
snapshot, recurrent or paged state cannot use Qwen3's in-place prompt rewind unchanged.

Use the same client and sources for both servers, as above. The interrupted run checks the return and
edited prefix lengths as well as output IDs. The optional NumPy probe reads the checkpoint and the generated
IDs on the CPU.

```sh
python3 tools/bench/qwen3_prefix.py --pid "$PID" --interrupted > before.json
# Start the updated server and use its PID.
python3 tools/bench/qwen3_prefix.py --pid "$PID" --interrupted --reference before.json > after.json
python3 tools/probe/qwen3_bfp.py "$HOME/models/goedel-prover-v2-8b-w4g64" before.json
```

**Block floating point.** The probe reconstructs first-layer RMSNorm inputs to the query projection.
It truncates to signed eight-bit mantissas with one exponent per 64 values. The eight signed bit-plane
contributions reproduced the integer dot products exactly across 7,808 groups. A packed row would take
4,160 bytes versus 8,192 in bf16. Relative L2 error was 2.90% on activations and 1.15% on the first query
head, including applying the weight scales after each group dot product. This is a precision check on
one head. It gives no device timing or model-level accuracy estimate. Production activation precision
is unchanged.
