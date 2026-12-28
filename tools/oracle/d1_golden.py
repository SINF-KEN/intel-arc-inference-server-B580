# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""The golden slot set of d1-Omni-2B or d1-2B (the snapshot's, d1_ref.model_of): requests in d1's own format and
their reference outputs (d1_ref.py).

    python -m tools.oracle.d1_golden make SNAPSHOT OUT [--seed 52]
    python -m tools.oracle.d1_golden run SNAPSHOT OUT --dtype bf16|fp32 [--device cpu|xpu] [--threads N] [--only P]

`make` writes OUT/requests/<name>.json (`{"state": ..., "questions": {name: question}}`) and OUT/requests.json (the
list, each request's packed length and question count). The requests: JSON and text states of the calibration's
domains (the quantizer repo's tools/quantize/d1/calib.py, other draws) at four packed lengths - 200 tokens (inside the sliding window),
1k, 4k and 16k - with 1, 4 and 16 questions a state (16: one `set` pass of the checkpoint's `d1_set_size`), the
questions of every type d1 reads (noul, choice with up to 26 and with more than 26 options, multiple, score, text /
number / date reads, a number estimate on a grid), and at each length a needle read: one line holding an access code
at 10, 50 and 90 % of a service log, read back by a text question (the long-context recall check).

`run` answers every request alone with d1_ref's runner (`system_one`, one pass a request) at `--dtype` on
`--device`, writing OUT/<dtype>/<name>.d1.safetensors and .d1.json (d1_ref.write_run: each slot's logits at the ids
its readout asks, the vocabulary's logsumexp, the slot hiddens, the state rows' final hidden, the answers). A request
whose output exists is skipped, so a run resumes; `--only` runs the requests whose name starts with P (one queue line a
set: a 16k bf16 request takes ~7 min on a 44-thread AVX2 CPU). The fp32 run on a card (`--device xpu`) pins IEEE fp32
(oracle/device.py).

d1-Omni-2B's golden audio set (oracle-out/d1-omni-2b/audio) is made in two steps, the first on macOS:

    python3 -m tools.oracle.d1_golden speech OUT          (macOS: `say` and ffmpeg, standard library only)
    python -m tools.oracle.d1_golden make SNAPSHOT OUT --audio

`speech` writes OUT/clips: English spoken questions and states (a support call, a dictated order) and states in
other macOS voices (German, French, Italian, Japanese, Chinese), 16-bit PCM at 16 kHz from `say`; the length sweep
(speech_1s .. speech_600s: sentences of several voices joined, silence to the exact length); and each speech clip's
format copies by ffmpeg - 44.1 kHz stereo 16-bit WAV, 24-bit and float WAV and MP3 at 16 kHz - with ffmpeg's own
decode of the last three beside each (`X.ffmpeg.f32`, little-endian fp32: the decoder check's yardstick,
audio_decode_test). The speech is macOS voices' output: it stays in the reference set, never in the repo.
`make --audio` adds the seeded clips (numpy: the d1 README's three beeps over noise, digital silence, white noise,
five tones), turns each `.ffmpeg.f32` into `X.npy` (what d1 reads for a format it hands to ffmpeg: the reference
reads ffmpeg's samples, the engine the file itself) and writes the requests of AUDIO_REQUESTS - a clip as the whole
state, a clip beside a text state with a read, two clips, spoken questions among written ones, 1 / 4 / 16
questions, every format and voice, every length - with each clip as d1's `{"type": "audio", "path": ...}`.
`run` takes the audio set as the text set.
"""

import argparse
import array
import copy
import json
from pathlib import Path
import random
import subprocess
import tempfile
import time
import wave

DTYPE_NAMES = ("bf16", "fp32")   # d1_ref.DTYPES' keys (imported with torch where a run needs them)

LENGTHS = (200, 1024, 4096, 16384)
COUNTS = {1: 5, 4: 4, 16: 3}   # questions a state: requests of that count at each length
DEPTHS = (10, 50, 90)          # the needle's place in its state, percent


def packed_len(ref, state, questions, media=()):
    seqs = ref._sequences([(state, [ref.ask(q) for q in questions.values()], list(media))])
    return sum(len(s[2]) for s in seqs)


def grown(ref, rng, make, grow, questions, target):
    """A state of `make`'s domain grown item by item until the packed request reaches `target` tokens."""
    state = make(rng)
    while packed_len(ref, state, questions) < target:
        state = grow(rng, copy.deepcopy(state))
    return state


def needle(ref, rng, target, depth):
    """A service log of about `target` packed tokens with an access code on the line at `depth` % of it."""
    from tools.quantize.d1 import calib

    code = f"{rng.choice('BCDFGHKMPRTVX')}{rng.choice('BCDFGHKMPRTVX')}-{rng.randint(1000, 9999)}"
    q = {"code": {"type": "text", "instructions": "What is the access code given in the log?"}}
    head = calib._log(rng)
    lines = []
    while packed_len(ref, head + "".join(lines), q) < target:
        lines.append(calib._log_grow(rng, ""))
    at = round(len(lines) * depth / 100)
    lines.insert(at, f"2026-03-14T09:{rng.randint(10, 59)}:00Z INFO auth-api[{rng.randint(100, 9999)}]: "
                     f"temporary access code for the maintenance window is {code}\n")
    return head + "".join(lines), q, code


def make(ref, out, seed):
    from tools.quantize.d1 import calib

    rng = random.Random(seed)
    (out / "requests").mkdir(parents=True, exist_ok=True)
    index = []
    pool = len(calib._questions(rng))
    turn = 0
    for target in LENGTHS:
        for count, draws in COUNTS.items():
            for d in range(draws):
                mk, grow = calib.DOMAINS[(turn + d) % len(calib.DOMAINS)]
                qs = calib._questions(rng)
                if count == 1:
                    picked = [qs[(turn * 3 + d) % pool]]   # every type at some length
                else:
                    picked = rng.sample(qs, count)
                questions = {f"q{k}": q for k, q in enumerate(picked)}
                state = grown(ref, rng, mk, grow, questions, target)
                name = f"len{target}-n{count}-{d}"
                index.append({"name": name, "domain": mk.__name__.strip("_"), "questions": count,
                              "tokens": packed_len(ref, state, questions)})
                (out / "requests" / f"{name}.json").write_text(json.dumps({"state": state, "questions": questions},
                                                                          indent=1) + "\n")
            turn += 1
        for depth in DEPTHS:
            state, questions, code = needle(ref, rng, target, depth)
            name = f"len{target}-needle{depth}"
            index.append({"name": name, "domain": "log", "questions": 1, "needle": code,
                          "tokens": packed_len(ref, state, questions)})
            (out / "requests" / f"{name}.json").write_text(json.dumps({"state": state, "questions": questions},
                                                                      indent=1) + "\n")
    (out / "requests.json").write_text(json.dumps({"seed": seed, "requests": index}, indent=1) + "\n")
    print(f"{len(index)} requests, {sum(r['tokens'] for r in index):,} tokens -> {out}")

# ---------------------------------------------------------------------------------------------------- the audio set

RATE = 16000
SAY = {  # clip -> [(voice, text), ...]: said one after another, 16-bit PCM at 16 kHz
    "q_refund": [("Samantha", "Does the caller ask for a refund?")],
    "q_urgent": [("Daniel", "How urgent is the caller's problem?")],
    "q_de": [("Anna", "Möchte der Anrufer sein Geld zurück?")],
    "call": [("Samantha", "Thank you for calling Northwind support, this is Sarah. How can I help you today?"),
             ("Fred", "Hi. My order arrived yesterday and the screen is cracked. The order number is A five eight two "
                      "one three. I would like my money back, please."),
             ("Samantha", "I am sorry to hear that. I can refund the full amount of two hundred and forty nine euros "
                          "to your card today."),
             ("Fred", "Thank you, that would be great.")],
    "order": [("Karen", "Hello, I would like to order twelve boxes of printer paper and three black toner "
                        "cartridges. Please deliver them on the fourteenth of March, twenty twenty seven, to our "
                        "office in Leipzig. My customer number is four four seven one.")],
    "de": [("Anna", "Guten Tag, meine Rechnung wurde doppelt abgebucht. Bitte erstatten Sie mir einen der beiden "
                    "Beträge.")],
    "fr": [("Thomas", "Bonjour, je voudrais annuler ma commande numéro cinq cent quatre-vingt-deux, car le colis "
                      "n'est jamais arrivé.")],
    "it": [("Alice", "Buongiorno, il mio ordine è arrivato danneggiato. Vorrei un rimborso, per favore.")],
    "ja": [("Kyoko", "こんにちは。注文した商品がまだ届いていません。返金をお願いします。")],
    "zh": [("Tingting", "你好，我的包裹三天前就应该到了，但是现在还没有收到。请帮我查一下。")],
}
JOINED = [("Samantha", "Thank you for calling Northwind support. How can I help you today?"),
          ("Rishi", "My parcel was supposed to arrive on Monday, but the tracking page still shows the old address."),
          ("Moira", "I checked the depot in Dresden, and the parcel was scanned twice there on Tuesday."),
          ("Daniel", "The invoice shows two charges of forty nine euros, and I only ordered one printer."),
          ("Karen", "Could you send a replacement, or should I return the broken one first?"),
          ("Fred", "Our team will call you back tomorrow morning between nine and eleven.")]
LENGTHS_S = (1, 10, 60, 300, 600)   # the length sweep: speech_<s>s
FORMATS = {  # a copy's name after the clip's -> ffmpeg output options (from the 16 kHz mono WAV)
    "_44k_stereo.wav": ["-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le"],
    "_s24.wav": ["-c:a", "pcm_s24le"],
    "_f32.wav": ["-c:a", "pcm_f32le"],
    ".mp3": ["-c:a", "libmp3lame", "-b:a", "48k"],
}
DECODED = {"s24": "_s24.wav", "f32": "_f32.wav", "mp3": ".mp3"}   # the copies d1 hands to ffmpeg: their ffmpeg decode is kept beside them


def pcm16(path):
    with wave.open(str(path), "rb") as f:
        assert f.getsampwidth() == 2 and f.getnchannels() == 1 and f.getframerate() == RATE, path
        return array.array("h", f.readframes(f.getnframes()))


def write16(path, samples):
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes(samples.tobytes())


def said(voice, text, tmp):
    out = Path(tmp) / "say.wav"
    subprocess.run(["say", "-v", voice, "-o", str(out), f"--data-format=LEI16@{RATE}", text], check=True)
    return pcm16(out)


def gap(seconds):
    return array.array("h", bytes(2 * round(seconds * RATE)))


def speech(out):
    """OUT/clips: the `say` clips, the length sweep and the format copies (module docstring)."""
    clips = out / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    made = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, lines in SAY.items():
            samples = array.array("h")
            for voice, text in lines:
                samples += said(voice, text, tmp) + gap(0.3)
            write16(clips / f"{name}.wav", samples)
            made.append(name)
        sentences = [said(voice, text, tmp) + gap(0.4) for voice, text in JOINED]
        short = said("Samantha", "Hello.", tmp)
        for seconds in LENGTHS_S:
            want = seconds * RATE
            samples = array.array("h", short[:want]) if seconds == 1 else array.array("h")
            k = 0
            while seconds > 1 and len(samples) + len(sentences[k % len(sentences)]) <= want:
                samples += sentences[k % len(sentences)]
                k += 1
            samples += gap((want - len(samples)) / RATE)
            write16(clips / f"speech_{seconds}s.wav", samples)
            made.append(f"speech_{seconds}s")
    for name in made:
        src = clips / f"{name}.wav"
        for suffix, options in FORMATS.items():
            dst = clips / f"{name}{suffix}"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), *options, str(dst)], check=True)
            if suffix in DECODED.values():
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(dst), "-f", "f32le", "-c:a", "pcm_f32le",
                                str(clips / f"{name}{suffix}.ffmpeg.f32")], check=True)
    print(f"{len(made)} speech clips and their {len(made) * len(FORMATS)} format copies -> {clips}")


def seeded_clips(clips):
    """The seeded clips (numpy): the d1 README's three beeps over noise (fp32, kept as .npy: the engine gets it as
    d1's decoded waveform), digital silence, white noise and five 440 Hz tones (16-bit WAV)."""
    import numpy as np

    beeps = np.random.default_rng(0).normal(0, 0.003, 4 * RATE).astype(np.float32)
    for start in (0.5, 1.5, 2.5):
        beeps[int(start * RATE):int(start * RATE) + 3200] += 0.3 * np.sin(2 * np.pi * 880 * np.arange(3200) / RATE)
    np.save(clips / "beeps_4s.npy", beeps)
    t = np.arange(10 * RATE) / RATE
    tones = np.zeros(t.size)
    for k in range(5):
        on = (t >= 1 + 1.6 * k) & (t < 1.5 + 1.6 * k)
        tones[on] = 0.3 * np.sin(2 * np.pi * 440 * t[on])
    waves = {"silence_10s": np.zeros(t.size), "noise_10s": np.random.default_rng(1).normal(0, 0.1, t.size),
             "tones_10s": tones}
    for name, w in waves.items():
        write16(clips / f"{name}.wav", array.array("h", np.clip(np.round(w * 32767), -32768, 32767).astype("<i2")
                                                    .tobytes()))
    for raw in sorted(clips.glob("*.ffmpeg.f32")):
        np.save(clips / raw.name.replace(".ffmpeg.f32", ".npy"), np.fromfile(raw, dtype="<f4"))


def clip(name):
    return {"type": "audio", "path": f"../clips/{name}"}


REFUND = {"type": "noul", "instructions": "Does the caller ask for a refund?"}
SPEECH = {"type": "noul", "instructions": "Does someone speak in the recording?"}
BEEPS = {"type": "number", "instructions": "How many beeps are there?", "range": [0, 10], "step": 1}
TEAM = {"type": "choice", "instructions": "Which team should handle this?",
        "criteria": {"billing": "Charges, refunds, invoices", "shipping": "Delivery and parcels",
                     "technical": "App or site faults"}}
URGENCY = {"type": "score", "instructions": "How urgent is it?", "criteria": ["Can wait", "Today", "Now"]}
MOOD = {"type": "score", "instructions": "How upset is the caller?",
        "criteria": ["calm", "a bit upset", "upset", "angry"]}
AMOUNT = {"type": "number", "instructions": "How much money is refunded, in euros?", "range": [0, 500], "step": 10}
LANGUAGE = {"type": "choice", "instructions": "Which language is spoken?",
            "criteria": {"english": "English", "german": "German", "french": "French", "italian": "Italian",
                         "japanese": "Japanese", "chinese": "Chinese", "none": "Nobody speaks"}}
TOPICS = {"type": "choice", "multiple": True, "instructions": "Which topics come up?",
          "criteria": {"refund": "Money back", "delivery": "Shipping and parcels", "damage": "A broken item",
                       "billing": "Charges and invoices"}}
BOXES = {"type": "number", "instructions": "How many boxes of printer paper are ordered?", "range": [0, 20],
         "step": 1}
FOUR = {"refund": REFUND, "team": TEAM, "urgency": URGENCY, "amount": AMOUNT}
SWEEP = {"speech": SPEECH, "language": LANGUAGE, "refund": REFUND, "mood": MOOD}
SIXTEEN = {**FOUR, "speech": SPEECH, "language": LANGUAGE, "topics": TOPICS, "mood": MOOD,
           **{k: {"type": "noul", "instructions": t} for k, t in (
               ("order_number", "Does the caller give an order number?"),
               ("apology", "Does the agent apologise?"),
               ("polite", "Is the caller polite?"),
               ("music", "Is there background music?"),
               ("solved", "Is the problem solved by the end?"),
               ("date", "Is a date mentioned?"),
               ("two_voices", "Do two different people speak?"),
               ("english", "Is the conversation in English?"))}}
TICKET = "Ticket 4471, opened by phone: the customer reports a cracked screen on order A-58213 and calls about it."
AUDIO_REQUESTS = {  # name -> request (d1's form; clips by path under ../clips)
    "call-n1": {"state": None, "media": [clip("call.wav")], "questions": {"refund": REFUND}},
    "call-n4": {"state": None, "media": [clip("call.wav")], "questions": FOUR},
    "call-n16": {"state": None, "media": [clip("call.wav")], "questions": SIXTEEN},
    "call-text-n4": {"state": TICKET, "media": [clip("call.wav")], "questions": {
        "refund": REFUND, "team": TEAM, "topics": TOPICS,
        "order": {"type": "text", "instructions": "What is the order id?"}}},
    "two-clips": {"state": None, "media": [clip("call.wav"), clip("order.wav")], "questions": {
        "same": {"type": "noul", "instructions": "Is it the same person speaking in both recordings?"},
        "order": {"type": "noul", "instructions": "Does someone place an order?"}, "team": TEAM}},
    "spoken-n4": {"state": TICKET, "questions": {
        "damage": {"type": "noul", "instructions": "Is the item damaged?"},
        "said_refund": {**REFUND, "instructions": clip("q_refund.wav")},
        "said_urgent": {**URGENCY, "instructions": clip("q_urgent.wav")},
        "team": TEAM}},
    "spoken-n16": {"state": None, "media": [clip("call.wav")], "questions": {
        **{k: v for k, v in list(SIXTEEN.items())[:7]},
        "said_de": {**REFUND, "instructions": clip("q_de.wav")},
        **{k: v for k, v in list(SIXTEEN.items())[7:14]},
        "said_refund": {**REFUND, "instructions": clip("q_refund.wav")}}},
    "order-n4": {"state": None, "media": [clip("order.wav")], "questions": {
        "boxes": BOXES, "language": LANGUAGE, "topics": TOPICS, "speech": SPEECH}},
    "beeps-4s": {"state": None, "media": [clip("beeps_4s.npy")], "questions": {"beeps": BEEPS, "speech": SPEECH}},
    **{f"{n}-10s": {"state": None, "media": [clip(f"{n}_10s.wav")], "questions": {"beeps": BEEPS, "speech": SPEECH}}
       for n in ("silence", "noise", "tones")},
    **{f"len{s}s-n4": {"state": None, "media": [clip(f"speech_{s}s.wav")], "questions": SWEEP} for s in LENGTHS_S},
    "len600s-n16": {"state": None, "media": [clip("speech_600s.wav")], "questions": SIXTEEN},
    # the format copies: 44.1 kHz stereo WAV d1 reads itself; the others d1 hands to ffmpeg, so the reference reads
    # ffmpeg's samples (X.npy) and the engine the file (d1_serve_check sends X for X.npy)
    "call-44k-n4": {"state": None, "media": [clip("call_44k_stereo.wav")], "questions": FOUR},
    **{f"call-{f}-n4": {"state": None, "media": [clip(f"call{tail}.npy")], "questions": FOUR}
       for f, tail in DECODED.items()},
    # (300 s: the MP3 of the 600 s clip decodes to 600.033 s, its MPEG-2 decoder delay kept as ffmpeg keeps it,
    # past the engine's 600 s cap)
    "len300s-mp3-n1": {"state": None, "media": [clip("speech_300s.mp3.npy")], "questions": {"speech": SPEECH}},
    "spoken-mp3-n4": {"state": TICKET, "questions": {
        "damage": {"type": "noul", "instructions": "Is the item damaged?"},
        "said_refund": {**REFUND, "instructions": clip("q_refund.mp3.npy")}, "team": TEAM, "urgency": URGENCY}},
    **{f"voice-{v}-n4": {"state": None, "media": [clip(f"{v}.wav")], "questions": {
        "language": LANGUAGE, "refund": REFUND, "speech": SPEECH, "team": TEAM}} for v in ("de", "fr", "it", "ja", "zh")},
}


def make_audio(ref, out):
    """The audio set's seeded clips, the reference's .npy copies and the requests (module docstring)."""
    from tools.oracle.d1_ref import load_request

    clips = out / "clips"
    if not (clips / "call.wav").exists():
        raise SystemExit(f"{clips} holds no speech: run `d1_golden speech {out}` on a Mac and copy OUT/clips here")
    seeded_clips(clips)
    (out / "requests").mkdir(parents=True, exist_ok=True)
    index = []
    for name, request in AUDIO_REQUESTS.items():
        path = out / "requests" / f"{name}.json"
        path.write_text(json.dumps(request, indent=1, ensure_ascii=False) + "\n")
        state, questions, media = load_request(path)
        index.append({"name": name, "questions": len(questions), "clips": len(request.get("media") or []),
                      "tokens": packed_len(ref, state, questions, media)})
    (out / "requests.json").write_text(json.dumps({"requests": index}, indent=1) + "\n")
    print(f"{len(index)} audio requests, {sum(r['tokens'] for r in index):,} tokens -> {out}")


def run(ref, out, dtype, only=""):
    from tools.oracle.d1_ref import load_request, write_run

    index = [r for r in json.loads((out / "requests.json").read_text())["requests"] if r["name"].startswith(only)]
    done = 0
    for r in index:
        dst = out / dtype / f"{r['name']}.d1.safetensors"
        if dst.exists() and dst.with_suffix(".json").exists():
            continue
        request = load_request(out / "requests" / f"{r['name']}.json")
        ref.records = []
        t0 = time.time()
        answer = ref.system_one(*request)
        write_run(ref, request, answer, dst)
        done += 1
        extra = ""
        if "needle" in r:
            extra = f"  needle {r['needle']} read {answer['answers']['code']}"
        print(f"[{index.index(r) + 1}/{len(index)}] {r['name']} {r['tokens']} tokens {time.time() - t0:.1f} s"
              f"{extra}", flush=True)
    print(f"{done} requests run, {dtype}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("speech").add_argument("out", type=Path)
    for name in ("make", "run"):
        q = sub.add_parser(name)
        q.add_argument("snapshot", type=Path)
        q.add_argument("out", type=Path)
        q.add_argument("--threads", type=int, default=8)
        if name == "make":
            q.add_argument("--seed", type=int, default=52)
            q.add_argument("--audio", action="store_true", help="d1-Omni-2B's audio set (after `speech`)")
        else:
            q.add_argument("--dtype", choices=DTYPE_NAMES, required=True)
            q.add_argument("--device", default="cpu")
            q.add_argument("--only", default="", help="the requests whose name starts with this (a queue line a set)")
    args = p.parse_args()
    if args.command == "speech":
        speech(args.out)
        return
    import torch

    from tools.oracle import device as oracle_device
    from tools.oracle.d1_ref import DTYPES, d1_package, model_of, reader

    torch.set_num_threads(args.threads)
    package = d1_package(model_of(args.snapshot))
    if args.command == "make":
        ref = reader(package)(args.snapshot, torch.bfloat16)
        make_audio(ref, args.out) if args.audio else make(ref, args.out, args.seed)
        return
    dev = oracle_device.setup(args.device)
    with torch.inference_mode():
        run(reader(package)(args.snapshot, DTYPES[args.dtype], dev), args.out, args.dtype, args.only)


if __name__ == "__main__":
    main()
