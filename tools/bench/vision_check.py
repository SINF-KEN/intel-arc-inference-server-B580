#!/usr/bin/env python3
"""Image input against a running b70-serve (any model with its vision tower): read, count and compare (stdlib only).

    python3 tools/bench/vision_check.py [--url http://localhost:8000] [--model NAME] [--repeat 3] [--keep-png DIR]

It draws its own PNGs (big black digits on white, a 2x2 colour grid, a 1920x1080 page with a code), sends them as
base64 data-URL image_url parts to /v1/chat/completions (greedy, thinking off unless --thinking), streams the answer
and checks it:

  models      /v1/models answers (the model name is taken from there if --model is not served)
  text        a text-only request works (also the baseline for the image-token count)
  digits      reads a random 4-digit code from an image, --repeat times (pass: at least 2 of 3 exact)
  grid        names the colours of the four quadrants of a 2x2 grid (pass: all four right)
  big         a 1920x1080 image with a code (2,040 image tokens, 1,296 on Inkling 2 Mini, 2,691 on Muse Glimmer 1.5;
              skip: --no-big)
  repeat      the same digits image again: the server's kept features and the prefix cache answer it sooner
  two         two images in one request, the codes in order (skip: --no-multi)

Per request it prints wall time, time to the first id, decode ids/s, prompt and completion tokens, cached tokens, and
the image tokens the server counted (prompt tokens minus the same request without the image, minus each image's
wrapper: Qwen's 2 vision markers, Inkling 2 Mini's message header, <|content_image|> and <|end_message|>, Muse
Glimmer 1.5's <|image_start|> and <|image_end|>) against the
count its image processor gives: for the Qwen models transformers' smart_resize at --min-pixels / --max-pixels
(b70-serve's defaults: the checkpoint's 65,536 and 4,194,304; pass the server's --vision-min-pixels /
--vision-max-pixels), for Inkling 2 Mini one token a 40 x 40 pixel tile, ceil(w / 40) x ceil(h / 40), for Muse
Glimmer 1.5 its processor's grid of 28 x 28 pixel tokens nearest the picture's aspect ratio, at most 4,096 of them
(fewer under a smaller --max-pixels). --processor picks the rule (auto: Inkling's or Muse's when the served model's
name holds "inkling" or "muse").
A check reads the answer's text only, never the reasoning; every request's completion is capped at --max-tokens (64,
or 4,096 with --thinking, where the reasoning is spent from the same cap).
Exit status: 0 every check passed, 1 a check failed, 2 the server is not reachable.
"""
import argparse
import base64
import http.client
import itertools
import json
import math
import os
import random
import re
import struct
import sys
import time
import urllib.parse
import zlib

# ----------------------------------------------------------------------------------------------- PNG writer

FONT = {  # 5 x 7 bitmaps, one string per row
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00010", "00100", "01000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("00110", "01000", "10000", "11110", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
}


def png_bytes(width, height, rows):
    """Encode 8-bit RGB rows (an iterable of bytes objects of 3*width bytes) as a PNG."""
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + bytes(r) for r in rows)  # filter type 0 (none) in front of every row
    assert len(raw) == height * (1 + 3 * width)
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6))
            + chunk(b"IEND", b""))


def digits_image(code, scale=16, margin=48, gap=None, size=None):
    """Black digits on white. Returns (png, width, height). size=(w,h) centres the code on a larger white page."""
    gap = scale * 2 if gap is None else gap
    cell_w, cell_h = 5 * scale, 7 * scale
    text_w = len(code) * cell_w + (len(code) - 1) * gap
    width, height = size if size else (text_w + 2 * margin, cell_h + 2 * margin)
    x0, y0 = (width - text_w) // 2, (height - cell_h) // 2
    white, black = b"\xff\xff\xff", b"\x00\x00\x00"
    glyph_rows = []  # per glyph pixel row: the bytes of the whole line segment inside the text box
    for gy in range(7):
        line = b""
        for i, ch in enumerate(code):
            bits = FONT[ch][gy]
            line += b"".join((black if b == "1" else white) * scale for b in bits)
            if i < len(code) - 1:
                line += white * gap
        glyph_rows.append(line)
    blank = white * width
    rows = []
    for y in range(height):
        if y0 <= y < y0 + cell_h:
            seg = glyph_rows[(y - y0) // scale]
            rows.append(white * x0 + seg + white * (width - x0 - text_w))
        else:
            rows.append(blank)
    return png_bytes(width, height, rows), width, height


COLOURS = {
    "red": (220, 30, 30), "green": (30, 170, 60), "blue": (30, 60, 220), "yellow": (240, 220, 20),
}


def grid_image(quadrants, side=512):
    """2x2 grid of flat colours: quadrants = [top-left, top-right, bottom-left, bottom-right] colour names."""
    half = side // 2
    top = b"".join(bytes(COLOURS[q]) * half for q in quadrants[:2])
    bottom = b"".join(bytes(COLOURS[q]) * half for q in quadrants[2:])
    return png_bytes(side, side, [top] * half + [bottom] * half), side, side


# ------------------------------------------------------------------------ expected image tokens (Qwen4)

def smart_resize(height, width, factor, min_pixels, max_pixels):
    """The processor's resize rule (transformers qwen2_vl smart_resize)."""
    if max(height, width) / min(height, width) > 200:
        raise ValueError("aspect ratio over 200")
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def expected_image_tokens(width, height, min_pixels, max_pixels, patch=16, merge=2):
    h, w = smart_resize(height, width, patch * merge, min_pixels, max_pixels)
    return (h // patch) * (w // patch) // (merge * merge)


def inkling_image_tokens(width, height, tile=40):
    """Inkling 2 Mini's processor: the image at its own size, one token a tile, the edge tiles padded."""
    return math.ceil(width / tile) * math.ceil(height / tile)


def muse_image_tokens(width, height, max_pixels, tile=28, cap=4096):
    """Muse Glimmer 1.5's processor (transformers muse_glimmer smart_resize): the grid of tiles nearest the picture's
    aspect ratio within the cap; of two equally near, the first in the set's order, as the processor takes it."""
    cap = min(cap, max_pixels // (tile * tile))
    ideal_h, ideal_w = height / tile, width / tile
    ratio = ideal_w / ideal_h
    if ideal_h * ideal_w > cap:
        ideal_h = (cap / ratio) ** 0.5
        ideal_w = ideal_h * ratio
    grids = list(set(itertools.product([math.floor(ideal_h), math.ceil(ideal_h)],
                                       [math.floor(ideal_w), math.ceil(ideal_w)])))
    grids = [(h, w) for h, w in grids if h >= 1 and w >= 1 and h * w <= cap]
    if not grids:
        grids = [(max(1, round(ideal_h)), max(1, round(ideal_w)))]
    h, w = min(grids, key=lambda g: abs(g[0] / g[1] - height / width))
    return h * w


def has_code(text, code):
    """The code is one of the answer's digit groups ("The 4-digit number is 1234" reads 1234)."""
    return code in re.findall(r"\d+", text)


# ------------------------------------------------------------------------------------------------- HTTP client

class Server:
    def __init__(self, url, api_key, timeout):
        u = urllib.parse.urlparse(url if "//" in url else "http://" + url)
        self.scheme, self.host, self.port = u.scheme, u.hostname, u.port or (443 if u.scheme == "https" else 80)
        self.prefix = u.path.rstrip("/")
        self.timeout = timeout
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = "Bearer " + api_key

    def conn(self):
        cls = http.client.HTTPSConnection if self.scheme == "https" else http.client.HTTPConnection
        return cls(self.host, self.port, timeout=self.timeout)

    def get(self, path, timeout=None):
        c = self.conn()
        if timeout:
            c.timeout = timeout
        try:
            c.request("GET", self.prefix + path, headers=self.headers)
            r = c.getresponse()
            return r.status, r.read()
        finally:
            c.close()

    def chat_stream(self, payload):
        """POST a streaming chat request. Returns a dict: text, reasoning, usage, t_first, t_last, wall, status, error."""
        out = {"text": "", "reasoning": "", "usage": None, "t_first": None, "t_last": None, "wall": None,
               "status": None, "error": None, "chunks": 0}
        body = dict(payload, stream=True, stream_options={"include_usage": True})
        c = self.conn()
        t0 = out["t0"] = time.perf_counter()
        try:
            c.request("POST", self.prefix + "/v1/chat/completions", body=json.dumps(body), headers=self.headers)
            r = c.getresponse()
            out["status"] = r.status
            if r.status != 200:
                out["error"] = r.read().decode("utf-8", "replace")[:1500]
                out["wall"] = time.perf_counter() - t0
                return out
            while True:
                line = r.readline()
                if not line:
                    break
                line = line.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except ValueError:
                    continue
                if "error" in obj:
                    out["error"] = json.dumps(obj["error"])[:1500]
                    continue
                if obj.get("usage"):
                    out["usage"] = obj["usage"]
                for ch in obj.get("choices") or []:
                    d = ch.get("delta") or {}
                    piece = d.get("content") or ""
                    rpiece = d.get("reasoning") or d.get("reasoning_content") or ""
                    if piece or rpiece:
                        now = time.perf_counter()
                        if out["t_first"] is None:
                            out["t_first"] = now
                        out["t_last"] = now
                        out["chunks"] += 1
                    out["text"] += piece
                    out["reasoning"] += rpiece
        except (OSError, http.client.HTTPException) as e:
            out["error"] = "%s: %s" % (type(e).__name__, e)
        finally:
            c.close()
        out["wall"] = time.perf_counter() - t0
        return out


# ------------------------------------------------------------------------------------------------------- checks

def data_url(png):
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def image_part(png):
    return {"type": "image_url", "image_url": {"url": data_url(png)}}


class Run:
    def __init__(self, server, model, args):
        self.server, self.model, self.args = server, model, args
        self.results = []   # (name, status, detail)
        self.inkling = args.processor == "inkling" or (args.processor == "auto" and "inkling" in model.lower())
        self.muse = args.processor == "muse" or (args.processor == "auto" and "muse" in model.lower())

    def payload(self, parts, question, max_tokens=None):
        content = list(parts) + [{"type": "text", "text": question}]
        p = {"model": self.model, "messages": [{"role": "user", "content": content}],
             "max_tokens": max_tokens or self.args.max_tokens, "temperature": 0}
        if not self.args.thinking:
            p["chat_template_kwargs"] = {"enable_thinking": False}
        return p

    def ask(self, parts, question):
        """One streaming request, capped at --max-tokens; returns the result dict."""
        return self.server.chat_stream(self.payload(parts, question))

    def text_prompt_tokens(self, parts, question):
        """Prompt tokens of the same request without its images (the baseline of the image-token count)."""
        text_parts = [p for p in parts if p.get("type") != "image_url"]
        r = self.server.chat_stream(self.payload(text_parts, question, 1))
        return (r["usage"] or {}).get("prompt_tokens")

    def request_line(self, r, parts=None, question=None, sizes=()):
        out = ["wall %.2fs" % r["wall"]]
        if r["t_first"] is not None:
            out.append("ttft %.2fs" % (r["t_first"] - r["t0"]))
        u = r["usage"] or {}
        ct = u.get("completion_tokens")
        if ct and ct > 1 and r["t_first"] is not None and r["t_last"] > r["t_first"]:
            out.append("decode %.1f tok/s" % ((ct - 1) / (r["t_last"] - r["t_first"])))
        if u:
            out.append("prompt %s + completion %s tokens" % (u.get("prompt_tokens"), ct))
            cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
            if cached is not None:
                out.append("cached %s" % cached)
        if u.get("prompt_tokens") is not None and sizes:
            base = self.text_prompt_tokens(parts, question)
            if base is None:
                out.append("image tokens: baseline request without the image failed")
            else:
                if self.inkling:
                    seen = u["prompt_tokens"] - base - 3 * len(sizes)
                    exp = sum(inkling_image_tokens(w, h) for w, h in sizes)
                    hint = ", differs: the served model may not be Inkling 2 Mini (--processor qwen)"
                elif self.muse:
                    seen = u["prompt_tokens"] - base - 2 * len(sizes)
                    exp = sum(muse_image_tokens(w, h, self.args.max_pixels) for w, h in sizes)
                    hint = ", differs: pass the server's --vision-max-pixels as --max-pixels"
                else:
                    seen = u["prompt_tokens"] - base - 2 * len(sizes)
                    exp = sum(expected_image_tokens(w, h, self.args.min_pixels, self.args.max_pixels) for w, h in sizes)
                    hint = ", differs: pass the server's image size limits as --min-pixels / --max-pixels"
                out.append("image tokens %d (predicted %d%s)" % (seen, exp, "" if seen == exp else hint))
        return "    " + ", ".join(out)

    def record(self, name, status, detail):
        self.results.append((name, status, detail))
        print("  [%s] %s: %s" % (status, name, detail))

    def fail_http(self, name, r):
        err = r["error"] or ("HTTP %s" % r["status"])
        hint = " -> the server loads no vision tower (start it with --vision on)" if "image parts are refused" in err else ""
        self.record(name, "FAIL", "HTTP %s %s%s" % (r["status"], err.replace("\n", " ")[:600], hint))

    # ---- individual checks
    def check_text(self):
        print("text-only request")
        r = self.ask([], self.args.question)
        if r["status"] != 200 or r["error"]:
            return self.fail_http("text", r)
        print(self.request_line(r))
        ok = bool((r["text"] or r["reasoning"]).strip())
        self.record("text", "PASS" if ok else "FAIL", repr((r["text"] or r["reasoning"])[:60]))

    def check_digits(self):
        print("digits (%d x repeat)" % self.args.repeat)
        ok = 0
        for i in range(self.args.repeat):
            code = "".join(random.choice("0123456789") for _ in range(4))
            png, w, h = digits_image(code)
            self.maybe_save("digits-%s.png" % code, png)
            parts, q = [image_part(png)], "Read the number written in the image. Answer with the digits only."
            r = self.ask(parts, q)
            if r["status"] != 200 or r["error"]:
                return self.fail_http("digits", r)
            print(self.request_line(r, parts, q, [(w, h)]))
            good = has_code(r["text"], code)
            ok += good
            print("    image %dx%d showed %s -> answer %r %s" % (w, h, code, r["text"].strip()[:60], "ok" if good else "WRONG"))
        need = math.ceil(self.args.repeat * 2 / 3)
        self.record("digits", "PASS" if ok >= need else "FAIL", "%d of %d codes read exactly (need %d)" % (ok, self.args.repeat, need))

    def check_grid(self):
        print("colour grid")
        names = list(COLOURS)
        random.shuffle(names)
        png, w, h = grid_image(names)
        self.maybe_save("grid-%s.png" % "-".join(names), png)
        parts = [image_part(png)]
        q = ("The image is a 2x2 grid of flat colours. Name the colour of each quadrant in the order top-left, top-right, "
             "bottom-left, bottom-right. Answer with four words from red, green, blue, yellow, separated by commas.")
        r = self.ask(parts, q)
        if r["status"] != 200 or r["error"]:
            return self.fail_http("grid", r)
        print(self.request_line(r, parts, q, [(w, h)]))
        words = re.findall(r"red|green|blue|yellow", r["text"].lower())
        print("    grid %s -> answer %r" % (names, r["text"].strip()[:80]))
        self.record("grid", "PASS" if words[:4] == names else "FAIL", "expected %s, got %s" % (names, words[:4]))

    def check_big(self):
        print("big image (1920x1080)")
        code = "".join(random.choice("0123456789") for _ in range(4))
        png, w, h = digits_image(code, scale=20, size=(1920, 1080))
        self.maybe_save("big-%s.png" % code, png)
        parts, q = [image_part(png)], "Read the number written in the image. Answer with the digits only."
        r = self.ask(parts, q)
        if r["status"] != 200 or r["error"]:
            return self.fail_http("big", r)
        print(self.request_line(r, parts, q, [(w, h)]))
        self.record("big", "PASS" if has_code(r["text"], code) else "FAIL",
                    "showed %s, answered %r (%d bytes PNG)" % (code, r["text"].strip()[:40], len(png)))

    def check_repeat(self):
        print("same image twice (kept features / prefix cache)")
        code = "".join(random.choice("0123456789") for _ in range(4))
        png, w, h = digits_image(code)
        times = []
        for i in range(2):
            parts, q = [image_part(png)], "Read the number written in the image. Answer with the digits only."
            r = self.ask(parts, q)
            if r["status"] != 200 or r["error"]:
                return self.fail_http("repeat", r)
            print(self.request_line(r, parts, q, [(w, h)]))
            times.append(r["t_first"] - r["t0"] if r["t_first"] else r["wall"])
            if not has_code(r["text"], code):
                return self.record("repeat", "FAIL", "answer %r for code %s on request %d" % (r["text"].strip()[:30], code, i + 1))
        self.record("repeat", "PASS", "ttft %.2fs then %.2fs" % (times[0], times[1]))

    def check_two(self):
        print("two images in one request")
        a, b = random.sample(range(1000, 9999), 2)
        pa, wa, ha = digits_image(str(a))
        pb, wb, hb = digits_image(str(b))
        parts = [{"type": "text", "text": "Image 1:"}, image_part(pa), {"type": "text", "text": "Image 2:"}, image_part(pb)]
        q = "Each image shows a 4-digit number. Answer with the two numbers, first image first, separated by a comma."
        r = self.ask(parts, q)
        if r["status"] != 200 or r["error"]:
            return self.fail_http("two", r)
        print(self.request_line(r, parts, q, [(wa, ha), (wb, hb)]))
        nums = re.findall(r"\d{4}", r["text"])
        self.record("two", "PASS" if nums[:2] == [str(a), str(b)] else "FAIL", "showed %s,%s answered %r" % (a, b, r["text"].strip()[:40]))

    def maybe_save(self, name, png):
        if self.args.keep_png:
            os.makedirs(self.args.keep_png, exist_ok=True)
            with open(os.path.join(self.args.keep_png, name), "wb") as f:
                f.write(png)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--model", default=None, help="served model name (default: the one /v1/models lists)")
    ap.add_argument("--api-key", default=None, help="sent as a bearer token, for a proxy in front of the server")
    ap.add_argument("--timeout", type=float, default=900, help="seconds per request")
    ap.add_argument("--min-pixels", type=int, default=65536,
                    help="the server's smallest image: its --vision-min-pixels, else the checkpoint's "
                         "(predicts image tokens)")
    ap.add_argument("--max-pixels", type=int, default=4194304,
                    help="the server's largest image: its --vision-max-pixels (predicts image tokens)")
    ap.add_argument("--processor", choices=("auto", "qwen", "inkling", "muse"), default="auto",
                    help="the image processor whose token count is predicted (auto: inkling or muse when the served "
                         "model's name holds it)")
    ap.add_argument("--repeat", type=int, default=3, help="digit codes to read")
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="every request's completion cap (default 64; 4096 with --thinking, which spends it on "
                         "reasoning)")
    ap.add_argument("--thinking", action="store_true", help="leave thinking on (default: enable_thinking=false)")
    ap.add_argument("--no-big", action="store_true")
    ap.add_argument("--no-multi", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--keep-png", metavar="DIR", help="also write the generated PNGs here")
    ap.add_argument("--question", default="What is the capital of France? Answer in one word.")
    args = ap.parse_args(argv)
    if args.max_tokens is None:
        args.max_tokens = 4096 if args.thinking else 64
    random.seed(args.seed if args.seed is not None else time.time_ns())

    server = Server(args.url, args.api_key, args.timeout)
    print("server %s" % args.url)
    try:
        status, body = server.get("/v1/models", timeout=30)
    except (OSError, http.client.HTTPException) as e:
        print("cannot reach %s: %s" % (args.url, e))
        return 2
    if status != 200:
        print("/v1/models answered HTTP %s: %s" % (status, body[:300]))
        return 2
    served = [m["id"] for m in json.loads(body).get("data", [])]
    model = args.model
    if model not in served:
        if model:
            print("model %r is not served (served: %s)" % (model, ", ".join(served)))
        if len(served) != 1:
            return 2
        model = served[0]
        print("using %r" % model)
    print("  [PASS] models: %s" % ", ".join(served))

    run = Run(server, model, args)
    run.check_text()
    if run.results[-1][1] != "PASS":
        print("text-only request failed; the image checks would only repeat the error")
        return 1
    run.check_digits()
    run.check_grid()
    if not args.no_big:
        run.check_big()
    run.check_repeat()
    if not args.no_multi:
        run.check_two()

    print("\nsummary")
    failed = [r for r in run.results if r[1] != "PASS"]
    for name, st, detail in run.results:
        print("  %-8s %s" % (name, st))
    print("%d of %d checks passed" % (len(run.results) - len(failed), len(run.results)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
