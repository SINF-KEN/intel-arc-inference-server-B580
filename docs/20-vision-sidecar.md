# The vision sidecar: encoding images in a process of its own

The vision encoder runs beside the engine, not inside it. One program, `b70-visiond`, owns the vision
weights and the socket; `b70-serve` keeps none of the first and reaches the second over one Unix
socket. This document is the process model, the protocol between the two, and what each failure looks
like from the other side.

## Why a second process

Three things follow from the separation, none of them available in-process:

- **The text process never holds vision weights.** The loader skips `model.visual.*` exactly as it
  does with no vision at all; the sidecar reads them from the snapshot itself. The memory plan still
  keeps the tower's bytes free on the server's card 0 ([below](#the-memory-plan)).
- **The sidecar can sit on a different card.** Level Zero enumerates devices per process, so
  `b70-visiond --device N` picks a card in its own view of the machine, independently of the text
  process's device. The driver's `ZE_AFFINITY_MASK` filters and renumbers that view: a launcher that
  starts both processes gives each one its own. The handshake carries the sidecar's device name,
  index and memory, and the text process logs them at startup.
- **A crash is a refused request, not a dead server.** If the sidecar dies, text-only serving is
  untouched - a request without images never consults it. An owned daemon is replaced with its
  original arguments on the next image request; an external daemon is restarted by its launcher.
  The request that observes the broken stream can fail, and the next one reconnects. The daemon ends
  itself when its encoder fails for a reason that is not the image's, a lost card first of all, so a
  broken daemon is replaced and not asked again.

## Running it

```
b70-serve <model> --vision on --vision-sidecar on        # the server starts and owns the daemon
b70-visiond --socket /run/iais/vision.sock --model <release> [--device N] [--max-pixels N] [--min-pixels N] [--fake]
b70-serve <model> --vision on --vision-sidecar /run/iais/vision.sock   # or connect to a daemon someone else started
```

The sidecar serves the Qwen family's tower (Qwen4-35B-A3B, Qwen3.8-27B, Qwen3.8-Flash-Next). Inkling 2 Mini's
and Muse Glimmer 1.5's towers load in `b70-serve` itself with `--vision on`: with one of those models
`--vision-sidecar` is refused by name before anything loads, and `b70-visiond --model` on a Muse Glimmer 1.5
release ends with the same reason.

`--vision-sidecar` requires `--vision on` or `--vision RELEASE`; the combination with `--vision off` is
refused before model dispatch. For an external daemon, match the effective pixel bounds, not just the
flag names. With the server default `--vision-max-pixels 4194304`, start the daemon with
`--max-pixels 4194304` and the same `--min-pixels` setting. Otherwise the handshake refuses the
processor identity instead of guessing which preprocessing to use. The owned `on` path passes the
server's values automatically.

`--vision-sidecar on` runs the `b70-visiond` beside the `b70-serve` binary on a socket of the
server's own (in `b70-visiond-<uid>/` under `$XDG_RUNTIME_DIR`, or under `/tmp` when that is not
set: a directory only this user can enter, so even the path is out of other users' reach), after
`--vision` chose the release and before the model loads, so a daemon that cannot seat names itself in
seconds; the greeting line names the card the daemon holds and the encoder behind it. With `--vision on` the daemon is started with that same
release as its `--model` and the same `--max-pixels`/`--min-pixels`, so both ends size the same
images. The daemon is the server's child: it takes the server's stdout/stderr and dies with it
(SIGTERM, waited for with a deadline, SIGKILL when the signal is ignored, its socket file removed).
A server that ends without stopping it - a crash, SIGKILL, a lost card - takes it along through the
daemon's lifeline: a pipe whose write end only the server holds. The kernel closes that end with the
server, and the daemon removes its socket file and ends at once, during an encode too; one that is
still loading its tower ends when the load is done.
A `--vision-sidecar PATH` daemon is nobody's child:
`b70-serve` greets it or refuses to start naming the socket, and leaves it running when the server
stops - restarting it is the launcher's job, and so are its `--model` and pixel bounds, which must
match the server's effective flags. If an owned child exits, the next image request reaps it, starts
a replacement with the original arguments, and greets the replacement before encoding. An already
active request can fail; subsequent requests use the replacement.

The daemon the server starts takes the first card the server sees: it inherits the server's
environment, `ZE_AFFINITY_MASK` with it, so `ZE_AFFINITY_MASK=1 b70-serve ...` keeps both on the
second card. `--vision-device N` passes the daemon its `--device` and drops the mask from its
environment: N counts every card of the machine, a card outside the server's mask included.
`vision_spawn_test` pins both, and that a real spawned daemon reports a real card in the greeting.

`--device` counts the cards in the daemon's own process (default 0); an index past the visible count
is refused at startup, naming the count: `--device 5: GPU index 5 out of range (1 GPUs)`.
`--fake` keeps Level Zero out entirely - the handshake and encodes are answered without a card, which
is how the protocol is tested on machines that have none. The daemon prints one startup line naming
the socket, the encoder behind it and the card it holds. A daemon is never a service for other
users' processes: it sets its socket file to `0600` before it starts answering, so only the user
who started it can connect.

Two daemons on one socket path are a configuration error: the first holds the path and the second
refuses at startup, naming the socket it could not take - and a refusal never unlinks a pathname
it did not bind, so the live daemon keeps every client that connects from then on. A socket file
left by a dead daemon is replaced at bind; a probe that cannot prove the path dead - a socket
whose permissions deny the asking - is refused by name, never replaced.

### The memory plan

The plan keeps the tower's weights and scratch free on the server's card 0 wherever the daemon sits.
The figure comes from the config alone and is what the daemon allocates. With the daemon on card 0
the two fit together. With `--vision-device N` or an external daemon on a card the server does not
use, card 0 has a slightly smaller KV cache than it could. A card other than card 0 that the server
also uses - the second card of `--parallel tp` - is not in the plan: the tower takes memory there
that the plan has given to the model, and either process can run out. Give the daemon card 0 or a
card of its own.

## The protocol

One blocking `AF_UNIX` `SOCK_STREAM` per client. The daemon accepts several clients with `poll` and
serves each stream on its own worker. A shared encoder mutex serializes cache lookup and tower work,
but socket reads and writes never hold it, so a slow peer cannot hold up another client's handshake
or transfer. `SidecarClient` keeps a small lazy pool of connections. Each connection carries one
ordered round trip at a time, while overlapping HTTP threads use different connections; separate
server processes have separate pools. Every lazy-pool greeting must match the first one's protocol,
device, encoder capabilities, VRAM and digest negotiation. A production replacement must retain the
protocol and encoder identity while those device, VRAM and digest fields may refresh. A failed stream
closes the client's other idle streams so they cannot be reused after a fault. The daemon listens
before its tower is loaded and greets after, so the client waits up to 60 s for a hello; nothing
bounds the wait for an encode, which has its turn behind other images.
Every frame is a 16-byte header (magic `BV1`, kind, flags, sequence, payload length - all
little-endian) and a payload. Control payloads are JSON; body payloads are raw bytes. A payload past
1 GiB is refused by the receiver before it allocates: bf16 feature rows for a 1080p image are about
10 MB, three orders below the cap. The client receives `kBodyRes` directly into its result vector;
a host-endianness `static_assert` covers the little-endian row representation, so there is no
intermediate frame buffer or per-word conversion loop.

| kind | direction | payload |
|---|---|---|
| `kHelloReq` | client -> | `{protocol, digest_lookup?}` |
| `kHelloRes` | <- daemon | `{protocol, digest_lookup?, device: {index, name, vram_bytes}, encoder: {name, hidden, merge, max_tokens, patch?, temporal_patch?, model_id?, processor_id?}}` |
| `kEncodeReq` | client -> | `{min_pixels, max_pixels}`; the image bytes follow in a `kBodyReq` frame of the same sequence |
| `kBodyReq` | client -> | the encoded image (JPEG, PNG - whatever the decoder accepts) |
| `kEncodeRes` | <- daemon | `{digest, grid_t, grid_h, grid_w, tokens, hidden, cache_hit, decode_s, tower_s}`, or `{error, no_memory?}` naming why this image was refused |
| `kBodyRes` | <- daemon | bf16 feature rows `[tokens][hidden]`, little-endian |
| `kPing` / `kPong` | both ways | empty; liveness, answered with the request's sequence |
| `kBye` | client -> | hang up; the daemon keeps listening |
| `kLookupReq` | client -> | `{image_sha256, min_pixels, max_pixels}`; no image body follows |
| `kLookupRes` | <- daemon | `{hit: false}`, or `{error, no_memory?}`; a hit is `kEncodeRes` plus `kBodyRes` under the lookup sequence |

The client advertises `digest_lookup: true`; the daemon advertises it only when the client requested
it. A missing field means false, and that connection sends every image whole. A lookup hit
returns the ordinary encode answer and rows under the lookup sequence. A miss returns
`kLookupRes` with `hit: false`; the client then sends an ordinary encode request and image body with
a fresh sequence.

The handshake's `protocol` is 1 and each end refuses the other's number if it differs - the daemon
answers such a greeting with `{error}` alone and serves nothing on that connection - so a version
mismatch fails at the greeting, before a pixel travels. `hidden` and `merge` are what the text
process needs to lay a prompt around an image: a `grid_t x grid_h x grid_w` patch grid yields
`grid_t*grid_h*grid_w / merge^2` feature rows of `hidden` bf16 columns; the client refuses an answer
whose `tokens` or `hidden` do not agree with its grid and the hello. `decode_s` and `tower_s` are the seconds the daemon spent decoding and
preprocessing the image and running the tower, both 0 for a cache hit. The server takes them as the
image's times, so a request's 30 s of decoding does not count the tower or the wait for it.

The `digest` is what the tower saw - the grid and the bf16 patches
(`vision/image.h`) - bit for bit the value the in-process tower hands the prefix cache, so an
image's tokens replay whichever process encoded it; the stand-in, whose features are drawn from
the bytes sent, reports the sha256 of those. Each daemon keys its own feature cache separately.

A real tower also advertises `patch`, `temporal_patch`, `model_id` and `processor_id`. The server
requires all four at startup and on a production replacement; the stand-in has none. `model_id` is
the server's content-based export digest over `config.json` and the weight index (or weight file
names and sizes), not a hash of the weight payloads. `processor_id` hashes every effective `ProcessorConfig` field, including pixel
bounds and exact float bit patterns. The tower's and processor's patch, temporal patch and merge
values are checked against each other before tower construction in both execution paths.

A refusal (`{error}`) is per-image and keeps the connection: the request gets a 400 with the daemon's
words, or a 503 when `no_memory` says the daemon's host has no memory for the image now, as from the
in-process tower. Any other failure of the encoder ends the daemon. A protocol fault - bad magic, a
truncated frame, a body length mismatch, a kind out of range - drops only that connection, so
unread bytes cannot become the next request's header. The daemon says so on its log and keeps
serving other clients. Shared-memory and card-to-card transports are not part of this v1 exchange.

## The encoder behind the socket

`--vision on` with `--vision-sidecar` runs the whole vision path in the daemon: it loads that
release's tower (`model.visual.*`, `runtime/vision/vision_tower.h`) and its image preprocessor
(`vision/image.h`), and the text process loads no vision weights. An image request reaches
`cli::SidecarVisionSide`, which takes the data URL off its base64 and sends the bytes; the daemon
preprocesses, encodes and answers with the feature rows - the same code, and the same digest of
the grid and the patches, as the in-process `cli::VisionSide`, so an image's prefix-cache keys and
the disk cache's namespace are the same whichever process encoded it. Cached daemon rows are shared
with lookups and socket writes instead of being copied; the client receives its own vector directly,
and the sidecar moves those rows through `Decoded::features` into the server's tracked allocation.
A daemon whose handshake names another tower, processor or effective pixel bounds than the served
model's is refused at startup, naming the mismatch.

The stand-in encoder stays for what it is for: `--fake`, and a daemon started without `--model`,
answer with a deterministic grid (1x4x4, four rows after the 2x2 merge, 64 bf16 columns, an LRU of
eight results) - what lets `vision_sidecar_test` pin the whole round trip byte for byte on a
machine with no card and no weights. A `--vision on` server refuses such a daemon at startup: the
handshake's encoder name says which is which.

## Failure semantics

| event | text process | sidecar |
|---|---|---|
| sidecar not up at startup | `--vision-sidecar on`: it is started and greeted here; a PATH is greeted or refused - starting that daemon first is the launcher's | - |
| sidecar dies mid-run | text requests are untouched; the request observing the loss can fail, and the next image request reconnects | an owned daemon is respawned with its original arguments; an external daemon is launcher-managed |
| server ends without stopping the daemon (crash, SIGKILL, lost card) | - | an owned daemon ends with its lifeline; an external daemon stays |
| encoder fails (a lost card, a driver error) | the request gets a 500; the next image request reconnects | logs the reason and ends; replaced as one that died |
| image refused (undecodable, past the pixel bounds, bounds wider than the daemon was sized for) | the request fails (400) with the daemon's own words | the connection and the cache stay intact |
| no host memory for the image | the request gets a 503 | the connection and the cache stay intact |
| protocol fault on one connection | that client reconnects | logged, dropped; other clients unaffected |

Testing the two-card placement (text on one card, sidecar on another) needs two cards; the handshake,
the out-of-range refusal and the per-process device view are all covered on one card, and
`vision_sidecar_test --fake` covers the rest with no card at all.
