# Kubernetes

This page covers the Helm chart in [charts/b70-serve](../charts/b70-serve): what a cluster needs, what the chart sets
up, and the values to change. The chart runs the same Docker image as the README's `docker run`, one model a release.

## What the cluster needs

- Nodes with Arc Pro B70, B65 or B60 cards on the `xe` kernel driver. A pod that takes two cards needs GuC firmware
  70.83.0 or newer on its node ([guc-firmware.md](guc-firmware.md)).
- On nodes with B60 cards, the image built for them: `--set image.tag=<version>-bmg-g21`
- Intel's GPU device plugin ([intel-device-plugins-for-kubernetes](https://github.com/intel/intel-device-plugins-for-kubernetes)),
  which hands a pod its cards' device nodes. A card on the `xe` driver is the resource `gpu.intel.com/xe`. Leave the
  plugin's sharing at its default of one pod a card: the engine plans each card's whole memory.
- The model in a Hugging Face cache the pod can mount. The engine never downloads, so fetch the model (and its
  drafter) into that cache first, with `hf download` on the node or into the volume.

## What the chart sets up

A Deployment and a Service on port 8000. Each pod:

- runs `b70-serve <model>` with the flags the values give;
- takes `cards` cards from the device plugin, 1 or 2; with 2 it runs `--parallel tp` (`parallel` names another
  mode). A new pod needs the cards the old one holds, so the Deployment replaces pods with the Recreate strategy;
- mounts the Hugging Face cache at `/root/.cache/huggingface` (`HF_HOME`), from a PersistentVolumeClaim
  (`hfCache.existingClaim`) or a directory on the node (`hfCache.hostPath`);
- has three probes. The startup probe polls `GET /health`, which answers 503 while the model loads, for up to 10
  minutes (`probes.startup`); a first Qwen3.8-Flash-Next load that writes its `--weights-cache` entry takes about 5. The liveness probe then polls `GET /health`, which answers 200 while the
  process answers. The readiness probe polls `GET /ready`, which answers 503 while the queue is full, so the Service
  sends new requests to another pod until a place frees.

## Values

| value | default | what it does |
|---|---|---|
| `image.repository`, `image.tag` | `urakozz/intel-arc-inference-server`, the chart's version | the image |
| `model` | `urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ` | the repo id in the cache, or a snapshot directory in the pod |
| `servedModelName` | the model's own | `--served-model-name` |
| `cards` | `1` | the cards a pod takes, 1 or 2 |
| `parallel` | `tp` | the mode with 2 cards (`--parallel`) |
| `gpuResource` | `gpu.intel.com/xe` | the device plugin's resource |
| `maxQueuedRequests` | unset | `--max-queued-requests`: with it, the request above the limit gets 429 with `Retry-After` |
| `requestTimeout` | `0` | `--request-timeout`, seconds; `0` is no limit |
| `apiKeySecret.name`, `apiKeySecret.key` | none, `api-key` | a Secret and its key holding the API key, passed as `B70_API_KEY` (out of the process list): a request with a wrong key or none gets 401. The probes' `/health` and `/ready` are never checked |
| `apiKeysSecret.name`, `apiKeysSecret.key`, `apiKeysSecret.scrapeKey` | none, `api-keys`, none | a Secret holding the file of named keys (`--api-keys`), mounted as a directory and passed as `B70_API_KEYS_FILE`; the server reads it again when the Secret changes. Every request then needs a key, `/metrics` too: `scrapeKey` names a key of the same Secret holding one of the keys itself, which the ServiceMonitor sends. Not with `apiKeySecret` |
| `serviceMonitor.enabled`, `serviceMonitor.interval` | `false`, `30s` | a `ServiceMonitor` (the kube-prometheus scrape resource) for `/metrics`; the chart passes `--metrics` with it |
| `extraArgs` | none | any other `b70-serve` flags, e.g. `["--prefix-split-last", "--metrics"]` |
| `hfCache.existingClaim`, `hfCache.hostPath` | none, `/var/lib/huggingface` | where the cache comes from: the claim when named, else the node's directory |
| `resources` | none | CPU and memory requests and limits; the chart adds the cards to the limits |
| `replicaCount` | `1` | pods, each with its own cards |

The routes, the queue limit and the timeout are described in
[17-running-models.md](17-running-models.md#health-readiness-and-limits).

## Memory

The prefix cache's `auto` size counts the node's free memory and the pod's memory limit, and leaves 8 GiB of the smaller
one free. A size given with `--prefix-cache-gb` in `extraArgs` is taken as it is, with a warning in the log when it leaves
less. See [host memory](17-running-models.md#host-memory)

## Install

```sh
helm install qwen4 charts/b70-serve --set model=urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ \
  --set maxQueuedRequests=4 --set requestTimeout=600
```

With an API key from a Secret:

```sh
kubectl create secret generic b70-key --from-literal=api-key="$(head -c 24 /dev/urandom | base64)"
helm install qwen4 charts/b70-serve --set apiKeySecret.name=b70-key
```

With named keys (the file's format is in [17-running-models.md](17-running-models.md#per-user-api-keys)) and a
ServiceMonitor that scrapes with one of the file's keys, held in plain under `scrape`:

```sh
kubectl create secret generic b70-keys --from-file=api-keys=./api-keys --from-literal=scrape="$PROMETHEUS_KEY"
helm install qwen4 charts/b70-serve --set apiKeysSecret.name=b70-keys --set apiKeysSecret.scrapeKey=scrape \
  --set serviceMonitor.enabled=true
```

A changed file reaches the pod without a restart:

```sh
kubectl create secret generic b70-keys --from-file=api-keys=./api-keys --from-literal=scrape="$PROMETHEUS_KEY" \
  --dry-run=client -o yaml | kubectl apply -f -
```

Two cards:

```sh
helm install flash-next charts/b70-serve --set model=urakozz/Qwen3.8-Flash-Next-int3-experts-g64-GPTQ --set cards=2
```
