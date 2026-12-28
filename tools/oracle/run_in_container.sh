#!/usr/bin/env bash
# Run an oracle command inside the reference container, on the GPU machine.
#   tools/oracle/run_in_container.sh '<shell command using "$SNAP">'
# $SNAP is the resolved checkpoint snapshot directory. Two ways to name one:
#   * ORACLE_MODEL (default) - a repo under the read-only HF cache mount, whose
#     single `snapshots/*/` is resolved inside the container;
#   * ORACLE_SNAP - an absolute host path to a snapshot directory, mounted
#     read-only at /snap (a snapshot inside $HF_CACHE/hub: the whole hub is mounted at its own path and $SNAP is
#     that path, so the snapshot's links into blobs/ resolve). This is how a self-quantised checkpoint that never
#     went through `hf download` is used (the quantizer repo's tools/quantize_qwen38_rtn.sh writes
#     one), and it takes precedence when set.
# Runs as the calling uid/gid so outputs are not root-owned (a root-owned file
# cannot be copied back or moved by the user), with HOME redirected to a writable scratch
# because a non-root container has no home.
#
# Memory: every run is capped and the
# container gets NO swap (--memory X --memory-swap X), so a CPU job can never
# push the machine into swap - at its cap the kernel kills the job inside its own
# container (exit 137) and nothing else on the machine notices. On Linux
# X is ORACLE_MEMORY, default 64g: on a 128 GB machine that leaves room for one GPU job's host side (up to
# ~52 GiB: the pinned prefix cache and the weight staging), the OS and ~10 GiB
# of page cache for its weight reads. A run that truly needs more says
# so (ORACLE_MEMORY=110g, at most MemTotal - 9 GiB: 4 for the OS + 5 buffer) and gets it only with the
# cards idle: when B70_GPU_LOCK names the machine's GPU lock file (the one its GPU jobs hold), it takes that
# lock exclusive and non-blocking for its whole run, so no GPU job starts beside it, and it is
# REFUSED (exit 75) while any GPU job holds that lock - never queued, so a
# caller already holding the lock cannot deadlock on itself. Without B70_GPU_LOCK no lock is taken. The cap counts
# the container's anon memory, its tmpfs writes (/scratch is the host's /tmp,
# a tmpfs) and its page cache; the page cache is reclaimed at the cap, so a
# layer-streamed reference only re-reads from disk. The memory planners
# (oracle_generate.py) read the cap from the container's memory.max.
# macOS: ORACLE_MEMORY as given (Docker Desktop's VM is shared), no default.
#
# ORACLE_THREADS caps the CPU pool. It exists because the machine may be shared: a
# dump that grabs all 44 threads fights whatever else is running, and torch's
# default is "all of them". Leave it unset for the default.
# ORACLE_PLE optionally mounts the engine's int8 PLE directory at /ple (read-only): a snapshot's PLE sibling
# can be an absolute symlink outside the HF cache, so the /hf mount alone cannot expose it.
# ORACLE_REF optionally mounts a second model directory at /ref (read-only) - a comparison against another checkpoint
# (a KL comparison); a cache entry (models--X) keeps its snapshots' relative blob links inside it.
# The reference sets: with B70_DATA set, $B70_DATA/oracle-out is mounted read-write at its own path (and each model
# directory there that is a link, at its target's path), so a command names a set by its host path
# ($B70_DATA/oracle-out/<model>/<set>, tools/oracle/README.md) and B70_DATA is set inside too.
# Env: ORACLE_IMAGE, HF_CACHE, REPO_DIR, ORACLE_MODEL, ORACLE_SNAP, ORACLE_PLE, ORACLE_REF, ORACLE_THREADS, ORACLE_MEMORY,
#      B70_DATA, B70_GPU_LOCK (the GPU lock file the machine's GPU jobs hold; unset: none).
set -euo pipefail
# A golden set records which image made it (docs/14-golden-gate.md).
IMAGE="${ORACLE_IMAGE:-b70-oracle:latest}"
HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"
# The tree this script lives in.
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)}"
ORACLE_MODEL="${ORACLE_MODEL:-models--urakozz--Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ}"
ORACLE_SNAP="${ORACLE_SNAP:-}"
ORACLE_THREADS="${ORACLE_THREADS:-}"
[ $# -ge 1 ] || { echo "usage: $0 '<command using \$SNAP>'" >&2; exit 2; }

mounts=(-v "$REPO_DIR:/ws" -w /ws -v "$HF_CACHE:/hf:ro" -v /tmp:/scratch)
if [ -n "$ORACLE_SNAP" ]; then
  [ -f "$ORACLE_SNAP/config.json" ] || {
    echo "ORACLE_SNAP=$ORACLE_SNAP has no config.json" >&2; exit 2; }
  if [ "${ORACLE_SNAP#"$HF_CACHE"/hub/}" != "$ORACLE_SNAP" ]; then
    # A snapshot of the HF cache is relative links into its blobs/: mount the whole hub read-only at its own path
    # and name the snapshot there, so the links resolve.
    mounts+=(-v "$HF_CACHE/hub:$HF_CACHE/hub:ro")
    resolve="SNAP=$ORACLE_SNAP"
  else
    mounts+=(-v "$ORACLE_SNAP:/snap:ro")
    resolve='SNAP=/snap'
  fi
else
  resolve="SNAP=\$(ls -d /hf/hub/$ORACLE_MODEL/snapshots/*/ | head -1)"
fi
if [ -n "${ORACLE_PLE:-}" ]; then
  [ -f "$ORACLE_PLE/model.safetensors.index.json" ] || {
    echo "ORACLE_PLE=$ORACLE_PLE has no model.safetensors.index.json" >&2; exit 2; }
  mounts+=(-v "$ORACLE_PLE:/ple:ro")
fi
if [ -n "${ORACLE_REF:-}" ]; then
  [ -d "$ORACLE_REF" ] || { echo "ORACLE_REF=$ORACLE_REF is not a directory" >&2; exit 2; }
  mounts+=(-v "$ORACLE_REF:/ref:ro")
fi

env_flags=(-e HF_HUB_OFFLINE=1 -e HF_HOME=/scratch/hf -e HOME=/scratch -e PYTHONUNBUFFERED=1)
if [ -n "${B70_DATA:-}" ] && [ -d "$B70_DATA/oracle-out" ]; then
  mounts+=(-v "$B70_DATA/oracle-out:$B70_DATA/oracle-out")
  for d in "$B70_DATA"/oracle-out/*; do
    [ -L "$d" ] && [ -d "$d" ] && mounts+=(-v "$(readlink -f "$d"):$(readlink -f "$d")")
  done
  env_flags+=(-e "B70_DATA=$B70_DATA")
fi
# ORACLE_MEMORY (<N>g): the container's memory cap, swap off (above). Linux: default CPU_CAP_GB.
CPU_CAP_GB=64
if [ -r /proc/meminfo ]; then   # Linux
  ORACLE_MEMORY="${ORACLE_MEMORY:-${CPU_CAP_GB}g}"
fi
if [ -n "${ORACLE_MEMORY:-}" ]; then
  [[ "$ORACLE_MEMORY" =~ ^[0-9]+g$ ]] || { echo "ORACLE_MEMORY is <N>g (got $ORACLE_MEMORY)" >&2; exit 2; }
  env_flags+=(--memory "$ORACLE_MEMORY" --memory-swap "$ORACLE_MEMORY")
fi
if [ -r /proc/meminfo ] && [ "${ORACLE_MEMORY%g}" -gt "$CPU_CAP_GB" ]; then
  want=${ORACLE_MEMORY%g}
  total=$(awk '/^MemTotal:/ { print int($2 / 1048576) }' /proc/meminfo)
  if [ "$want" -gt $((total - 9)) ]; then
    echo "run_in_container: REFUSED: ORACLE_MEMORY=${want}g > MemTotal ${total} GiB - 9 GiB (the OS 4 + a 5 GiB buffer)" >&2; exit 2
  fi
  # Above the CPU cap only with the cards idle: the GPU lock, exclusive, for the whole run
  # (fd 8 stays open in docker's client, which waits for the container: --rm, foreground).
  if [ -n "${B70_GPU_LOCK:-}" ]; then
    exec 8> "$B70_GPU_LOCK" || exit 2
    if ! flock -n -x 8; then
      echo "run_in_container: REFUSED: ORACLE_MEMORY=${want}g is above the ${CPU_CAP_GB}g CPU-job cap, which needs" \
           "the cards idle, and a GPU job holds $B70_GPU_LOCK; run it when no GPU job runs" >&2
      exit 75
    fi
    echo "run_in_container: ORACLE_MEMORY=${want}g > ${CPU_CAP_GB}g: holding the GPU lock for this run" >&2
  else
    echo "run_in_container: ORACLE_MEMORY=${want}g > ${CPU_CAP_GB}g: no B70_GPU_LOCK set, so nothing keeps GPU jobs off" >&2
  fi
fi
if [ -n "$ORACLE_THREADS" ]; then
  # torch takes its intra-op pool from OMP_NUM_THREADS at import; MKL's own
  # knob is separate. dump.py prints torch.get_num_threads() so the cap is
  # visible in the log rather than assumed.
  env_flags+=(-e "OMP_NUM_THREADS=$ORACLE_THREADS" -e "MKL_NUM_THREADS=$ORACLE_THREADS")
fi

exec docker run --rm --entrypoint bash -u "$(id -u):$(id -g)" \
  "${mounts[@]}" "${env_flags[@]}" "$IMAGE" -c \
  "set -euo pipefail; $resolve; $*"
