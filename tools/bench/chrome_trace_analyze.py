#!/usr/bin/env python3
"""Analyze and compare B70_CHROME_TRACE Chromium Trace Event JSON files.

Computes exact GPU utilization, CPU/GPU/NVMe overlap, GPU idle bubbles, and
per-kernel/per-phase breakdowns from hardware-timestamped Chromium trace files.
"""
import argparse
import collections
import json
import statistics


def merge_intervals(intervals):
    if not intervals:
        return []
    iv = sorted(intervals)
    out = [list(iv[0])]
    for s, e in iv[1:]:
        if s <= out[-1][1]:
            if e > out[-1][1]:
                out[-1][1] = e
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def total_len(intervals):
    return sum(e - s for s, e in intervals)


def intersections(a, b):
    i = j = 0
    while i < len(a) and j < len(b):
        s = max(a[i][0], b[j][0])
        e = min(a[i][1], b[j][1])
        if e > s:
            yield s, e
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1


def load_trace(path, window_name=None, skip_first=1):
    with open(path, "r") as f:
        data = json.load(f)
    meta = data.get("metadata", {}) if isinstance(data, dict) else {}
    dropped = int(meta.get("dropped", 0))
    raw = data["traceEvents"] if isinstance(data, dict) else data
    events = [
        e for e in raw
        if e.get("ph") == "X" and e.get("cat") != "blink.user_timing" and e.get("dur", 0) >= 0
    ]

    # Pick analysis window explicitly: requested name, or auto-detect decode step events.
    win_start, win_end = None, None
    chosen_window = window_name
    if chosen_window == "auto":
        for cand in ("decode_step", "m5_step_many", "q3_submit_wait", "q4_submit_wait", "q4_tp_submit_wait"):
            if any(e.get("name") == cand for e in events):
                chosen_window = cand
                break
        else:
            chosen_window = None
    if chosen_window:
        wins = sorted(
            [(e["ts"], e["ts"] + e["dur"]) for e in events if e.get("name") == chosen_window]
        )
        if not wins:
            raise ValueError(f"{path}: no window events matching '{chosen_window}' (pass --window '' for full trace)")
        if skip_first < 0 or skip_first >= len(wins):
            raise ValueError(
                f"{path}: --skip {skip_first} out of range for {len(wins)} '{chosen_window}' window events"
            )
        wins = wins[skip_first:]
        win_start = wins[0][0]
        win_end = max(e for _, e in wins)
    if win_start is None and events:
        win_start = min(e["ts"] for e in events)
        win_end = max(e["ts"] + e["dur"] for e in events)

    # Half-open [win_start, win_end) excludes adjacent steps that only touch the boundary.
    filtered = []
    for e in events:
        s = e["ts"]
        end = s + e["dur"]
        if end <= win_start or s >= win_end:
            continue
        filtered.append(e)
    # Mistral bursts vary in length. Count the anchor and accepted drafts
    # only when every retained burst has its own counter.
    tokens = None
    if chosen_window == "m5_step_many" and not dropped:
        accepted = sorted(
            (e["ts"], e["args"]["accepted"]) for e in raw
            if e.get("ph") == "C" and e.get("pid") == 1 and e.get("name") == "MTP Accepted"
            and win_start <= e["ts"] <= win_end
        )
        if len(accepted) == len(wins) and all(s <= t <= end for (s, end), (t, _) in zip(wins, accepted)):
            tokens = sum(1 + int(n) for _, n in accepted)
    return filtered, win_start or 0.0, win_end or 0.0, dropped, tokens


def analyze(path, window_name=None, skip_first=1):
    events, t0, t1, dropped, tokens = load_trace(path, window_name, skip_first)
    wall_us = max(1e-6, t1 - t0)

    gpu_iv = []
    gpu_by_tid = collections.defaultdict(list)
    gpu_by_name = collections.defaultdict(list)
    gpu_by_cat = collections.defaultdict(float)
    gpu_sum_us = 0.0
    cpu_main_by_name = collections.defaultdict(list)
    cpu_main_iv_by_name = collections.defaultdict(list)
    worker_iv = []
    worker_by_tid = collections.defaultdict(list)
    worker_by_name = collections.defaultdict(list)
    nvme_iv = []
    nvme_bytes = 0
    nvme_experts = 0
    steps = 0

    for e in events:
        pid, tid = e.get("pid"), e.get("tid")
        s = max(t0, e["ts"])
        end = min(t1, e["ts"] + e["dur"])
        d = max(0.0, end - s)
        name = e.get("name", "")
        cat = e.get("cat", "")
        if pid == 2 and (tid == 1 or tid >= 10):
            gpu_iv.append((s, end))
            gpu_by_tid[tid].append((s, end))
            gpu_by_name[name].append(d)
            gpu_by_cat[cat] += d
            gpu_sum_us += d
        elif pid == 1 and (tid == 1 or 10 <= tid < 100):
            cpu_main_by_name[name].append(d)
            cpu_main_iv_by_name[name].append((s, end))
            if name in ("decode_step", "m5_step_many", "q3_submit_wait", "q4_submit_wait", "q4_tp_submit_wait"):
                steps += 1
        elif pid == 1 and tid >= 100 and cat in ("cpu_moe", "cpu_q4"):
            # The offload coordinator (tid 2), barriers and I/O waits are not worker compute.
            worker_iv.append((s, end))
            worker_by_tid[tid].append((s, end))
            worker_by_name[name].append(d)
        elif pid == 3:
            nvme_iv.append((s, end))
            args = e.get("args", {})
            nvme_bytes += int(args.get("bytes", 0))
            nvme_experts += int(args.get("experts", 0))

    gpu_m = merge_intervals(gpu_iv)
    gpu_card_busy = {tid: total_len(merge_intervals(ivs)) for tid, ivs in sorted(gpu_by_tid.items())}
    wrk_m = merge_intervals(worker_iv)
    worker_ms = {tid: total_len(merge_intervals(ivs)) / 1000.0 for tid, ivs in sorted(worker_by_tid.items())}
    nvme_m = merge_intervals(nvme_iv)

    gpu_busy = total_len(gpu_m)
    wrk_busy = total_len(wrk_m)
    nvme_busy = total_len(nvme_m)
    gpu_wrk = list(intersections(gpu_m, wrk_m))
    gpu_wrk_ov = total_len(gpu_wrk)
    triple_ov = total_len(intersections(gpu_wrk, nvme_m))
    gpu_nvme_ov = total_len(intersections(gpu_m, nvme_m))
    wrk_nvme_ov = total_len(intersections(wrk_m, nvme_m))

    # Partition interior GPU gaps by observed activity. NVMe spans include
    # time until the host reaps a completion, even if DMA has finished.
    gap_iv = [(a, b) for (_, a), (b, _) in zip(gpu_m, gpu_m[1:]) if b - a > 5.0]
    gaps = [b - a for a, b in gap_iv]
    gap_wrk = list(intersections(gap_iv, wrk_m))
    gap_both = total_len(intersections(gap_wrk, nvme_m))
    gap_io_only = total_len(intersections(gap_iv, nvme_m)) - gap_both
    gap_cpu_only = total_len(gap_wrk) - gap_both
    gap_other = sum(gaps) - gap_cpu_only - gap_io_only - gap_both

    return {
        "path": path,
        "dropped": dropped,
        "t0": t0,
        "t1": t1,
        "wall_ms": wall_us / 1000.0,
        "steps": steps,
        "tokens": tokens,
        "ms_per_token": wall_us / 1000.0 / tokens if tokens else None,
        "gpu_busy_ms": gpu_busy / 1000.0,
        "gpu_sum_ms": gpu_sum_us / 1000.0,
        "gpu_card_busy_ms": {tid: us / 1000.0 for tid, us in gpu_card_busy.items()},
        "gpu_util_pct": 100.0 * gpu_busy / wall_us,
        "gpu_idle_ms": (wall_us - gpu_busy) / 1000.0,
        "gpu_gap_count": len(gaps),
        "gpu_gap_ms": sum(gaps) / 1000.0,
        "gap_cpu_only_ms": gap_cpu_only / 1000.0,
        "gap_cpu_io_ms": gap_both / 1000.0,
        "gap_io_only_ms": gap_io_only / 1000.0,
        "gap_other_ms": gap_other / 1000.0,
        "gpu_gap_p50_us": statistics.median(gaps) if gaps else 0.0,
        "gpu_gap_max_us": max(gaps) if gaps else 0.0,
        "wrk_busy_ms": wrk_busy / 1000.0,
        "wrk_util_pct": 100.0 * wrk_busy / wall_us,
        "wrk_threads": len(worker_by_tid),
        "wrk_thread_ms": worker_ms,
        "wrk_sum_ms": sum(worker_ms.values()),
        "nvme_busy_ms": nvme_busy / 1000.0,
        "nvme_util_pct": 100.0 * nvme_busy / wall_us,
        "nvme_mb": nvme_bytes / 1e6,
        "nvme_experts": nvme_experts,
        "gpu_wrk_io_ms": triple_ov / 1000.0,
        "gpu_wrk_overlap_ms": gpu_wrk_ov / 1000.0,
        "gpu_wrk_overlap_pct_of_gpu": 100.0 * gpu_wrk_ov / max(1e-6, gpu_busy),
        "gpu_nvme_overlap_ms": gpu_nvme_ov / 1000.0,
        "wrk_nvme_overlap_ms": wrk_nvme_ov / 1000.0,
        "gpu_by_name": gpu_by_name,
        "gpu_by_cat": gpu_by_cat,
        "cpu_main_by_name": cpu_main_by_name,
        "cpu_main_union_us": {name: total_len(merge_intervals(ivs)) for name, ivs in cpu_main_iv_by_name.items()},
        "worker_by_name": worker_by_name,
        "events": events,
    }


def print_report(r, top_n=20):
    print(f"=== Chrome Trace Summary: {r['path']} ===")
    if r["dropped"] > 0:
        print(f"WARNING: {r['dropped']} trace events were dropped (increase B70_CHROME_TRACE_MAX_EVENTS)")
    print(f"Window wall:    {r['wall_ms']:8.2f} ms  ({r['steps']} bursts/steps)")
    if r["tokens"]:
        print(f"Verified rows:  {r['tokens']:8d} tokens ({r['ms_per_token']:.2f} ms/token in trace)")
    print(f"GPU Compute:    {r['gpu_busy_ms']:8.2f} ms  ({r['gpu_util_pct']:5.1f}% wall union, {r['gpu_idle_ms']:.2f} ms idle)")
    if len(r["gpu_card_busy_ms"]) > 1:
        parts = [
            f"tid={tid}: {ms:.2f} ms ({100.0 * ms / max(1e-6, r['wall_ms']):.1f}%)"
            for tid, ms in r["gpu_card_busy_ms"].items()
        ]
        print(f"GPU Per-Card:   {', '.join(parts)} (sum={r['gpu_sum_ms']:.2f} ms)")
    print(f"GPU Idle Gaps:  {r['gpu_gap_count']:8d} gaps >5us, sum={r['gpu_gap_ms']:.2f} ms, p50={r['gpu_gap_p50_us']:.1f} us, max={r['gpu_gap_max_us']:.1f} us")
    print(f"During gaps:    workers only {r['gap_cpu_only_ms']:.2f} ms | workers + IO {r['gap_cpu_io_ms']:.2f} ms | "
          f"IO only {r['gap_io_only_ms']:.2f} ms | neither {r['gap_other_ms']:.2f} ms")
    print(f"CPU Workers:    {r['wrk_busy_ms']:8.2f} ms  ({r['wrk_util_pct']:5.1f}% wall, {r['wrk_threads']} worker tracks)")
    if r["wrk_threads"]:
        times = r["wrk_thread_ms"].values()
        print(f"Per worker:     {min(times):8.2f} / {statistics.mean(times):.2f} / {max(times):.2f} ms "
              f"(min / mean / max, {r['wrk_sum_ms']:.2f} thread-ms)")
    print(f"NVMe io_uring:  {r['nvme_busy_ms']:8.2f} ms  ({r['nvme_util_pct']:5.1f}% wall, {r['nvme_experts']} experts, {r['nvme_mb']:.1f} MB)")
    print(f"Overlap GPU∩CPU:{r['gpu_wrk_overlap_ms']:8.2f} ms  ({r['gpu_wrk_overlap_pct_of_gpu']:5.1f}% of GPU time)")
    print(f"Overlap GPU∩IO: {r['gpu_nvme_overlap_ms']:8.2f} ms | CPU∩IO: {r['wrk_nvme_overlap_ms']:.2f} ms")
    print(f"GPU∩CPU∩IO:     {r['gpu_wrk_io_ms']:8.2f} ms  ({100.0 * r['gpu_wrk_io_ms'] / r['wall_ms']:5.1f}% wall)")

    gpu_share_denom = max(1e-6, r["gpu_sum_ms"] * 1000.0)
    print("\nGPU by category:")
    for cat, us in sorted(r["gpu_by_cat"].items(), key=lambda kv: -kv[1]):
        print(f"  {cat:<16} {us/1000.0:8.2f} ms  ({100.0*us/gpu_share_denom:5.1f}%)")

    print(f"\nTop {top_n} GPU kernels/ops:")
    rows = [(name, len(v), sum(v), statistics.mean(v), statistics.median(v)) for name, v in r["gpu_by_name"].items()]
    rows.sort(key=lambda x: -x[2])
    print(f"  {'name':<28} {'calls':>7} {'total_ms':>9} {'mean_us':>9} {'p50_us':>9} {'%gpu':>6}")
    for name, cnt, tot, mn, p50 in rows[:top_n]:
        pct = 100.0 * tot / gpu_share_denom
        print(f"  {name:<28} {cnt:7d} {tot/1000.0:9.2f} {mn:9.1f} {p50:9.1f} {pct:5.1f}%")

    print(f"\nTop {top_n} CPU Main spans:")
    crows = [
        (name, len(v), sum(v), statistics.mean(v), r["cpu_main_union_us"].get(name, 0.0))
        for name, v in r["cpu_main_by_name"].items()
    ]
    crows.sort(key=lambda x: -x[2])
    print(f"  {'name':<28} {'calls':>7} {'total_ms':>9} {'mean_us':>9} {'%wall':>6}")
    for name, cnt, tot, mn, union_us in crows[:top_n]:
        pct = 100.0 * union_us / max(1e-6, r["wall_ms"] * 1000.0)
        print(f"  {name:<28} {cnt:7d} {tot/1000.0:9.2f} {mn:9.1f} {pct:5.1f}%")

    if r["worker_by_name"]:
        print("\nCPU Worker spans (summed across threads):")
        wrows = [(name, len(v), sum(v), statistics.mean(v)) for name, v in r["worker_by_name"].items()]
        wrows.sort(key=lambda x: -x[2])
        for name, cnt, tot, mn in wrows[:12]:
            print(f"  {name:<28} {cnt:7d} {tot/1000.0:9.2f} {mn:9.1f}")


def main():
    ap = argparse.ArgumentParser(description="Analyze B70 Chrome Trace Event JSON files")
    ap.add_argument("trace", help="Path to trace .json")
    ap.add_argument("--window", default="auto", help="Event name defining timed window ('auto' or '' for full trace)")
    ap.add_argument("--skip", type=int, default=1, help="Warm-up window events to skip")
    ap.add_argument("--top", type=int, default=20, help="Top N kernels/phases")
    ap.add_argument("--compare", help="Optional second trace .json to compare against")
    args = ap.parse_args()

    win = args.window if args.window else None
    r1 = analyze(args.trace, win, args.skip)
    print_report(r1, args.top)
    if args.compare:
        r2 = analyze(args.compare, win, args.skip)
        print()
        print_report(r2, args.top)
        print("\n=== Delta (second vs first) ===")
        for k in ("wall_ms", "tokens", "ms_per_token", "gpu_busy_ms", "gpu_util_pct", "gpu_idle_ms", "gpu_gap_ms",
                  "gap_cpu_only_ms", "gap_cpu_io_ms", "gap_io_only_ms", "gap_other_ms", "wrk_busy_ms",
                  "wrk_sum_ms", "nvme_busy_ms", "gpu_wrk_overlap_ms", "gpu_nvme_overlap_ms", "wrk_nvme_overlap_ms",
                  "gpu_wrk_io_ms"):
            a, b = r1[k], r2[k]
            if a is None or b is None:
                continue
            delta = f"{100.0 * (b - a) / a:+6.1f}%" if a else "n/a"
            print(f"  {k:<20} {a:8.2f} -> {b:8.2f} ({delta})")


if __name__ == "__main__":
    main()
