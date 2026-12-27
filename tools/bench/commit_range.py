#!/usr/bin/env python3
"""Measure the same cold INT4 expert workload at every commit in a linear range.

Run from a trusted checkout on Linux with GCC 16. Only the temporary clone
changes revision. Build everything first so compilation cannot overlap timing.
"""
import argparse
import csv
import fcntl
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def result_row(output):
    """Select the 64-expert batch, excluding the smaller working sets."""
    for line in output.splitlines():
        fields = line.split()
        if fields[:3] == ["1", "1", "64"] and len(fields) == 5:
            return float(fields[3]), float(fields[4])
    raise ValueError(f"missing M=1, threads=1, N=64 result:\n{output}")


def build_series(repo, revisions, work, jobs, compiler):
    source = work / "src"
    build = work / "build"
    binaries = work / "bin"
    binaries.mkdir()

    def run(*args):
        subprocess.run(args, check=True, stdout=sys.stderr)

    run("git", "clone", "--quiet", "--local", "--no-checkout", repo, source)
    for index, revision in enumerate(revisions):
        print(f"[{index + 1}/{len(revisions)}] {revision[:12]}", file=sys.stderr)
        run("git", "-C", source, "checkout", "--quiet", "--detach", revision)
        if index == 0:
            run("cmake", "-S", source, "-B", build, "-G", "Ninja",
                "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_CXX_COMPILER={compiler}",
                "-DB70_DEVICE_KERNELS=OFF")
        run("cmake", "--build", build, "--target", "cpu_expert_bench", "-j", str(jobs))
        shutil.copy2(build / "tools/probe/cpu_expert_bench", binaries / revision)
    return binaries


def measure(binaries, revisions, isa, stream):
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["commit", "us_per_expert", "gb_per_s"])
    for revision in revisions:
        command = [binaries / revision, "--isa", isa, "--m", "1", "--threads", "1", "--reps", "11"]
        output = subprocess.check_output(command, text=True)
        latency, throughput = result_row(output)
        writer.writerow([revision, f"{latency:.1f}", f"{throughput:.2f}"])
        stream.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="exclusive starting commit")
    parser.add_argument("tip", nargs="?", default="HEAD")
    parser.add_argument("--isa", choices=["avx2", "avx512"], default="avx512")
    parser.add_argument("--compiler", default="/usr/bin/g++")
    parser.add_argument("-j", type=int, default=2, help="parallel build jobs")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]

    def git(*args):
        return subprocess.check_output(["git", "-C", repo, *args], text=True).strip()

    base, tip = (git("rev-parse", "--verify", "--end-of-options", ref + "^{commit}")
                 for ref in (args.base, args.tip))
    revisions = git("rev-list", "--first-parent", "--reverse", f"{base}..{tip}").splitlines()
    if not revisions or git("rev-parse", revisions[0] + "^1") != base:
        parser.error("choose a nonempty range on the first-parent chain")
    if args.j < 1:
        parser.error("-j must be positive")
    with tempfile.TemporaryDirectory(prefix="b70-bench-") as work:
        binaries = build_series(repo, revisions, Path(work), args.j, args.compiler)
        with open("/tmp/b70-cpu-model.lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            measure(binaries, revisions, args.isa, sys.stdout)


if __name__ == "__main__":
    main()
