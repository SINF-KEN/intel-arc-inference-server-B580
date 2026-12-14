"""Fresh-process, alternating Qwen4 B580 comparisons. Run from a private results directory."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import socket
import statistics
import subprocess
import threading
import time
import urllib.request

MODEL = 'urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ'
TRIE = 'Write complete Python code for a trie with insert, search, delete, prefix iteration and unit tests. Include type hints.'
SECOND = 'Explain why the sky is blue in daylight and red at sunset, with a quantitative example.'
CAL = ['Implement a persistent red-black tree in Lean 4 and prove lookup after insertion.',
       'Implement an LRU cache with tests in Python. Explain eviction and memory usage.',
       'Explain how to prove a lemma by strong induction in Lean 4 with a worked example.',
       'Write a Rust parser for a CSV file with quotes, escapes and newlines. Include tests.']
DEVICE = Path('/sys/class/drm/card0/device')
FREQ = DEVICE / 'tile0/gt0/freq0'


def chat(prompt):
    return [dict(role='user', content=prompt)]


def request(messages, n):
    body = dict(model='qwen4-35b-a3b', messages=messages, temperature=0, top_p=.95,
                presence_penalty=.2, repetition_penalty=1.05, max_tokens=n,
                reasoning_effort='low', return_token_ids=True)
    t = time.monotonic()
    q = urllib.request.Request(url + '/v1/chat/completions', json.dumps(body).encode(),
                               {'Content-Type': 'application/json'})
    with urllib.request.urlopen(q, timeout=300) as f:
        res = json.load(f)
    elapsed = time.monotonic() - t
    choice = res['choices'][0]
    ids = choice['token_ids']
    if len(ids) != res['usage']['completion_tokens'] or not ids:
        raise ValueError('incomplete token sequence')
    return dict(seconds=elapsed, timings=res['timings'], usage=res['usage'], ids=ids,
                digest=hashlib.sha256(json.dumps(choice['message'], sort_keys=True).encode()).hexdigest())


def drm(pid):
    for fd in Path(f'/proc/{pid}/fdinfo').iterdir():
        try:
            s = fd.read_text()
        except OSError:
            continue
        if 'drm-driver:\txe' in s and DEVICE.resolve().name in s:
            return {k: int(v) for k, v in re.findall(r'^drm-([\w-]+):\s+(\d+)', s, re.M)}
    raise RuntimeError('missing Xe counters')


def other_clients(pid):
    clients = {}
    for proc in Path('/proc').glob('[0-9]*'):
        if proc.name == str(pid):
            continue
        try:
            for fd in (proc/'fdinfo').iterdir():
                if not str((proc/'fd'/fd.name).readlink()).startswith('/dev/dri/'):
                    continue
                text = fd.read_text()
                if DEVICE.resolve().name in text:
                    clients[fd] = sum(map(int, re.findall(r'^drm-cycles-\w+:\s+(\d+)', text, re.M)))
        except OSError:
            continue
    return clients


def measure(pid, prompts, n):
    samples = []
    stop = threading.Event()
    temp = next(DEVICE.glob('hwmon/*/temp2_input'))

    def poll():
        while not stop.is_set():
            samples.append([int(p.read_text()) for p in (temp, FREQ/'act_freq', FREQ/'throttle/status')])
            stop.wait(.2)

    thread = threading.Thread(target=poll)
    others = other_clients(pid)
    before = drm(pid)
    cpu = sum(map(int, Path(f'/proc/{pid}/stat').read_text().split()[13:15]))
    thread.start()
    start = time.monotonic()
    try:
        with concurrent.futures.ThreadPoolExecutor(len(prompts)) as pool:
            jobs = []
            for prompt in prompts:
                if jobs:
                    time.sleep(.025)
                jobs.append(pool.submit(request, prompt, n))
            results = [job.result() for job in jobs]
        wall = time.monotonic() - start
    finally:
        stop.set()
        thread.join()
    cpu = sum(map(int, Path(f'/proc/{pid}/stat').read_text().split()[13:15])) - cpu
    after = drm(pid)
    busy = any(value > others.get(key, 0) for key, value in other_clients(pid).items())
    stats = dict(other_gpu_busy=busy, rss_kib=int(Path(f'/proc/{pid}/status').read_text().split('VmRSS:')[1].split()[0]),
                 cpu_cores=cpu/os.sysconf('SC_CLK_TCK')/wall, vram_kib=after['resident-vram0'],
                 gtt_kib=after['resident-gtt'], max_mC=max(x[0] for x in samples),
                 mhz=statistics.median(x[1] for x in samples), throttle=sum(x[2] for x in samples))
    for engine in ('ccs', 'bcs'):
        dt = after['total-cycles-'+engine] - before['total-cycles-'+engine]
        stats[engine] = (after['cycles-'+engine] - before['cycles-'+engine])/dt if dt else None
    tps = (results[0]['timings']['predicted_per_second'] if len(results) == 1
           else sum(len(r['ids']) for r in results)/wall)
    return dict(tps=tps, wall=wall, requests=results, **stats)


def run(arm, iteration):
    label = f'{iteration}-{arm}'
    env = {k: v for k, v in os.environ.items() if not k.startswith('B70_')}
    if arm in ('frequency', 'combined'):
        env['B70_Q4_LEND'] = 'frequency'
    if arm == 'small':
        env['B70_Q4_SMALL_BATCH'] = '1'
    if arm in ('distinct', 'recent', 'combined', 'rows'):
        env['B70_Q4_PROFILE_PATH'] = ('recent' if arm == 'combined' else arm) + '.safetensors'
    if args.trace:
        env['B70_Q4_TRACE'] = str(out / (label + '.bin'))
    binary = args.variant if arm == 'kernel' else args.server
    cmd = [binary, MODEL, '--parallel', '1', '--max-num-seqs', '4', '--kv-cache', 'int8',
           '--max-len', '16384', '--prefill-backend', 'l0-int8', '--prefix-cache-gb', '0',
           '--host', '127.0.0.1', '--port', str(args.port), '--spec', args.spec]
    if args.fixed_k:
        cmd.extend(['--spec-max', str(args.fixed_k), '--spec-fixed-k'])
    log = out / (label + '.log')
    with log.open('x') as stream:
        p = subprocess.Popen(cmd, stderr=subprocess.STDOUT, stdout=stream, env=env)
        try:
            for _ in range(180):
                if p.poll() is not None:
                    raise RuntimeError(log.read_text()[-800:])
                try:
                    with urllib.request.urlopen(url + '/health', timeout=1) as f:
                        if f.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(.5)
            else:
                raise TimeoutError(log)
            for name, prompts, n in windows:
                trace = Path(env['B70_Q4_TRACE']) if args.trace else None
                start = trace.stat().st_size if trace and trace.exists() else 0
                result = measure(p.pid, prompts, n)
                if trace:
                    result['trace'] = [str(trace), start, trace.stat().st_size]
                result.update(arm=arm, window=name, iteration=iteration, cmd=cmd,
                              env={k: v for k, v in env.items() if k.startswith('B70_')})
                with (out / 'runs.jsonl').open('a') as f:
                    print(json.dumps(result), file=f)
                print(label, name, round(result['tps'], 3), result['mhz'], result['throttle'], flush=True)
                for i, req in enumerate(result['requests']):
                    key = (name, i)
                    if expected.setdefault(key, req['ids']) != req['ids']:
                        raise ValueError(f'{label} {key} output tokens differ')
        finally:
            p.terminate()
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


def summarize(file):
    rows = [json.loads(line) for line in file.open()]
    for window in dict.fromkeys(r['window'] for r in rows):
        group = [r for r in rows if r['window'] == window]
        expected = [req['ids'] for req in group[0]['requests']]
        if any([req['ids'] for req in r['requests']] != expected for r in group):
            raise ValueError(f'{window} output tokens differ')
        exclude = {r['iteration'] for r in group if r.get('other_gpu_busy') or r['throttle']}
        if exclude:
            print(window, 'excluded rounds with contention or throttling', sorted(exclude))
        groups = {}
        for r in group:
            if r['iteration'] >= 0 and r['iteration'] not in exclude:
                groups.setdefault(r['arm'], {})[r['iteration']] = r
        for arm, rates in groups.items():
            xs = [r['tps'] for r in rates.values()]
            print(window, arm, 'n/median/min/max/population sd', len(xs),
                  *(round(x, 3) for x in (statistics.median(xs), min(xs), max(xs), statistics.pstdev(xs))))
            stats = {k: statistics.median(r[k] for r in rates.values())
                     for k in ('vram_kib', 'gtt_kib', 'rss_kib', 'cpu_cores', 'ccs', 'bcs', 'mhz', 'wall')}
            stats['max_mC'] = max(r['max_mC'] for r in rates.values())
            stats['slowest_prompt_ms'] = statistics.median(
                max(q['timings']['prompt_ms'] for q in r['requests']) for r in rates.values())
            stats['ms_per_token'] = statistics.median(
                q['timings']['predicted_ms']/len(q['ids']) for r in rates.values() for q in r['requests'])
            print({k: round(v, 4) for k, v in stats.items()})
            if arm != 'base' and 'base' in groups:
                lr = [math.log(r['tps']/groups['base'][i]['tps']) for i, r in rates.items() if i in groups['base']]
                if lr:
                    mu = statistics.mean(lr)
                    print('paired ratio', math.exp(mu))
                    if len(lr) in (5, 10):
                        delta = {5: 2.77645, 10: 2.26216}[len(lr)]*statistics.stdev(lr)/math.sqrt(len(lr))
                        print('95% CI', math.exp(mu-delta), math.exp(mu+delta))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--server', default='build/src/cli/b70-serve')
    parser.add_argument('--variant')
    parser.add_argument('--revision')
    parser.add_argument('--arms', nargs='+', default=['base', 'frequency'],
                        choices='base frequency small rows distinct recent combined kernel'.split())
    parser.add_argument('--rounds', type=int, default=5)
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--spec', default='dflash', choices=['dflash', 'off'])
    parser.add_argument('--fixed-k', type=int, choices=range(1, 8), help='hold DFlash draft width constant')
    parser.add_argument('--port', type=int, default=18192)
    parser.add_argument('--batch', type=Path, help='JSON array of chat message arrays')
    parser.add_argument('--trace', action='store_true')
    parser.add_argument('--calibrate', action='store_true')
    parser.add_argument('--summary', action='store_true')
    args = parser.parse_args()
    out = args.out
    if args.summary:
        summarize(out/'runs.jsonl')
        raise SystemExit
    if 'kernel' in args.arms and not args.variant:
        parser.error('specify --variant for kernel comparisons')
    if args.fixed_k and args.spec != 'dflash':
        parser.error('--fixed-k requires DFlash')
    if not args.revision:
        parser.error('specify --revision for the server build')
    url = f'http://127.0.0.1:{args.port}'
    windows = [('trie', [chat(TRIE)], 256)]
    if args.batch:
        windows.append(('batch', json.loads(args.batch.read_text()), 512))
    else:
        windows.append(('sky', [chat(SECOND)], 128))
    if args.calibrate:
        windows = [('train', list(map(chat, CAL)), 192)]
    expected = {}
    if (DEVICE/'device').read_text().strip().lower() != '0xe20b':
        parser.error('expected the Arc B580 on card0')
    lock = Path(os.environ.get('B70_GPU_LOCK', Path.home()/'.b70-gpu.lock')).open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(('127.0.0.1', args.port))
    out.mkdir(mode=0o700)
    meta = dict(args=vars(args), windows=windows, kernel=platform.release(),
                binary=hashlib.sha256(Path(args.server).read_bytes()).hexdigest(),
                drivers=subprocess.getoutput('pacman -Q intel-compute-runtime level-zero-loader intel-graphics-compiler'))
    hub = Path(os.environ.get('HF_HOME', Path.home()/'.cache/huggingface'))/'hub'
    for repo in (MODEL, 'RadixArk/Qwen4-35B-A3B-Dflash2'):
        ref = hub/('models--'+repo.replace('/', '--'))/'refs/main'
        if ref.is_file():
            meta[repo] = ref.read_text().strip()
    if args.variant:
        meta['variant'] = hashlib.sha256(Path(args.variant).read_bytes()).hexdigest()
    meta['profiles'] = {str(f): hashlib.sha256(f.read_bytes()).hexdigest()
                        for f in map(Path, ['rows.safetensors', 'distinct.safetensors', 'recent.safetensors']) if f.is_file()}
    (out/'settings.json').write_text(json.dumps(meta, default=str, indent=2))
    for iteration in range(-args.warmup, args.rounds):
        for arm in (args.arms[::-1] if iteration % 2 else args.arms):
            run(arm, iteration)
    summarize(out/'runs.jsonl')
