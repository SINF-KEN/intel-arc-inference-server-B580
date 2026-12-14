"""Read GPTQ nibbles directly. Sample eight experts per layer and three projections per expert."""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import statistics
import struct
import time
from compression import zstd


def sample(snapshot, routes, full=False):
    index = json.loads((snapshot/'model.safetensors.index.json').read_text())['weight_map']
    files = collections.defaultdict(list)
    for layer in range(40):
        ids = range(0, 256, 32)
        if routes:
            scores = routes[layer*256:(layer+1)*256]
            order = sorted(range(256), key=lambda e: -scores[e])
            ids = order[200:201] if full else order[112::18]
        for expert in ids:
            for proj in ('down', 'gate', 'up'):
                prefix = f'model.language_model.layers.{layer}.mlp.experts.{expert}.{proj}_proj.'
                files[index[prefix+'qweight']].append(prefix)
    for file, names in files.items():
        with (snapshot/file).open('rb') as f:
            size = int.from_bytes(f.read(8), 'little')
            header = json.loads(f.read(size))
            for prefix in names:
                if full:
                    for key in ('qweight', 'scales'):
                        start, end = header[prefix+key]['data_offsets']
                        f.seek(8+size+start)
                        yield f.read(end-start)
                    continue
                for key in ('qzeros', 'qweight'):
                    tensor = header[prefix+key]
                    start, end = tensor['data_offsets']
                    f.seek(8+size+start)
                    data = f.read(min(4096, end-start))
                    if key == 'qzeros':
                        if data != b'\x77'*len(data):
                            raise ValueError(f'non-symmetric zero point at {prefix}')
                    elif len(data) == 4096 and tensor['dtype'] == 'I32':
                        yield data
                    else:
                        raise ValueError(prefix)


def report(raw):
    hist = [0]*16
    for byte, count in collections.Counter(raw).items():
        hist[byte & 15] += count
        hist[byte >> 4] += count
    n = sum(hist)
    p = [x/n for x in hist if x]
    print('sha256', hashlib.sha256(raw).hexdigest(), 'weights', n, 'histogram', hist)
    print('zero', hist[8]/n, 'bitmap bpw', 1+4*(1-hist[8]/n), 'entropy', -sum(x*math.log2(x) for x in p))
    compression(raw, 12288)


def compression(raw, size):
    # One independent frame per sampled expert. No dictionary or cross-expert history.
    frames = [zstd.compress(raw[i:i+size], level=1) for i in range(0, len(raw), size)]
    times = []
    for _ in range(6):
        start = time.perf_counter_ns()
        decoded = [zstd.decompress(frame) for frame in frames]
        times.append((time.perf_counter_ns()-start)/1e6)
        if b''.join(decoded) != raw:
            raise ValueError('lossless check failed')
    print('Zstd bytes', sum(map(len, frames)), 'of', len(raw), 'decode ms', times[1:],
          'median', statistics.median(times[1:]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('routes', type=Path)
    parser.add_argument('--whole', action='store_true', help='time whole cold experts including FP16 scales')
    args = parser.parse_args()
    routes = struct.unpack('<10240I', args.routes.read_bytes())
    if args.whole:
        raw = b''.join(sample(args.snapshot, routes, True))
        if len(raw) != 40*1671168:
            raise ValueError('unexpected expert size')
        compression(raw, 1671168)
        raise SystemExit
    for profile in (None, routes):
        print('cold sample' if profile else 'stratified sample')
        report(b''.join(sample(args.snapshot, profile)))
