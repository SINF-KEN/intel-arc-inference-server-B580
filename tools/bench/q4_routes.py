"""Audit Qwen4-35B-A3B placements and convert measured verify batches into sidecars."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import struct

LAYERS, EXPERTS, K = 40, 256, 8
BLOCK = 3 * 2048 * 512 * 34 // 64
COUNTS = struct.Struct('<10240I')


def calibration(profile, routes):
    data = profile.read_bytes()
    size = int.from_bytes(data[:8], 'little')
    header = json.loads(data[8:8+size])
    raw = routes.read_bytes()
    counts = COUNTS.unpack(raw)
    tensor = header['counts']
    lo, hi = tensor['data_offsets']
    if (tensor['shape'] != [LAYERS, EXPERTS] or tensor['dtype'] != 'U32' or
            data[8+size+lo:8+size+hi] != raw):
        raise ValueError('sidecar and routes differ')
    tokens = int(header['__metadata__']['tokens'])
    rows = [counts[i:i+EXPERTS] for i in range(0, len(counts), EXPERTS)]
    if not all(sum(r) == tokens*K and max(r) <= tokens for r in rows):
        raise ValueError('invalid calibration')
    ranked = [sorted(r, reverse=True) for r in rows]
    static = sum(sum(r[:92]) for r in ranked)
    spare = sorted([x for r in ranked for x in r[92:]], reverse=True)
    total = sum(counts)
    print('decisions', total, 'bytes/expert', BLOCK, 'sha256', hashlib.sha256(raw).hexdigest())
    print('by id, 92/94', *(sum(sum(r[:n]) for r in rows)/total for n in (92, 94)))
    for n in (0, 666, 897):
        current = sum(sum(r[:92+(n+39-i)//40]) for i, r in enumerate(ranked))
        better = static + sum(spare[:n])
        best = sum(sorted(counts, reverse=True)[:3680+n])
        print(n, 'uniform, constrained, global, miss reduction', current/total, better/total,
              best/total, (better-current)/(total-current))
    return header, counts


def read_trace(record):
    path, start, end = record['trace']
    with open(path, 'rb') as f:
        f.seek(start)
        data = f.read(end-start)
    rows, distinct, recent = [collections.Counter() for _ in range(3)]
    p = misses = host = steps = 0
    while p < len(data):
        m, = struct.unpack_from('<I', data, p)
        if not 1 <= m <= 16:
            raise ValueError('invalid batch width')
        p += 4
        steps += 1
        for layer in range(LAYERS):
            ids = struct.unpack_from(f'<{K*m}H', data, p)
            p += 2*K*m
            if any((e & 32767) >= EXPERTS for e in ids):
                raise ValueError('invalid expert')
            if any(len(set(ids[i:i+K])) != K for i in range(0, len(ids), K)):
                raise ValueError('duplicate within top-k')
            misses += sum(e >> 15 for e in ids)
            host += sum(e >> 15 for e in set(ids))
            keys = [layer*EXPERTS + (e & 32767) for e in ids]
            rows.update(keys)
            distinct.update(set(keys))
            if p > len(data)//2:
                recent.update(set(keys))
    if p != end-start or not steps:
        raise ValueError('empty or incomplete trace')
    print(record['arm'], record['window'], 'steps', steps, 'routes', rows.total(), 'host', misses,
          'distinct', distinct.total(), 'host', host, 'hit', 1-host/distinct.total(),
          'host MiB/step', host*BLOCK/steps/2**20, 'duplicate host reads avoided', misses-host)
    return dict(rows=rows, distinct=distinct, recent=recent), hashlib.sha256(data).hexdigest()


def replay(scores, histogram, spare, label):
    # Fixed capacity after scratch refill. Compare exactly the same distinct reads for all policies.
    layers = [sorted(range(l*EXPERTS, (l+1)*EXPERTS), key=lambda i: -scores[i]) for l in range(LAYERS)]
    fixed = [i for layer in layers for i in layer[:92]]
    candidates = [i for row in zip(*(layer[92:] for layer in layers)) for i in row]
    priority = sorted(candidates, key=lambda i: -scores[i])
    global_order = sorted(range(len(scores)), key=lambda i: -scores[i])
    for name, ids in [('uniform', fixed + candidates[:spare]),
                      ('frequency', fixed + priority[:spare]),
                      ('global', global_order[:len(fixed)+spare])]:
        per_layer = collections.Counter(i//EXPERTS for i in ids)
        misses = histogram.total() - sum(histogram[i] for i in ids)
        print(label, name, 'slots', len(ids), 'min/max per layer', min(per_layer.values()),
              max(per_layer.values()), 'distinct misses', misses, 'hit', 1-misses/histogram.total())


def write_profiles(header, counts, profiles, digest):
    # Prior and verify sample have equal mass. For recent, also weight the last half a second time.
    sum_counts = sum(counts)
    for name, hist in profiles.items():
        parts = [profiles['distinct'], hist] if name == 'recent' else [hist]
        values = [round(1024*(x + sum(h[i]*sum_counts/h.total() for h in parts)/len(parts)))
                  for i, x in enumerate(counts)]
        metadata = dict(header['__metadata__'])
        metadata['tokens'] = str(profiles['rows'].total() // (LAYERS*K))
        metadata.update(sources=json.dumps([name]), traces=json.dumps([dict(name='verify', sha256=digest)]),
                        scoring='prior and normalized verify counts, weighted equally, sum scaled by 1024',
                        prior_sha256=hashlib.sha256(COUNTS.pack(*counts)).hexdigest())
        h = json.dumps(dict(__metadata__=metadata, counts=dict(dtype='U32', shape=[LAYERS, EXPERTS],
                                                               data_offsets=[0, COUNTS.size]),
                            mtp_counts=dict(dtype='U32', shape=[EXPERTS],
                                            data_offsets=[COUNTS.size, COUNTS.size+4*EXPERTS]))).encode()
        h += b' '*(-len(h) % 8)
        with open(name+'.safetensors', 'xb') as f:
            f.write(struct.pack('<Q', len(h)) + h + COUNTS.pack(*values) + bytes(4*EXPERTS))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('calibration', type=Path)
    parser.add_argument('runs', type=Path, nargs='*')
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--replay', type=Path, nargs='*', help='also score candidate profiles at 4,346 slots')
    args = parser.parse_args()
    header, counts = calibration(args.calibration/'expert-profile.safetensors', args.calibration/'routes.bin')
    for journal in args.runs:
        for line in journal.open():
            record = json.loads(line)
            profiles, digest = read_trace(record)
            if args.replay is not None:
                replay(counts, profiles['distinct'], 666, 'original')
                for path in args.replay:
                    data = path.read_bytes()
                    start = 8+int.from_bytes(data[:8], 'little')
                    tensor = json.loads(data[8:start])['counts']
                    if tensor['dtype'] != 'U32' or tensor['shape'] != [LAYERS, EXPERTS]:
                        raise ValueError(path)
                    scores = COUNTS.unpack_from(data, start+tensor['data_offsets'][0])
                    replay(scores, profiles['distinct'], 666, path.stem)
            if args.train and record['window'] == 'train':
                write_profiles(header, counts, profiles, digest)
