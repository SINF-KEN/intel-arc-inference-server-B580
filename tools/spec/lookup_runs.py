#!/usr/bin/env python3
"""how the output ids of recorded requests split into exact-copy runs against their context.

For each request (prompt_ids, out_ids) the context at output position i is prompt + out[:i]. Two views:
  policy: the server's lookup policy (PromptLookup: longest suffix match, most recent on ties, levels 2..64,
          64 candidates a level; LookupInDFlash with no window: ENTER on a match >= 8, STAY on >= 3 while each
          verify keeps >= 3). A run = the ids of out[i:] equal to the chosen source's continuation (unbounded).
          After a run of r the verify's own id is out[i+r] (i += r + 1); with no proposal i += 1.
  oracle: the longest prefix of out[i:] that occurs anywhere in the context (key >= 8 ids), greedy.
Prints the run-length histogram, the share of output ids in runs >= 8 / >= 16, and how many verifies a
lookup-covered run takes at K = 3 (M = 4), 7 (M = 8) and 15 (M = 16).
  lookup_runs.py DIR [DIR...]   (b70-serve --log-requests directories or recordings: NNNNNN.json with prompt_ids, out_ids)

--price walks each request with the server's policy (server::LookupInDFlash inside MTP, window 0,
max_k 3; EngineAdapter::step_drafts_or_confirmed) and prices every iteration from a cost table, for the ladders
  16 only;  earn (a wide verify kept whole asks for the next width, any other goes back to 15 drafts - the server's
  observe());  jump (a wide verify kept whole asks for the narrowest list that holds the source's remaining
  continuation, the ids after the source's end in the context; the same fall-back);  served (the shipped
  policy: jump on a whole keep, down a width on a keep of at least half, back to 15 drafts below half, and a request
  whose last two wide verifies both missed stays at 15 drafts).
Earn and jump are walked with lists up to 32 and up to 64 rows. Assumed (no record of it): the MTP head drafts the
true ids (a confirmation is cand[:2] == the next two ids; an MTP iteration is K = 3, kept whole).
Costs: the table's ms a step by rows (1 = plain, 16 / 32 / 64) at its key counts, linear between and beyond them;
a K-draft lookup verify on the head's lists is plain x VERIFY[K]; an MTP iteration plain x (DRAFT[3] + VERIFY[3]);
a confirmed entry adds plain x DRAFT[2]; a wide verify adds the replay's ms for each committed row.
  lookup_runs.py --price [TABLE.json] DIR   (TABLE: {"keys": [...], "1": [...], "16": [...], "32": [...],
                                             "64": [...], "replay": ms}; default PRICE_TABLE)

--store FILE walks the same ladders with a session store (tools/spec/session_store.py build) as a second source:
asked only where the request's own matcher has no match of 8 (ENTER); its answer is the most recent occurrence of the
tail's last k ids, queried one step earlier and applied when the ids committed since equal its continuation's first
ids (the server's asynchronous rule); a store continuation enters only through the confirmation (the head's first two
drafts equal its first two ids), and a hot run follows it while the committed ids keep agreeing. --wait-ms N instead
asks for the answer of the current tail and adds N ms for each ask; --head A1,A2 draws the confirmation at the head's
acceptance a1 x a2 (the same draw for the in-prompt and the store candidate at a position) where the default
assumes the head drafts the true ids. Prints, per request and for the set, t/s without and with the store, the
share of ids kept from each source and the store's entries.
  lookup_runs.py --store FILE [--table TABLE.json|fn] [--head 0.92,0.87] [--wait-ms N] [--ladder NAME] DIR...
"""
import json
import math
import sys
import zlib
from collections import Counter
from pathlib import Path

try:
    import numpy as np
except ImportError:   # only --store needs it
    np = None

sys.path.insert(0, str(Path(__file__).resolve().parent))
import session_store as ss  # noqa: E402

LEVELS = (64, 32, 16, 8, 4, 2)
MAXC = 64


class Index:
    def __init__(self):
        self.s = []
        self.tab = {k: {} for k in LEVELS}

    def append(self, x):
        self.s.append(x)
        p = len(self.s) - 1
        for k in LEVELS:
            if p + 1 >= k:
                self.tab[k].setdefault(hash(tuple(self.s[p - k + 1:p + 1])), []).append(p)

    def truncate(self, n):
        """Take the ids from position n on off again (the chains' last entries)."""
        for p in range(len(self.s) - 1, n - 1, -1):
            for k in LEVELS:
                if p + 1 >= k:
                    h = hash(tuple(self.s[p - k + 1:p + 1]))
                    chain = self.tab[k][h]
                    chain.pop()
                    if not chain:
                        del self.tab[k][h]
        del self.s[n:]

    def match(self, min_n, before=None):
        """(end, m) of the longest suffix match (most recent on ties) with m >= min_n, or None; `before`: only ends
        whose continuation starts before it (PromptLookup's source_before)."""
        s, t = self.s, len(self.s)
        for k in LEVELS:
            if k > 64 or t < k + 1:
                continue
            if k < min_n and k != max(l for l in LEVELS if l <= min_n):
                break
            key = s[t - k:t]
            chain = self.tab[k].get(hash(tuple(key)))
            if not chain:
                continue
            best = None
            seen = 0
            for e in reversed(chain):
                if e >= t - 1 or (before is not None and e + 1 >= before) or s[e - k + 1:e + 1] != key:
                    continue
                m = k
                while m < 64 and e - m >= 0 and s[e - m] == s[t - 1 - m]:
                    m += 1
                if best is None or m > best[1]:
                    best = (e, m)
                seen += 1
                if m >= 64 or seen >= MAXC:
                    break
            if best is not None:
                return best if best[1] >= min_n else None
        return None


def policy_runs(prompt, out):
    ix = Index()
    for x in prompt:
        ix.append(x)
    full = prompt + out
    runs, i, inl, n = [], 0, False, len(prompt)
    covered = 0
    while i < len(out):
        mt = ix.match(3 if inl else 8)
        if mt is None:
            inl = False
            ix.append(out[i])
            i += 1
            continue
        e = mt[0]
        r = 0
        while i + r < len(out) and full[e + 1 + r] == out[i + r]:
            r += 1
        runs.append(r)
        covered += r
        inl = r >= 3
        step = min(r + 1, len(out) - i)
        for x in out[i:i + step]:
            ix.append(x)
        i += step
    return runs


def oracle_runs(prompt, out):
    ix = {}
    full = prompt + out
    K = 8

    def add(p):
        if p + 1 >= K:
            ix.setdefault(tuple(full[p - K + 1:p + 1]), []).append(p - K + 1)

    for p in range(len(prompt)):
        add(p)
    runs, i, n = [], 0, len(prompt)
    while i < len(out):
        best = 0
        if i + K <= len(out):
            for st in reversed(ix.get(tuple(out[i:i + K]), [])[-256:]):
                r = 0
                while i + r < len(out) and st + r < n + i and full[st + r] == out[i + r]:
                    r += 1
                best = max(best, r)
        step = best if best >= K else 1
        if best >= K:
            runs.append(best)
        for p in range(n + i, n + i + step):
            add(p)
        i += step
    return runs


def load(d):
    for f in sorted(Path(d).glob('*.json')):
        j = json.loads(f.read_text())
        if j.get('out_ids') and j.get('prompt_ids'):
            yield f.name, j['prompt_ids'], j['out_ids']


def ceil(a, b):
    return -(-a // b)


def report(name, reqs, kind):
    total = 0
    runs = []
    per_req = []
    for fn, p, o in reqs:
        r = policy_runs(p, o) if kind == 'policy' else oracle_runs(p, o)
        total += len(o)
        runs += r
        per_req.append((fn, len(o), sum(x for x in r if x >= 8)))
    bins = [(0, 0), (1, 2), (3, 7), (8, 15), (16, 31), (32, 63), (64, 10**9)]
    h = Counter()
    hid = Counter()
    for x in runs:
        for lo, hi in bins:
            if lo <= x <= hi:
                h[(lo, hi)] += 1
                hid[(lo, hi)] += x
    cov = sum(runs)
    ge8 = sum(x for x in runs if x >= 8)
    ge16 = sum(x for x in runs if x >= 16)
    print(f'== {name} [{kind}]: {len(reqs)} requests, {total} output ids; ids in lookup runs {cov} '
          f'({100 * cov / max(total, 1):.1f} %); in runs >= 8: {ge8} ({100 * ge8 / max(total, 1):.1f} %); '
          f'>= 16: {ge16} ({100 * ge16 / max(total, 1):.1f} %)')
    for b in bins:
        lab = f'{b[0]}-{b[1]}' if b[1] < 10**9 else f'{b[0]}+'
        print(f'   run {lab:>7}: {h[b]:6d} runs, {hid[b]:7d} ids ({100 * hid[b] / max(total, 1):5.1f} %)')
    if kind == 'policy':
        for k in (3, 7, 15):
            v = sum(ceil(x, k) if x else 1 for x in runs)
            print(f'   verifies over the lookup runs at K = {k:2d} (M = {k + 1:2d}): {v}')
    top = sorted(per_req, key=lambda t: -t[2])[:5]
    print('   most copy (file, out, ids in runs >= 8):', top)


# table (derived): ms a step at the edit / copy set's 8k / 32k / 64k / 99k keys. 16 / 32 / 64 rows
# estimated; 1 row (plain) interpolated from the measured 30.83 ms at 4,096, 34.92 at 32,768 and 49.78 at 150,000.
PRICE_TABLE = {'keys': [8192, 32768, 65536, 99000], '1': [31.4, 34.9, 39.1, 43.3],
               '16': [46, 59, 74, 92], '32': [70, 93, 123, 156], '64': [97, 144, 203, 270], 'replay': 0.086}
VERIFY = (1.000, 1.040, 1.070, 1.100)   # b70-serve's mtp auto table: a verify of M = 1..4 rows, plain steps
DRAFT = (0.0, 0.130, 0.260, 0.380)      # the head drafting k = 0..3, plain steps
LADDERS = (('16 only', 16, 'earn'), ('earn 32', 32, 'earn'), ('jump 32', 32, 'jump'),
           ('earn 64', 64, 'earn'), ('jump 64', 64, 'jump'), ('served 64', 64, 'served'))


def cost_at(table, rows, keys):
    xs, ys = table['keys'], table[str(rows)]
    if table.get('clamp'):
        keys = min(max(keys, xs[0]), xs[-1])
    j = max(1, min(len(xs) - 1, sum(1 for x in xs if x <= keys)))
    return ys[j - 1] + (ys[j] - ys[j - 1]) * (keys - xs[j - 1]) / (xs[j] - xs[j - 1])


def drafts(s, e, k):
    """k drafts continuing the source ending at e (an overlapping copy past the end of s, as PromptLookup)."""
    d = []
    for j in range(k):
        p = e + 1 + j
        d.append(s[p] if p < len(s) else d[p - len(s)])
    return d


class StoreView:
    """A session store in memory with session_store.query's answers: the most recent occurrence of the tail's last
    k ids (a k-gram never spans a boundary), the match extended backwards to 64, up to 192 continuation ids. Built
    from documents (id lists) or from a store file; the bucket pages' overflow drops are not modelled (a store
    file's `dropped` says how many there were)."""

    def __init__(self, docs, k):
        self.k = k
        parts = []
        for doc in docs:
            if parts:
                parts.append(np.array([ss.BOUNDARY], dtype=np.uint32))
            parts.append(np.asarray(doc, dtype=np.uint32))
        self.corpus = np.concatenate(parts) if parts else np.zeros(0, dtype=np.uint32)
        n = len(self.corpus)
        self.keys = np.zeros(0, dtype=np.uint64)
        self.pos = np.zeros(0, dtype=np.int64)
        if n >= k:
            c = self.corpus.astype(np.uint64)
            w = n - k + 1
            h = np.zeros(w, dtype=np.uint64)
            base = np.uint64(ss.BASE)
            with np.errstate(over='ignore'):
                for j in range(k):
                    h = h * base + c[j:j + w]
                h ^= h >> np.uint64(33)
                h *= np.uint64(0xFF51AFD7ED558CCD)
                h ^= h >> np.uint64(33)
            bound = np.concatenate(([0], np.cumsum(self.corpus == ss.BOUNDARY)))
            ok = bound[k:n + 1] == bound[:w]   # no boundary inside the window
            idx = np.nonzero(ok)[0]
            hh = h[idx]
            # the most recent occurrence: unique over the reversed windows keeps the first of them
            u, first = np.unique(hh[::-1], return_index=True)
            self.keys = u
            self.pos = idx[::-1][first] + k - 1   # the window's last id
        self.bounds = np.nonzero(self.corpus == ss.BOUNDARY)[0]

    @classmethod
    def from_file(cls, path):
        st = ss.load_store(path)
        docs, cur = [], []
        for x in st['corpus']:
            if x == ss.BOUNDARY:
                docs.append(cur)
                cur = []
            else:
                cur.append(x)
        if st['id_words']:
            docs.append(cur)
        return cls(docs, st['k'])

    def answer(self, tail):
        """{'match', 'cont'} for the tail, or None."""
        k = self.k
        if len(tail) < k or not len(self.keys):
            return None
        h = np.uint64(ss.kgram_hash(tail[-k:]))
        j = int(np.searchsorted(self.keys, h))
        if j >= len(self.keys) or self.keys[j] != h:
            return None
        pos = int(self.pos[j])
        c = self.corpus
        if c[pos - k + 1:pos + 1].tolist() != list(tail[-k:]):
            return None
        b = int(np.searchsorted(self.bounds, pos))   # the first boundary at or after pos; the doc starts after the one before
        start = int(self.bounds[b - 1]) + 1 if b > 0 else 0
        end = int(self.bounds[b]) if b < len(self.bounds) else len(c)
        m = k
        while m < 64 and m < len(tail) and pos - m >= start and c[pos - m] == tail[len(tail) - 1 - m]:
            m += 1
        return {'match': m, 'cont': c[pos + 1:min(end, pos + 193)].tolist()}


def draw(key, i):
    """A deterministic uniform in [0, 1) for a request and an output position: the baseline and the store walks
    draw the head's confirmation the same way."""
    return (zlib.crc32(f'{key}:{i}'.encode()) & 0xFFFFFF) / float(1 << 24)


def price(prompt, out, table, maxw, ladder, store=None, head=None, wait_ms=None, mtp=None, key='', ix=None):
    """(ms, emitted ids after the first, counts) of one request under the ladder, lists up to maxw rows.
    store: a StoreView (see the module's --store); head: the head's confirmation probability (a1 x a2) or None for
    "the head drafts the true ids"; wait_ms: None asks one step late, a number asks for the current tail's answer and
    pays that many ms for each ask (counts['store_ask']); mtp: the model's (VERIFY, DRAFT) tables; ix: an Index that
    holds the prompt, shared by several walks (the output goes on it and comes off again).
    counts also holds the ids kept from each source ('kept_prompt', 'kept_store'), 'store_cand' (a store answer at a
    candidate's place), 'store_wrong' (its first two ids not the true ones), 'store_miss' (right, but the head's
    drafts did not confirm), 'store_entry' (entered), 'store_short' (entered and kept under 3)."""
    verify_t, draft_t = mtp or (VERIFY, DRAFT)
    lists = [w for w in (15, 31, 63) if w < maxw]
    shared = ix is not None
    if not shared:
        ix = Index()
        for x in prompt:
            ix.append(x)
    base = len(ix.s)
    ix.append(out[0])
    i, ms, lookup, hot, width = 1, 0.0, False, False, 15
    misses, narrow = 0, False   # 'served': wide verifies in a row that missed; two of them keep the request at 15
    n = Counter()
    prev = None      # (the tail's length, the store's answer for it): queried at the previous iteration
    cursor = None    # the store continuation a hot run follows, aligned with the context's end

    def emit(c):
        nonlocal i
        for x in out[i:i + c]:
            ix.append(x)
        i += c

    def confirms(cand):
        if cand[:2] != out[i:i + 2]:
            return False
        return head is None or draw(key, i) < head

    while i < len(out):
        t = len(ix.s)
        plain = cost_at(table, 1, t)
        before = t - 1   # window 0: a source before the pending id
        sa = None        # the store's continuation aligned with t, when there is one
        ans = store.answer(ix.s) if store is not None else None
        if store is not None:
            if wait_ms is not None:
                sa = ans['cont'] if ans else None
            elif prev is not None and prev[1] is not None:
                nc = t - prev[0]
                if prev[1]['cont'][:nc] == ix.s[prev[0]:t]:
                    sa = prev[1]['cont'][nc:]
            prev = (t, ans)
            if cursor:
                sa = cursor   # a hot run follows its source; the answer is for a run that is not hot
        d, from_store, entry = [], False, False
        if lookup:
            mt = ix.match(3, before)
            if mt is not None:
                src = mt[0]
                if hot:
                    w = width
                    if ladder in ('jump', 'served') and w > 15:   # the narrowest list holding the source's remaining ids
                        w = next((l for l in lists if l >= t - 1 - src), lists[-1])
                    d = drafts(ix.s, src, w)
                else:
                    d = drafts(ix.s, src, 3)
            elif cursor:
                w = width if hot else 3
                if ladder in ('jump', 'served') and w > 15:
                    w = next((l for l in lists if l >= len(cursor)), lists[-1])
                d = (cursor + [-1] * w)[:w]   # a list holds its width; the ids past the source's end never match
                from_store = True
            else:
                lookup = hot = False
                width = 15
        else:
            mt = ix.match(8, before)
            if mt is not None:
                d, lookup = drafts(ix.s, mt[0], 3), True
        if not d:
            if store is not None:
                ms += wait_ms or 0.0
                n['store_ask'] += 1
            mt = ix.match(2, before)
            cand = drafts(ix.s, mt[0], 15) if mt is not None else []
            if sa and len(sa) >= 2 and store is not None:   # the store's match (>= k) is longer than any short one
                cand, st_cand = (sa + [-1] * 15)[:15], True
                n['store_cand'] += 1
            else:
                st_cand = False
            if cand and confirms(cand):   # the head's first two drafts agree: entered hot
                ms += plain * draft_t[2]
                d, lookup, hot, width = cand, True, True, 15
                from_store = entry = st_cand
                n['confirmed'] += 1
                if st_cand:
                    n['store_entry'] += 1
            else:   # an MTP iteration, K = 3 kept whole
                if st_cand:
                    n['store_wrong' if cand[:2] != out[i:i + 2] else 'store_miss'] += 1
                ms += plain * (draft_t[3] + verify_t[3])
                n['mtp'] += 1
                emit(4)
                cursor = None
                continue
        if from_store and not cursor:
            cursor = sa[:]
        r = 0
        while r < len(d) and i + r < len(out) and d[r] == out[i + r]:
            r += 1
        rows = len(d) + 1
        if len(d) > 3:
            ms += cost_at(table, rows, t) + table['replay'] * (r + 1)
        else:
            ms += plain * verify_t[len(d)]
        n[rows] += 1
        n['kept_store' if from_store else 'kept_prompt'] += r
        if entry and r < 3:
            n['store_short'] += 1
        if from_store:   # the store's continuation moves on with the committed ids while they agree with it
            c = r + 1
            cursor = cursor[c:] if cursor[:c] == out[i:i + c] and len(cursor) > c else None
        else:
            cursor = None
        emit(r + 1)
        wide = len(d) > 3   # observe(): proposed = len(d), kept = r
        hot = r >= 8 if wide else r == len(d)
        if ladder == 'served':   # server::LookupInDFlash::observe
            misses = misses + 1 if wide and r < len(d) else 0 if wide else misses
            narrow = narrow or misses >= 2
            at = lists.index(len(d)) if wide else 0
            width = 15 if narrow or not wide else lists[-1] if r == len(d) \
                else lists[max(at - 1, 0)] if 2 * r >= len(d) else 15
        else:
            width = (lists[min(lists.index(len(d)) + 1, len(lists) - 1)] if ladder == 'earn' else lists[-1]) \
                if wide and r == len(d) else 15
        if r < min(3, len(d)):
            lookup = hot = False
            width = 15
            cursor = None
    if shared:
        ix.truncate(base)
    return ms, len(out) - 1, n


def price_report(table, d):
    reqs = list(load(d))
    rows = []
    for fn, p, o in reqs:
        tps = []
        for _, maxw, ladder in LADDERS:
            ms, ids, n = price(p, o, table, maxw, ladder)
            tps.append((1000 * ids / ms, n))
        rows.append((fn, len(p), tps))
    print('| request | keys | ' + ' | '.join(name for name, _, _ in LADDERS) + ' |')
    print('|---|---:|' + '---:|' * len(LADDERS))
    for fn, k, tps in rows:
        print(f'| {fn} | {k} | ' + ' | '.join(f'{v:.1f}' for v, _ in tps) + ' |')
    for c, (name, _, _) in enumerate(LADDERS):
        mean = sum(t[c][0] for _, _, t in rows) / len(rows)
        geo = math.exp(sum(math.log(t[c][0] / t[0][0]) for _, _, t in rows) / len(rows))
        print(f'{name}: mean {mean:.1f} t/s, geomean {geo:.3f}x 16 only')
    for fn, _, tps in rows:
        print(f'   verifies {fn}: ' + '; '.join(
            f'{name} ' + ' '.join(f'{k}:{v}' for k, v in sorted(n.items(), key=str))
            for (name, _, _), (_, n) in zip(LADDERS, tps)))


FN_TABLE = {'keys': [4096, 31400], 'clamp': True, '1': [20.88, 22.05], '16': [91.4, 75.0], '32': [148.8, 117.3],
            '64': [263.6, 202.0], 'replay': 0.086}   # Flash-Next: the 16 / 32-row verifies measured at 4k / 31k
# (the 64-row verify extends the 16 -> 32 slope, the replay is Qwen3.8's: derived); the plain step by rows, VERIFY_FN
# the 2 / 3 / 4-row verifies in plain steps (2-row measured 1.06 / 0.93, 4-row 1.20 / 1.33, 3-row between: derived)
VERIFY_FN = (1.000, 1.000, 1.130, 1.265)


def walk(reqs, table, ladder, store, head=None, wait_ms=None, mtp=None):
    """Totals of the requests (name, prompt, out) under one ladder (a LADDERS row's name), without the store and
    with it: {'ids', 'ms0', 'ms1', 'n0', 'n1'} (n = the summed counts)."""
    maxw, lad = next((w, l) for name, w, l in LADDERS if name == ladder)
    tot = {'ids': 0, 'ms0': 0.0, 'ms1': 0.0, 'n0': Counter(), 'n1': Counter()}
    for fn, p, o in reqs:
        ms0, ids, n0 = price(p, o, table, maxw, lad, None, head, None, mtp, fn)
        ms1, _, n1 = price(p, o, table, maxw, lad, store, head, wait_ms, mtp, fn)
        tot['ids'] += ids
        tot['ms0'] += ms0
        tot['ms1'] += ms1
        tot['n0'].update(n0)
        tot['n1'].update(n1)
    return tot


def store_report(table, store, d, ladder, head, wait_ms, mtp):
    reqs = list(load(d))
    for fn, p, o in reqs:
        t = walk([(fn, p, o)], table, ladder, store, head, wait_ms, mtp)
        print(f'{fn}: {1000 * t["ids"] / t["ms0"]:.1f} -> {1000 * t["ids"] / t["ms1"]:.1f} t/s ({ladder}); '
              f'ids kept from the request {t["n1"]["kept_prompt"]}, from the store {t["n1"]["kept_store"]}; '
              f'store entries {t["n1"]["store_entry"]}, entered and kept < 3: {t["n1"]["store_short"]}')
    t = walk(reqs, table, ladder, store, head, wait_ms, mtp)
    print(f'{d}: {len(reqs)} requests, {t["ids"]} ids: {1000 * t["ids"] / t["ms0"]:.1f} -> '
          f'{1000 * t["ids"] / t["ms1"]:.1f} t/s ({t["ms0"] / t["ms1"]:.3f}x); ids kept from the request '
          f'{100 * t["n1"]["kept_prompt"] / t["ids"]:.1f} %, from the store only {100 * t["n1"]["kept_store"] / t["ids"]:.1f} %')


def main():
    if sys.argv[1:2] == ['--store']:
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument('--store', required=True)
        ap.add_argument('--table', default='', help='TABLE.json, or fn (Flash-Next on pp)')
        ap.add_argument('--head', default='', help='the head acceptance a1,a2 of the confirmation')
        ap.add_argument('--wait-ms', type=float, default=None)
        ap.add_argument('--ladder', default='served 64', choices=[l[0] for l in LADDERS])
        ap.add_argument('dirs', nargs='+')
        a = ap.parse_args()
        table, mtp = PRICE_TABLE, None
        if a.table.endswith('.json'):
            table = json.loads(Path(a.table).read_text())
        elif a.table == 'fn':
            table, mtp = FN_TABLE, (VERIFY_FN, DRAFT)
        head = math.prod(float(x) for x in a.head.split(',')) if a.head else None
        view = StoreView.from_file(a.store)
        for d in a.dirs:
            store_report(table, view, d, a.ladder, head, a.wait_ms, mtp)
        return
    if sys.argv[1:2] == ['--price']:
        args = sys.argv[2:]
        table = PRICE_TABLE
        if args[0].endswith('.json'):
            table = json.loads(Path(args.pop(0)).read_text())
        for d in args:
            price_report(table, d)
        return
    for d in sys.argv[1:]:
        reqs = list(load(d))
        for kind in ('policy', 'oracle'):
            report(d, reqs, kind)


if __name__ == '__main__':
    main()
