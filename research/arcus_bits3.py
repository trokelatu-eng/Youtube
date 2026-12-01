#!/usr/bin/env python3
"""Exhaustive fixed injective 7-colour -> 3-bit code assignments.

Tests each visible/Morse stream and their XOR under a shared code assignment.
Unknown Morse bits stay in position. No substring or word-search scoring.
"""
import itertools
import json
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
raw = json.loads((ROOT / 'arcus_data.json').read_text())
records = raw['records']
palette = 'ROYGBIV'
mc = np.array([palette.find(r['morseColor']) for r in records])
vc = np.array([palette.index(r['visualColor']) for r in records])
maps = np.array(list(itertools.permutations(range(8), 7)), dtype=np.uint8)
powers = np.array([128, 64, 32, 16, 8, 4, 2, 1], dtype=np.uint16)
bitshifts = np.array([2, 1, 0], dtype=np.uint8)
best = {name: [] for name in ('visual', 'morse', 'xor_shared_mapping')}
full_ascii = {name: 0 for name in best}
tested = {name: 0 for name in best}
started = time.monotonic()

for start in range(0, len(maps), 256):
    code = maps[start:start + 256]
    for reverse in (False, True):
        mi = mc[::-1] if reverse else mc
        vi = vc[::-1] if reverse else vc
        m = code[:, np.maximum(mi, 0)]
        v = code[:, vi]
        for name, values, known in (
            ('visual', v, np.ones(len(vi), dtype=bool)),
            ('morse', m, mi >= 0),
            ('xor_shared_mapping', np.bitwise_xor(m, v), mi >= 0),
        ):
            bits = ((values[:, :, None] >> bitshifts) & 1).reshape(len(code), -1)
            known_bits = np.repeat(known, 3)
            for phase in range(8):
                count = (bits.shape[1] - phase) // 8
                end = phase + 8 * count
                kb = known_bits[phase:end].reshape(count, 8).all(axis=1)
                n = int(kb.sum())
                octets = (bits[:, phase:end].reshape(len(code), count, 8) * powers).sum(axis=2)
                printable = ((octets >= 32) & (octets <= 126)) | np.isin(octets, [9, 10, 13])
                scores = (printable & kb[None, :]).sum(axis=1)
                full_ascii[name] += int((scores == n).sum())
                tested[name] += len(code)
                winner = int(scores.argmax())
                score = int(scores[winner])
                result = {
                    'mapping_ROYGBIV': code[winner].astype(int).tolist(),
                    'reverse_events': reverse,
                    'byte_phase': phase,
                    'known_bytes': n,
                    'total_bytes': count,
                    'ascii_or_whitespace_bytes': score,
                    'fraction': score / n,
                    'preview': ''.join(
                        chr(int(b)) if k and 32 <= b <= 126 else '\u00b7'
                        for b, k in zip(octets[winner], kb)
                    ),
                }
                best[name].append(result)
                best[name].sort(key=lambda a: (a['fraction'], a['ascii_or_whitespace_bytes']), reverse=True)
                best[name] = best[name][:5]

out = {
    'source_sha256': raw['sha256'],
    'scope': 'Every injective assignment of the seven observed colours to seven of the eight 3-bit words; chronological and reversed events; all eight byte phases. Separate visible and Morse stream; or XOR of their codes using the same fixed assignment.',
    'mapping_count': len(maps),
    'tested_by_source': tested,
    'tested_total': sum(tested.values()),
    'all_known_bytes_ascii_by_source': full_ascii,
    'best_by_source': best,
    'unknown_handling': 'B6? contributes three unknown Morse/XOR bits in its exact position. Any octet touching them is excluded from scoring, not removed from the bitstream.',
    'limitations': 'No exclusion of binary payloads, compression, additional encryption, variable-length codes, 5/6/7-bit character alphabets, independently different mappings before XOR, or time-dependent colour codes. Printable fraction is a descriptive whole-output filter, not a significance test.',
    'seconds': time.monotonic() - started,
}
(ROOT / 'arcus_bits3_results.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps({
    'tested_total': out['tested_total'],
    'full_ascii': full_ascii,
    'best': {k: {j: v[0][j] for j in ('ascii_or_whitespace_bytes', 'known_bytes', 'fraction')} for k, v in best.items()},
    'seconds': out['seconds'],
}, indent=2))
