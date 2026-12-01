"""Bounded interpretations of the literal handle suffix7117.

Enumerates decimal segmentations into available video numbers, reports the
selected observations, and checks only the explicitly proposed VRRV pattern.
No password probing, plaintext search, or invented extraction rules.
"""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
data = json.loads((ROOT / 'arcus_data.json').read_text())
videos = {v['video']: v for v in data['videos']}
records = data['records']
digits = '7117'
allowed = []
rejected = []
for mask in range(1 << (len(digits) - 1)):
    parts = []
    start = 0
    for pos in range(len(digits) - 1):
        if mask & (1 << pos):
            parts.append(digits[start:pos + 1])
            start = pos + 1
    parts.append(digits[start:])
    numbers = list(map(int, parts))
    item = {'partition': '|'.join(parts), 'numbers': numbers}
    if all(n in videos for n in numbers):
        selected = []
        for n in numbers:
            v = videos[n]
            selected.append({'video': n, 'title': v['title'],
                             'visual_triplets': [r['visual'] for r in v['records']],
                             'morse_triplets': [r['morse'] for r in v['records']]})
        item['selected_videos_in_order'] = selected
        item['stipulated_ASCII_n_plus_31'] = {
            'codes': [n + 31 for n in numbers],
            'text': ''.join(chr(n + 31) for n in numbers),
            'labels': ['SPACE' if n == 1 else chr(n + 31) for n in numbers],
            'status': 'Unproved index-label assumption; not extracted from any video signal.'
        }
        allowed.append(item)
    else:
        item['numbers_absent_from_1_to_96_dataset'] = [n for n in numbers if n not in videos]
        rejected.append(item)
allowed.sort(key=lambda x: (len(x['numbers']), x['numbers']))
assert len(allowed) == 5

palette = 'ROYGBIV'
pattern = ''.join(palette[int(d) - 1] for d in digits)
assert pattern == 'VRRV'


def location(r):
    return {'video': r['video'], 'position': r['position'], 'index': r['index']}


pattern_checks = []
for field in ('visualColor', 'morseColor'):
    exact = []
    unresolved_compatible = []
    within_count = across_count = 0
    for i in range(len(records) - len(pattern) + 1):
        window = records[i:i + len(pattern)]
        s = ''.join(r[field] for r in window)
        within = len({r['video'] for r in window}) == 1
        within_count += within
        across_count += not within
        entry = {'colors': s, 'positions': [location(r) for r in window],
                 'within_one_video': within}
        if s == pattern:
            exact.append(entry)
        elif '?' in s and all(a == b or a == '?' for a, b in zip(s, pattern)):
            unresolved_compatible.append(entry)
    pattern_checks.append({'channel': field, 'pattern': pattern,
                            'within_video_windows_examined': within_count,
                            'cross_boundary_windows_examined': across_count,
                            'within_video_exact_matches': [x for x in exact if x['within_one_video']],
                            'cross_boundary_exact_matches': [x for x in exact if not x['within_one_video']],
                            'unknown_compatible_windows': unresolved_compatible,
                            'method': 'Contiguous four-event windows in recorded video order. No sorting, deletion, skipping or arbitrary color permutation.'})

unique_selected = sorted({n for x in allowed for n in x['numbers']})
out = {
    'source': 'arcus_data.json', 'source_csv_sha256': data['sha256'],
    'source_status': 'Unchanged community transcript. Visual full audit exists; final original audio status is handled separately by parent.',
    'literal_under_test': digits,
    'provenance_limit': 'Literal suffix of the currently observed handle @arcusgrid7117, as verified by parent; not a claim about a 2014 creator clue. The string007117 is a zero-padded construction, not the observed literal handle suffix.',
    'all_eight_decimal_segmentations_checked': len(allowed) + len(rejected) == 8,
    'valid_video_number_segmentations': allowed,
    'invalid_video_number_segmentations': rejected,
    'unique_selected_videos': unique_selected,
    'direct_position_or_coordinate_interpretation': {
        'six_event_positions': 'Digits7,1,1,7 cannot all be direct indices in1..6; the two7 values are outside the domain.',
        'six_by_six_coordinate_pairs': 'Pairs71 and17 each contain a7 and are outside a literal1..6 by1..6 coordinate alphabet.',
        'limit': 'Modulo reduction, linear cell numbering, offsets or another grid would be additional unproved rules, not implied by the literal digits.'
    },
    'color_interpretation': {'assumption': 'One-based ROYGBIV, with1=R and7=V', 'result': pattern,
                              'limit': 'This is one explicit coding convention. Other origins or palettes must not be silently substituted.',
                              'checks': pattern_checks,
                              'posthoc_limit': 'VRRV is proposed after seeing the handle suffix. A match would be a location of that pattern, not a significance test, key proof or message.'},
    'possible_endpoint': {'video7117_in_supplied_dataset': 7117 in videos,
                          'dataset_video_range': [min(videos), max(videos)],
                          'global_video_existence_claimed': False,
                          'password7117_verified': False,
                          'password_limit': 'No destination, password prompt, cryptographic verifier or expected artifact is specified. The digits cannot be validated as a password or final answer from these observations alone.'},
    'conclusion': 'Five literal video selections can be listed exactly, but none specifies how to read a message from their six-event contents. The stipulated ASCII labels are derived from video indices only, not decoded. No solution is established.'
}
(ROOT / 'arcus_number4_7117.json').write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n')
print(json.dumps({'segmentations': [{k: v for k, v in x.items() if k != 'selected_videos_in_order'} for x in allowed],
                  'unique_selected_videos': unique_selected,
                  'pattern_checks': pattern_checks}, ensure_ascii=False, indent=2))
