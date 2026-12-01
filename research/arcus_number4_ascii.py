"""Bounded 96-video/ASCII hypothesis: cardinality, direct indices, repetitions.

No plaintext search. Reads the unchanged transcript. Unknown Morse colors
are explicitly checked under all seven permitted completions.
"""
from pathlib import Path
import collections
import itertools
import json

ROOT = Path(__file__).resolve().parent
data = json.loads((ROOT / 'arcus_data.json').read_text())
videos = data['videos']
colors = 'ROYGBIV'


def block_groups(field, completion=None):
    out = collections.defaultdict(list)
    for v in videos:
        parts = []
        for r in v['records']:
            value = r[field]
            if completion is not None:
                value = value.replace('?', completion)
            parts.append(value)
        out[tuple(parts)].append(v['video'])
    return out


repetitions = {}
for field in ('visual', 'morse', 'visualCoord', 'morseCoord', 'visualColor', 'morseColor'):
    group = block_groups(field)
    repeat = [{'sequence': list(s), 'videos': ids} for s, ids in group.items() if len(ids) > 1]
    item = {'blocks': len(videos), 'distinct_literal_blocks': len(group), 'repeated_blocks': repeat}
    if field in ('morse', 'morseColor'):
        checks = []
        for color in colors:
            filled = block_groups(field, color)
            checks.append({'completion_for_unknown': color, 'distinct_blocks': len(filled),
                           'repeated_blocks': [{'sequence': list(s), 'videos': ids} for s, ids in filled.items() if len(ids) > 1]})
        item['unknown_color_completion_checks'] = checks
        item['distinct_for_every_allowed_completion'] = all(x['distinct_blocks'] == len(videos) for x in checks)
    repetitions[field] = item


def ascii_label(n):
    if n == 32:
        return 'SPACE'
    if n == 127:
        return 'DEL'
    if 33 <= n <= 126:
        return chr(n)
    return f'outside_7_bit_ASCII_U+{n:04X}'


direct = []
for offset in (31, 32):
    rows = [{'video': n, 'decimal_code': n + offset, 'label': ascii_label(n + offset),
             'is_printable_ASCII_including_space': 32 <= n + offset <= 126,
             'is_7_bit_ASCII': n + offset <= 127}
            for n in range(1, 97)]
    direct.append({'formula': f'code = video_number + {offset}',
                   'first': rows[0], 'last_two': rows[-2:],
                   'printable_count': sum(r['is_printable_ASCII_including_space'] for r in rows),
                   'DEL_videos': [r['video'] for r in rows if r['decimal_code'] == 127],
                   'outside_7_bit_ASCII_videos': [r['video'] for r in rows if not r['is_7_bit_ASCII']],
                   'rows': rows,
                   'inference_limit': 'This is a stipulated index labeling. It does not use or decode a single video signal.'})

rotation_checks = []
for shift in range(96):
    seq = [32 + (n - 1 + shift) % 96 for n in range(1, 97)]
    rotation_checks.append({'shift': shift, 'distinct_codes': len(set(seq)),
                             'printable_count': sum(32 <= x <= 126 for x in seq),
                             'DEL_video': next(n for n, x in enumerate(seq, 1) if x == 127)})
assert all(x['distinct_codes'] == 96 and x['printable_count'] == 95 for x in rotation_checks)

out = {
    'source': 'arcus_data.json', 'source_csv_sha256': data['sha256'],
    'scope': 'Only full six-event codeword repetitions and direct video-index labels. No language scoring, keyword hunting, or fitted character assignment.',
    'ASCII_cardinality': {'printable_including_space': {'first': 32, 'last': 126, 'count': 95},
                          'range_32_through_127': {'count': 96, 'nonprintable_member': {'code': 127, 'name': 'DEL'}},
                          'source_attribution': {'url': 'https://www.rfc-editor.org/rfc/rfc20',
                                                 'reference': 'RFC20 code table: SP2/0, ~7/14, DEL7/15; primary reference checked by parent.',
                                                 'role': 'This program implements the corresponding integer ranges; it does not fetch the reference.'}},
    'block_repetition_checks': repetitions,
    'direct_index_mappings': direct,
    'cyclic_96_code_labels': {'formula': '32 + ((video_number - 1 + shift) mod 96)',
                              'all_shifts_keep_95_printable_plus_one_DEL': True,
                              'checks': rotation_checks,
                              'limit': 'All cyclic shifts are equally possible from cardinality alone. No shift is selected by this analysis.'},
    'conclusions': [
        'Each of the96 visual six-event codewords is different. The96 Morse coordinate sequences are already different, so completing the missing Morse color cannot introduce a duplicate complete Morse codeword.',
        'A bijective substitution from these96 codewords to96 character labels has no repetition pattern to identify the labels. If the labels are the96 codes32..127, any of96! assignments has the same uniqueness property.',
        'A simple injective codebook of96 codewords cannot map into only95 printable ASCII labels. A homophonic or otherwise non-injective mapping could; this count does not exclude it.',
        'Reading the indexed labels in ascending video order yields the chosen alphabet order by construction, not a decoded message.',
        'One video per character remains a possible mechanism or codebook interpretation, but the number96 alone neither identifies ASCII nor determines a character assignment.',
        'The96 videos could be96 alphabet/codebook entries rather than a96-character message. No repetitions would then be expected. Assigning index n to ASCII n+31 would be an unproved known-plaintext assumption, not a result of these recordings.',
        'Structural information inside the codewords, an independent key, a justified state rule, or externally grounded labels could constrain the mapping; uniqueness alone cannot.'
    ]
}
(ROOT / 'arcus_number4_ascii.json').write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n')
print(json.dumps({'block_distinct_counts': {k: v['distinct_literal_blocks'] for k, v in repetitions.items()},
                  'morse_distinct_for_all_completions': repetitions['morse']['distinct_for_every_allowed_completion'],
                  'morse_color_distinct_for_all_completions': repetitions['morseColor']['distinct_for_every_allowed_completion'],
                  'direct_index_summary': [{k: v for k, v in x.items() if k != 'rows'} for x in direct]}, ensure_ascii=False, indent=2))
