"""Canonical arithmetic differences/XOR for all576 Arcus observations.

Primary values use the final accepted original-audio readings, retaining six
unknown colors and every character qualification. The unchanged transcript
is retained separately, never silently promoted to an original measurement.
"""
from pathlib import Path
import collections
import csv
import hashlib
import itertools
import json

ROOT = Path(__file__).resolve().parent
data = json.loads((ROOT / 'arcus_data.json').read_text())
audio_path = ROOT / 'recording_all_audio_analysis.json'
visual_path = ROOT / 'recording_all_visual_title_alignment_independent.json'
audio = json.loads(audio_path.read_text())
visual = json.loads(visual_path.read_text())
palette = 'ROYGBIV'
metrics = ('delta_signed', 'delta_mod252', 'delta_mod256', 'xor8')

audio_blocks = {}
for source in audio['files']:
    for block in source['blocks']:
        if not block['complete_play']:
            continue
        assert block['video'] not in audio_blocks
        audio_blocks[block['video']] = (source, block)
visual_blocks = {}
for source in visual['files']:
    for block in source['blocks']:
        if not block['complete_play_candidate']:
            continue
        assert block['video'] not in visual_blocks
        visual_blocks[block['video']] = (source, block)
assert set(audio_blocks) == set(visual_blocks) == set(range(1, 97))


def encode(s):
    if '?' in s:
        return None
    column = ord(s[0]) - ord('A')
    row = int(s[1]) - 1
    color = palette.index(s[2])
    assert 0 <= column < 6 and 0 <= row < 6
    return 7 * (6 * row + column) + color


def key_values(m, v):
    if m is None:
        return {key: None for key in metrics}
    return {'delta_signed': v - m, 'delta_mod252': (v - m) % 252,
            'delta_mod256': (v - m) % 256, 'xor8': m ^ v}


rows = []
for source_row in data['records']:
    number, position = source_row['video'], source_row['position']
    source, block = audio_blocks[number]
    vsource, vblock = visual_blocks[number]
    ms = block['accepted_triplets'][position - 1]
    vs = vblock['positions'][position - 1]['symbol']
    assert vs == source_row['visual']
    chars = [c for c in block['characters'] if c['position'] == position]
    assert len(chars) == 3
    assert ''.join(c['accepted'] for c in chars) == ms
    statuses = [c['status'] for c in chars]
    m, v, mt = encode(ms), encode(vs), encode(source_row['morse'])
    row = {
        'index': source_row['index'], 'video': number, 'position': position,
        'morse_accepted': ms, 'visual': vs, 'M': m, 'V': v,
        **key_values(m, v),
        'delta_column_mod6': (ord(vs[0]) - ord(ms[0])) % 6,
        'delta_row_mod6': (int(vs[1]) - int(ms[1])) % 6,
        'delta_color_mod7': None if '?' in ms else (palette.index(vs[2]) - palette.index(ms[2])) % 7,
        'audio_character_statuses': statuses,
        'all_three_characters_status_identified': all(s == 'identified' for s in statuses),
        'qualification': 'Every accepted character and its status follows the final audio audit; identified is not a blanket claim that all final tones were fully received.',
        'morse_transcript': source_row['morse'], 'M_transcript': mt,
        'transcript_keys': key_values(mt, v),
        'audio_source_filename': source['source_filename'], 'audio_source_sha256': source['source_sha256'],
        'audio_block': block['block'], 'visual_source_filename': vsource['source_filename'],
    }
    rows.append(row)
assert len(rows) == 576
assert sum(r['M'] is not None for r in rows) == 570
assert sum(r['M_transcript'] is not None for r in rows) == 575
assert [r['video'] for r in rows if r['M'] is None] == [2, 27, 54, 71, 72, 93]


def value(row, metric, dataset):
    return row[metric] if dataset == 'accepted_original_570' else row['transcript_keys'][metric]


def witness_row(row, metric, dataset):
    return {'index': row['index'], 'event_number': row['index'] + 1,
            'video': row['video'], 'position': row['position'],
            'morse': row['morse_accepted'] if dataset == 'accepted_original_570' else row['morse_transcript'],
            'visual': row['visual'],
            'M': row['M'] if dataset == 'accepted_original_570' else row['M_transcript'],
            'V': row['V'], 'key_value': value(row, metric, dataset),
            'audio_character_statuses': row['audio_character_statuses'],
            'ordinary_identified_original_triplet': row['all_three_characters_status_identified'] and
            (dataset == 'accepted_original_570' or row['morse_transcript'] == row['morse_accepted'])}


def constant_by(rows, dataset, metric, grouping):
    groups = collections.defaultdict(list)
    for row in rows:
        if value(row, metric, dataset) is not None:
            groups[grouping(row)].append(row)
    results = []
    for group, items in groups.items():
        counts = collections.Counter(value(row, metric, dataset) for row in items)
        witness = None
        if len(counts) > 1:
            candidates = [(a, b) for a, b in itertools.combinations(items, 2)
                          if value(a, metric, dataset) != value(b, metric, dataset)]
            # Prefer unqualified ordinary-identified original values, then earlier evidence.
            a, b = min(candidates, key=lambda pair: (
                -sum(witness_row(r, metric, dataset)['ordinary_identified_original_triplet'] for r in pair),
                max(r['index'] for r in pair)))
            witness = [witness_row(a, metric, dataset), witness_row(b, metric, dataset)]
        results.append({'group': group, 'known_records': len(items), 'distinct_values': len(counts),
                        'constant': len(counts) == 1, 'contradiction_witness': witness})
    return results


tests = []
for dataset in ('accepted_original_570', 'unchanged_transcript_575'):
    dataset_results = {'dataset': dataset, 'known_records': 570 if dataset == 'accepted_original_570' else 575,
                       'masking': 'All576 stream positions retained. Unknown keys are skipped in constraints, never deleted from the index sequence.',
                       'metrics': {}}
    for metric in metrics:
        global_group = constant_by(rows, dataset, metric, lambda r: 0)[0]
        positions = constant_by(rows, dataset, metric, lambda r: r['position'])
        videos = constant_by(rows, dataset, metric, lambda r: r['video'])
        periods = []
        for period in range(1, 289):
            phases = constant_by(rows, dataset, metric, lambda r, p=period: r['index'] % p)
            contradictions = [g for g in phases if not g['constant']]
            witnesses = [g['contradiction_witness'] for g in contradictions]
            best_witness = min(witnesses, key=lambda pair: (
                -sum(r['ordinary_identified_original_triplet'] for r in pair),
                max(r['index'] for r in pair))) if witnesses else None
            periods.append({'period': period, 'exact_period': not contradictions,
                            'observed_phases': len(phases), 'contradictory_phases': len(contradictions),
                            'contradiction_witness': best_witness})
        dataset_results['metrics'][metric] = {
            'global': global_group,
            'position_groups': positions, 'all_six_positions_constant': all(g['constant'] for g in positions),
            'video_groups': videos, 'all_96_videos_constant': all(g['constant'] for g in videos),
            'periods_1_through_288': periods,
            'exact_periods': [p['period'] for p in periods if p['exact_period']],
            'period_rejections_with_two_ordinary_identified_original_witnesses': sum(
                p['contradiction_witness'] is not None and
                all(r['ordinary_identified_original_triplet'] for r in p['contradiction_witness']) for p in periods)
        }
    tests.append(dataset_results)

examples = [next(r for r in rows if (r['video'], r['position']) == pair)
            for pair in [(1, 3), (20, 3), (64, 1), (64, 4)]]
assert [(r['M'], r['V'], r['delta_signed'], r['delta_mod252'], r['xor8']) for r in examples] == [
    (113, 81, -32, 220, 32), (113, 179, 66, 66, 194), (0, 88, 88, 88, 88), (0, 185, 185, 185, 185)]

fields = ['Video', 'Position', 'Morse_akzeptiert', 'Bild', 'M', 'V', 'Delta_V_minus_M',
          'Delta_mod252', 'Delta_mod256', 'XOR_8bit', 'XOR_Binaer',
          'Delta_Spalte_mod6', 'Delta_Zeile_mod6', 'Delta_Farbe_mod7',
          'Morse_Status_Spalte', 'Morse_Status_Zeile', 'Morse_Status_Farbe',
          'Morse_Transkript', 'M_Transkript', 'Delta_signed_Transkript',
          'Delta_mod252_Transkript', 'Delta_mod256_Transkript', 'XOR_Transkript',
          'Audio_Quelldatei', 'Audio_Block']
with (ROOT / 'Arcus_Differenz_XOR_576_Paare.csv').open('w', newline='', encoding='utf-8-sig') as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    for r in rows:
        writer.writerow({
            'Video': f"{r['video']:06d}", 'Position': r['position'],
            'Morse_akzeptiert': r['morse_accepted'], 'Bild': r['visual'], 'M': r['M'], 'V': r['V'],
            'Delta_V_minus_M': r['delta_signed'], 'Delta_mod252': r['delta_mod252'],
            'Delta_mod256': r['delta_mod256'], 'XOR_8bit': r['xor8'],
            'XOR_Binaer': '' if r['xor8'] is None else f"{r['xor8']:08b}",
            'Delta_Spalte_mod6': r['delta_column_mod6'], 'Delta_Zeile_mod6': r['delta_row_mod6'],
            'Delta_Farbe_mod7': r['delta_color_mod7'],
            'Morse_Status_Spalte': r['audio_character_statuses'][0],
            'Morse_Status_Zeile': r['audio_character_statuses'][1],
            'Morse_Status_Farbe': r['audio_character_statuses'][2],
            'Morse_Transkript': r['morse_transcript'], 'M_Transkript': r['M_transcript'],
            'Delta_signed_Transkript': r['transcript_keys']['delta_signed'],
            'Delta_mod252_Transkript': r['transcript_keys']['delta_mod252'],
            'Delta_mod256_Transkript': r['transcript_keys']['delta_mod256'],
            'XOR_Transkript': r['transcript_keys']['xor8'],
            'Audio_Quelldatei': r['audio_source_filename'], 'Audio_Block': r['audio_block'],
        })

summary = []
for dataset in tests:
    summary.append({'dataset': dataset['dataset'], 'known_records': dataset['known_records'],
                    'metrics': {metric: {
                        'global_distinct_values': result['global']['distinct_values'],
                        'constant_position_groups': sum(g['constant'] for g in result['position_groups']),
                        'constant_video_groups': sum(g['constant'] for g in result['video_groups']),
                        'exact_periods_1_to_288': result['exact_periods'],
                        'period_rejections_with_two_ordinary_identified_original_witnesses': result['period_rejections_with_two_ordinary_identified_original_witnesses']
                    } for metric, result in dataset['metrics'].items()}})
out = {
    'source_csv_sha256': data['sha256'],
    'audio_source': audio_path.name, 'audio_source_sha256': hashlib.sha256(audio_path.read_bytes()).hexdigest(),
    'visual_source': visual_path.name, 'visual_source_sha256': hashlib.sha256(visual_path.read_bytes()).hexdigest(),
    'canonical_encoding': {'formula': 'z = 7 * (6 * (row - 1) + column_index) + color_index',
                           'column_indices': {c: i for i, c in enumerate('ABCDEF')},
                           'row_values': [1, 2, 3, 4, 5, 6],
                           'color_indices': {c: i for i, c in enumerate(palette)},
                           'range': [0, 251],
                           'status': 'Explicit analysis convention; not proven to be the creator\'s encoding.'},
    'key_definitions': {'delta_signed': 'V-M', 'delta_mod252': '(V-M) mod252',
                        'delta_mod256': '(V-M) mod256', 'xor8': 'M XOR V using8-bit nonnegative integer codes'},
    'identities': ['V = M + delta_signed', 'V = (M + delta_mod252) mod252',
                   'V = (M + delta_mod256) mod256', 'V = M XOR xor8'],
    'tautology_limit': 'Every observed pair admits these keys by construction. A key sequence is not an independently derived generative rule, secret, plaintext or proof of intended XOR.',
    'counts': {'rows': len(rows), 'accepted_original_known': 570, 'unchanged_transcript_known': 575,
                'unknown_original_color_videos': [2, 27, 54, 71, 72, 93],
                'ordinary_identified_triplets_without_extra_character_qualifications': sum(r['all_three_characters_status_identified'] for r in rows)},
    'original_status_limit': 'Accepted readings follow per-character qualifications in the final audio audit. Identified is not synonymous with fully received. No raw transcript correction is made.',
    'examples': examples,
    'structure_tests': tests,
    'structure_summary': summary,
    'prior_search_not_repeated': {'files': ['arcus_cipher_bytes.mjs', 'arcus_cipher_bytes.json'],
                                  'scope': 'Earlier483840 explicit mixed-radix/color/axis/operation variants did not produce fully readable ASCII. This round supplies canonical pair values and finite key consistency tests, not another plaintext scan.'},
    'limitations': ['All tests use ordinal pairing within each video.',
                    'A nonperiodic, longer-period, stateful or otherwise more complicated key function is not excluded.',
                    'A different encoding may change arithmetic/XOR values. The specified row-major encoding is held fixed here.',
                    'Unknown keys are not inferred from a failed model and do not shift subsequent records.'],
    'rows': rows
}
(ROOT / 'arcus_delta4_results.json').write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n')
print(json.dumps({'counts': out['counts'], 'structure_summary': summary,
                  'examples': [{k: r[k] for k in ('video', 'position', 'morse_accepted', 'visual', 'M', 'V', 'delta_signed', 'delta_mod252', 'delta_mod256', 'xor8')} for r in examples]}, ensure_ascii=False, indent=2))
