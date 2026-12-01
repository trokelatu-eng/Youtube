"""Bounded title-number hypotheses for Arcus Grid.

No plaintext scoring and no changes to the transcript. Optional original
observations only annotate witnesses; they never fit the model parameters.
"""
from pathlib import Path
import argparse
import collections
import itertools
import json
import re

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--data', type=Path, default=ROOT / 'arcus_data.json')
parser.add_argument('--verified-observations', type=Path)
args = parser.parse_args()
data = json.loads(args.data.read_text())
records = data['records']
complete = [r for r in records if '?' not in r['morse'] and '?' not in r['visual']]
colors = 'ROYGBIV'

verified = {}
old = json.loads((ROOT / 'recording_validation.json').read_text())
for r in old['checks']:
    if r['visualMatchesTranscript'] and r['morseMatchesTranscript']:
        verified[(r['video'], r['position'])] = (r['morseVerified'], r['visualVerified'])
new = json.loads((ROOT / 'recording2_validation.json').read_text())
for r in new['observations']:
    if r['visual_matches_transcript'] and r['morse_matches_known_transcript'] and '?' not in r['morse_reading']:
        verified[(r['video'], r['position'])] = (r['morse_reading'], r['visual_verified'])
if args.verified_observations:
    extra = json.loads(args.verified_observations.read_text())
    for r in extra:
        if '?' not in r['morse'] and '?' not in r['visual']:
            verified[(r['video'], r['position'])] = (r['morse'], r['visual'])


def tiny(r):
    return {k: r[k] for k in ('video', 'position', 'morse', 'visual')} | {
        'both_values_independently_original_checked':
        verified.get((r['video'], r['position'])) == (r['morse'], r['visual'])
    }


def conflicts(rows, key, target):
    buckets = collections.defaultdict(list)
    for r in rows:
        buckets[key(r)].append(r)
    bad = []
    min_removals = 0
    for k, items in buckets.items():
        counts = collections.Counter(target(r) for r in items)
        min_removals += len(items) - max(counts.values())
        if len(counts) > 1:
            witness = None
            pairs = [(a, b) for a, b in itertools.combinations(items, 2)
                     if target(a) != target(b)]
            # Prefer an already original-checked pair, without discarding other conflicts.
            pairs.sort(key=lambda pair: (
                -sum(tiny(r)['both_values_independently_original_checked'] for r in pair),
                -sum(r['position'] < 6 for r in pair),
                max(r['index'] for r in pair)))
            witness = [tiny(r) for r in pairs[0]]
            bad.append({'key': k, 'different_outputs': len(counts), 'witness': witness})
    bad.sort(key=lambda x: (
        -sum(r['both_values_independently_original_checked'] for r in x['witness']),
        -sum(r['position'] < 6 for r in x['witness']),
        max(r['video'] * 6 + r['position'] for r in x['witness'])))
    return {'distinct_keys': len(buckets), 'contradictory_keys': len(bad),
            'minimum_record_removals_for_function': min_removals,
            'exact_function': not bad, 'conflicts': bad}


title_strings = [r['title'] for r in data['videos']]
title_numbers = [re.fullmatch(r'Arcus Grid (\d{6})', s).group(1)
                 if re.fullmatch(r'Arcus Grid (\d{6})', s) else None for s in title_strings]
metadata = json.loads((ROOT / 'arcus_sourcecheck_verified.json').read_text())
metadata_title_numbers = sorted({int(m.group(1)) for row in metadata
                                 if (m := re.fullmatch(r'Arcus Grid (\d{6})', row['title']))})
title_check = {
    'transcript_title_count': len(title_strings),
    'all_transcript_titles_six_decimal_digits': all(s is not None for s in title_numbers),
    'transcript_sequence_is_000001_through_000096': title_numbers == [f'{n:06d}' for n in range(1, 97)],
    'observed_digits_at_each_decimal_position': [sorted({s[p] for s in title_numbers if s}) for p in range(6)],
    'saved_original_metadata_numbers_with_matching_format': metadata_title_numbers,
    'limit': 'The complete title list initially comes from the transcript. Saved original metadata checks cover only the listed numbers; the new media audit may extend this.',
    'mathematical_information': 'The leading four decimal zero digits are constant over 1..96. Fixed-width formatting preserves decimal ordering under lexical sort. This property does not establish the creator\'s intention or rule out a keyed use of the integer.'
}
new_titles_path = ROOT / 'recording_all_visual_title_alignment_independent.json'
if new_titles_path.exists():
    new_titles = json.loads(new_titles_path.read_text())
    observed_numbers = set()
    literal_checks = []
    for source in new_titles['files']:
        for block in source['blocks']:
            observed_numbers.add(block['video'])
            for sample in block['title_samples']:
                literal_checks.append(sample['literal_number'] == f"{block['video']:06d}")
    title_check['new_media_title_check'] = {
        'source': new_titles_path.name,
        'stage': new_titles['stage'],
        'video_numbers': sorted(observed_numbers),
        'all_96_video_numbers_present': observed_numbers == set(range(1, 97)),
        'literal_title_samples_checked': len(literal_checks),
        'all_assigned_literal_samples_match_six_digits': all(literal_checks),
        'limit': 'Independent title/grid algorithm plus its saved block alignment; this is a title-format check, not a complete audio verification.'
    }
    title_check['limit'] = 'All96 titles are additionally represented in the independently aligned new recording title samples. Saved public metadata covers1..36. Intent behind the six-digit format remains unknown.'

per_video = []
for src, dst in [('morse', 'visual'), ('visual', 'morse')]:
    out = conflicts(complete, lambda r: (r['video'], r[src]), lambda r: r[dst])
    per_video.append({'direction': f'{src}_to_{dst}',
                      'model': 'An arbitrary deterministic table chosen by full video number, fixed within that video; no position or history state.',
                      **out})

digit_models = []
for src, dst in [('morse', 'visual'), ('visual', 'morse')]:
    for direction in (1, -1):
        for offset in range(6):
            def key(r, direction=direction, offset=offset):
                p = r['position'] - 1
                digit_position = (direction * p + offset) % 6
                digit = int(f"{r['video']:06d}"[digit_position])
                return (p, digit, r[src])
            out = conflicts(complete, key, lambda r: r[dst])
            digit_models.append({'direction': f'{src}_to_{dst}',
                                 'digit_alignment_direction': direction,
                                 'digit_alignment_offset': offset,
                                 'model': 'For each of six event positions and its assigned title digit, allow an arbitrary fixed input-to-output table.',
                                 **out})


def enc(s):
    return (ord(s[0]) - 65, int(s[1]) - 1, colors.index(s[2]))


def code(v):
    return (v[0] * 6 + v[1]) * 7 + v[2]


features = [
    ('video_index_zero_based', lambda n: n - 1),
    ('decimal_units_digit', lambda n: n % 10),
    ('decimal_tens_digit', lambda n: n // 10),
    ('six_video_block_zero_based', lambda n: (n - 1) // 6),
    ('twentyfour_video_block_zero_based', lambda n: (n - 1) // 24),
]
translations = []
baselines = []
coefficients = list(itertools.product(range(6), range(6), range(7)))
train_rows = [r for r in complete if r['video'] <= 48]
eval_rows = [r for r in complete if r['video'] > 48]


def translation_fit(src, dst, feature_name, feature, coeff):
    """Normalize only the target then allow an unknown fixed table per position."""
    fit = collections.defaultdict(collections.Counter)
    all_fit = collections.defaultdict(collections.Counter)
    chronological_last = {}
    repeated = correct = 0
    first_conflict = None
    a, b, c = coeff
    pairs = []
    for r in complete:
        x, y, z = enc(r[dst])
        f = feature(r['video'])
        normalized = code(((x - a*f) % 6, (y - b*f) % 6, (z - c*f) % 7))
        key = (r['position'], r[src])
        pairs.append((r, key, normalized))
        if r['video'] <= 48:
            fit[key][normalized] += 1
        all_fit[key][normalized] += 1
        if key in chronological_last:
            repeated += 1
            correct += chronological_last[key][0] == normalized
            if first_conflict is None and chronological_last[key][0] != normalized:
                first_conflict = [tiny(chronological_last[key][1]), tiny(r)]
        chronological_last[key] = (normalized, r)
    # Ties are resolved by the lowest numeric symbol, never by evaluation results.
    table = {k: min(v, key=lambda x: (-v[x], x)) for k, v in fit.items()}
    train_correct = sum(max(v.values()) for v in fit.values())
    eval_known = eval_correct = 0
    for r, k, v in pairs:
        if r['video'] > 48 and k in table:
            eval_known += 1
            eval_correct += table[k] == v
    return {
        'direction': f'{src}_to_{dst}', 'feature': feature_name, 'coefficients': list(coeff),
        'contradictory_keys': sum(len(v) > 1 for v in all_fit.values()),
        'minimum_record_removals_for_function': sum(sum(v.values()) - max(v.values()) for v in all_fit.values()),
        'train_correct_of_287': train_correct, 'train_keys': len(fit),
        'evaluation_correct': eval_correct, 'evaluation_predictable': eval_known,
        'evaluation_total': len(eval_rows),
        'chronological_repeat_predictions_correct': correct,
        'chronological_repeat_predictions_total': repeated,
        'first_conflict': first_conflict,
    }


for src, dst in [('morse', 'visual'), ('visual', 'morse')]:
    baselines.append(translation_fit(src, dst, 'no_shift_baseline', lambda n: 0, (0, 0, 0)))
    for name, f in features:
        for coeff in coefficients:
            translations.append(translation_fit(src, dst, name, f, coeff))

translation_summary = []
for src, dst in [('morse', 'visual'), ('visual', 'morse')]:
    subset = [r for r in translations if r['direction'] == f'{src}_to_{dst}']
    # Freeze the selected model using training fit only, with deterministic tie order.
    best = max(subset, key=lambda r: r['train_correct_of_287'])
    tied = [r for r in subset if r['train_correct_of_287'] == best['train_correct_of_287']]
    translation_summary.append({
        'direction': f'{src}_to_{dst}', 'models': len(subset),
        'exact_models': sum(r['contradictory_keys'] == 0 for r in subset),
        'minimum_contradictory_keys': min(r['contradictory_keys'] for r in subset),
        'training_selected_model': best,
        'number_of_training_ties': len(tied),
        'training_tie_evaluation_correct_range': [min(r['evaluation_correct'] for r in tied), max(r['evaluation_correct'] for r in tied)],
        'exploratory_max_evaluation_correct': max(r['evaluation_correct'] for r in subset),
    })

report = {
    'source': args.data.name,
    'source_csv_sha256': data['sha256'],
    'source_status': ('Community transcript, unchanged. Original media verification is annotated per witness using the final supplied qualified observation list; unverified transcript values remain marked separately.' if args.verified_observations else 'Community transcript, unchanged. Original media verification is annotated per witness; complete new recordings are being audited separately.'),
    'additional_verification_source': args.verified_observations.name if args.verified_observations else None,
    'verified_observations_supplied': len(verified),
    'counts': {'videos': len(data['videos']), 'records': len(records), 'complete_triplets': len(complete)},
    'title_format': title_check,
    'per_video_tables': per_video,
    'six_digit_key_models': digit_models,
    'six_digit_key_summary': {'models': len(digit_models), 'exact_models': sum(r['exact_function'] for r in digit_models),
                              'minimum_contradictory_keys': min(r['contradictory_keys'] for r in digit_models)},
    'index_translation_definition': {
        'formula': 'target_normalized = target - (a*f(video), b*f(video), c*f(video)) modulo (6,6,7); then target_normalized = F_position(input), with six arbitrary fixed tables.',
        'coefficients': 'a,b in 0..5; c in 0..6. Both directions. ROYGBIV=0..6.',
        'features': [name for name, _ in features],
        'numbering_origin': 'Changing n to n-1 for a linear feature adds a constant displacement, absorbed by the unknown tables; it is not an extra model.',
        'training': 'Videos1..48 fit one modal output per input and position; numerical ties choose lowest output code. Parameters selected solely by training correctness; first enumerated winner breaks model ties.',
        'evaluation': 'Videos49..96 use frozen tables. Previously examined data, so this is not a pristine holdout or a significance test. Missing training keys are unpredicted and remain in total denominator.',
        'limit': 'No translation of the input, no arbitrary nonlinear index function, no history state, no number-dependent permutations other than these target translations.'
    },
    'index_translation_summary': translation_summary,
    'index_translation_baselines': baselines,
    'index_translation_models': translations,
    'limitations': [
        'A fixed-width decimal title is not proof of a cipher key or proof that the number is irrelevant.',
        'The within-video contradiction rules out an arbitrary number-selected fixed function only under ordinal pairing and no additional position/history input.',
        'An unrestricted function of video number, position and input can memorize nearly every observation; a fit alone would not reveal a mechanism.',
        'The model family and evaluation records were not untouched by earlier project exploration; no statistical discovery probability is claimed.',
    ]
}
(ROOT / 'arcus_number4_results.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
summary = {k: report[k] for k in ('counts', 'title_format', 'six_digit_key_summary', 'index_translation_summary', 'index_translation_baselines')}
summary['per_video_table_conflicts'] = [{k: row[k] for k in ('direction', 'contradictory_keys', 'conflicts')} for row in per_video]
(ROOT / 'arcus_number4_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
print(json.dumps(summary, ensure_ascii=False, indent=2))
