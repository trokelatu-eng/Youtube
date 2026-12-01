"""Combine independently saved image/audio readings; preserve missing colour."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
raw = json.loads((ROOT / 'arcus_data.json').read_text())
visual = json.loads((ROOT / 'recording2_visual_events.json').read_text())
audio = json.loads((ROOT / 'recording2_audio_template_independent.json').read_text())
old = json.loads((ROOT / 'recording_validation.json').read_text())
observations = []
for block, video in zip(audio['independent_conclusions'], [20, 27]):
    assert block['block'] == (1 if video == 20 else 2)
    for position, morse in enumerate(block['triplets'], 1):
        v = next(x for x in visual['events'] if x['video'] == video and x['position'] == position)
        source = next(x for x in raw['records'] if x['video'] == video and x['position'] == position)
        status = 'readable_with_truncated_final_dash' if (video, position) == (20, 6) else ('prefix_only_final_colour_unknown' if '?' in morse else 'complete')
        observations.append({
            'video': video, 'position': position,
            'visual_verified': v['symbol'], 'morse_reading': morse,
            'morse_verified_prefix': morse.split('?')[0],
            'all_three_morse_characters_identified': '?' not in morse,
            'morse_signal_status': status,
            'visual_matches_transcript': v['symbol'] == source['visual'],
            'morse_matches_known_transcript': all(a == b for a,b in zip(morse,source['morse']) if a != '?' and b != '?'),
            'visual_observed_seconds': [v['first_visible_sample_s'],v['last_visible_sample_s']],
        })
assert len(observations) == 12
assert all(x['visual_matches_transcript'] and x['morse_matches_known_transcript'] for x in observations)
a = next(x for x in old['checks'] if x['video'] == 1 and x['position'] == 3)
b = next(x for x in observations if x['video'] == 20 and x['position'] == 3)
assert a['morseVerified'] == b['morse_reading'] == 'E3O'
assert a['visualVerified'] != b['visual_verified']
out = {
    'source_filename':visual['source_filename'], 'source_sha256':visual['source_sha256'],
    'videos_confirmed_by_visible_title_and_url':[20,27],
    'pairing':'Ordinal image phase and ordinal Morse group within each video. This records the observed order, not proof of the intended cryptographic relationship.',
    'independent_audio_precomparison_record':'recording2_audio_template_independent.json',
    'observations': observations,
    'result':{'visual_symbols_verified':12,'morse_triplets_identified':11,'additional_verified_morse_prefix':'B6',
              'unknown_final_morse_colour_preserved':True,'raw_transcript_changed':False,
              'fully_received_morse_characters':34,'additional_identified_truncated_character':'Y in video20 position6',
              'unidentified_morse_characters':1},
    'new_verified_fixed_phase_function_counterexample':{
        'assumption':'At each ordinal phase p, the visible triplet is a fixed deterministic function of the Morse triplet, shared by every video, with no additional state.',
        'first':{'video':1,'position':3,'morse':a['morseVerified'],'visual':a['visualVerified'],'evidence':'recording_validation.json'},
        'second':{'video':20,'position':3,'morse':b['morse_reading'],'visual':b['visual_verified'],'evidence':'this recording'},
        'conclusion':'Same input E3O at phase3 has two different outputs F2B and B5B; this direct fixed phase-conditioned function is impossible for the verified observations.',
        'limit':'Other alignment, hidden state, changing tables and a different role for the two channels are not excluded.'},
}
(ROOT / 'recording2_validation.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({'result':out['result'],'counterexample':out['new_verified_fixed_phase_function_counterexample']},indent=2))
