"""Join independently measured full-series image/audio data without altering source."""
from pathlib import Path
import csv
import hashlib
import json
from collections import Counter

ROOT=Path(__file__).resolve().parent
raw=json.loads((ROOT/'arcus_data.json').read_text())
visual=json.loads((ROOT/'recording_all_visual_analysis.json').read_text())
audio=json.loads((ROOT/'recording_all_audio_analysis.json').read_text())
by_source={(r['video'],r['position']):r for r in raw['records']}
by_audio={b['video']:(f,b) for f in audio['files'] for b in f['blocks'] if b['complete_play']}
records=[]
strict_statuses={'identified','identified_terminal_fragment'}
for v in visual['records']:
    n,p=v['video'],v['position']; f,b=by_audio[n]
    chars=b['characters'][(p-1)*3:p*3]; m=''.join(c['accepted'] for c in chars)
    r=by_source[n,p]
    assert m==b['accepted_triplets'][p-1]
    records.append({'video':n,'title_number':f'{n:06d}','position':p,
        'visual':v['visual'],'morse':m,'morse_character_statuses':[c['status'] for c in chars],
        'morse_evidence_notes':[c['evidence_basis'] for c in chars if c['status']!='identified'],
        'all_characters_identified':'?' not in m,
        'strictly_supported_for_constraint_tests':all(c['status'] in strict_statuses for c in chars),
        'source_visual':r['visual'],'source_morse':r['morse'],
        'visual_matches_source':v['visual']==r['visual'],
        'identified_morse_characters_match_source':all(a==z for a,z in zip(m,r['morse']) if a!='?' and z!='?'),
        'file_index':f['file_index'],'source_filename':f['source_filename'],
        'source_sha256':f['source_sha256'],'play_block':b['block'],
        'image_sample_s':v['sample_center_s'],
        'morse_start_s':chars[0]['observed_region'][0],'morse_end_s':chars[-1]['observed_region'][1]})
records.sort(key=lambda r:(r['video'],r['position']))
assert len(records)==576 and {r['video'] for r in records}==set(range(1,97))
assert all(r['visual_matches_source'] and r['identified_morse_characters_match_source'] for r in records)
strict=[{'video':r['video'],'position':r['position'],'morse':r['morse'],'visual':r['visual']} for r in records if r['strictly_supported_for_constraint_tests']]
summary={'video_count':96,'visual_triplets':576,'visual_matches':576,
    'identified_morse_triplets':sum(r['all_characters_identified'] for r in records),
    'strict_pairs_for_constraint_tests':len(strict),
    'identified_morse_characters':sum(sum(c!='?' for c in r['morse']) for r in records),
    'character_status_counts':dict(Counter(c for r in records for c in r['morse_character_statuses'])),
    'unresolved':[{'video':r['video'],'position':r['position'],'observed':r['morse'],'source':r['source_morse'],'notes':r['morse_evidence_notes']} for r in records if not r['all_characters_identified']],
    'confirmed_transcript_corrections':0,'raw_source_changed':False,
    'raw_source_sha256':hashlib.sha256((ROOT/'arcus_source.csv').read_bytes()).hexdigest(),
    'additional_partial_play':audio['summary']['additional_partial_play']}
out={'summary':summary,'method':'Separate image/audio algorithms followed by transcript comparison; inherited examples and targeted review prevent a claim of complete human blinding.',
    'pairing':'Ordinal image phase and ordinal Morse group; this is a bookkeeping convention, not a proven cryptographic relation.',
    'confidence_limit':'Identified triplets include marked fragments or completion/timing qualifications. Strict constraint list excludes the latter qualifications.',
    'sources':visual['source_files'],'records':records}
(ROOT/'recording_all_validation.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
(ROOT/'recording_all_verified_observations.json').write_text(json.dumps(strict,indent=2)+'\n')
headers=['Videonummer','Position','Bild_Aufnahme','Morse_Aufnahme','Morse_Status','Streng_fuer_Regeltests','Bild_Transkript','Morse_Transkript','Bild_uebereinstimmend','Bekannte_Morsezeichen_uebereinstimmend','Aufnahme','Bildzeit_s','Morsebeginn_s','Morseende_s']
with (ROOT/'Arcus_Originalabgleich_alle_96_Videos.csv').open('w',newline='',encoding='utf-8-sig') as file:
    writer=csv.writer(file);writer.writerow(headers)
    for r in records:
        writer.writerow([r['title_number'],r['position'],r['visual'],r['morse'],' / '.join(r['morse_character_statuses']),r['strictly_supported_for_constraint_tests'],r['source_visual'],r['source_morse'],r['visual_matches_source'],r['identified_morse_characters_match_source'],r['source_filename'],round(r['image_sample_s'],3),round(r['morse_start_s'],3),round(r['morse_end_s'],3)])
print(json.dumps(summary,ensure_ascii=False,indent=2))
