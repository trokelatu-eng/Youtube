#!/usr/bin/env python3
"""Independent static timing audit. No media download and no new decoding.
Uses saved original-player metadata and the prior measured1/7 audio analysis.
"""
import hashlib,json,pathlib,re
P=pathlib.Path(__file__).resolve().parent
D=json.loads((P/'arcus_data.json').read_text());R=D['records'];C='ROYGBIV'
M={'A':'.-','B':'-...','C':'-.-.','D':'-..','E':'.','F':'..-.',
   '1':'.----','2':'..---','3':'...--','4':'....-','5':'.....','6':'-....',
   'R':'.-.','O':'---','Y':'-.--','G':'--.','I':'..','V':'...-'}
def timeline(s):
    t=0;chars=[]
    for i,c in enumerate(s):
        code=M[c];start=t;pulses=[]
        for j,z in enumerate(code):
            length=1 if z=='.' else 3
            pulses.append({'symbol':z,'start_unit':t,'end_unit':t+length});t+=length
            if j<len(code)-1:t+=1
        chars.append({'character':c,'code':code,'start_unit':start,'end_unit':t,'pulses':pulses})
        if i<len(s)-1:t+=7 if i%3==2 else 3
    return {'units':t,'ms_at_24ms':24*t,'characters':chars}
all_videos=[]
for v in range(1,97):
    rr=[r for r in R if r['video']==v];s=''.join(r['morse'] for r in rr)
    variants={color:timeline(s.replace('?',color)) for color in (C if '?' in s else ['known'])}
    all_videos.append({'video':v,'triplets':[r['morse'] for r in rr],
        'variants':{k:{j:z for j,z in t.items() if j!='characters'} for k,t in variants.items()}})
selected=[]
cachepath=P/'arcus_state3_morse_duration_audit_results.json'
cache={x['video']:x for x in json.loads(cachepath.read_text()).get('selected_original_metadata',[])} if cachepath.exists() else {}
files={1:'arcus_sourcecheck_first.html',7:'arcus_sourcecheck_007.html',
       20:'arcus_sourcecheck_sheet020.html',27:'arcus_sourcecheck_027.html'}
for v,name in files.items():
    p=P/name
    if p.exists():
        t=p.read_text();m=re.search(r'(?:var\s+)?ytInitialPlayerResponse\s*=\s*',t)
        if not m:raise RuntimeError('No saved player assignment: '+name)
        raw,end=json.JSONDecoder().raw_decode(t[m.end():]);vd=raw['videoDetails'];sd=raw.get('streamingData',{})
        formats=[{k:x[k] for k in ('itag','mimeType','approxDurationMs') if k in x}
                 for group in ('formats','adaptiveFormats') for x in sd.get(group,[])]
        sourcehash=hashlib.sha256(p.read_bytes()).hexdigest()
    else:
        # Portable archive omits raw player pages. Recompute the timing from
        # previously extracted safe metadata, without pretending to reverify it.
        x=cache[v];vd={'title':x['title'],'videoId':x['video_id'],'lengthSeconds':x['lengthSeconds']}
        formats=x['formats'];sourcehash=x['raw_page_sha256']
    assert vd['title'].endswith(str(v).zfill(6))
    rr=[r for r in R if r['video']==v];s=''.join(r['morse'] for r in rr)
    variants={color:timeline(s.replace('?',color)) for color in (C if '?' in s else ['known'])}
    audio_ms=max(int(f['approxDurationMs']) for f in formats if f['mimeType'].startswith('audio/'))
    selected.append({'video':v,'video_id':vd['videoId'],'url':'https://www.youtube.com/watch?v='+vd['videoId'],
      'saved_source':name,'raw_page_sha256':sourcehash,'raw_source_rechecked_this_run':p.exists(),
      'raw_page_included':False,'title':vd['title'],'lengthSeconds':vd['lengthSeconds'],
      'formats':formats,'maximum_saved_audio_duration_ms':audio_ms,
      'variants':{color:{**tl,'maximum_unit_ms_to_fit_without_leading_silence':audio_ms/tl['units']}
                  for color,tl in variants.items()}})
audio=json.loads((P/'recording_audio_analysis.json').read_text())
calibration=[]
for v,b in zip((1,7),audio['blocks']):
    u=all_videos[v-1]['variants']['known']['units'];observed=(b['end_s']-b['start_s'])*1000
    calibration.append({'video':v,'units':u,'observed_first_pulse_to_last_end_ms':observed,
       'predicted_at24ms':u*24,'difference_ms':observed-u*24,
       'independently_fitted_unit_ms':1000*b['unit_s_fit_excluding_first_transient']})
known=[x['variants']['known']['units'] for x in all_videos if 'known' in x['variants']]
out={'source_sha256':D['sha256'],'formula':'Sum(dot=1,dash=3,intra-character silence=1) plus12 character gaps*3 and5 triplet gaps*7 =71 outer-gap units; no leading or trailing silence.',
 'calibration':calibration,'selected_original_metadata':selected,
 'known_video_count':len(known),'known_unit_min_max':[min(known),max(known)],
 'all_video_unit_counts':all_videos,
 'conditional_conclusion':'At the same24ms unit and3/7 gap spacing measured in recordings1/7, transcripts20 and27 do not fit even the longest saved approximate audio durations, with zero leading silence. This is a targeted inconsistency in assumptions, not proof of a transcript error or clipped source.',
 'alternatives':['Different actual tempo or playback speed in the recordings versus these videos.','Different inter-character or inter-triplet spacing.','A mistaken transcript symbol.','A cropped final audio segment.','Approximate duration metadata differs from actual decodable media duration.'],
 'next_check':'Original audio of20 and27 at normal speed, including beginning and full end; estimate dot unit and3/7 spacing before attempting final-color recovery. Under fixed24ms spacing, V27 final color would begin at6336ms and is absent from a6153ms clip; do not promise recovery from silence.'}
(P/'arcus_state3_morse_duration_audit_results.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({'calibration':calibration,'known_unit_min_max':[min(known),max(known)],
 'first_videos_above6121ms':[x['video'] for x in all_videos if 'known' in x['variants'] and x['variants']['known']['ms_at_24ms']>6121][:12],
 'selected':[{'video':x['video'],'audio_max_ms':x['maximum_saved_audio_duration_ms'],
             'variants':{k:{j:v for j,v in z.items() if j!='characters'} for k,z in x['variants'].items()}}
             for x in selected]},indent=2))
