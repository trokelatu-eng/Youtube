"""Join saved signal readings to title IDs and record qualified conclusions.

This stage is explicitly post-comparison. It retains the pre-comparison raw
candidate file and explains signal-model review decisions without rewriting
the source transcription. Timing anomalies are measured, not interpreted as
messages or assigned causes.
"""
from pathlib import Path
from datetime import datetime, timezone
import csv, json, subprocess
import numpy as np
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
raw=json.loads((ROOT/'recording_all_audio_independent.json').read_text())
other=json.loads((ROOT/'recording_all_audio_work/threshold15_independent.json').read_text())
titles=json.loads((ROOT/'recording_all_visual_title_alignment_independent.json').read_text())
refinement=json.loads((ROOT/'recording_all_audio_refinement.json').read_text())
source=json.loads((ROOT/'arcus_data.json').read_text())
byvideo={v['video']:v for v in source['videos']}
codes=dict(zip('ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789',
 ['.-','-...','-.-.','-..','.','..-.','--.','....','..','.---','-.-','.-..','--','-.','---','.--.','--.-','.-.','...','-','..-','...-','.--','-..-','-.--','--..','-----','.----','..---','...--','....-','.....','-....','--...','---..','----.']))
length={c:sum(1 if q=='.' else 3 for q in code)+len(code)-1 for c,code in codes.items()}
review={(r['video'],r['character_index']):r for r in refinement['results']}
overrides={(21,3):'B',(40,6):'B',(44,3):'B',(77,9):'B',(95,17):'2'}
unresolved_ends={
 2:'The third tone is cut short; G/O both fit the received two-dash prefix.',
 27:'Only one dot-sized tone is received. I/R/V share a first-dot prefix; a clipped first dash is not excluded. No color assignment.',
 54:'The terminal sequence is incomplete; B is favored by the rectangular prefix model, but a clipped longer third pulse (including Y) is not securely excluded.',
 71:'The final tone stops abruptly near the common truncation length. G/O prefix alternatives are threshold-sensitive.',
 72:'Two dot-like tones reach the common truncation length. I is a full-character fit, but an interrupted longer color is not securely excluded.',
 93:'The final tone has a distorted short tail near the clipping boundary. G/O cannot be separated confidently.'}
regular_endpoint_reviews={24:'I',56:'G',57:'I',77:'I',86:'G',92:'I'}

def timing(chars,accepted,video):
 counters=[0]
 for i,c in enumerate(accepted[:-1]):
  assert c in length
  counters.append(counters[-1]+length[c]+(7 if (i+1)%3==0 else 3))
 counters=np.array(counters,dtype=float)
 notes=[]
 if video==69:
  counters[15:]+=4
  notes.append('Four extra units after character15 are directly supported by the long measured gap; included in timing counters.')
 fit_n=16 if video==56 else 17 if video==95 else 18
 if video==56:notes.append('Fit uses character starts1..16. Starts17/18 occur about24ms early; no exact deletion unit is imposed.')
 if video==95:notes.append('Fit uses character starts1..17. Character18 occurs about20ms early after distorted character17; no uniform local clock is imposed there.')
 starts=np.array([c['observed_region'][0] for c in chars])
 fit=least_squares(lambda p:starts[:fit_n]-p[0]-p[1]*counters[:fit_n],[starts[0],.024],loss='soft_l1',f_scale=.002)
 residual=starts-fit.x[0]-fit.x[1]*counters
 gaps=[]
 for i in range(17):
  duration=chars[i+1]['observed_region'][0]-chars[i]['observed_region'][1]
  gaps.append({'after_character':i+1,'gap_s':duration,'units_of_fitted_clock':float(duration/fit.x[1]),'nominal_units':7 if (i+1)%3==0 else 3})
 return {'unit_s':float(fit.x[1]),'origin_s':float(fit.x[0]),'fit_character_starts':fit_n,
         'rms_residual_ms_on_fit':float(np.sqrt(np.mean(residual[:fit_n]**2))*1000),
         'all_start_residuals_ms':(residual*1000).tolist(),'character_start_units':counters.tolist(),
         'observed_gaps':gaps,'notes':notes}

files=[];character_rows=[];video_rows=[];all_unknown=[];qualifications=[];threshold_differences=[]
for f,v,g in zip(raw['files'],titles['files'],other['files']):
 assert f['source_filename']==v['source_filename']==g['source_filename']
 pcm=subprocess.run(['ffmpeg','-v','error','-i',str(ROOT/'upload'/f['source_filename']),'-vn','-ar','44100','-ac','1','-f','f32le','-'],capture_output=True,check=True).stdout
 signal=np.frombuffer(pcm,'<f4')
 out={'file_index':f['file_index'],'source_filename':f['source_filename'],'source_sha256':f['source_sha256'],
      'segmentation_robustness':f['segmentation_robustness'],'blocks':[]}
 for b,m,z in zip(f['blocks'],v['blocks'],g['blocks']):
  assert b['block']==m['block']==z['block']
  video=m['video'];accepted=list(b['initial_text']);full=b['complete_play_candidate'];decisions=[]
  if b['initial_text']!=z['initial_text']:
   threshold_differences.append({'video':video,'block':b['block'],'at_12pct':b['initial_text'],'at_15pct':z['initial_text']})
  if full:
   for (vid,idx),char in overrides.items():
    if video==vid:
     prior=accepted[idx-1];accepted[idx-1]=char
     decisions.append({'character':idx,'initial_rectangular_candidate':prior,'accepted':char,
       'basis':'All-alphabet smoothed energy model plus received pulse morphology; fits no expected transcript text.' if char=='B' else 'Two short and three long tone regions support2 in the row-digit alphabet; local timing is distorted, and unrestricted J also fits partially.'})
   if video in regular_endpoint_reviews:
    accepted[-1]=regular_endpoint_reviews[video]
    decisions.append({'character':18,'accepted':accepted[-1],'basis':'A complete-looking Morse form with its final tone returning to silence before the common truncation region. The purely right-censored alternative is retained separately; classification assumes ordinary Morse completion rather than an arbitrary earlier source cut.'})
   if video in unresolved_ends:
    accepted[-1]='?';decisions.append({'character':18,'accepted':'?','basis':unresolved_ends[video]})
    all_unknown.append(video)
  text=''.join(accepted)
  fit=timing(b['characters'],accepted,video) if full else None
  chars=[]
  for i,(c,ch) in enumerate(zip(b['characters'],accepted),1):
   final=i==len(b['characters']);status='identified'
   basis='Signal-driven full-alphabet rectangular template agrees with the role alphabet.'
   if c['unrestricted_best'] and c['role_best'] and c['unrestricted_best'][0]['char']!=c['role_best'][0]['char']:
    basis='Role-alphabet rectangular candidate; inspected with the targeted smooth-envelope alternative where nonterminal.'
   if (video,i) in review:
    basis='Rectangular and targeted smooth-envelope diagnostics, with manual inspection of flagged forms. Candidate lists retained.'
   if (video,i)==(71,12):basis='Three long regions at the block clock support O. A much faster19.4ms Y model can fit waveform modulation but conflicts with the independently measured23.66ms character clock; O retained.'
   if (video,i)==(95,17):status='identified_with_timing_distortion'
   if ch=='?':status='unresolved_terminal_fragment';basis=unresolved_ends.get(video,'Incomplete fragment.')
   if not full and final:status='identified_from_restricted_prefix';basis='Partial row digit: an initial dash selects6 among1..6; the remaining digit is not received.'
   endpoint_shortfall=None
   if full and final and ch!='?':
    endpoint_shortfall=c['observed_region'][0]+.003+length[ch]*fit['unit_s']-c['observed_region'][1]
    if endpoint_shortfall>.006:
     status='identified_terminal_fragment';basis='Color identifiable from received prefix despite a shortened modeled ending; ordinary block clock used only to describe shortfall.'
   if video in regular_endpoint_reviews and final:status='identified_complete_form_with_cut_assumption';basis=decisions[-1]['basis']
   row={'video':video,'file_index':f['file_index'],'source_block':b['block'],'character':i,
        'position':(i-1)//3+1,'role':('column','row','color')[(i-1)%3],
        'accepted':ch,'code':codes.get(ch),'status':status,'observed_region':c['observed_region'],
        'evidence_basis':basis,'endpoint_shortfall_s':endpoint_shortfall}
   chars.append(row)
   character_rows.append({k:vv for k,vv in row.items() if k not in ['observed_region','code'] }|{'code':codes.get(ch),'start_s':c['observed_region'][0],'end_s':c['observed_region'][1]})
  comparison=None
  if full:
   expected=byvideo[video]['fullMorse']
   mismatches=[{'character':i+1,'accepted':a,'transcript':e} for i,(a,e) in enumerate(zip(text,expected)) if a!='?' and e!='?' and a!=e]
   comparison={'transcript':expected,'accepted_known_characters_match':not mismatches,'mismatches':mismatches,
               'unverified_transcript_characters':[{'character':i+1,'transcript':e} for i,(a,e) in enumerate(zip(text,expected)) if a=='?']}
   assert not mismatches
  audio_a,audio_z=b['audio_region_s'];wave=signal[int(audio_a*44100):int(audio_z*44100)].astype(float)
  spectrum=abs(np.fft.rfft(wave*np.hanning(len(wave))))**2;frequencies=np.fft.rfftfreq(len(wave),1/44100)
  carrier={'peak_hz':float(frequencies[int(np.argmax(spectrum))]),
           'energy_fraction_900_1100hz':float(spectrum[(frequencies>=900)&(frequencies<=1100)].sum()/spectrum.sum()),
           'analysis_sample_rate_hz':44100,'window':'Hann over audible block',
           'limit':'FFT maxima are affected by modulation/time processing and are not evidence of discrete frequency-coded symbols.'}
  row={'video':video,'block':b['block'],'complete_play':full,'audio_region_s':b['audio_region_s'],
       'character_regions':len(b['characters']),'accepted_text':text,
       'accepted_triplets':[text[i:i+3] for i in range(0,len(text),3)],
       'initial_rectangular_text':b['initial_text'],'strict_right_censored_text':b['initial_text'] if b['initial_text']==z['initial_text'] else b['initial_text'][:-1]+'?',
       'review_decisions':decisions,'characters':chars,'timing':fit,'carrier':carrier,
       'onset_lattice_without_decoding':b['onset_lattice'],'transcript_comparison_after_decoding':comparison}
  out['blocks'].append(row)
  if full:video_rows.append({'video':video,'file_index':f['file_index'],'source_block':b['block'],'morse':text,
      'unit_ms':fit['unit_s']*1000,'fit_rms_ms':fit['rms_residual_ms_on_fit'],
      'audio_start_s':b['audio_region_s'][0],'audio_end_s':b['audio_region_s'][1],
      'unresolved_color':video in unresolved_ends,'transcript_known_match':not comparison['mismatches']})
 files.append(out)

complete=[b for f in files for b in f['blocks'] if b['complete_play']]
assert len(complete)==96 and sorted(b['video'] for b in complete)==list(range(1,97))
known=sum(c['accepted']!='?' for b in complete for c in b['characters'])
summary={'complete_video_plays':96,'additional_partial_play':{'video':59,'file_index':4,'block':13,'accepted_restricted_prefix':'F6','qualification':'Only F and the beginning of6; not an extra complete video.'},
 'character_regions_in_complete_plays':1728,'identified_characters_in_complete_plays':known,
 'unresolved_terminal_color_videos':all_unknown,'identified_triplets':sum('?' not in triplet for b in complete for triplet in b['accepted_triplets']),
 'confirmed_transcript_corrections':0,'raw_transcript_changed':False,
 'caution':'Identified does not mean every final tone is complete. End fragments, ordinary-completion assumptions, and timing distortion are marked per character.'}
report={'stage':'Final qualified full audio audit; source transcript is compared after saved signal-only decoding.',
 'saved_utc':datetime.now(timezone.utc).isoformat(),'precomparison_decode_saved_utc':raw['saved_utc'],
 'precomparison_file':'recording_all_audio_independent.json','title_mapping_file':'recording_all_visual_title_alignment_independent.json',
 'human_blinding_limit':raw['human_blinding_limit'],'summary':summary,
 'threshold_text_differences':threshold_differences,'files':files,
 'limitations':['Screen-recorded, processed audio; source creation, playback and recording effects cannot be separated.',
  'Template scores are not calibrated probabilities. Complete-looking I/G endings before the common clipping region use ordinary Morse completion; arbitrary earlier source truncation remains logically possible.',
  'The candidate list from a right-censored model is not automatically an accepted final color.',
  'Audio identities use independently read visible titles, not an assumed sequence.',
  'Video28 final G is supported by a complete-looking third dot; a source cut chosen exactly at that dot boundary is not mathematically excluded. Prefer nonterminal repeated-input witnesses for strict cryptographic exclusions.']}
(ROOT/'recording_all_audio_analysis.json').write_text(json.dumps(report,indent=2)+'\n')
for name,rows in [('recording_all_audio_character_timings.tsv',character_rows),('recording_all_audio_video_summary.tsv',video_rows)]:
 with (ROOT/name).open('w',newline='') as fp:
  w=csv.DictWriter(fp,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)

# Only numerical signal plots, never full phone-interface screenshots.
fig,axes=plt.subplots(6,1,figsize=(17,12))
for ax,f in zip(axes,files):
 env=np.load(ROOT/'recording_all_audio_work'/f"file{f['file_index']}.npz")['env'];tt=np.arange(len(env))/1000
 ax.plot(tt[::10],env[::10],lw=.6,color='#334e68')
 for b in f['blocks']:
  a,z=b['audio_region_s'];ax.axvspan(a,z,color='#3a86ff',alpha=.06);ax.text((a+z)/2,.72,str(b['video']),ha='center',fontsize=8)
 ax.set_ylim(0,.82);ax.set_title(f['source_filename']);ax.set_ylabel('RMS')
axes[-1].set_xlabel('Recording time / s');fig.tight_layout();fig.savefig(ROOT/'recording_all_audio_overview.png',dpi=150);plt.close(fig)

fig,axes=plt.subplots(2,3,figsize=(15,7))
for ax,video in zip(axes.ravel(),all_unknown):
 f,b=next((f,b) for f in files for b in f['blocks'] if b['complete_play'] and b['video']==video)
 c=b['characters'][-1];a,z=c['observed_region'];env=np.load(ROOT/'recording_all_audio_work'/f"file{f['file_index']}.npz")['env']
 lo=int((a-.035)*1000);hi=int((z+.065)*1000);ax.plot(np.arange(lo,hi)-a*1000,env[lo:hi]);ax.axvline((z-a)*1000,color='#d1495b',alpha=.5)
 ax.set_title(f'Video {video}: unresolved final color');ax.set_xlabel('ms from final region start');ax.set_ylabel('RMS')
fig.tight_layout();fig.savefig(ROOT/'recording_all_audio_unresolved_tails.png',dpi=170);plt.close(fig)

fig,axes=plt.subplots(5,1,figsize=(14,11))
for ax,(video,index) in zip(axes,[(21,3),(40,6),(44,3),(77,9),(95,17)]):
 result=review[(video,index)];f,b=next((f,b) for f in files for b in f['blocks'] if b['complete_play'] and b['video']==video)
 a,z=result['observed_region'];lo=int((a-.035)*1000);hi=int((z+.040)*1000);tt=np.arange(lo,hi)/1000
 env=np.load(ROOT/'recording_all_audio_work'/f"file{f['file_index']}.npz")['env'][lo:hi].astype(float)
 ax.plot((tt-a)*1000,env,color='#253746',label='Measured RMS',lw=1.5)
 selected=overrides[(video,index)];alternative='G' if selected=='B' else '3'
 for char,color in [(selected,'#2374ab'),(alternative,'#e08e45')]:
  fit=next(q for q in result['role_best'] if q['char']==char)
  pred=np.zeros(len(tt));pos=0
  for symbol in fit['code']:
   width=1 if symbol=='.' else 3
   pred+=((tt>=fit['start_s']+pos*fit['unit_s'])&(tt<fit['start_s']+(pos+width)*fit['unit_s']))
   pos+=width+1
  if fit['smooth_energy_sigma_ms']:
   pred=np.sqrt(gaussian_filter1d(pred,sigma=fit['smooth_energy_sigma_ms'],mode='constant'))
  pred*=fit['amplitude']*max(env)
  ax.plot((tt-a)*1000,pred,color=color,alpha=.8,label=f'{char} {fit["code"]}, cost={fit["cost"]:.4f}')
 ax.set_title(f'Video {video}, character {index}: reviewed {selected}'+(' (row alphabet; timing distorted)' if video==95 else ''))
 ax.set_ylabel('RMS');ax.legend(fontsize=8,loc='upper right')
axes[-1].set_xlabel('ms from character region start');fig.tight_layout();fig.savefig(ROOT/'recording_all_audio_model_review.png',dpi=170);plt.close(fig)
print(json.dumps(summary,indent=2))
