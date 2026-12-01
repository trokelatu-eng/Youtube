import json, subprocess, sys
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.ndimage import uniform_filter1d
from scipy.signal import periodogram
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

base=Path(__file__).resolve().parent
source=Path(sys.argv[1]) if len(sys.argv)>1 else base/'upload'/'ScreenRecording_11-30-2026 19-55-19_1.mp4'
if not (base/'recording_audio_mono.wav').exists():
 subprocess.run(['ffmpeg','-v','error','-i',str(source),'-vn','-ac','1','-ar','44100','-c:a','pcm_s16le',str(base/'recording_audio_mono.wav')],check=True)
fs,x=wavfile.read(base/'recording_audio_mono.wav')
x=x.astype(float)/32768
r=np.sqrt(uniform_filter1d(x*x,size=221))
morse={'.-':'A','-...':'B','-.-.':'C','-..':'D','.':'E','..-.':'F','--.':'G','....':'H','..':'I','.---':'J','-.-':'K','.-..':'L','--':'M','-.':'N','---':'O','.--.':'P','--.-':'Q','.-.':'R','...':'S','-':'T','..-':'U','...-':'V','.--':'W','-..-':'X','-.--':'Y','--..':'Z','-----':'0','.----':'1','..---':'2','...--':'3','....-':'4','.....':'5','-....':'6','--...':'7','---..':'8','----.':'9'}

def detect(threshold):
 m=r>threshold
 d=np.diff(np.r_[False,m,False].astype(int))
 return [(int(s),int(e)) for s,e in zip(np.flatnonzero(d==1),np.flatnonzero(d==-1)) if (e-s)/fs>.008]

coarse=detect(.03)
pulses=[]
for i,(s,e) in enumerate(coarse):
 a=max(0,s-200); b=min(len(r),e+200)
 peak=float(np.quantile(r[s:e],.9))
 d=np.diff(np.r_[False,r[a:b]>peak/2,False].astype(int))
 ss=np.flatnonzero(d==1)+a; ee=np.flatnonzero(d==-1)+a
 k=np.argmax(ee-ss); s2=int(ss[k]); e2=int(ee[k]); length=(e2-s2)/fs
 pulses.append({'index':i+1,'start_s':s2/fs,'end_s':e2/fs,'duration_s':length,'symbol':'.' if length<.05 else '-','rms_amplitude':peak})

characters=[]
char=[]
for i,p in enumerate(pulses):
 char.append(p)
 gap=pulses[i+1]['start_s']-p['end_s'] if i<len(pulses)-1 else len(x)/fs-p['end_s']
 p['gap_after_s']=gap
 if gap>.045 or i==len(pulses)-1:
  code=''.join(v['symbol'] for v in char)
  characters.append({'code':code,'decoded':morse.get(code,'?'),'start_s':char[0]['start_s'],'end_s':char[-1]['end_s'],'pulse_indices':[v['index'] for v in char],'gap_after_s':gap})
  char=[]

groups=[]; group=[]
for c in characters:
 group.append(c)
 if c['gap_after_s']>.12:
  groups.append({'text':''.join(v['decoded'] for v in group),'morse':' / '.join(v['code'] for v in group),'start_s':group[0]['start_s'],'end_s':group[-1]['end_s'],'characters':group,'gap_after_s':c['gap_after_s']})
  group=[]
blocks=[]; block=[]
for g in groups:
 block.append(g)
 if g['gap_after_s']>1:
  ps=[p for p in pulses if g['end_s']>=p['end_s'] and p['start_s']>=block[0]['start_s']]
  units=[0]
  for p in ps[:-1]:
   duration=1 if p['symbol']=='.' else 3
   gap=1 if p['gap_after_s']<.045 else (3 if p['gap_after_s']<.12 else 7)
   units.append(units[-1]+duration+gap)
  slope,intercept=np.polyfit(units[1:],[p['start_s'] for p in ps[1:]],1)
  residual=np.asarray([p['start_s'] for p in ps])-np.asarray(units)*slope-intercept
  b={'text':' / '.join(v['text'] for v in block),'start_s':block[0]['start_s'],'end_s':g['end_s'],'groups':block,'pulse_count':len(ps),'unit_s_fit_excluding_first_transient':float(slope),'onset_fit_max_residual_excluding_first_ms':float(max(abs(residual[1:]))*1000),'onset_first_residual_ms':float(residual[0]*1000)}
  blocks.append(b); block=[]

threshold_robustness=[]
for threshold in [.005,.01,.02,.03,.04,.05,.06,.07,.08]:
 seg=detect(threshold); syms=['.' if (e-s)/fs<.05 else '-' for s,e in seg]
 threshold_robustness.append({'threshold_rms':threshold,'pulse_count':len(seg),'identical_symbol_sequence':syms==[p['symbol'] for p in pulses]})

gaps=[p['gap_after_s'] for p in pulses if p['gap_after_s']<1]
f,P=periodogram(x,fs,nfft=1048576)
i=int(np.argmax(P)); peak_frequency=float(f[i])
result={'source_file':'upload/ScreenRecording_11-30-2026 19-55-19_1.mp4','sample_rate_hz':fs,'wave_duration_s':len(x)/fs,'dominant_frequency_hz':peak_frequency,'pulse_count':len(pulses),'dot_duration_median_s':float(np.median([p['duration_s'] for p in pulses if p['symbol']=='.'])),'dash_duration_median_s':float(np.median([p['duration_s'] for p in pulses if p['symbol']=='-'])),'intra_character_gap_median_s':float(np.median([g for g in gaps if g<.045])),'inter_character_gap_median_s':float(np.median([g for g in gaps if .045<g<.12])),'inter_group_gap_median_s':float(np.median([g for g in gaps if .12<g<1])),'threshold_robustness':threshold_robustness,'blocks':blocks,'pulses':pulses}
(base/'recording_audio_analysis.json').write_text(json.dumps(result,indent=2))
with (base/'recording_audio_character_timings.tsv').open('w') as f:
 f.write('block\tgroup\ttext\tcharacter\tmorse\tstart_s\tend_s\n')
 for bi,b in enumerate(blocks,1):
  for gi,g in enumerate(b['groups'],1):
   for c in g['characters']: f.write(f"{bi}\t{gi}\t{g['text']}\t{c['decoded']}\t{c['code']}\t{c['start_s']:.6f}\t{c['end_s']:.6f}\n")

fig,axes=plt.subplots(3,1,figsize=(15,8.5),gridspec_kw={'height_ratios':[1,1.3,1.3]},constrained_layout=True)
axes[0].plot(np.arange(len(r))[::44]/fs,r[::44],lw=.6,color='#13486a')
axes[0].set_xlim(0,len(x)/fs); axes[0].set_title('Screen recording: actual audio envelope and independent Morse decode',loc='left',fontweight='bold')
axes[0].set_ylabel('RMS amplitude')
for ax,block in zip(axes[1:],blocks):
 a=max(0,block['start_s']-.1); b=block['end_s']+.15; ix=np.arange(int(a*fs),int(b*fs),10)
 ax.plot(ix/fs,r[ix],lw=.8,color='#13486a'); ax.set_xlim(a,b); ax.set_ylim(0,.35)
 for group in block['groups']:
  ax.axvspan(group['start_s'],group['end_s'],alpha=.07,color='#1d8a99')
  ax.text((group['start_s']+group['end_s'])/2,.295,group['text'],ha='center',va='center',fontweight='bold')
  for char in group['characters']:
   ax.text((char['start_s']+char['end_s'])/2,.247,char['code'],ha='center',va='center',fontsize=8,fontfamily='monospace')
 ax.set_ylabel('RMS amplitude'); ax.set_xlabel('Recording-relative time (seconds)')
for ax in axes: ax.spines[['top','right']].set_visible(False); ax.grid(axis='x',alpha=.15)
fig.savefig(base/'recording_audio_waveform.png',dpi=180)
print(json.dumps({k:v for k,v in result.items() if k not in ['blocks','pulses']},indent=2))
for bi,b in enumerate(blocks,1):
 print('\nBLOCK',bi, b['text'], f"start {b['start_s']:.6f}, end {b['end_s']:.6f}, unit {b['unit_s_fit_excluding_first_transient']:.9f}, max residual {b['onset_fit_max_residual_excluding_first_ms']:.4f}ms, first residual {b['onset_first_residual_ms']:.4f}ms")
 for g in b['groups']:
  print(f" {g['start_s']:.3f}–{g['end_s']:.3f}: {g['text']}  {g['morse']}")
  for c in g['characters']: print(f"    {c['start_s']:.3f}–{c['end_s']:.3f}: {c['decoded']} {c['code']}")
