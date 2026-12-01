"""Independent terminal-signal audit of the second user screen recording.

No transcript is used to classify terminal fragments. Numerical signal views
are safe to archive; the original recording remains a separate user upload.
"""
from pathlib import Path
import hashlib
import json
import subprocess
import sys

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import stft
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
source = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'upload'/'ScreenRecording_11-30-2026 22-00-17_1.mp4'
rate = 44100
raw = subprocess.run(['ffmpeg','-v','error','-i',str(source),'-vn','-ar',str(rate),'-ac','2','-f','f32le','-'],check=True,stdout=subprocess.PIPE).stdout
stereo = np.frombuffer(raw,dtype='<f4').reshape(-1,2).astype(float)
x=stereo.mean(axis=1)
t=np.arange(len(x))/rate
rms=np.sqrt(np.maximum(0.,uniform_filter1d(x*x,size=45)))

def spectrum_window(a,b):
    q=x[int(a*rate):int(b*rate)]
    q=q-q.mean()
    tt=np.arange(len(q))/rate
    best=None
    for f in np.arange(850.,1151.,1.):
        z=np.stack([np.sin(2*np.pi*f*tt),np.cos(2*np.pi*f*tt)],axis=1)
        co=np.linalg.lstsq(z,q,rcond=None)[0]
        fit=z@co
        explained=float(1-np.sum((q-fit)**2)/np.sum(q*q)) if np.sum(q*q)>0 else 0.
        if best is None or explained>best['fraction_energy_explained_by_sine']:
            best={'best_sine_frequency_hz':float(f),'sine_amplitude':float(np.linalg.norm(co)),
                  'fraction_energy_explained_by_sine':explained}
    corr=float(np.corrcoef(stereo[int(a*rate):int(b*rate)].T)[0,1])
    return {'window_s':[a,b],'rms':float(np.sqrt(np.mean(q*q))), 'peak_abs':float(np.max(abs(q))),
            'stereo_correlation':corr,**best}

windows={
 'first_last_fragment':(9.445,9.480),
 'first_prior_dash':(9.355,9.416),
 'first_prior_dot':(9.309,9.326),
 'first_after_silence':(9.510,9.545),
 'second_last_fragment':(21.213,21.222),
 'second_prior_dot':(21.115,21.133),
 'second_before_silence':(21.178,21.198),
 'second_after_silence':(21.245,21.265),
}
metrics={k:spectrum_window(*v) for k,v in windows.items()}

# Raw RMS threshold sweep, deliberately different from Root's filtered Hilbert
# boundary method. Only windows around the terminal candidate are considered.
tails={}
for name,(a,b),reference in [('first',(9.425,9.505),'first_prior_dash'),('second',(21.195,21.240),'second_prior_dot')]:
    s,e=int(a*rate),int(b*rate)
    ref=metrics[reference]['rms']
    runs=[]
    for ratio in [.10,.20,.30,.40,.50,.60,.70]:
        d=np.diff(np.r_[False,rms[s:e]>ratio*ref,False].astype(int))
        spans=[((s+i)/rate,(s+j)/rate) for i,j in zip(np.flatnonzero(d==1),np.flatnonzero(d==-1)) if j-i>=rate*.002]
        runs.append({'fraction_of_reference_rms':ratio,'spans':[{'start_s':u,'end_s':v,'duration_ms':1000*(v-u)} for u,v in spans]})
    tails[name]=runs

# Tail-onset intervals for the first block use only well-separated terminal
# carrier bursts, not expected letter names.
first_onsets=[9.21399,9.30662,9.35197,9.44320]
first_onset_intervals=np.diff(first_onsets)

out={'source_filename':source.name,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
     'sample_rate_hz':rate,'duration_s':len(x)/rate,
     'method':'Independent re-extraction of stereo PCM; raw 1ms RMS; least-squares sine sweep850..1150Hz in predeclared terminal/quiet/reference windows. No Morse transcript consulted.',
     'window_metrics':metrics,'raw_rms_boundary_sweep':tails,
     'first_terminal_onset_intervals_ms':(first_onset_intervals*1000).tolist(),
     'first_intervals_divided_by_4_2_4_ms':(first_onset_intervals/np.array([4,2,4])*1000).tolist(),
     'limits':'A terminal fragment can be a genuine carrier while its intended full dot/dash duration remains unknown. End of tone is not identical to screen/video end; source-vs-recording truncation is not identified by waveform alone.'}
(ROOT/'recording2_signalcheck_results.json').write_text(json.dumps(out,indent=2)+'\n')

fig,ax=plt.subplots(2,2,figsize=(13,7.5),layout='constrained')
for row,(a,b,title,tail) in enumerate([(8.78,9.56,'First playback: terminal pulses',(9.425,9.505)),(20.65,21.30,'Second playback: terminal pulses',(21.195,21.240))]):
    ix=(t>=a)&(t<=b)
    ax[row,0].plot(t[ix],x[ix],color='#78909c',lw=.35,alpha=.7,label='raw mono waveform')
    ax[row,0].plot(t[ix],rms[ix],color='#124e78',lw=.8,label='1 ms RMS')
    ax[row,0].set_title(title,loc='left',fontweight='bold')
    ax[row,0].axvspan(*tail,color='#de6b35',alpha=.15)
    ix=(t>=tail[0])&(t<=tail[1])
    ax[row,1].plot(t[ix],x[ix],color='#124e78',lw=.7)
    ax[row,1].plot(t[ix],rms[ix],color='#de6b35',lw=1,label='1 ms RMS')
    ax[row,1].set_title('Terminal fragment in raw PCM',loc='left')
    for col in [0,1]:
        ax[row,col].set_xlabel('Recording time (seconds)')
        ax[row,col].set_ylabel('Normalized amplitude')
        ax[row,col].grid(alpha=.15)
        ax[row,col].spines[['top','right']].set_visible(False)
fig.savefig(ROOT/'recording2_signalcheck_tails.png',dpi=180)
print(json.dumps({'metrics':metrics,'tail_boundaries':tails,'intervals':out['first_intervals_divided_by_4_2_4_ms']},indent=2))
