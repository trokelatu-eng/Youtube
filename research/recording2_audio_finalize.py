"""Summarize independently saved character fits, then compare to transcript.

Reproduce the independent stage first with recording2_audio_template_decode.py.
That script never reads the transcript. This file may read arcus_data.json only
after it loads and preserves the independently obtained sequence.
"""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.ndimage import uniform_filter1d
from scipy.optimize import least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
raw = json.loads((ROOT / 'recording2_audio_template_independent.json').read_text())
fs, x = wavfile.read(ROOT / 'recording2_audio_mono.wav')
x = x.astype(float) / 32768
t = np.arange(len(x)) / fs
r5 = np.sqrt(np.maximum(0, uniform_filter1d(x*x, size=221)))
r1 = np.sqrt(np.maximum(0, uniform_filter1d(x*x, size=45)))

def segment(threshold):
    d = np.diff(np.r_[False, r5 > threshold, False].astype(int))
    pieces = [(a,b) for a,b in zip(np.flatnonzero(d==1),np.flatnonzero(d==-1)) if b-a>fs*.002]
    chars = []
    for a,b in pieces:
        if chars and a-chars[-1][1] < fs*.045:
            chars[-1] = (chars[-1][0],b)
        else:
            chars.append((a,b))
    return np.array(chars) / fs

def length(code):
    return sum(1 if z=='.' else 3 for z in code) + len(code)-1

def fit_onsets(counter, y):
    fit = least_squares(lambda p:y-(p[0]+p[1]*counter), [y[0],.023], loss='soft_l1', f_scale=.002)
    residual = y-(fit.x[0]+fit.x[1]*counter)
    residual24 = y-(np.mean(y-.024*counter)+.024*counter)
    return {'origin_s':float(fit.x[0]), 'unit_s':float(fit.x[1]),
            'rms_residual_ms':float(np.sqrt(np.mean(residual**2))*1000),
            'max_abs_residual_ms':float(np.max(abs(residual))*1000),
            'fixed_24ms_rms_residual_ms':float(np.sqrt(np.mean(residual24**2))*1000),
            'residuals_ms':(residual*1000).tolist()}

results = []
char_rows = []
pulse_rows = []
for bi, block in enumerate(raw['blocks']):
    chars = block['characters']
    chosen = [c['role_best'][0] for c in chars]
    text = ''.join(c['char'] for c in chosen)
    if bi == 1:
        text = text[:-1] + '?'
    counters = [0]
    cumulative_code = [0]
    for i,c in enumerate(chosen[:-1]):
        n = length(c['code'])
        counters.append(counters[-1] + n + (7 if (i+1)%3==0 else 3))
        cumulative_code.append(cumulative_code[-1]+n)
    counters = np.array(counters)
    raw_starts = np.array([c['observed_region'][0] for c in chars])
    template_starts = np.array([c['start_s'] for c in chosen])
    raw_fit = fit_onsets(counters,raw_starts)
    template_fit = fit_onsets(counters,template_starts)
    # Do not impose 3u/7u for this second fit: estimate both gap durations.
    i = np.arange(len(chars)); group_gaps = i//3; letter_gaps = i-group_gaps
    design = np.c_[np.ones(len(chars)), cumulative_code, letter_gaps, group_gaps]
    separate = np.linalg.lstsq(design, raw_starts, rcond=None)[0]
    gap_fit = {'unit_s':float(separate[1]), 'letter_gap_s':float(separate[2]),
               'triplet_gap_s':float(separate[3]), 'letter_gap_units':float(separate[2]/separate[1]),
               'triplet_gap_units':float(separate[3]/separate[1]),
               'rms_residual_ms':float(np.sqrt(np.mean((raw_starts-design@separate)**2))*1000)}
    threshold_checks = []
    for threshold in [.03,.035,.04,.045,.05,.055,.06]:
        segmented = segment(threshold)
        item = {'rms_threshold':threshold, 'all_character_regions':len(segmented)}
        if len(segmented)==36:
            fit = fit_onsets(counters,segmented[bi*18:(bi+1)*18,0])
            item.update(unit_s=fit['unit_s'],rms_residual_ms=fit['rms_residual_ms'])
        threshold_checks.append(item)
    unit = template_fit['unit_s']; origin = template_fit['origin_s']
    # Pulse spans are guided by the independently decoded Morse sequence.
    # Boundaries are first/last crossing of 50% of each pulse's 90th-percentile
    # 1-ms RMS amplitude inside its isolated model window. Internal holes are
    # not miscounted as extra Morse pulses.
    pulses = []
    for ci,(c,cc,offset) in enumerate(zip(chars,chosen,counters)):
        expected_start = origin+unit*offset
        terminal_unknown = bi==1 and ci==17
        code = '?' if terminal_unknown else cc['code']
        char_rows.append({'block':bi+1,'video':20 if bi==0 else 27,'character':ci+1,
                          'triplet':ci//3+1,'role':('column','row','color')[ci%3],
                          'decoded':text[ci], 'morse':code,
                          'status':'unknown_partial' if terminal_unknown else 'truncated_last_dash' if bi==0 and ci==17 else 'complete',
                          'observed_region_start_s':c['observed_region'][0],
                          'observed_region_end_s':c['observed_region'][1],
                          'model_start_s':expected_start,
                          'local_template_start_s':cc['start_s'],
                          'local_template_unit_ms':cc['unit_s']*1000,
                          'template_cost':cc['cost']})
        pos = 0
        for pi, symbol in enumerate('?' if terminal_unknown else code):
            size = 1 if symbol in '.?' else 3
            model_a = expected_start+unit*pos
            model_b = model_a+unit*size
            if terminal_unknown:
                a,b = c['observed_region'][0]-.003,c['observed_region'][1]+.003
            else:
                a,b = model_a-unit*.4,model_b+unit*.4
            lo,hi = max(0,int(a*fs)),min(len(x),int(b*fs))
            ee = r1[lo:hi]
            threshold = .5*np.quantile(ee,.90)
            active = np.flatnonzero(ee>threshold)
            ma,mb = ((lo+active[0])/fs,(lo+active[-1]+1)/fs) if len(active) else (None,None)
            row={'block':bi+1,'video':20 if bi==0 else 27,'character':ci+1,'triplet':ci//3+1,
                 'decoded_character':text[ci], 'pulse':pi+1,'morse_element':symbol,
                 'model_start_s':model_a,'model_end_s':None if terminal_unknown else model_b,
                 'measured_span_start_s':ma,'measured_span_end_s':mb,
                 'measured_span_ms':None if ma is None else (mb-ma)*1000,
                 'right_censored':bool(ci==17 and pi==len(code)-1),
                 'method':'template-isolated 1ms RMS, 50% of local 90th percentile; first-to-last crossing'}
            pulses.append(row);pulse_rows.append(row)
            pos += size+1
    start,end=chars[0]['observed_region'][0],chars[-1]['observed_region'][1]
    signal=x[int(start*fs):int(end*fs)]; spectrum=abs(np.fft.rfft(signal))**2;freq=np.fft.rfftfreq(len(signal),1/fs)
    band=(freq>=950)&(freq<=1050)
    freq_summary={'dominant_fft_bin_hz':float(freq[np.argmax(spectrum)]),
                  'energy_fraction_950_1050hz':float(spectrum[band].sum()/spectrum.sum()),
                  'comment':'Carrier is near 1 kHz; amplitude/phase distortion broadens its spectrum. A single FFT peak is not an exact stable carrier frequency.'}
    known_pulses=[p for p in pulses if not p['right_censored']]
    width_summary={symbol:{'count':len([p for p in known_pulses if p['morse_element']==symbol]),
                          'median_span_ms':float(np.median([p['measured_span_ms'] for p in known_pulses if p['morse_element']==symbol]))}
                   for symbol in '.-'}
    result={'block':bi+1,'video_identified_by_visual_agent':20 if bi==0 else 27,
            'independent_decode':text,'triplets':[text[i:i+3] for i in range(0,18,3)],
            'decodedGroups':[text[i:i+3] for i in range(0,18,3)],
            'characters':[c for c in char_rows if c['block']==bi+1],
            'cutoff_flags':{'first_character_complete':True,'last_character_incomplete':True,
                            'last_color_recoverable_from_prefix':bi==0,'last_color_unknown':bi==1},
            'audio_region_s':[start,end], 'raw_character_start_fit':raw_fit,
            'template_character_start_fit':template_fit,'free_gap_fit':gap_fit,
            'threshold_robustness':threshold_checks,'character_unit_positions':counters.tolist(),
            'carrier':freq_summary,'template_guided_pulse_width_summary':width_summary,
            'terminal_pulse':pulses[-1],
            'final_character_note':('The first three elements -.- identify Y within ROYGBIV. The fourth pulse is longer than a dot but shorter than a full dash; Y also wins the unrestricted alphabet template fit.' if bi==0 else 'Only a dot-sized first pulse is available. I/R/V tie if this is a complete first dot. A clipped first dash cannot be excluded. Retain ?. No complete color character is heard.')}
    results.append(result)

# Only post-decode comparison: never feeds back into the template choices.
transcript=json.loads((ROOT/'arcus_data.json').read_text())
for result in results:
    video=next(v for v in transcript['videos'] if v['video']==result['video_identified_by_visual_agent'])
    result['post_decode_transcript_comparison']={'transcript':video['fullMorse'],
                                                'matches_independent_decode_with_unknown':result['independent_decode']==video['fullMorse']}

report={'source_recording':'upload/ScreenRecording_11-30-2026 22-00-17_1.mp4',
        'sampling_rate_hz':fs,'decoded_audio_duration_s':len(x)/fs,
        'method':'Blind full-alphabet A-Z/0-9 pulse-template matching after long-silence character segmentation. Nonterminal character duration constrained within 20ms of observed region. Terminal templates right-censored. Source text consulted only after independent conclusions were saved.',
        'independent_stage_file':'recording2_audio_template_independent.json',
        'independent_conclusion_saved_utc':raw.get('independent_conclusion_saved_utc'),
        'summary':'34 complete characters, one partly truncated Y supported by its prefix and remaining fourth pulse, and one unknown terminal color. Both sequences match transcript after decoding.',
        'limitations':['Screen recording is not original source media; signal-processing and cutoff origin cannot be attributed.',
                       'Template costs are fitting errors, not calibrated posterior probabilities.',
                       'Absolute pulse edge measurements vary with envelope threshold because amplitude is distorted.',
                       'Speed units are independently estimated per block; a shared 24ms unit is rejected for this recording.'],
        'blocks':results}
(ROOT/'recording2_audio_analysis.json').write_text(json.dumps(report,indent=2))
for name,rows in [('recording2_audio_character_timings.tsv',char_rows),('recording2_audio_pulse_timings.tsv',pulse_rows)]:
    with (ROOT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)

fig,axes=plt.subplots(2,1,figsize=(17,6.6))
for bi,(ax,result) in enumerate(zip(axes,results)):
    a,b=result['audio_region_s']; z=(t>=a-.06)&(t<=b+.14)
    ax.plot(t[z][::22],r5[z][::22],color='#4b5563',lw=.8,label='Measured 5 ms RMS envelope')
    for p in [p for p in pulse_rows if p['block']==bi+1]:
        if p['model_end_s'] is not None:
            ax.plot([p['model_start_s'],p['model_end_s']],[.53,.53],color='#1978b9',lw=2)
    for c in [c for c in char_rows if c['block']==bi+1]:
        ax.text(c['model_start_s'],.575,c['decoded'],fontsize=10,color='#111827',ha='left')
        if c['character']%3==1:ax.axvline(c['model_start_s'],color='#c4ccd4',lw=.6,ls=':')
    end_pulse=result['terminal_pulse']
    ax.axvspan(end_pulse['measured_span_start_s'],end_pulse['measured_span_end_s'],color='#dc6b27',alpha=.3)
    unit=result['raw_character_start_fit']['unit_s']*1000
    ax.set(title=f"Video {result['video_identified_by_visual_agent']}: {' / '.join(result['triplets'])}    |    estimated unit {unit:.3f} ms",
           xlim=(a-.06,b+.14),ylim=(0,.635),ylabel='RMS amplitude')
    ax.grid(axis='x',alpha=.15);ax.spines[['top','right']].set_visible(False)
axes[-1].set_xlabel('Recording time (seconds)')
fig.suptitle('Independent Morse decode — gray: recorded envelope; blue: ideal decoded pulses; orange: terminal fragment',fontsize=12,y=.985)
fig.tight_layout(rect=(0,0,1,.95));fig.savefig(ROOT/'recording2_audio_waveform.png',dpi=180);plt.close(fig)

notes='''RECORDING 2 — INDEPENDENT AUDIO ANALYSIS

Input: ScreenRecording_11-30-2026 22-00-17_1.mp4, 25.866667 s video;
AAC 44.1 kHz stereo. Extracted PCM is 25.840181 s. Stereo channels are nearly
identical (correlation 0.999999991); mono summing does not cause the envelope holes.

Blind character template decoding was saved before reading arcus_data.json.
Both unrestricted A-Z/0-9 and positional alphabets agree on every reported known
character. A total of 34 characters are complete; the last Y of the first block
is partly clipped; the final color of the second block is unknown.

Video 20: F6Y C2Y E3O C5V A3Y D3Y
Video 27: F1Y C2B E2Y C4V C2Y B6?
Both match the sheet after independent decoding. Video identification is from
the visual agent, not assumed by this decoder.

The final Y has observed prefix -.- and a fourth pulse roughly 40 ms wide.
The prefix uniquely selects Y among ROYGBIV; the unrestricted template also
selects Y. Its final dash is shorter than a normal approximately 69 ms dash.
This is not a claim that a complete four-element Y is present.

The second ending contains a real ~1 kHz pulse about one dot long, not merely a
10 ms artifact. Its envelope is distorted and its later part is louder, so a
high global threshold detects only part of it. I/R/V are tied if one assumes a
complete first dot. A clipped first dash remains possible. Therefore the color
must remain ?, and no missing color has been filled from the transcript.

Raw 5 ms RMS character-start fit: V20 22.850237 ms/unit, V27 22.352340 ms/unit.
Residual RMS: 0.608 and 0.681 ms. Free waveform-template starts give 22.849465
and 22.351465 ms. A fixed 24 ms unit instead leaves 86.844 and 132.524 ms RMS
character-start error. Independent onset-lattice checks by the parent agree.

Fitting letter/triplet gaps independently gives 3.00185/6.99167 units (V20)
and 2.99833/6.97072 units (V27), consistent with ordinary 3/7 Morse gaps.
Seven RMS segmentation thresholds 0.03 through 0.06 retain all 36 character
regions; full numerical fit sensitivity is in recording2_audio_analysis.json.

Pulse TSV boundaries are TEMPLATE-GUIDED local-RMS spans. Because the signal
contains amplitude holes, a naive fixed-threshold pulse counter fragments
dashes or joins neighboring pulses. The initial such attempt was discarded.
Do not treat its old diagnostic output as a valid decode. The finalized TSV
and plot replace the initial versions and identify truncated/unknown endings.

The approximately 1 kHz carrier is distorted. Source construction, playback
processing, or recording processing cannot be distinguished from this capture.
Visual phases remain one second apart; do not infer a uniform video-speed change.

Reproduce: extract mono PCM at 44.1 kHz using ffmpeg, run
recording2_audio_template_decode.py (no transcript access), then
recording2_audio_finalize.py (post-decode transcript comparison only).
The independent decoder preserves unrestricted and role-restricted candidates,
costs, local units, and right-censoring. Its raw role_text ending in I is the
first among tied candidates, not an accepted color assignment; use the explicit
independent_conclusions / final analysis, which retain ?.
'''
(ROOT/'recording2_audio_notes.txt').write_text(notes)
print(json.dumps({'outputs':['recording2_audio_analysis.json','recording2_audio_character_timings.tsv',
                            'recording2_audio_pulse_timings.tsv','recording2_audio_waveform.png','recording2_audio_notes.txt'],
                  'blocks':[{'video':r['video_identified_by_visual_agent'],'text':r['independent_decode'],
                             'unit_ms':r['raw_character_start_fit']['unit_s']*1000,
                             'threshold_unit_range_ms':[min(z['unit_s'] for z in r['threshold_robustness'])*1000,max(z['unit_s'] for z in r['threshold_robustness'])*1000],
                             'pulse_summary':r['template_guided_pulse_width_summary']} for r in results]},indent=2))
