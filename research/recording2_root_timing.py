"""Independent frequency-selective timing audit, without transcript decoding."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys

import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert
from scipy.ndimage import uniform_filter1d

ROOT = Path(__file__).resolve().parent
source = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'upload' / 'ScreenRecording_11-30-2026 22-00-17_1.mp4'
rate = 44100
data = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(source), '-vn', '-ac', '1', '-ar', str(rate), '-f', 'f32le', '-'], check=True, stdout=subprocess.PIPE).stdout
x = np.frombuffer(data, dtype='<f4').astype(float)
power = abs(np.fft.rfft(x)) ** 2
freq = np.fft.rfftfreq(len(x), 1 / rate)
peak = float(freq[np.argmax(np.where((freq > 100) & (freq < 10000), power, 0))])
sos = butter(4, [peak - 150, peak + 150], fs=rate, btype='bandpass', output='sos')
env = uniform_filter1d(abs(hilbert(sosfiltfilt(sos, x))), size=45)
scale = float(np.quantile(env, .96))
def lattice(onsets):
    # Morse pulse onsets use even multiples of one unit when tone lengths and
    # gaps are all odd multiples. This checks timing without reading letters.
    t = np.asarray(onsets) - onsets[0]
    units = np.linspace(.019, .026, 7001)
    z = np.exp(2j*np.pi*t[None, :]/(2*units[:, None])).mean(axis=1)
    k = int(np.argmax(abs(z)))
    u = float(units[k])
    phase = float(np.angle(z[k])/(2*np.pi))
    residual = ((t/(2*u) - phase + .5) % 1 - .5)*(2*u)
    return {'best_unit_ms':1000*u, 'phase_coherence':float(abs(z[k])),
            'coherence_at_24ms':float(abs(np.exp(2j*np.pi*t/.048).mean())),
            'median_abs_lattice_residual_ms':float(np.median(abs(residual)))*1000,
            'max_abs_lattice_residual_ms':float(max(abs(residual)))*1000,
            'caveat':'Exploratory timing diagnostic with possible fragmented pulses; not a decoded Morse unit or proof of constant playback tempo.'}
out = {'source_filename': source.name, 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
       'duration_s': len(x) / rate, 'sample_rate_hz': rate, 'dominant_frequency_hz': peak,
       'method': 'Bandpass +-150Hz around measured dominant tone; analytic-signal envelope; 1ms moving mean. Boundaries vary with relative threshold. No Morse transcript consulted or decoded.',
       'limitations': 'Global amplitude thresholds may split one modulated Morse pulse into several candidates and miss a faint onset or tail. Counts and threshold widths here are diagnostic, not final decoded pulse counts. Consult recording2_audio_analysis.json and recording2_signalcheck_results.json for character decoding and local terminal-pulse assessment.',
       'threshold_runs': []}
for fraction in [.15, .25, .35, .50, .65]:
    active = env > scale * fraction
    ends = np.diff(np.r_[False, active, False].astype(int))
    pairs = [(int(a), int(b)) for a, b in zip(np.flatnonzero(ends == 1), np.flatnonzero(ends == -1)) if b-a > rate*.008]
    blocks = []
    for a, b in pairs:
        if not blocks or a/rate - blocks[-1][-1][1]/rate > .8: blocks.append([])
        blocks[-1].append((a, b))
    summaries = []
    for block in blocks:
        duration = np.array([(b-a)/rate for a, b in block])
        gaps = np.array([(block[i+1][0]-block[i][1])/rate for i in range(len(block)-1)])
        # Standard duration split is used only to describe observed clusters,
        # not to reconstruct a missing dot/dash or force a final character.
        summaries.append({'start_s': block[0][0]/rate, 'end_s': block[-1][1]/rate, 'pulse_count':len(block),
            'onset_lattice':lattice([a/rate for a,b in block]),
            'short_duration_median_s': float(np.median(duration[duration < .05])),
            'long_duration_median_s': float(np.median(duration[duration >= .05])),
            'short_gap_median_s': float(np.median(gaps[gaps < .045])),
            'medium_gap_median_s': float(np.median(gaps[(gaps >= .045) & (gaps < .12)])),
            'long_gap_median_s': float(np.median(gaps[(gaps >= .12) & (gaps < .8)])),
            'last_six_pulses': [{'start_s':a/rate,'end_s':b/rate,'duration_s':(b-a)/rate} for a,b in block[-6:]]})
    out['threshold_runs'].append({'relative_threshold': fraction, 'blocks': summaries})
old = json.loads((ROOT / 'recording_audio_analysis.json').read_text())
out['earlier_recording_calibration_lattices'] = [lattice([p['start_s'] for p in old['pulses'] if b['start_s']-.001 <= p['start_s'] <= b['end_s']+.001]) for b in old['blocks']]
(ROOT / 'recording2_root_timing_results.json').write_text(json.dumps(out, indent=2)+'\n')
print(json.dumps({'peak_frequency_hz':peak, 'main_threshold':out['threshold_runs'][3]},indent=2))
