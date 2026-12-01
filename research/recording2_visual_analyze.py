#!/usr/bin/env python3
"""Visual-only analysis of Tobi's second Arcus Grid screen recording.

Initial cell reading was saved before the community transcript was consulted.
Only grid crops are retained as a user-facing evidence image. Full UI frames
are working files and should not be included in the research archive.
"""
from pathlib import Path
import hashlib
import json
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
SOURCE = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'upload' / 'ScreenRecording_11-30-2026 22-00-17_1.mp4'
FPS = 30
ROI = {'x': 144, 'y': 111, 'width': 224, 'height': 224}
WINDOWS = [(2.4, 10.1), (14.3, 22.0)]
PALETTE = {
    'R': [255, 0, 0], 'O': [255, 165, 0], 'Y': [255, 255, 0],
    'G': [0, 128, 0], 'B': [0, 0, 255], 'I': [75, 0, 130],
    'V': [148, 0, 211],
}
PALETTE = {k: np.array(v, dtype=float) / max(v) for k, v in PALETTE.items()}
cmd = ['ffmpeg', '-v', 'error', '-i', str(SOURCE), '-vf', 'fps=30,crop=224:224:144:111', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-']
raw = subprocess.run(cmd, check=True, stdout=subprocess.PIPE).stdout
frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 224, 224, 3)

def classify(chroma_threshold=25, brightness_threshold=30, patch_radius=5):
    events = []
    for i, frame in enumerate(frames):
        t = i / FPS
        if not any(a <= t <= b for a, b in WINDOWS):
            continue
        candidates = []
        for row in range(6):
            for col in range(6):
                x = round((col + .5) * 224 / 6)
                y = round((row + .5) * 224 / 6)
                p = np.median(frame[y-patch_radius:y+patch_radius, x-patch_radius:x+patch_radius], axis=(0, 1)).astype(float)
                if p.max() - p.min() <= chroma_threshold or p.max() <= brightness_threshold:
                    continue
                distances = sorted((float(np.linalg.norm(p / p.max() - v)), k) for k, v in PALETTE.items())
                candidates.append((col, row, distances[0][1], p.tolist(), distances[0][0], distances[1][0] - distances[0][0]))
        if len(candidates) != 1:
            continue
        col, row, color, rgb, distance, margin = candidates[0]
        symbol = f'{chr(65+col)}{row+1}{color}'
        if events and events[-1]['symbol'] == symbol and t - events[-1]['last_visible_sample_s'] < .1:
            events[-1]['last_visible_sample_s'] = t
            events[-1]['samples'] += 1
        else:
            events.append({'symbol': symbol, 'first_visible_sample_s': t, 'last_visible_sample_s': t, 'samples': 1, 'representative_rgb': rgb, 'normalized_palette_distance': distance, 'next_palette_margin': margin})
    return [e for e in events if e['samples'] >= 3]

events = classify()
checks = []
for threshold in (20, 25, 35, 45):
    for radius in (3, 5, 7):
        ev = classify(threshold, 30, radius)
        checks.append({'chroma_threshold': threshold, 'patch_radius': radius, 'sequence': [e['symbol'] for e in ev], 'matches_default_sequence': [e['symbol'] for e in ev] == [e['symbol'] for e in events]})

video_numbers = [20] * 6 + [27] * 6
assert len(events) == len(video_numbers), events
transcript = json.loads((ROOT / 'arcus_data.json').read_text())
by_video = {v['records'][0]['video']: v['records'] for v in transcript['videos']}
for i, (e, number) in enumerate(zip(events, video_numbers)):
    position = i % 6 + 1
    expected = by_video[number][position-1]['visual']
    e.update(video=number, position=position, transcript_visual=expected, matches_transcript=e['symbol'] == expected)

times = [3.8, 4.8, 5.8, 6.8, 7.8, 8.8, 15.6, 16.6, 17.6, 18.6, 19.6, 20.6]
sheet = Image.new('RGB', (720, 1024), (30, 30, 30))
draw = ImageDraw.Draw(sheet)
for i, t in enumerate(times):
    x, y = (i % 3) * 240, (i // 3) * 256
    draw.text((x+8, y+5), f'{t:.1f} s', fill='white')
    sheet.paste(Image.fromarray(frames[round(t * FPS)]), (x+8, y+25))
sheet.save(ROOT / 'recording2_visual_grid_evidence.png')

result = {
    'source_filename': SOURCE.name,
    'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
    'fps_resampled': FPS,
    'roi_pixels': ROI,
    'method': 'Median central patches in all36 cells; exactly one chromatic candidate; nearest nominal seven-color chromatic ratio normalized to maximum channel. Initial unpaired reading saved separately before consulting transcript; every cell/color manually reviewed in grid-only contact sheet.',
    'titles_visually_verified': ['Arcus Grid 000020', 'Arcus Grid 000027'],
    'urls_visually_verified': {'20': 'https://www.youtube.com/watch?v=UVgW5974jBY', '27': 'https://www.youtube.com/watch?v=yvtegOHRQUY'},
    'url_evidence': 'Each full YouTube watch URL is visibly displayed in the ChatGPT link-confirmation popup immediately before its corresponding video opens; title is then visible on the YouTube page.',
    'plays_observed': 2,
    'playback_speed': 'No playback-speed setting or change visible. Internal colored phases each last approximately1s; this alone does not establish an explicitly selected1x setting.',
    'independent_initial_decode_file': 'recording2_visual_initial_decode.json',
    'events': events,
    'all12_match_transcript': all(e['matches_transcript'] for e in events),
    'robustness_checks': checks,
    'all_threshold_patch_sequences_match': all(c['matches_default_sequence'] for c in checks),
    'inferred_raster_start_from_internal_1s_boundaries': {'20': 3.433333333333333, '27': 15.233333333333333},
    'timing_limit': 'Times are sample timestamps with roughly1/30s resolution. First cell is already visible shortly before its inferred playback phase and may include a thumbnail. The final cell can persist as a frozen end frame. Visibility endpoints are not audio boundaries or precise media start/end.',
    'overlays': 'Video27 early cells are dimmed by player controls; chromatic ratios and manual inspection preserve the orange/green/yellow readings. No target colored cell is completely hidden in chosen evidence frames.',
    'evidence_image': 'recording2_visual_grid_evidence.png',
    'evidence_frame_times_s': times,
}
(ROOT / 'recording2_visual_events.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({'events': events, 'all12_match_transcript': result['all12_match_transcript'], 'all_threshold_patch_sequences_match': result['all_threshold_patch_sequences_match']}, indent=2))
