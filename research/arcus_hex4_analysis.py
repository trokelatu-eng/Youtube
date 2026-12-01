"""Bounded tests of literal hexadecimal titles and a direct visible rainbow.

No colour-space optimisation, cryptographic key search or transcript changes.
Uses the independently extracted RGB statistics of all96 original videos.
"""
from collections import Counter
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parent
raw=json.loads((ROOT/'recording_all_visual_analysis.json').read_text())
records=raw['records']
assert len(records)==576
by_video={v:sorted([r for r in records if r['video']==v],key=lambda r:r['position']) for v in range(1,97)}

def hex_rgb(s):
 return [int(s[i:i+2],16) for i in (0,2,4)]

titles=[{'video':v,'literal_title_number':f'{v:06d}','as_hex_rgb':hex_rgb(f'{v:06d}'),'first_visual':by_video[v][0]['visual'],'visual_colours':''.join(r['visual'][-1] for r in by_video[v]),'distinct_visual_colours':len({r['visual'][-1] for r in by_video[v]})} for v in range(1,97)]
all_vectors=Counter(tuple(round(x,6) for x in r['median_normalised_rgb']) for r in records)
first_vectors=Counter(tuple(round(x,6) for x in by_video[v][0]['median_normalised_rgb']) for v in range(1,97))
steps=[titles[i+1]['as_hex_rgb'][2]-titles[i]['as_hex_rgb'][2] for i in range(95)]
position_runs=[]
for p in range(6):
 sequence=''.join(by_video[v][p]['visual'][-1] for v in range(1,97))
 changes=sum(a!=b for a,b in zip(sequence,sequence[1:]))
 position_runs.append({'position':p+1,'sequence':sequence,'colour_changes_across_95_video_boundaries':changes,'nonwrapping_monotone_seven_band_maximum':6,'single_wrap_seven_band_maximum':7,'fits_single_traversal_quantised_rainbow':changes<=7})
out={
 'scope':'Literal #RRGGBB interpretation of the observed six-digit title strings; one visible colour per video; one monotone passage through seven rainbow bands at any fixed position. No arbitrary HSV scans or hidden-state models.',
 'handle_provenance':{'verified_handle_by_root':'@arcusgrid7117','literal_007117_observed_as_handle':False,'candidate_construction':'Two leading zeros are added to the four-digit suffix7117 to produce six hexadecimal digits.','candidate_hex':'007117','candidate_rgb':hex_rgb('007117'),'interpretation':'Dark green as an RGB colour value. This arithmetic does not establish an intended puzzle key.','verification_source_file':'arcus_sources4.json (main investigation; includes saved original channel metadata and official YouTube handle-history sources)','historical_limit':'Current handle is not independently established as a2014 puzzle element. General handle introduction was announced in2022; this does not prove that the digits7117 were never used earlier.'},
 'literal_titles':{'observed_titles':'000001 through000096, decimal serial numbers padded to six characters','rgb_range_first_last':[hex_rgb('000001'),hex_rgb('000096')],'all_red_channels_zero':all(t['as_hex_rgb'][0]==0 for t in titles),'all_green_channels_zero':all(t['as_hex_rgb'][1]==0 for t in titles),'all_candidates_blue_channel_only':all(t['as_hex_rgb'][:2]==[0,0] for t in titles),'blue_step_counts':dict(Counter(steps)),'examples':[t for t in titles if t['video'] in (1,9,10,15,16,96)],'finding':'This literal interpretation yields96 intensities on the blue axis, with jumps at decimal tens. It is not a visible rainbow progression.','direct_counterexample':'Video1 is labelled000001, which ashex is RGB(0,0,1), but its first observed field is yellow A6Y and its full sequence contains five colour categories.'},
 'visible_palette':{'visual_phases':576,'colour_counts':{c:s['visual_event_count'] for c,s in raw['colour_statistics'].items()},'distinct_per_video_minimum':min(t['distinct_visual_colours'] for t in titles),'distinct_per_video_maximum':max(t['distinct_visual_colours'] for t in titles),'videos_with_one_uniform_colour':sum(t['distinct_visual_colours']==1 for t in titles),'median_normalised_rgb_distinct_vectors_rounded6':len(all_vectors),'first_position_distinct_vectors_rounded6':len(first_vectors),'seven_most_common_vectors':[{'normalised_rgb':list(k),'events':n} for k,n in all_vectors.most_common(7)],'events_equal_to_one_of_seven_most_common_vectors':sum(n for _,n in all_vectors.most_common(7)),'meaning':'The observed pictures repeatedly use seven separated colour families, not96 distinct visible spectral steps. Small sample-value differences remain; captured RGB is not a measurement of physical wavelength or an exact recovery of original source CSS values.'},
 'fixed_position_single_pass_test':position_runs,
 'excluded':'Direct title-string-to-visible-RGB rule; exactly one uniform displayed colour per video; a single monotone quantised rainbow pass across video numbers at a fixed phase.',
 'not_excluded':'An encoded, reordered, repeated-cycle or state-dependent relation between numbers and colours. Merely imagining an unspecified96-step colour wheel supplies no prediction and therefore is not a tested mechanism.',
 'source_visual_file':'recording_all_visual_analysis.json',
 'all_title_values':titles,
}
(ROOT/'arcus_hex4_results.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k not in ['all_title_values','fixed_position_single_pass_test']},indent=2))
