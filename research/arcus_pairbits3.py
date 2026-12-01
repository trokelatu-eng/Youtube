#!/usr/bin/env python3
"""Bounded payload tests for the inferred {O,Y},{G,B},{I,V},R partition.

Every unknown Morse color is explicitly completed in all seven ways; no
unknown event is silently removed. No substring or dictionary-word scoring.
"""
from pathlib import Path
import json,itertools,collections

P=Path(__file__).resolve().parent
D=json.loads((P/'arcus_data.json').read_text());R=D['records'];C='ROYGBIV'
PAIRS=['OY','GB','IV'];GROUPS=['R','OY','GB','IV']
group={c:i for i,g in enumerate(GROUPS) for c in g}
datasets=[('visual',None,''.join(r['visualColor'] for r in R))]
ms=''.join(r['morseColor'] for r in R)
datasets += [('morse',c,ms.replace('?',c)) for c in C]

models=[];best={};n_datasets=0

def offer(key,e,metric,limit=4):
    a=best.setdefault(key,[]);a.append(e)
    a.sort(key=lambda t:(t[metric],t['printable_fraction'],t['letter_space_fraction']),reverse=True)
    if len(a)>limit:a.pop()

def inspect_bits(bits,base):
    for reverse_events in (False,True):
        # For a bit stream without symbols this is the reverse chronological
        # readout. Two-bit group units are reversed before concatenation below.
        bb=bits[::-1] if reverse_events else bits
        for width in (7,8):
            for phase in range(width):
                chunks=[bb[j:j+width] for j in range(phase,len(bb)-width+1,width)]
                for bit_order in ('MSB_first','LSB_first'):
                    vals=[int(z if bit_order=='MSB_first' else z[::-1],2) for z in chunks]
                    inspect_values(vals,{**base,'reverse_bit_stream':reverse_events,'char_width':width,
                        'phase_bits':phase,'bit_order_in_character':bit_order,
                        'input_bits':len(bits),'leading_discarded_bits':phase,
                        'trailing_discarded_bits':(len(bits)-phase)%width})

def inspect_units(units,base):
    for rev in (False,True):
        uu=units[::-1] if rev else units
        bits=''.join(uu)
        for width in (7,8):
            for phase in range(width):
                chunks=[bits[j:j+width] for j in range(phase,len(bits)-width+1,width)]
                for bit_order in ('MSB_first','LSB_first'):
                    vals=[int(z if bit_order=='MSB_first' else z[::-1],2) for z in chunks]
                    inspect_values(vals,{**base,'reverse_event_units':rev,'char_width':width,
                        'phase_bits':phase,'bit_order_in_character':bit_order,
                        'input_bits':len(bits),'leading_discarded_bits':phase,
                        'trailing_discarded_bits':(len(bits)-phase)%width})

def inspect_values(vals,desc):
    n=len(vals)
    printable=sum(32<=v<=126 or v in (9,10,13) for v in vals)
    letters=sum(65<=v<=90 or 97<=v<=122 or v==32 for v in vals)
    spaces=vals.count(32)
    longest=run=0
    for v in vals:
        if 65<=v<=90 or 97<=v<=122 or v==32:run+=1;longest=max(longest,run)
        else:run=0
    e={**desc,'characters':n,'printable_characters':printable,'letter_space_characters':letters,'spaces':spaces,
       'printable_fraction':printable/n,'letter_space_fraction':letters/n,
       'longest_letter_space_run':longest,
       'whole_output_score':(printable+0.5*letters)/n,
       'hex':bytes(vals).hex(),
       'display':''.join(chr(v) if 32<=v<=126 else '\\n' if v==10 else '\\r' if v==13 else '\\t' if v==9 else '·' for v in vals)}
    models.append({k:v for k,v in e.items() if k not in ('hex','display')})
    for metric in ('printable_fraction','letter_space_fraction','whole_output_score'):
        offer(desc['family']+':'+str(desc['char_width'])+':'+metric,e,metric)
        if n>=32:offer(desc['family']+':'+str(desc['char_width'])+':'+metric+':at_least32chars',e,metric)

lengths={};red_segments={}
for source,completion,s in datasets:
    tag=source+(':'+completion if completion else '')
    lengths[tag]={p:sum(c in p for c in s) for p in PAIRS}
    lengths[tag]['R']=s.count('R');lengths[tag]['without_R']=len(s)-s.count('R')
    chunks=s.split('R');interior=[len(z) for z in chunks[1:-1]]
    red_segments[tag]={'interior_segments':len(interior),'length_histogram':dict(sorted(collections.Counter(interior).items())),
      'leading_length':len(chunks[0]),'trailing_length':len(chunks[-1]),
      'all_internal_lengths_7':all(x==7 for x in interior),'all_internal_lengths_8':all(x==8 for x in interior),
      'positive_internal_segments':sum(x>0 for x in interior),
      'positive_lengths_divisible_by7':sum(x>0 and x%7==0 for x in interior),
      'positive_lengths_divisible_by8':sum(x>0 and x%8==0 for x in interior),
      'decision':'No fixed 7/8-bit character framing is present; no per-segment word fishing performed.'}
    base={'source':source,'unknown_morse_color_completion':completion}
    for pair in PAIRS:
        for flip in (0,1):
            bits=''.join(str(pair.index(c)^flip) for c in s if c in pair)
            inspect_bits(bits,{**base,'family':'one_pair_channel','pair':pair,'polarity_flip':flip})
    for flips in itertools.product((0,1),repeat=3):
        bits=''.join(str(PAIRS[group[c]-1].index(c)^flips[group[c]-1]) for c in s if c!='R')
        inspect_bits(bits,{**base,'family':'non_R_pair_payload','pair_polarity_flips':list(flips)})
    for plane in range(3):
        for flip in (0,1):
            bits=''.join(str(((C.index(c)+1)>>plane&1)^flip) for c in s)
            inspect_bits(bits,{**base,'family':'raw_1to7_bit_plane','plane_lsb0':plane,'polarity_flip':flip})
    # All24 bijections of R,OY,GB,IV to 00,01,10,11. Includes raw upper2bits
    # of color codes1..7 as mapping[0,1,2,3], with all576 positions retained.
    for mapping in itertools.permutations(range(4)):
        units=[f'{mapping[group[c]]:02b}' for c in s]
        inspect_units(units,{**base,'family':'four_group_2bit','groups':GROUPS,'group_to_2bit_integer':list(mapping)})

summary={}
for family in sorted({m['family'] for m in models}):
    summary[family]={}
    for width in (7,8):
        a=[m for m in models if m['family']==family and m['char_width']==width]
        long=[m for m in a if m['characters']>=32]
        summary[family][width]={'models':len(a),'min_characters':min(x['characters'] for x in a),
            'max_characters':max(x['characters'] for x in a),
            'max_printable_fraction':max(x['printable_fraction'] for x in a),
            'max_letter_space_fraction':max(x['letter_space_fraction'] for x in a),
            'all_printable_models':sum(x['printable_fraction']==1 for x in a),
            'all_printable_and_atleast80percent_letters_spaces':sum(x['printable_fraction']==1 and x['letter_space_fraction']>=.8 for x in a),
            'long_models_atleast32chars':len(long),
            'long_max_printable_fraction':max((x['printable_fraction'] for x in long),default=None),
            'long_max_letter_space_fraction':max((x['letter_space_fraction'] for x in long),default=None)}

out={'source_sha256':D['sha256'],'hypothesis':'Color partition R | OY | GB | IV may separate selector/group bits from binary payload. This is a hypothesis, not a confirmed multiplex scheme.',
 'dataset_handling':'Visual uses all576 events. Morse uses seven explicit completions of the one unknown color at V27p6; no unknown event is silently removed.',
 'models_tested':len(models),'channel_lengths':lengths,'R_delimiter_segments':red_segments,
 'summary':summary,'top_complete_outputs':best,'models':models,
 'criteria':['Score whole decoded outputs, not word fragments. Printable means ASCII32..126 plus tab, LF, CR.',
             '7-bit ASCII has a high random printable fraction, so printable characters alone are not evidence of text.',
             'Short independent pair channels have only12..27 output characters and many tested orientations/phases; apparent printable fragments are particularly weak.',
             'Each reported phase discards only the unavoidable incomplete edge character, explicitly counted.',
             'All-model maxima are exploratory; neither a color pairing nor a selected codebook is independently validated by its best text score.']}
(P/'arcus_pairbits3_results.json').write_text(json.dumps(out,indent=2)+'\n')
(P/'arcus_pairbits3_summary.json').write_text(json.dumps({
    'source_sha256':D['sha256'],'models_tested':len(models),'summary':summary,
    'channel_lengths':lengths,'R_delimiter_segments':red_segments,
    'best_whole_output_per_family_and_width':{k:v[0] for k,v in best.items() if k.endswith(':whole_output_score')},
    'criteria':out['criteria']},indent=2)+'\n')
print(json.dumps({'models_tested':len(models),'summary':summary,'visual_lengths':lengths['visual'],
                  'visual_R_segments':red_segments['visual']},indent=2))
