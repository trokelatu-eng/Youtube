"""Exact bounded checks of permutation-only and scalar stream-mask models."""
from pathlib import Path
import json
from collections import Counter, defaultdict

ROOT=Path(__file__).resolve().parent
data=json.loads((ROOT/'recording_all_validation.json').read_text())
records=data['records']
def encode(s):
    if '?' in s:return None
    return 7*(6*(int(s[1])-1)+ord(s[0])-ord('A'))+'ROYGBIV'.index(s[2])
by_video=defaultdict(list)
for r in records:by_video[r['video']].append(r)
permutation=[]
for direction in [('morse','visual'),('visual','morse')]:
    src,dst=direction
    for n,rs in by_video.items():
        if not all(r['strictly_supported_for_constraint_tests'] for r in rs):continue
        a=[r[src] for r in rs]; b=[r[dst] for r in rs]
        repeats=[s for s,c in Counter(a).items() if c>1]
        if repeats and len(set(b))==6:
            permutation.append({'video':n,'direction':src+'->'+dst,'inputs':a,'outputs':b,'repeated_inputs':repeats,
                'reason':'Any permutation preserves input duplicates; a fixed function must output the same symbol for duplicate input, but all6 output symbols differ. This holds even with a separate fixed function per video.'})
mc=Counter(r['morse'] for r in records if '?'not in r['morse'])
unknown=Counter(r['morse'][:2] for r in records if '?' in r['morse'])
vc=Counter(r['visual'] for r in records)
all_symbols=[a+str(b)+c for a in 'ABCDEF' for b in range(1,7) for c in 'ROYGBIV']
upper={s:mc[s]+unknown[s[:2]] for s in all_symbols}
global_perm={'largest_visual_multiplicity':max(vc.values()),'visual_symbols_with_largest_multiplicity':[s for s,n in vc.items()if n==max(vc.values())],
    'largest_possible_morse_multiplicity_with_all6_unknown_colors':max(upper.values()),
    'result':'No arbitrary global permutation plus a single fixed bijection can connect the streams, even allowing any of7 colours at each uncertain ending.',
    'scope':'A global non-injective mapping or changes of symbols during rearrangement are outside this frequency argument.'}

transitions={'delta_mod252':[],'xor8':[]}
for n,rs in by_video.items():
    for p in range(5):
        a,b=rs[p:p+2]
        if not(a['strictly_supported_for_constraint_tests'] and b['strictly_supported_for_constraint_tests']):continue
        ma,va,mb,vb=encode(a['morse']),encode(a['visual']),encode(b['morse']),encode(b['visual'])
        transitions['delta_mod252'].append({'video':n,'from_position':p+1,'x':(va-ma)%252,'y':(vb-mb)%252})
        transitions['xor8'].append({'video':n,'from_position':p+1,'x':va^ma,'y':vb^mb})

def lcg_check(rows,q):
    if not rows:return None
    candidates=[(a,(rows[0]['y']-a*rows[0]['x'])%q) for a in range(q)]
    prefix=[]
    for row in rows:
        before=len(candidates);candidates=[(a,b)for a,b in candidates if (a*row['x']+b)%q==row['y']]
        if len(candidates)!=before:prefix.append({'constraint':row,'remaining_candidates':len(candidates)})
        if not candidates:break
    return {'modulus':q,'transitions_available':len(rows),'exact_candidates':candidates,'elimination_witness':prefix}

models={}
for name,q in [('delta_mod252',252),('xor8',256)]:
    trs=transitions[name]
    models[name]={'constant_global_affine_recurrence':lcg_check(trs,q),
        'separate_affine_rule_for_each_position':[{'from_position':p,'fit':lcg_check([r for r in trs if r['from_position']==p],q)}for p in range(1,6)]}
def rol8(x,r):return ((x<<r)|(x>>(8-r)))&255 if r else x
trs=transitions['xor8']; first=trs[0]
rotation=[(r,first['y']^rol8(first['x'],r))for r in range(8)]
for row in trs:rotation=[(r,b)for r,b in rotation if rol8(row['x'],r)^b==row['y']]
models['xor8']['rotate_then_xor_constant']={'transitions':len(trs),'candidates':rotation,'rotations_tested':list(range(8))}
out={'data':'Original-checked image/audio pairs with strict flags; no source transcript change.',
    'numeric_encoding':'z=7*(6*(row-1)+colIndex)+colorIndex; A..F=0..5, ROYGBIV=0..6.',
    'per_video_permutation_witnesses':permutation,'global_bijection_permutation':global_perm,
    'mask_recurrence_models':models,
    'limits':['A stream cipher with larger hidden state is not excluded.','Video number as initialization and7117 as key do not specify an algorithm; no unique cipher can be inferred from those labels.','The scalar masks are computed from both observed channels. Their existence is an identity, not proof of encryption.','A common two-input operation producing a third quantity remains possible.','Neither a message nor intentional encryption is proven.']}
(ROOT/'arcus_structure4_results.json').write_text(json.dumps(out,indent=2)+'\n')
notes='''ARCUS GRID – UMORDNUNG, ZUSTAND UND ZWEI EINGABEKANÄLE

Die drei vom Nutzer vorgeschlagenen Familien sind sinnvolle Suchrichtungen.
Der wiederholte Eingang allein beweist jedoch lediglich das Scheitern einer
festen direkten Zuordnung. Er beweist weder Verschlüsselung noch Klartext.

REINE UMORDNUNG INNERHALB EINES VIDEOS
Video64 enthält im Morse zweimalA1R, aber sechs verschiedene Bildtripel.
Jede beliebige Umordnung der sechs Paare lässt diese doppelte Eingabe bestehen.
Eine feste Funktion müsste ihr zweimal dieselbe Ausgabe zuweisen; dafür gibt
es unter den sechs verschiedenen Bildern keine Möglichkeit. Das gilt auch
bei einer eigenen festen Tabelle pro Videonummer. Eine Umordnung allein
repariert dieses Modell deshalb nicht. Video53 liefert ein weiteres Beispiel.
In umgekehrter Richtung liefert Video48 dieselbe Art Widerspruch.
Alle dafür benutzten Zeichen gehören zur streng unterstützten Teilmenge.

GLOBALE UMORDNUNG MIT FESTER BIJEKTION
Das sichtbareC5B erscheint neunmal. Kein Morsetripel kann häufiger als achtmal
vorkommen, selbst wenn alle sechs unklaren Schlussfarben beliebig gewählt
werden. Eine globale Umordnung plus eine feste bijektive Ersetzung bewahrt
diese Häufigkeiten und scheitert daher ebenfalls. Nicht-injektive oder
zustandsabhängige zusätzliche Schritte sind andere Modelle.

BEGRENZTE SKALARE SCHLÜSSELFOLGEN
Für die kanonische Zahlencodierung wurden die aus beiden Kanälen berechneten
Differenzwerte modulo252 und XOR-Bytes betrachtet. Innerhalb jedes Videos
wurde die Folge K[p+1]=(a*K[p]+b)modq mit globalen a,b geprüft; die erste
Schlüsselzahl darf pro Video beliebig sein. Zusätzlich durften die fünf
Schrittpositionen jeweils eigene feste a,b haben. Alle Parameter werden
exakt geprüft; früh auftretende Widersprüche stehen in der JSON.
Für XOR wurden außerdem alle acht Bitrotationen plus eine feste XOR-Konstante
als Folgeregel geprüft. Kein passendes Modell dieser Familien bleibt übrig.

Das schließt keine Enigma-artige Maschine oder kryptographische
Schlüsselstromerzeugung mit größerem verborgenem Zustand aus. Es zeigt nur,
dass diese konkreten einfachen Folgeregeln nicht passen. Videonummer als
Startwert und7117 als Grundschlüssel definieren für sich noch keinen Generator.

ZWEI GLEICHBERECHTIGTE KANÄLE
Differenz oder XOR können einen dritten Wert aus Bild und Ton erzeugen.
Dass derselbe Morsewert mit verschiedenen Bildern vorkommt, widerspricht
diesem Modell nicht. Die konkrete Tabelle dokumentiert solche Werte; eine
weitere überprüfbare Regel zur Interpretation fehlt weiterhin. Frühere
breite feste Byte-/Farbkodierungsprüfungen lieferten keinen lesbaren Klartext.

Code/Ergebnisse: arcus_structure4_analysis.py / arcus_structure4_results.json.
Die Prüfung verwendet keine frei an jedes Video angepassten Schlüssel und
keine nachträgliche Auswahl zufällig lesbarer kurzer Wortfragmente.
'''
(ROOT/'arcus_structure4_notes.txt').write_text(notes)
print(json.dumps({'permutation_witnesses':[(p['video'],p['direction'])for p in permutation],
 'global_permutation':global_perm,'recurrences':{k:v['constant_global_affine_recurrence']['exact_candidates']for k,v in models.items()},
 'phase_specific_exact_candidates':{k:[p['fit']['exact_candidates']for p in v['separate_affine_rule_for_each_position']]for k,v in models.items()},
 'rotation_candidates':rotation},indent=2))
