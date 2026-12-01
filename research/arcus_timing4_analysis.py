"""Whole-series timing and gap checks, separate from text identification.

Lattice units and observed regions are from the signal-only decoder. Text
length comparisons explicitly use the unchanged community transcript and do
not determine uncertain terminal colours.
"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
audio = json.loads((ROOT/'recording_all_audio_independent.json').read_text())
visual = json.loads((ROOT/'recording_all_visual_title_alignment_independent.json').read_text())
source = json.loads((ROOT/'arcus_data.json').read_text())
transcript = {v['video']: v['fullMorse'] for v in source['videos']}
codes = {'A':'.-','B':'-...','C':'-.-.','D':'-..','E':'.','F':'..-.',
         'G':'--.','I':'..','O':'---','R':'.-.','V':'...-','Y':'-.--',
         '1':'.----','2':'..---','3':'...--','4':'....-','5':'.....','6':'-....'}
def units(text):
    if '?' in text: return None
    return sum(sum(1 if e=='.' else 3 for e in codes[c])+len(codes[c])-1 for c in text)+17*3+5*4

rows, gaps = [], []
for af,vf in zip(audio['files'],visual['files']):
    assert af['source_sha256']==vf['source_sha256']
    for a,v in zip(af['blocks'],vf['blocks']):
        assert a['block']==v['block']
        if not v['complete_play_candidate']: continue
        n=v['video']; u=a['onset_lattice']['unit_s']; U=units(transcript[n])
        rows.append({'video':n,'file_index':af['file_index'],'source_filename':af['source_filename'],
            'block':a['block'],'unit_s':u,'lattice_coherence':a['onset_lattice']['coherence'],
            'audio_region_s':a['audio_region_s'],'observed_rms_span_s':a['audio_region_s'][1]-a['audio_region_s'][0],
            'transcript_standard_units':U,'transcript_units_times_measured_unit_s':None if U is None else U*u,
            'unit_below_23_9ms':u<.0239})
        cs=a['characters']
        for i in range(len(cs)-1):
            end=cs[i]['observed_region'][1]; start=cs[i+1]['observed_region'][0]
            expected=7 if (i+1)%3==0 else 3
            measured=(start-end)/u
            gaps.append({'video':n,'after_character':i+1,'after_triplet':(i+1)//3 if (i+1)%3==0 else None,
                'expected_nominal_units':expected,'rms_gap_units':measured,'gap_s':start-end,
                'region_end_s':end,'next_region_start_s':start,'source_filename':af['source_filename'],
                'large_departure_from_typical_rms_gap':abs(measured-expected+.3)>.8})

assert len(rows)==96 and sorted(r['video'] for r in rows)==list(range(1,97))
assert len(gaps)==1632
known=[r for r in rows if r['transcript_standard_units'] is not None]
short=[r for r in known if r['transcript_standard_units']<=247]
long=[r for r in known if r['transcript_standard_units']>=249]
by_units={}
for r in known:by_units.setdefault(str(r['transcript_standard_units']),[]).append({'video':r['video'],'unit_ms':r['unit_s']*1000})
gap_summary={}
for expected in (3,7):
    g=[x['rms_gap_units'] for x in gaps if x['expected_nominal_units']==expected]
    gap_summary[str(expected)]={'count':len(g),'quantiles_0_1_50_99_100pct':np.quantile(g,[0,.01,.5,.99,1]).tolist()}
summary={
    'full_videos':96,'transcript_complete_videos_for_length_comparison':len(known),
    'short_texts_up_to_247_units':{'count':len(short),'all_units_above_23_9ms':all(r['unit_s']>.0239 for r in short),
        'range_ms':[min(r['unit_s'] for r in short)*1000,max(r['unit_s'] for r in short)*1000]},
    'long_texts_from_249_units':{'count':len(long),'all_units_below_23_9ms':all(r['unit_s']<.0239 for r in long),
        'range_ms':[min(r['unit_s'] for r in long)*1000,max(r['unit_s'] for r in long)*1000]},
    'all_observed_units_range_ms':[min(r['unit_s'] for r in rows)*1000,max(r['unit_s'] for r in rows)*1000],
    'gap_summary':gap_summary,
    'large_gap_departures':[g for g in gaps if g['large_departure_from_typical_rms_gap']],
    'video69_interpretation':'Approximately four additional units between groups5 and6; text itself agrees with transcript. A cause or message is not established.',
    'video56_interpretation':'One locally shorter measured gap before character17; inspect pulse shapes rather than infer an intentional deletion.',
    'duration_inference_limit':'Longer transcript strings have shorter measured units, consistent with a length-related production or processing effect. No exact common normalization rule is established. Equal transcript lengths have different tempos. No missing colour is inferred from this relation.'
}
out={'method':'All96 signal-only onset lattices and1632 observed RMS inter-character gaps, then a clearly conditional comparison with transcript lengths.',
    'boundary_bias':'5ms RMS envelope extends detected tones; ordinary gaps measure about0.3unit below nominal3/7. This is not a new Morse spacing rule.',
    'summary':summary,'videos':rows,'gaps':gaps,'tempos_grouped_by_transcript_unit_count':by_units}
(ROOT/'arcus_timing4_results.json').write_text(json.dumps(out,indent=2)+'\n')

fig,axes=plt.subplots(1,2,figsize=(11,4.7))
axes[0].scatter([r['transcript_standard_units'] for r in short],[r['unit_s']*1000 for r in short],s=26,color='#1676a2',label='Bis247 Einheiten')
axes[0].scatter([r['transcript_standard_units'] for r in long],[r['unit_s']*1000 for r in long],s=26,color='#b25a22',label='Ab249 Einheiten')
axes[0].axhline(24,color='#777777',ls='--',lw=1)
axes[0].set(xlabel='Morselänge laut Transkript (Einheiten)',ylabel='Gemessene Punkteinheit (ms)',title='Das Tempo hängt mit der Nachrichtenlänge zusammen')
axes[0].legend(fontsize=8);axes[0].grid(alpha=.16)
gg=[g for g in gaps if g['expected_nominal_units']==7]
axes[1].scatter([g['video'] for g in gg],[g['rms_gap_units'] for g in gg],s=13,color='#1676a2',alpha=.6)
q=next(g for g in gg if g['video']==69 and g['after_character']==15)
axes[1].scatter([69],[q['rms_gap_units']],s=45,color='#b25a22')
axes[1].annotate('Video69: zusätzliche Pause',xy=(69,q['rms_gap_units']),xytext=(24,10.05),arrowprops={'arrowstyle':'->','color':'#555555'},fontsize=9)
axes[1].set(xlabel='Videonummer',ylabel='Gemessene Gruppenpause (Punkteinheiten)',title='Eine deutlich längere Gruppenpause')
axes[1].grid(alpha=.16)
fig.suptitle('Arcus Grid: vollständige Timingkontrolle',fontsize=14)
fig.text(.02,.015,'Links: bedingte Rechnung mit dem unveränderten Transkript; Video27 ausgenommen. Rechts: RMS-Grenzen liegen etwas innerhalb der nominellen Pausen.',fontsize=7.6)
fig.tight_layout(rect=(0,.06,1,.94));fig.savefig(ROOT/'arcus_timing4_observed.png',dpi=180);plt.close(fig)
notes=f'''ARCUS GRID – TEMPO UND PAUSEN IN ALLEN 96 VIDEOS

Quelle: sechs Bildschirmaufnahmen, unabhängig extrahierte Zeichenregionen
und sichtbare Titel. Keine zusätzliche Ton- oder Zeicheninterpretation durch
diese Auswertung. Die Textlängen stammen ausdrücklich aus dem unveränderten
Transkript; unbekannte/abgeschnittene Endfarben werden damit nicht ergänzt.

Die {len(short)} vollständig transkribierten Folgen mit höchstens247 Einheiten
haben Punkteinheiten nahe24ms. Alle {len(long)} Folgen ab249 Einheiten liegen
darunter. Das entspricht einer Grenze nahe sechs Sekunden bei24ms. Der
Zusammenhang ist deskriptiv und spricht für einen Effekt der Nachrichtenlänge.
Welcher Erzeugungs-/Verarbeitungsschritt ihn verursacht, bleibt unbewiesen.
Gleich lange transkribierte Folgen haben unterschiedliche Tempi, beispielsweise
die Videos20,40,75 und94 mit jeweils261 Einheiten. Eine universelle exakte
Regel allein aus dieser Zeichenlänge reicht daher nicht aus. Insbesondere
ist dies kein Verfahren zur Ergänzung vonB6? in Video27.

Alle1632 Pausen zwischen den18 Zeichen wurden gemessen:1152 Zeichenpausen
und480 Gruppenpausen. Wegen der RMS-Hüllkurve liegen die gewöhnlichen
gemessenen Lücken bei ungefähr2,7 bzw6,7 Einheiten statt den idealen3/7.
Diese Messgrenze darf nicht als neue Kodierungsregel ausgegeben werden.

Video69 hat zwischen dem fünften und sechsten Tripel eine zusätzliche Pause
von ungefähr vier Einheiten: Ende der Region des15.Zeichens89,058s, Beginn
des16.Zeichens89,315s in Datei22-41-43. Das sind ungefähr257ms bzw10,70
gemessene Einheiten. Die anderen Gruppenpausen liegen um6,7 Einheiten.
Das erklärt, weshalb seine Tonspanne rund96ms länger als die einfache
Standardrechnung ist, obwohl die gelesenen Zeichen mit der Tabelle stimmen.
Die Ursache bleibt offen; ein einzelner längerer Abstand ist kein Klartext.

Video56 besitzt außerdem eine kürzere lokale Messlücke vor Zeichen17
(45ms). Aus einer solchen Signalabweichung allein folgt keine absichtliche
Kürzung einer Morse-Einheit. Die Zeichenprüfung bleibt beim Audioaudit.

Dateien: arcus_timing4_results.json enthält alle96 Tempozeilen und1632 Lücken;
arcus_timing4_observed.png visualisiert den Längenzusammenhang und Video69.
Wiederholung: python3 arcus_timing4_analysis.py; benötigt NumPy/Matplotlib.
'''
(ROOT/'arcus_timing4_notes.txt').write_text(notes)
print(json.dumps(summary,indent=2))
