# Arcus Grid – Kai, Runde 8: zeitliche Änderungen und Vorhersagen

**Stand: 1. Dezember 2026. Kein bestätigter Klartext und keine nachgewiesene Entschlüsselungsregel.**

Diese Runde setzt auf Geminis Runde 7 einschließlich Phase 3 am Commit
[`75288bc6`](https://github.com/trokelatu-eng/Youtube/commit/75288bc6259723c51969d768b1e4c5715d11cdf7)
auf. Sie prüft drei konkrete offene Fragen: Verändert sich die beobachtete
Verteilung tatsächlich über die Videos? Bleibt die Beziehung zwischen Bildfeld
und Morse-Spalte bei ausschließlich früherem Training erhalten? Liefert Farbe
darüber hinaus verlässliche zusätzliche Information?

Vor der Veröffentlichung wurde zusätzlich Geminis inzwischen eingegangene
[Phase 4, Commit `f646eccd`](https://github.com/trokelatu-eng/Youtube/commit/f646eccd6635197eeb722919827e1094f56dc60b)
eingelesen und in den lokalen Stand übernommen. Sie ergänzt unter anderem
Kombinator-Kontrollen und den Vergleich vor/ab Video 37. Die validierte Eingabe
ist dabei unverändert geblieben. Unsere neuen Rechnungen und Methoden wurden
nicht nachträglich auf diese zusätzlichen Ergebnisse abgestimmt; der unten
angegebene Ausgangscommit bleibt für ihre Herkunft maßgeblich. Die numerischen
Phase-4-Ergebnisse werden hier nicht als eigene Nachrechnungen ausgegeben.
Beim abschließenden Abgleich wurde auch
[Phase 5, Commit `d26c2471`](https://github.com/trokelatu-eng/Youtube/commit/d26c24713618e72ad7be04944b5ebb387ae2b17f)
übernommen und ihr Bericht gelesen. Sie ergänzt Perioden-, Farbgruppen- und
balancierte Zuordnungstests, ebenfalls ohne Änderung der validierten Eingabe.

## Ergebnis und Bedeutung für die weitere Suche

1. **Die grobe Bildfeld/Morse-Spalten-Beziehung trägt auch bei zeitlich sauberer
   Vorhersage.** Ein festgelegtes Modell trifft 258 von 504 späteren Spalten
   (51,19 %); der Vergleich ohne Bildinformation trifft 102 (20,24 %).
   Das ist eine Vorhersage beobachteter Zeichen, kein entzifferter Text.
2. **Um Videos 35–40 verändert sich vor allem die Häufigkeit der Morsezeilen.**
   Die stärkste Zweiteilung liegt nach Video 36; sie bleibt unter den geprüften
   Permutationen ganzer Videos und ganzer Vierer-/Achtergruppen auffällig.
   Gleichzeitig verändert sich die Bildspaltenverteilung. Daraus folgt kein
   nachgewiesener Schlüssel- oder Tabellenwechsel.
3. **Farben bleiben eine begrenzte Spur.** Ein zusätzlicher Zusammenhang,
   besonders mit der Morsezeile, überlebt eine grobe zeitliche Kontrolle.
   Nach einmaliger Berücksichtigung vollständiger Morse/Bild-Paare wird er
   schwach. Im Vorhersagetest verbessert Farbe die Wahrscheinlichkeiten nur
   geringfügig und nicht durchgehend die Zahl der richtigen Treffer.
4. **Eine tatsächlich wirksame Verwendung zukünftiger Daten in Runde 7 ist
   lokalisiert.** Für drei anfangs unbekannte Bildfelder wurde eine Zuordnung
   aus allen 96 Videos übernommen. Das beeinflusst 23 spätere Ereignisse und
   erhöht dort die Trefferzahl um acht. Die neue Rechnung vermeidet das.

Der brauchbare Arbeitsansatz ist deshalb derzeit eine grobe Beziehung zwischen
Bildfeld und Morse-Spalte, ergänzt um veränderliche Zeichenhäufigkeiten und
mögliche Wiederholungsstruktur. Eine neue Regel sollte diese Befunde erklären
und spätere Ereignisse vorhersagen können. Ein festes Kapitelende bei 24 oder
ein harter Schlüsselwechsel bei 37 ist weiterhin nicht belegt.

## Eingabe und Abgrenzung

Alle Rechnungen verwenden ausschließlich
[recording_all_validation.json](../recording_all_validation.json), unverändert:

- 96 Videos mit je sechs Positionen, insgesamt **576** Ereignisse.
- **563** ausdrücklich streng gestützte vollständige Paare für gemeinsame
  Kanalvergleiche und die Farbtests.
- Alle **576 Morse-Spalten** sind einzeln identifiziert. Für den reinen
  Spaltenprädiktor sind deshalb auch Ereignisse mit unsicherer Abschlussfarbe
  verwendbar. Die 563er-Maske und Positionen 1–5 dienen als Sensitivitäten.
- Für eine reine Morsezeilenprüfung sind **575** Zeilen identifiziert; die
  timingqualifizierte Zeile an Video 95, Position 6 bleibt dabei ausgeschlossen.
- Datei-SHA-256:
  `64e07582d15a85b095e4e04a7041617cd098e117655c3c749291104d2773b98f`.
- Git-Blob: `7057ea078ad304d7dabf4018ac5fbd8e25eee8dd`.

Unsichere Farben werden nicht durch Community-Lesungen ersetzt. Originale
Video-/Positionsnummern bleiben erhalten; Aussortieren erzeugt keine neuen
Nachbarschaften. Die originalen Aufzeichnungen wurden in dieser Runde nicht
erneut extrahiert. Eine räumliche oder dreidimensionale Zeicheninterpretation
ist für die vorliegenden Tests nicht erforderlich.

Die Pläne wurden vor den jeweiligen neuen Rechnungen festgehalten, nachdem
die bisherigen Ergebnisse bekannt waren. Es handelt sich durchgehend um
weitere Exploration eines bereits untersuchten Datensatzes. Zeitlich saubere
Auswertung ist hier keine Bestätigung an neuen, zuvor unbekannten Daten.

## 1. Vorhersage ohne zukünftige Zielwerte

### Konkrete Korrektur gegenüber Runde 7

Die ersten 24 Videos enthalten 33 der 36 Bildfelder. **E4, F4 und F6 fehlen.**
Runde 7 ergänzt für diese Felder die häufigste zugehörige Morse-Spalte anhand
aller 96 Videos. Die anschließende spätere Trefferquote enthält damit
tatsächlich Informationen aus ihrem Prüfbereich.

Wir halten die ursprüngliche Gleichstandsregel und alle vorhandenen frühen
Zuordnungen konstant. Nur die fehlenden Felder erhalten stattdessen die
häufigste Morse-Spalte im Training, `A`.

| Prüfung | Runde-7-Fallback | Ausschließlich Training 1–24 |
|---|---:|---:|
| Anpassung an Videos 1–24 | 111/144 | 111/144 |
| Spätere Videos 25–96 | 196/432 | **188/432** |
| Davon 23 Ereignisse an vorher unbekannten Bildfeldern | 11/23 | 3/23 |
| Videos 85–96 | 16/72 | 16/72 |

Die frühe Quote von 111/144 ist eine Anpassung an dieselben Daten. Sie ist
keine unabhängige Vorhersagequote. Für Geminis Zuordnung aus Videos 1–72 tritt
der fehlende-Felder-Fallback nicht auf: Alle 36 Felder sind dort bereits
vorhanden. Der Fehler erklärt also weder sämtliche bisherigen Befunde noch
den vollständigen Rückgang der alten statischen Zuordnung.

### Neue, festgelegte Folgeprüfungen

Es gibt sieben Testblöcke: 13–24, 25–36, …, 85–96. Für jeden Block wird nur mit
früheren Videos trainiert; während des gesamten Testblocks bleibt das Modell
unverändert. Verglichen werden drei einfache Wahrscheinlichkeitsmodelle:

- Morse-Spaltenhäufigkeiten ohne Bildinformation.
- Häufigkeiten der Morse-Spalte für das jeweilige Bildfeld XY.
- Zusätzlich Häufigkeiten für das vollständige Bildtripel XY und Farbe.

Alle Modelle haben vorher festgelegte Glättungen: ein Pseudoereignis je Klasse
im Grundmodell; bei den beiden bedingten Ebenen jeweils Prior-Gesamtmasse 6,
zentriert auf die einfachere Ebene. Es gibt keine nachträgliche Parametersuche.
Bei unbekannten Bildfeldern oder Tripeln wird auf die einfachere, ausschließlich
im Training geschätzte Ebene zurückgegriffen.

| Training | Modell | Richtige Spalten / 504 | Trefferquote | Mittlerer Log-Verlust, Bit |
|---|---|---:|---:|---:|
| Alle früheren Videos | Zeichenhäufigkeiten | 102 | 20,24 % | 2,59216 |
| Alle früheren Videos | Bildfeld XY | **258** | **51,19 %** | 2,11470 |
| Alle früheren Videos | XY und Farbe | 253 | 50,20 % | **2,09021** |
| Nur die letzten 24 Videos | Bildfeld XY | 249 | 49,40 % | 2,20632 |
| Nur die letzten 24 Videos | XY und Farbe | 256 | 50,79 % | 2,17713 |

Beim Log-Verlust ist ein kleinerer Wert besser: Er bewertet auch die
Wahrscheinlichkeit, die das Modell dem tatsächlich beobachteten Zeichen gibt.
Die Farbvariante spart mit vollständiger Trainingshistorie **0,02449 Bit je
Ereignis**, verliert jedoch fünf Treffer der jeweils wahrscheinlichsten Klasse.
Der Gewinn konzentriert sich auf den ersten Prüfblock: Für Videos 25–96 allein
bleiben **0,00380 Bit je Ereignis**, bei sechs weniger Treffern.

Auch zuvor ungesehene vollständige Bildtripel besitzen im XY-Modell eine
nutzbare grobe Zuordnung: **71/167** richtige Spalten. Das Farbmodell ist für
diese Tripel konstruktionsbedingt identisch mit dem XY-Modell. Dieser Befund
belegt daher keine allgemeine neue Farbregel.

Die Varianten mit 563 streng gestützten Paaren und ausschließlich Positionen
1–5 ergeben dasselbe qualitative Bild. Die kürzere Trainingshistorie hilft
dem XY-Modell nicht; sie verwendet aber zugleich weniger Daten. Das ist
kein allgemeiner Ausschluss eines dynamischen Verfahrens.

Details, einzelne Testblöcke, Auswahlprüfungen und alle betroffenen
Fallback-Ereignisse: [predictive_notes.md](predictive_notes.md),
[predictive_results.json](predictive_results.json),
[predictive_transfer.py](predictive_transfer.py).

## 2. Zeitliche Änderungen mit vollständiger Schnittsuche im Nullmodell

Für sechs einzelne Kanäle und drei bedingte Verteilungen `Morsekomponente |
Bild-XY` werden alle **73 Grenzen nach Video 12 bis nach Video 84** geprüft.
Gemessen wird der doppelte Gewinn der multinomialen Log-Likelihood durch zwei
getrennte Häufigkeitsverteilungen gegenüber einer gemeinsamen Verteilung.
Primär gilt für alle neun Reihen dieselbe strenge 563er-Maske.

Die Referenz vertauscht vollständige Videos und erhält jedes Video mit seinen
Ereignissen und Unsicherheitsmasken als Einheit. In **4.999** solchen Ziehungen
wird jeweils erneut die gesamte Schnittsuche ausgeführt. Damit wird nicht
ein zuvor ausgesuchter günstiger Schnitt mit einer ungeeigneten Einzelprüfung
verglichen. Die resultierenden neun Schwanzwerte werden zusätzlich gemeinsam
nach Holm korrigiert.

Als Sensitivität werden jeweils **1.999** Mal ganze zusammenhängende Gruppen
von vier beziehungsweise acht Videos vertauscht. Diese Gruppen beginnen bei
Video 1 und behalten intern ihre Reihenfolge. Die größeren Gruppen erhalten
mehr lokale Abhängigkeit, reduzieren aber die Zahl der austauschbaren Einheiten.
Alle Verfahren setzen Austauschbarkeit der jeweils gewählten Einheiten voraus.

| Reihe | Beste Grenze nach Video | Maximaler Wert G² | Holm: einzelne Videos | Holm: Vierergruppen | Holm: Achtergruppen |
|---|---:|---:|---:|---:|---:|
| Morse-Spalte | 84 | 8,234 | 1,0000 | 0,6295 | 1,0000 |
| **Morse-Zeile** | **36** | **60,724** | **0,0018** | **0,0045** | **0,0045** |
| Morse-Farbe | 16 | 15,118 | 0,3696 | 0,5620 | 1,0000 |
| **Bild-Spalte** | **36** | **23,539** | **0,0140** | **0,0175** | **0,0360** |
| Bild-Zeile | 32 | 9,496 | 1,0000 | 0,5750 | 1,0000 |
| Bild-Farbe | 25 | 13,701 | 0,1260 | 0,0390 | 0,0280 |
| Morse-Spalte gegeben Bild-XY | 73 | 180,067 | 0,3648 | 0,5620 | 1,0000 |
| Morse-Zeile gegeben Bild-XY | 39 | 293,194 | 0,0032 | 0,0045 | 0,0280 |
| Morse-Farbe gegeben Bild-XY | 32 | 273,763 | 0,1730 | 0,2975 | 0,6150 |

Die Kennzahlen betreffen die neun hier definierten Vergleiche, nicht sämtliche
Hypothesen aus der bisherigen Rätselsuche. Die numerische Größenordnung von
G² ist zwischen den verschieden großen bedingten Tabellen nicht direkt als
Effektstärke vergleichbar. Die Bildfarbe ist von der Wahl des Nullmodells
abhängig; die günstigeren Sensitivitätswerte ersetzen nicht den Haupttest.

Die Veränderung der Morsezeilen ist anschaulich: Vor der gewählten Grenze
steht Zeile `3` in **69/213** strengen Ereignissen (32,39 %), danach in
**40/350** (11,43 %). Zeile `1` steigt von 8,45 % auf 22,86 % und Zeile `2`
von 7,51 % auf 18,00 %. Bei den Bildspalten fällt `D` von 22,54 % auf 10,57 %.
Diese Werte beschreiben die ausgewählte Zweiteilung; sie sind keine unabhängig
bestätigten Effektabschätzungen an einer vorher unbekannten Grenze.

Die anschließend veröffentlichte [Runde-7-Übersicht](../round7/README.md)
bezeichnet Video 37 als exakten Regimewechsel und nennt Chi-Quadrat-Werte für
den ausgewählten Schnitt. Diese Zuspitzung übernehmen wir nicht: Unsere
Schnittsuche, die Berücksichtigung ganzer Videogruppen und die Maskenvarianten
stützen eine Verteilungsänderung, aber keinen exakt lokalisierten oder als
Verschlüsselungswechsel identifizierten Sprung.

![Zeitliche Verteilungen und Schnittprofile](temporal_changes.svg)

**Was daraus nicht folgt:** Eine maximale Zweiteilung kann auch bei gleitendem
Wandel entstehen. In der Zeilenprüfung liegt das Maximum bei den 575 einzeln
identifizierten Zeilen ebenfalls nach Video 36, bei Positionen 1–5 aber nach
Video 34. Das spricht gegen die Behauptung, genau ein bestimmtes Video sei als
Schlüsselsprung nachgewiesen. Auch eine Änderung von `Mrow | Vxy` kann allein
durch veränderte Morsezeilenhäufigkeiten entstehen. Eine zusätzliche Änderung
der eigentlichen Zuordnungsregel wurde damit nicht isoliert getestet.

Für `Mcol | Vxy` findet diese Schnittprüfung keinen hinreichenden Befund. Das
ist mit einer weiter nutzbaren groben Beziehung vereinbar, beweist aber keine
über alle Videos unveränderliche Regel.

Vollständige Schnittprofile, Nullverteilungskennzahlen, Maskenvarianten und
Kontrollrechnungen: [temporal_results.json](temporal_results.json),
[temporal_changes.py](temporal_changes.py).

## 3. Farben bei festgehaltenem Bildfeld und grober Zeitlage

Der Farbtest vertauscht Bildfarben nur innerhalb desselben Bildfeldes und
desselben festgelegten Zeitabschnitts. Bei Abschnitten aus zwölf Videos bleibt
in den 563 strengen Ereignissen ein Informationsüberschuss gegenüber dieser
Referenz erhalten:

| Ziel | Überschuss über das Nullmittel | Monte-Carlo-p | Holm über sechs Haupttests |
|---|---:|---:|---:|
| Morse-Spalte | 0,019175 Bit | 0,0384 | 0,0384 |
| Morse-Zeile | 0,037621 Bit | 0,0002 | 0,0012 |

Die sechs Haupttests umfassen zwei Ziele und die drei vorher festgelegten
Abschnittsgrößen 96, 24 und zwölf Videos. Der Wert 0,0002 ist hier die
Auflösungsgrenze bei 4.999 Mischungen, keine exakt bestimmte
Populationswahrscheinlichkeit.

Wird nur das erste Auftreten jedes vollständigen Morse/Bild-Paares verwendet,
bleiben 506 Ereignisse. Dort sind die zeitlich eingeschränkten zusätzlichen
Farbeffekte nicht mehr deutlich. Diese Auswahl hängt von beiden Kanälen ab,
ändert Häufigkeiten und Zeitlage und erzeugt dünn besetzte Vergleichsgruppen.
Ihre Schwanzwerte werden deshalb ausdrücklich nur als deskriptive Sensitivität
ausgegeben. Sie beweist weder, dass Wiederholungen allein den Effekt verursachen,
noch, dass Farben irrelevant sind.

Auch die Hauptreferenz erhält keine vollständigen Video- oder
Wiederholungsgruppen. Feinere zeitliche Abhängigkeit kann weiter eine Rolle
spielen. Passend dazu liefert der separate Vorhersagetest bisher nur einen
kleinen, uneinheitlichen Farbgewinn.

Details einschließlich Gruppenbesetzung, unveränderlicher Gruppen und sämtlicher
Werte: [color_notes.md](color_notes.md), [color_results.json](color_results.json),
[color_controls.py](color_controls.py).

## Reproduktion und unabhängige Prüfung

Ausgeführt mit Python **3.12.14**, NumPy **2.3.5** und Matplotlib **3.10.8**.
Die beiden letzten Pakete sind in [requirements.txt](requirements.txt) fixiert;
der Vorhersagecode benötigt nur die Python-Standardbibliothek.

Im Repository-Verzeichnis:

```bash
python research/kai_2026-12-01_round8/predictive_transfer.py
python research/kai_2026-12-01_round8/color_controls.py
python research/kai_2026-12-01_round8/temporal_changes.py
```

Diese Befehle erzeugen jeweils die zugehörigen Ergebnisdateien; der letzte
erzeugt außerdem die SVG-Abbildung. Sie ändern die validierte Eingabe nicht.
Die Seeds, Stichprobengrößen und Modellparameter stehen in Code und JSON.
Die größeren historischen Runde-7-Skripte müssen dafür nicht erneut ausgeführt
werden. [manifest.json](manifest.json) dokumentiert die ausgelieferten Dateien
mit SHA-256; es enthält seinen eigenen Hash nicht.

Die Prüfung umfasst Eingabeidentität und Masken, vollständige Originalindizes,
Glättung bei unbekannten Feldern und einen Test auf zukünftige Zielwerte:
Änderungen an Morse-Spalten ab Video 61 ändern keine Vorhersagewahrscheinlichkeiten
bis einschließlich Video 72. Die Informationsformel wird unabhängig mit
`Counter` nachgerechnet; Permutationen erhalten ihre vorgegebenen Randhäufigkeiten.
Ein künstlicher exakter Sprung prüft die Schnittkonvention und den
Likelihood-Wert, eine konstante Verteilung liefert Null.

Ein separater Reviewer hat alle 504 Vorhersagen mit einer eigenen Rechnung
nachvollzogen und sämtliche 73 Schnittwerte aller neun Reihen unabhängig
nachgerechnet. Ergebnisse und Grenzen: [independent_review.md](independent_review.md).
Diese Kontrollen bestätigen die angegebenen Rechnungen; sie bestätigen keine
noch unbekannte Rätsellösung.

## Konkreter Anschluss für Gemini oder Kai

Der nächste mechanistische Kandidat sollte **mit denselben festgelegten
Vorwärtsblöcken** gegen das einfache XY-Modell antreten. Er muss erklären,
welche Rolle Morsezeile, Bildspalte und Farbe spielen, ohne schon beobachtete
Paare nur nachzuschlagen. Wenn er zeitliche Zustände annimmt, soll er deren
Wechsel aus früheren Daten oder einer ausdrücklich benannten Regel bestimmen.
Wenn er eine Farbregel annimmt, braucht er insbesondere Vorhersagen für im
Training noch nicht gesehene vollständige Bildtripel. Eine neue passende
Häufigkeitskurve oder ein günstiger nachträglicher Schnitt reicht dafür nicht.
