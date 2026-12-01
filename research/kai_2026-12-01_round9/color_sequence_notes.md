# Farbpaare: Kennzeichnungs-Audit und zeitliche Vorhersage

## Vor der Rechnung festgelegtes Vorgehen

Ausgangscommit: `64f69cb5253b9aa8d401eb2971d708c7004159f1`.
Eingabe ausschließlich `research/recording_all_validation.json`; alle 576
Bildfarben sind bekannt. Es werden nur die fünf unmittelbaren Übergänge
innerhalb jedes Videos verwendet: 480 Übergänge, keine neuen Nachbarschaften
durch Filtern und keine Verbindung über Videogrenzen.

Der Archivbericht `Arcus_Farbpaare_und_Originalton_Runde_3.txt` enthält bereits
die eindeutige beste Paarung OY/GB/IV mit R als Einzelfarbe und einen
Maximalwertvergleich über alle 105 Paarungen bei 10.000 Umordnungen. Eine
erneute Rechnung ist eine Replikation anhand der validierten Quelle und
keine neue unabhängige Entdeckung. Geminis Runde 8 benennt dieselbe Struktur
als XOR=1 unter der Nummerierung ROYGBIV=1..7.

### Audit und Replikation

Alle 5.040 bijektiven Zuweisungen der Farben zu 1..7 werden auf ihre
XOR=1-Kanten reduziert. Diese bestehen aus drei disjunkten ungerichteten
Paaren und einer Einzelfarbe. Erwartet werden 105 verschiedene Paarungen,
jeweils 48 äquivalente Nummerierungen. Angegeben werden echte Gleichstandsränge
und die Multiplikität, statt einer von lexikografischer Sortierung abhängigen
Einzelposition.

9.999 feste Monte-Carlo-Ziehungen (Seed 2026120109) vertauschen die sechs
Positionen jedes Videos unabhängig. Jede Ziehung erhält das genaue
Farbinventar jedes Videos. Verglichen werden die bekannte Paarung und das
Maximum über sämtliche 105 Paarungen, wobei letzteres in jeder Ziehung neu
bestimmt wird. Die Formel für den einseitigen Monte-Carlo-Schwanzwert ist
`(1 + Anzahl[Nullwert >= Beobachtung]) / 10000`. Dieser Vergleich kontrolliert
nur die hier definierte Paarungssuche, nicht die gesamte Forschungsgeschichte.
Die Nullannahme verlangt Austauschbarkeit der Positionen innerhalb eines
Videos; sie erhält keine positionsspezifischen Häufigkeiten.

### Neue Vorwärtsprüfung

Sieben Testblöcke sind Videos 13–24, 25–36, …, 85–96. Das Training umfasst
jeweils ausschließlich alle früheren Videos. Alle Parameter bleiben während
eines Testblocks unverändert. Prognostiziert wird die nächste Bildfarbe nach
Beobachtung der unmittelbar vorherigen Bildfarbe im selben Video. Das ist
eine Ein-Schritt-Vorhersage, keine Vorhersage eines gesamten Videos ohne
laufende Beobachtung.

Vier vorher festgelegte Modelle:

1. **Marginal:** Ziel-Farbhäufigkeiten im Training, je Farbe ein Pseudoereignis.
2. **Markov:** eigene Zielverteilung für jede vorherige Farbe; Prior-Gesamtmasse
   7, zentriert auf die Marginalverteilung.
3. **Feste Paarung:** OY/GB/IV, R ungepaart. Ein gemeinsamer nichtnegativer
   Log-Gewichtszuschlag `beta` erhöht die Wahrscheinlichkeit der Partnerfarbe:
   `p(b|a) = q(b) * exp(beta * I[b=partner(a)]) / Z(a)`.
   Für die ungepaarte Farbe gilt `p=q`. `q` stammt aus Modell 1. `beta` maximiert
   ausschließlich im Training die Log-Likelihood minus `beta**2/2`.
   Die feste Paarung ist aus früherer Exploration desselben Gesamtdatensatzes
   bekannt; zeitliche Parametertrennung macht sie nicht unabhängig bestätigt.
4. **Im Training gewählte Paarung:** dasselbe Modell, jedoch werden sämtliche
   105 Paarungen im jeweiligen Training angepasst und die mit der höchsten
   penalisierten Trainings-Likelihood gewählt. Gleichstände werden in der
   dokumentierten ROYGBIV-Indexreihenfolge aufgelöst. Auch diese Auswahl erfolgt
   ohne Einsicht in den Testblock.

Hauptmaß ist mittlerer negativer Logarithmus der Wahrscheinlichkeit der
tatsächlichen Farbe (Bit; kleiner besser). Ergänzend werden richtige
wahrscheinlichste Farben, Brier-Verlust und einzelne Blockergebnisse berichtet.
Bei gleichen Vorhersagewahrscheinlichkeiten gilt ROYGBIV-Reihenfolge.
Es gibt keine nachträgliche Auswahl von Glättung oder Regularisierung.
Die Daten sind bereits umfangreich untersucht; alle Ergebnisse bleiben
explorativ und sind keine Entschlüsselung.

Relevante Prüfungen: bekannte Eingabeidentität und 96×6-Indizes, 480 echte
Übergänge, vollständige Enumeration 105×48=5.040, exakte Multiset-Erhaltung,
normierte positive Wahrscheinlichkeiten und Invarianz bereits eingefrorener
Prognosen bei Änderung späterer Zielwerte.

## Ergebnisse

### Die 5.040 Nummerierungen sind 105 verschiedene Paarhypothesen

Die vollständige Enumeration ergibt genau **105 Paarungen mit jeweils 48
äquivalenten Nummerierungen**. OY/GB/IV mit R ungepaart ist die einzige
Paarung mit dem Maximum **101/480**. Keine der 5.040 Nummerierungen erzielt
mehr Treffer; 48 erzielen dieselben 101 Treffer. Der korrekte Wettbewerbsrang
der natürlichen Nummerierung ist daher **geteilter Rang 1**, nicht eine
eigenständige statistische Position 22. Die 22 entsteht in Runde 8 durch die
lexikografische Sortierung der gleich guten Zeichenfolgen.

Die Äquivalenz folgt auch ohne Daten: Den drei Paaren lassen sich die
Codepaare `{2,3}`, `{4,5}`, `{6,7}` in 3! Reihenfolgen zuweisen; jedes Paar
lässt sich in zwei Richtungen orientieren. Somit gibt es `3! × 2³ = 48`
Nummerierungen für dieselben beobachteten Kanten. Die ungepaarte Farbe erhält
Code 1. Diese Statistik kann weder diese Orientierungen noch ein
tatsächliches niederwertiges Datenbit bestimmen.

| Bekanntes Paar | Erste → zweite Farbe | Zweite → erste Farbe | Gesamt | Exakte Inventar-Erwartung |
|---|---:|---:|---:|---:|
| OY | 15 | 17 | 32 | 27,3333 |
| GB | 21 | 17 | 38 | 22,0000 |
| IV | 21 | 10 | 31 | 18,6667 |
| Summe | 57 | 44 | **101** | **68,0000** |

Die Erwartung hält je Video das genaue Farbinventar fest. Sie übernimmt
keine geschätzte Nullmitte als exakte Zahl. Bei 9.999 erneuten Mischungen
beträgt das Mittel der bekannten Paarung 68,01560. Das jeweils beste Ergebnis
über alle 105 Paarungen hat Mittel **81,17372**, Standardabweichung 3,95000
und Maximum **100**. Keine Mischung erreicht den beobachteten Wert 101;
der Plus-eins-Schwanzwert ist **0,0001**, die Auflösungsgrenze dieser Rechnung.
Das reproduziert den bereits archivierten Befund. Es bestätigt weder eine
Nachricht noch eine konkrete Bitkodierung und ist keine neue unabhängige
Bestätigung nach Auswahl des Musters.

### Ein kleiner Vorhersagegewinn, keine Farbentschlüsselung

Die sieben späteren Testblöcke enthalten zusammen **420** Ein-Schritt-
Vorhersagen. Die frühesten zwölf Videos werden nur zum ersten Training
verwendet. Alle sieben Wahrscheinlichkeiten werden bewertet, nicht nur der
jeweilige Treffer der wahrscheinlichsten Farbe.

| Modell | Richtige Farben / 420 | Trefferquote | Log-Verlust, Bit | Gewinn gegenüber Marginal, Bit |
|---|---:|---:|---:|---:|
| Marginalverteilung | 62 | 14,76 % | 2,824850 | — |
| Vollständige Übergangstabelle | 79 | 18,81 % | 2,860651 | −0,035801 |
| Bekannte feste Paarung, trainierter Zuschlag | **89** | **21,19 %** | **2,789036** | **0,035814** |
| Paarung und Zuschlag ausschließlich im Training gewählt | 79 | 18,81 % | 2,815497 | 0,009354 |

Die feste bekannte Paarung verbessert die Wahrscheinlichkeiten leicht.
**Die Auswahl dieser festen Paarung selbst stammt aber aus früheren Analysen
aller 96 Videos.** Die fairere Prüfung einer rein aus früheren Daten
ausgewählten Paarung erzielt nur 0,00935 Bit mittleren Gewinn und fällt in
den ersten drei Testblöcken beim Log-Verlust jeweils hinter das Marginalmodell
zurück. Weder der kleinere Gewinn noch der größere ist hier als unabhängig
bestätigter Populationseffekt ausgewiesen.

Die freie Übergangstabelle trifft mehr wahrscheinlichste Farben als das
Marginalmodell, bewertet die tatsächlich beobachteten Farben insgesamt aber
schlechter. Mehr richtige Spitzenprognosen allein bedeuten also keine insgesamt
bessere Wahrscheinlichkeitsvorhersage. Dieses Ergebnis gilt für die festgelegte Glättung 7;
es widerlegt nicht sämtliche Übergangsmodelle.

| Testvideos | Im früheren Training gewählte Paare; ungepaarte Farbe | Marginal: richtige Farben / 60 | Feste Paarung | Gewählte Paarung |
|---|---|---:|---:|---:|
| 13–24 | RV, OY, GB; I | 13 | 9 | 9 |
| 25–36 | RI, OV, YB; G | 11 | 9 | 10 |
| 37–48 | RV, OG, YB; I | 10 | 10 | 4 |
| 49–60 | RO, GB, IV; Y | 11 | 13 | 11 |
| 61–72 | RO, GB, IV; Y | 5 | 16 | 13 |
| 73–84 | OY, GB, IV; R | 7 | 15 | 15 |
| 85–96 | OY, GB, IV; R | 5 | 17 | 17 |

Der Algorithmus wählt OY/GB/IV erst für die letzten beiden Testblöcke selbst.
Sein Auswahlmaß ist die regularisierte Trainings-Likelihood des konkreten
Wahrscheinlichkeitsmodells, nicht die bloße Zahl der Paarwechsel. Deshalb
ist eine andere frühe Wahl mit dem historischen Vollstichproben-Maximum
vereinbar. Die letzten vier Testblöcke sind im Bericht zusätzlich als
deskriptive Zusammenfassung enthalten; sie ersetzen den Gesamtvergleich
nicht und wurden nicht als eigener Bestätigungsdatensatz behandelt.

Die Richtung des vorhandenen Befundes bleibt damit konkret: Farbpaare helfen
bei einer begrenzten Ein-Schritt-Prognose, tragen aber überwiegend keine
deterministische Folge. Schon die feste Paarung lässt **331 von 420**
wahrscheinlichsten Farben falsch vorhergesagt. Eine Entschlüsselung verlangt
zusätzliche, überprüfbare Struktur, die diese Fälle erklärt.

## Reproduktion und Kontrollen

```bash
python research/kai_2026-12-01_round9/color_sequence.py
```

Python 3.12.14, NumPy 2.3.5. Die Ausgabe
`color_sequence_results.json` enthält alle 105 Paarwerte, Nullhistogramme,
die sieben Trainingszählmatrizen, sämtliche eingefrorenen
Vorhersagematrizen, Auswahlparameter sowie Ergebnisse je Block und Video.
Damit sind alle 420 Prognosen ohne erneute Monte-Carlo-Rechnung rekonstruierbar.

Der Quellhash wird vor der Rechnung geprüft. In jeder Permutationsziehung
werden die sortierten Farbinventare aller 96 Videos verglichen. Jede
Trainingsgrenze liegt strikt vor dem jeweiligen Prüfblock. Ein separater
Softwaretest ändert ausschließlich Zielwerte ab Video 61, während die
Prädiktoreingaben unverändert bleiben: Alle **300** Prognosen für Videos
13–72 bleiben bitgleich. Das ist eine Leckageprüfung der Software, keine
Behauptung, eine solche künstliche Folge sei eine alternative physisch
konsistente Videoaufnahme.
