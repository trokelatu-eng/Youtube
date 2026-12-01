# Verborgene Komponenten: festgelegte Folgeprüfung

## Plan, vor den neuen Rechnungen festgehalten

Ausgangsstand: `64f69cb5253b9aa8d401eb2971d708c7004159f1`, insbesondere
Geminis Runde 8, Track 3. Die folgenden Methoden wurden nach Kenntnis der
früheren Ergebnisse, aber vor Ausführung dieser neuen Prüfung festgelegt.
Das ist weitere Exploration desselben Datensatzes, keine Bestätigung an
neuen, bisher unbekannten Videos.

**Prüffrage:** Hilft eine kategorielle Mischung bei der Vorhersage der
Morse-Spalte aus dem Bildfeld mehr als die einfache geglättete XY-Tabelle?
Geprüft wird `P(Mcol | Vxy)`, also die beiden Merkmale mit 6 beziehungsweise
36 möglichen Werten. Das ist eine praktische Fortsetzung der bisherigen
Spaltenvorhersage; es ist keine Wiederholung der früheren gemeinsamen
Likelihood über zwei vollständige Koordinaten oder sechs Einzelmerkmale.

- Alle 576 Morse-Spalten und Bildfelder sind für diese Frage identifiziert.
  Die unsicheren Morsezeilen und -farben werden nicht benötigt. Es bleiben
  alle Originalindizes erhalten.
- Sieben unveränderte Prüfblöcke: Videos 13–24, 25–36, …, 85–96. Das Training
  verwendet ausschließlich alle jeweils früheren Videos. Innerhalb eines
  Prüfblocks werden keine Parameter nachgelernt.
- Vergleich: die Spaltenhäufigkeiten mit einem Pseudoereignis je Klasse und
  die exakt gleiche XY-Tabelle wie in Kais Runde 8, mit Prior-Gesamtmasse 6,
  zentriert auf diese geglätteten Spaltenhäufigkeiten.
- Mischungen: `K = 1, 2, 4, 6, 8, 12`. Alle werden berichtet. Jede Mischung
  hat vier deterministische Zufallsstarts, maximal 200 EM-Schritte und
  relative Verbesserungsschwelle `1e-8`. Es wird jeweils **nur anhand des
  Trainingsziels** der beste Start gewählt. Die Prüfung erhält keine
  Möglichkeit, einen Start auszuwählen.
- Glättung: 0,5 Pseudoereignisse je Mischungsgewicht und je Kategorie jeder
  Komponentenverteilung. Das entspricht einem MAP-Ziel mit unabhängigen
  symmetrischen Dirichlet-Parametern 1,5. Maximiert wird die gemeinsame
  Trainings-Log-Likelihood plus `0,5 * Summe(log Parameter)`. Dieses Ziel
  entscheidet auch über Startauswahl und Konvergenz. Ziele verschiedener K
  werden nicht direkt gegeneinander verglichen.
- Zusätzlich eine adaptive Auswahl von K: Die letzten zwölf Videos des
  Trainings bilden eine innere Prüfung; alle früheren Trainingsvideos
  liefern ihre Modelle. Gewählt wird das kleinste K mit minimalem bedingtem
  Log-Verlust auf dieser inneren Prüfung; danach wird mit allen früheren
  Daten neu angepasst. Für den ersten äußeren Block gibt es keine solche
  innere Trainingshistorie; dort ist K=1 die festgelegte Rückfallregel.
- Auswertung: Treffer der wahrscheinlichsten Spalte und mittlerer
  Log-Verlust in Bit, insgesamt und je Block. Bei exakt gleichen
  Wahrscheinlichkeiten entscheidet A vor B vor … vor F. Die vollständige
  Modellliste vermeidet die Darstellung eines erst nach Sichtung der
  Prüfwerte ausgewählten K als unabhängig bestätigt.
- Kontrollen: Eingabehash und Masken, monotones MAP-Ziel in jedem EM-Lauf,
  geschlossene K=1-Lösung, positive normierte Wahrscheinlichkeiten,
  Wiedergabe der alten XY-Referenz und Änderung aller Morse-Spalten ab
  Video 61. Diese Änderung darf die Vorhersagewahrscheinlichkeiten bis
  einschließlich Video 72 nicht verändern.

## Quellcodeprüfung der früheren Runde

`fit_nb_mixture_em` in
`../round8/arcus_r8_track3_latent_recovery.py` wählt den besten Zufallsstart
anhand von `val_ll` und gibt genau diesen höchsten Prüfwert zurück. Der
Prüfsatz wird dadurch zur Startauswahl verwendet. Die Größe des dadurch
entstehenden Optimismus wird hier nicht geschätzt.

Das frühere K=6-Maximum gehört zu den **zwei vollständigen XY-Merkmalen**.
Bei den sechs Einzelmerkmalen war K=36 das beste der untersuchten K. Die
anschließend dargestellten K=6-Profile wurden dennoch über die sechs
Einzelmerkmale angepasst. Diese Profile belegen daher weder ein dort
ausgewähltes Optimum noch sechs tatsächlich vorhandene Chiffrierzustände.
Die zweidimensionale XY-Prüfung verwendete zudem alle 576 Einträge und
damit auch die timingqualifizierte Morsezeile an Video 95, Position 6.

Im früheren HMM-Vergleich erhält die Mischung zwei Starts und 20 Schritte,
das HMM einen Start und 15 Schritte. Die Mischung wählt ihren Start
zusätzlich nach der äußeren Prüfung. Der Vergleich reicht deshalb nicht
für einen allgemeinen Ausschluss einer zeitlichen Zustandsabhängigkeit.
Hier wird kein neues HMM angepasst; diese offene Frage bleibt offen.

## Grenzen der Interpretation

Komponenten einer Mischung sind eine flexible statistische Darstellung.
Ihre Anzahl ist ohne zusätzliche Annahmen keine Zahl tatsächlicher
Schlüsselzustände. Beim hier geprüften 6×36-Problem kann bereits jede
gemeinsame Häufigkeitstabelle als Mischung mit höchstens sechs Komponenten
dargestellt werden, indem jede Komponente eine Morse-Spalte festhält.
Ein günstiges K=6 wäre daher allein kein Beleg für sechs reale Zustände.
Unsere positive Glättung schränkt die angepassten Modelle zusätzlich ein.

Die festgelegte Glättung, Initialisierung und Rechenlänge sind Teil der
geprüften Modellfamilie. Ein ausbleibender Gewinn widerlegt nicht sämtliche
latenten oder zeitabhängigen Modelle. Kein Modell erzeugt hier Klartext.

## Ergebnisse

Die sieben Vorwärtsblöcke enthalten zusammen 504 Ereignisse. Geringerer
Log-Verlust bedeutet bessere Wahrscheinlichkeitsvorhersagen.

| Modell | Treffer / 504 | Mittlerer Log-Verlust, Bit |
|---|---:|---:|
| Spaltenhäufigkeiten | 102 | 2,592158 |
| XY-Referenz | **258** | **2,114700** |
| Mischung K=1 | 102 | 2,592651 |
| Mischung K=2 | 135 | 2,472547 |
| Mischung K=4 | 203 | 2,256450 |
| Mischung K=6 | 241 | 2,124317 |
| Mischung K=8 | 242 | 2,122419 |
| Mischung K=12 | 244 | 2,125378 |
| K ausschließlich aus früheren Daten gewählt | 228 | 2,196572 |

**Keines der sechs festgelegten K verbessert den Gesamtscore gegenüber der
einfachen XY-Tabelle.** Die größeren Mischungen liegen beim Log-Verlust
allerdings sehr nahe an der Referenz. Diese deskriptive Differenz ist kein
Nachweis einer statistisch gesicherten Unterlegenheit. Insbesondere K=6
zeigt hier keinen eigenen prädiktiven Durchbruch.

Die adaptive Auswahl wählt der Reihe nach `1, 8, 6, 12, 6, 6, 12`.
Der erste Wert ist die festgelegte Rückfallregel, weil noch keine innere
Prüfhistorie vorliegt. Diese anfängliche Einschränkung trägt zum schlechteren
Gesamtergebnis der adaptiven Variante bei.

| Prüfvideos | XY: Treffer / 72 | K=6: Treffer / 72 | XY: Verlust | K=6: Verlust |
|---|---:|---:|---:|---:|
| 13–24 | 43 | 26 | 1,988352 | 2,139544 |
| 25–36 | 34 | 34 | 2,139173 | 2,100213 |
| 37–48 | 31 | 31 | 2,315860 | 2,312773 |
| 49–60 | 43 | 43 | 1,899933 | 1,845235 |
| 61–72 | 42 | 42 | 1,872799 | 1,828166 |
| 73–84 | 38 | 38 | 2,138866 | 2,148460 |
| 85–96 | 27 | 27 | 2,447919 | 2,495830 |

Eine nach Sichtung dieser Blockwerte ergänzte, ausdrücklich **deskriptive**
Auswertung ab Video 25 zeigt: K=6 und XY treffen jeweils 215/432 Spalten;
K=6 verbessert dort den mittleren Log-Verlust von 2,135758 auf 2,121779 Bit,
also um 0,013979 Bit pro Ereignis. Die adaptive Variante trifft ab Video 25
212/432 bei 2,128465 Bit. Deshalb wäre die Aussage „latente Mischungen
funktionieren nicht“ zu stark. Die praktischen Unterschiede nach der
Anfangsphase sind klein; bislang ergibt sich kein klar überlegenes Modell
und keine neue Entschlüsselungsregel.

Der K=1-Verlust weicht geringfügig vom einfachen Spaltenmodell ab, weil
die vorab festgelegten Pseudoereignisse 0,5 statt 1 betragen. Beide Modelle
haben dieselbe häufigste Klasse.

## Durchführung und Nachprüfbarkeit

Ausgeführt mit Python 3.12.14 und NumPy 2.3.5. Eingabe-SHA-256:
`64e07582d15a85b095e4e04a7041617cd098e117655c3c749291104d2773b98f`.

```bash
python research/kai_2026-12-01_round9/latent_prediction.py
```

Die JSON-Datei enthält alle sechs K, sämtliche Block- und Videoscores,
die innere K-Auswahl, die ausgewählten vollständigen Modellparameter,
die Ziele aller vier Starts pro Anpassung und die Reproduktionsparameter.
Die öffentlichen Funktionen `fit_mixture`, `conditional_matrix`,
`count_table` und `forward` erlauben getrennte Kontrollrechnungen.

Alle angegebenen Kontrollen bestanden. Insbesondere reproduziert die
XY-Referenz exakt die vorherigen 258/504 Treffer und ihren Log-Verlust.
Nach Änderung aller Morse-Spalten ab Video 61 bleiben die 360
Vorhersageverteilungen für Videos 13–72 in allen neun Varianten bitweise
identisch, einschließlich der adaptiven K-Auswahl.

Von 168 EM-Läufen erreichen 165 die festgelegte Konvergenztoleranz, von
42 ausgewählten Anpassungen 40. Zwei ausgewählte K=2-Anpassungen, trainiert
bis Video 36 beziehungsweise 48, erreichen die feste Grenze von 200
Schritten. Alle K=6-, K=8- und K=12-Anpassungen erreichen die Toleranz.
Konvergenz garantiert kein globales Optimum. Es wurden weder nach Sichtung
der Prüfwerte weitere Starts hinzugefügt noch Glättungen oder K verändert.

**Anschluss:** Die XY-Tabelle bleibt die einfache Referenz für einen neuen
mechanistischen Kandidaten. Ein solcher Kandidat müsste mehr liefern als
eine ähnlich gute Faktorisierung derselben Häufigkeitstabelle, beispielsweise
eine unabhängig bestimmte Zustandsfolge oder eine zusätzliche verlässliche
Vorhersage der Morsezeile. Die hier geprüften Mischungen liefern das noch
nicht.
