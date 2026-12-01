# Farben nach Kontrolle von Zeit und Wiederholungen

**Ergebnis:** Grobe zeitliche Verschiebungen allein erklären den in Runde 7 beobachteten Farbeffekt nicht. In den 563 streng gestützten Ereignissen bleibt besonders für die Morsezeile eine zusätzliche Beziehung zur Bildfarbe erkennbar, auch wenn nur innerhalb desselben Bildfeldes und desselben Zwölf-Video-Abschnitts verglichen wird. Nach einmaliger Berücksichtigung jedes vollständigen Morse/Bild-Paares ist dieser Befund jedoch nicht mehr deutlich. Das macht Wiederholungen zu einem wichtigen Bestandteil des Signals; es beweist weder einen eigenständigen Farbdecoder noch die Bedeutungslosigkeit der Farben. **Kein Klartext und keine Entschlüsselungsregel gefunden.**

## Bezug und Daten

Die Untersuchung ergänzt Geminis [Runde 7, Phase 3](../round7/Arcus_Runde_7_Bericht.txt), Modul 1, am Ausgangscommit `75288bc6259723c51969d768b1e4c5715d11cdf7`. Die dortige globale Farbmischung wird durch örtlich und zeitlich eingeschränkte Mischungen ergänzt.

- Eingabe: [recording_all_validation.json](../recording_all_validation.json).
- Unveränderte Datei, SHA-256 `64e07582d15a85b095e4e04a7041617cd098e117655c3c749291104d2773b98f`.
- Hauptauswahl: die ausdrücklich als streng gestützt markierten **563** vollständigen Ereignisse. Unsichere Abschlussfarben und die timingqualifizierte Morsezeile werden hier nicht ergänzt. Dieses konservative gemeinsame Sample ist etwas kleiner als für reine Spalten- oder Zeilenfragen notwendig.
- Sensitivitätsauswahl: **506** unterschiedliche vollständige `(morse, visual)`-Paare; jeweils das zeitlich erste streng gestützte Auftreten bleibt erhalten. Die ursprünglichen Video- und Positionsindizes bleiben unverändert. Es werden keine neuen Nachbarschaften konstruiert.

Die Auswahl nach vollständigen Paaren hängt von beiden Kanälen ab und verändert auch die zeitliche Zusammensetzung. Ihre Permutationsergebnisse sind deshalb **deskriptive Sensitivitätswerte**, kein sauber kalibrierter neuer Unabhängigkeitstest. Auch ein Unterschied zwischen beiden Auswahlen isoliert nicht ausschließlich einen kausalen Wiederholungseffekt.

## Festgelegte Rechnung

Der Plan im Skript wurde vor dieser neuen Rechnung festgehalten, nachdem die explorativen Ergebnisse aus Runde 7 bereits bekannt waren. Dies ist weitere Exploration desselben Datensatzes, keine Bestätigung an neuen Daten.

Für die Ziele Morse-Spalte (`Mcol`) und Morse-Zeile (`Mrow`) wird die bedingte gegenseitige Information

`I(Bildfarbe; Ziel | Bild-XY, Zeitabschnitt)`

aus Häufigkeiten berechnet. Die Zeitabschnitte sind fest: alle 96 Videos zusammen, vier Abschnitte zu 24 Videos oder acht Abschnitte zu zwölf Videos, jeweils beginnend mit Video 1. Es wird nicht nach dem günstigsten Abschnittsanfang gesucht.

In **4.999** Zufallsmischungen je Auswahl und Abschnittsgröße werden ausschließlich die Bildfarben innerhalb desselben `(Bild-XY, Zeitabschnitt)` vertauscht. Damit bleiben dort sowohl Farb- als auch Zielhäufigkeiten erhalten. Beide Zielvariablen verwenden dieselben Mischungen. Die Statistik wird nach jeder Mischung neu berechnet. Der obere Monte-Carlo-Schwanz ist `(1 + Zahl der mindestens gleich großen Nullwerte) / 5.000`; Gleichstände haben eine Toleranz von `10^-12` Bit. Holm korrigiert die sechs Haupttests gemeinsam. Die separate Holm-Spalte der deduplizierten Auswahl ist ebenfalls nur deskriptiv.

Die sechs Tests berücksichtigen die hier festgelegten Vergleiche, nicht sämtliche bereits in früheren Runden betrachteten Hypothesen. Die Mischannahme verlangt Austauschbarkeit innerhalb der jeweiligen Gruppe. Reihenfolge innerhalb eines Abschnitts, Abhängigkeiten innerhalb eines Videos und vollständige Wiederholungsgruppen werden **nicht** erhalten. Feinere zeitliche oder andere gemeinsame Einflüsse bleiben möglich.

## Zahlen

Die Tabelle verwendet **beobachtete Information minus mittlere Nullinformation**. Die unbereinigte Information selbst ist bei den vielen kleinen Gruppen auch ohne echten Effekt positiv und darf nicht als Decoderleistung gelesen werden. Sämtliche Rohwerte und Nullverteilungskennzahlen stehen in [color_results.json](color_results.json).

### Hauptauswahl: 563 strenge Ereignisse

| Zeitabschnitt | Ziel | Überschuss über Nullmittel, Bit | Monte-Carlo-p | Holm, sechs Tests |
|---|---|---:|---:|---:|
| 96 Videos | Morse-Spalte | 0,115261 | 0,0002 | 0,0012 |
| 96 Videos | Morse-Zeile | 0,131596 | 0,0002 | 0,0012 |
| 24 Videos | Morse-Spalte | 0,052338 | 0,0012 | 0,0024 |
| 24 Videos | Morse-Zeile | 0,070000 | 0,0002 | 0,0012 |
| 12 Videos | Morse-Spalte | 0,019175 | 0,0384 | 0,0384 |
| 12 Videos | Morse-Zeile | 0,037621 | 0,0002 | 0,0012 |

`0,0002` ist die Auflösungsgrenze dieser Monte-Carlo-Rechnung: keine der 4.999 Mischungen erreichte den beobachteten Wert. Das ist keine Messung eines exakten Populations-p-Wertes. Der Spaltenbefund im Zwölf-Video-Modell ist deutlich schwächer als die übrigen Hauptbefunde.

### Sensitivität: 506 einmalige vollständige Paare

| Zeitabschnitt | Ziel | Überschuss über Nullmittel, Bit | Deskriptiver oberer Schwanz | Deskriptiv Holm |
|---|---|---:|---:|---:|
| 96 Videos | Morse-Spalte | 0,037689 | 0,0552 | 0,3312 |
| 96 Videos | Morse-Zeile | 0,023107 | 0,1936 | 0,7744 |
| 24 Videos | Morse-Spalte | 0,018639 | 0,1288 | 0,6440 |
| 24 Videos | Morse-Zeile | 0,012243 | 0,2136 | 0,7744 |
| 12 Videos | Morse-Spalte | −0,003423 | 0,6728 | 0,7744 |
| 12 Videos | Morse-Zeile | 0,007881 | 0,2378 | 0,7744 |

Die globale Spaltensensitivität reproduziert damit ungefähr Geminis früheren Wert von 0,05594 bei 1.000 Mischungen, trotz anderem Zufallsstrom und größerer Mischzahl. Die neue zeitlich eingeschränkte Sensitivität liefert ebenfalls keine robuste zusätzliche Farbzuordnung. Wegen der Auswahl nach dem Ergebnis, des kleineren Samples und der dünneren Gruppen ist dies ausdrücklich kein Beweis für Unabhängigkeit.

## Wie viel kann das Nullmodell tatsächlich verändern?

| Auswahl | Abschnitt | besetzte XY/Zeit-Gruppen | Gruppen mit nur einem Ereignis | Ereignisse in Gruppen mit mehreren Farben | erwartete Farbänderungen je Mischung |
|---|---:|---:|---:|---:|---:|
| 563 strenge Ereignisse | 96 | 36 | 0 | 563 | 435,73 |
| 563 strenge Ereignisse | 24 | 135 | 11 | 535 | 346,62 |
| 563 strenge Ereignisse | 12 | 246 | 79 | 456 | 258,97 |
| 506 einmalige Paare | 96 | 36 | 0 | 506 | 395,67 |
| 506 einmalige Paare | 24 | 135 | 14 | 477 | 312,14 |
| 506 einmalige Paare | 12 | 244 | 95 | 399 | 226,90 |

Auch veränderliche Farben garantieren keine veränderliche Informationsstatistik: Wenn innerhalb einer Gruppe jede Farbe oder jeder Zielwert nur einmal vorkommt, kann die gemeinsame Tabellenentropie bei jeder Vertauschung gleich bleiben. Im Zwölf-Video-Modell besitzen in der Hauptauswahl nur **37** Gruppen wiederholte Farben und wiederholte Spaltenwerte, nur **32** wiederholte Farben und wiederholte Zeilenwerte; in der deduplizierten Auswahl sind es **25** bzw. **19**. Selbst diese Bedingung garantiert noch keine nichtkonstante Statistik. Die tatsächlich beobachteten Nullstandardabweichungen sind positiv, aber die kürzeren Abschnitte haben wenig Unterscheidungskraft. Ein ausbleibender Befund in einem so eingeschränkten Nullmodell darf nicht als Ausschluss eines Farbmechanismus ausgegeben werden.

## Reproduktion und Nutzen für die Fortsetzung

```bash
python research/kai_2026-12-01_round8/color_controls.py
```

[color_controls.py](color_controls.py) benötigt Python und NumPy; ausgeführt mit Python 3.12.14 und NumPy 2.3.5. Seed `2026120101`, PCG64, sechs über `SeedSequence.spawn` getrennte Zufallsströme. Es erzeugt nur die benachbarte JSON-Ergebnisdatei. Vor der Rechnung werden die 576 Originalpositionen und beide Auswahlgrößen geprüft. Eine unabhängige `Counter`-Formel kontrolliert die Informationsstatistik für alle zwölf beobachteten Vergleiche; für die erste Mischung jedes Modells werden die erhaltenen Gruppen/Farbhäufigkeiten kontrolliert. Der Eingabehash wird nach dem Lauf erneut überprüft.

Für den nächsten Ansatz sind Wiederholungen und ihre zeitliche Lage weiter relevant. Eine brauchbare Farbregel sollte zusätzliche richtige Vorhersagen für andere Videos liefern und möglichst auch für zuvor nicht gesehene vollständige Morse/Bild-Paare tragen. Die vorliegende Rechnung benennt dafür den nötigen Kontrollvergleich; sie liefert selbst keine solche Vorhersageregel.
