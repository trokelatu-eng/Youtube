# Arcus Grid – Forschungsstand zu 96 YouTube-Videos

Dieses Repository dokumentiert die Untersuchung der Videos **Arcus Grid 000001 bis 000096**: Transkripte, getrennte Bild- und Tonkontrollen, explizite Unsicherheiten, reproduzierbare Rechnungen und Grafiken. Der archivierte Stand ist vom **1. Dezember 2026**.

**Es gibt keinen bestätigten Klartext und keine nachgewiesene Entschlüsselungsregel.** Wiederholte vollständige Bild/Ton-Paare und weitere Strukturen sind belegt. Ihre Bedeutung bleibt offen.

## Hier anfangen

1. **[Arcus_Geometrie_Runde_6.txt](research/Arcus_Geometrie_Runde_6.txt)**: aktueller ausführlicher Bericht mit Befunden, Gegenbelegen, Modellgrenzen und Verweisen auf die Rechnungen. Er enthält auch die abschließenden Wiederholungs-, Block- und Tokenprüfungen.
2. **[recording_all_validation.json](research/recording_all_validation.json)**: maßgeblicher aktueller Beobachtungsdatensatz. Für neue Analysen dessen Werte, Qualifikationen und Masken verwenden.
3. **[arcus_source.csv](research/arcus_source.csv)**: unveränderter Community-Quelltranskriptstand mit den 96 YouTube-Links. Er ist eine Vergleichsquelle und ersetzt die spätere Originalkontrolle nicht.
4. **[GEMINI.md](GEMINI.md)**: sachliche Arbeitsregeln für die Fortsetzung durch Gemini oder andere Analysewerkzeuge.

Das [ursprünglich verlinkte Community-Spreadsheet](https://docs.google.com/spreadsheets/d/1rr3h04k42X5xZL753OSrPkbXbO3TDJiYef3QhAQHYKg/edit) ist eine externe Quelle; die im Repository archivierte CSV ist der dokumentierte lokale Stand.

## Aufbau und Quellenabdeckung

| Pfad | Inhalt |
|---|---|
| `README.md`, `GEMINI.md` | Einstieg und Arbeitsregeln für dieses Repository |
| [`research/`](research/) | Vollständiger unveränderter Forschungsstand mit 290 Dateien einschließlich Archivmanifest |
| [`research/manifest.json`](research/manifest.json) | Namen, Größen und SHA256 der 289 übrigen Dateien dieses Forschungsstands |
| `research/Arcus_*.txt` | Zusammenfassende Berichte der verschiedenen Untersuchungsrunden |
| `research/recording_all_*` | Bild-/Tonbelege, Validierung und Beobachtungsprovenienz |
| `research/arcus_internal6_*` | Aktuelle Geometrie-, Wiederholungs-, Sortier-, Block- und Tokenrechnungen |
| Andere `research/arcus_*` | Frühere genau abgegrenzte Ansätze, Spezifikationen, Ergebnisse und Quellen |

Der Validierungsdatensatz referenziert **sechs Screenrecording-Quelldateien** mit Dateinamen und SHA256. Eine solche Referenz bedeutet nicht automatisch, dass die zugehörige Binärdatei mitgeliefert ist. Zusätzlich veröffentlichte Originalaufzeichnungen und ihr tatsächlicher Umfang sind dem Quellmanifest beziehungsweise dem veröffentlichten Dateiinventar zu entnehmen; das Archivmanifest allein beschreibt den eingefrorenen Forschungsstand. Die enthaltenen Bildbelege und Auswertungsergebnisse sind bereits ohne erneute Videoextraktion lesbar.

## Datenformat und Unsicherheit

Ein Token wie `C5V` bezeichnet **Spalte C, Zeile 5, Farbe V**. Die Spalten sind `A..F`, die Zeilen `1..6`; die Farben heißen `R O Y G B I V` für Red, Orange, Yellow, Green, Blue, Indigo, Violet.

Jedes der 96 Videos hat sechs Ereignispositionen. Die JSON-Datei enthält deshalb 576 Records. Die Zuordnung von Bildphase und Morsegruppe nach ihrer laufenden Position ist zunächst eine **Buchführungskonvention**, keine bewiesene kryptografische Beziehung.

| Feld in `records[]` | Bedeutung |
|---|---|
| `video`, `title_number` | Videonummer 1–96 und unveränderte sechsstellige Titelnummer, z. B. `000001` |
| `position` | Ereignisposition 1–6 innerhalb des Videos |
| `morse`, `visual` | Beobachtetes Morsetripel und Bildtripel; `?` bleibt unbekannt |
| `morse_character_statuses` | Drei separate Statuswerte für Spalte, Zeile und Farbe |
| `morse_evidence_notes` | Begründung von Fragment-, Abschluss- oder Timingqualifikationen |
| `strictly_supported_for_constraint_tests` | Auswahlmaske für vollständige, streng gestützte Paarprüfungen |
| `source_morse`, `source_visual` | Vergleichswerte des Community-Transkripts; keine automatische Ersatzlesung |
| `source_filename`, `source_sha256`, `file_index` | Verweis auf die Screenrecording-Quelle |
| `image_sample_s`, `morse_start_s`, `morse_end_s` | Zeitstellen innerhalb der jeweiligen Aufzeichnung |

### Abdeckung des aktuellen Datensatzes

| Auswahl | Zahl |
|---|---:|
| Gesamte Ereignispositionen | 576 |
| Bekannte Bildtripel | 576 |
| Akzeptierte vollständige Morsetripel, einschließlich qualifizierter Lesungen | 570 |
| Vollständig streng gestützte Morse/Bild-Paare | **563** |
| Videos mit sechs vollständig strengen Paaren | **83** |
| Streng gestützte Paare bei ausschließlicher XY-Koordinatenprüfung | **575** |
| Gewöhnlich identifizierte Ereignisse an Positionen 1–5 | 480 |

Die **13 nicht vollständig strengen Records liegen sämtlich an Position 6**:

- Unaufgelöste Morsefarbe: Videos **2, 27, 54, 71, 72, 93**.
- Akzeptierte Morsefarbe mit Annahme über den abgeschnittenen Abschluss: **24, 56, 57, 77, 86, 92**.
- Timingqualifizierte Morsezeile: **95**.

Die strenge Gesamtmaske ist maßgeblich; sie lässt sich nicht durch den Test „enthält kein `?`“ ersetzen. Für reine Koordinatenfragen können sichere Koordinaten auch bei unbekannter Farbe verwendet werden. Jede Analyse muss ihre tatsächlich benötigten Komponenten und ihre Auswahl nennen.

Bei Sequenzanalysen bleiben unsichere Stellen an ihren ursprünglichen Positionen. Der globale **1-basierte** Ereignisindex lautet `6 * (video - 1) + position`. Herausfiltern und anschließendes Zusammenrücken würde falsche Nachbarschaften und Abstände erzeugen. Konservative Kandidatenmengen sind mathematische Möglichkeiten, keine zusätzlich beobachteten Lesungen.

## Wesentliche Befunde

### Exakte Wiederholungen sind vorhanden

Eine vollständige gerichtete Kante ist hier das geordnete Paar **`(morse, visual)`**. Diese diskrete Definition benötigt keine räumliche Interpretation.

Die 563 strengen Ereignisse ergeben **506 verschiedene Kantentypen**, davon **48 wiederholte Typen**, **57 zusätzliche Vorkommen** über je ein erstes Exemplar hinaus und **68 ungeordnete Paare identischer Ereignisse**. Diese vier Zahlen bezeichnen verschiedene Größen.

| Vorkommen je Typ | Anzahl Typen | Beitrag zu den 68 gleichen Ereignispaaren |
|---:|---:|---:|
| 1 | 458 | 0 |
| 2 | 41 | 41 |
| 3 | 5 | 15 |
| 4 | 2 | 12 |

Beispiel: `A3O → F5B` liegt an den globalen Indizes **2, 7, 40, 49**, also in Video/Position **1/2, 2/1, 7/4, 9/1**. Die aufeinanderfolgenden Indexabstände sind **5, 33, 9**.

Beim empirischen Neuzuordnen der vorhandenen Bildtripel zu den vorhandenen Morsetripeln entstehen im Mittel etwa vier identische Ereignispaare: analytisch **4,04452507** global und **4,24098128** innerhalb fester Zwölferfenster. Je 10.000 gespeicherte Ziehungen ergeben Mittelwerte **4,0604** beziehungsweise **4,2593**; keine erreicht 68. Das zeigt Paarungsstruktur gegenüber diesen Referenzen. Es identifiziert weder den Code noch die Absicht des Urhebers. Die Prüfungen sind explorativ; die Auswahlkorrekturen erfassen nicht die gesamte bisherige Rätselsuche.

Belege: [Duplikate](research/arcus_internal6_duplicates_notes.txt), [empirische Neupaarung](research/arcus_internal6_dupnull_notes.txt), [unabhängiger Abschlussaudit](research/arcus_internal6_finalaudit.json).

### Häufung am Anfang belegt keine 24er-Kapitel

Feste Blöcke ab Video 1 mit Größen **16, 24, 32** enthalten jeweils **28, 39, 46** der 68 identischen Ereignispaare. Der stärkste standardisierte Wert bei Größe 24 beweist keine Kapitel dieser Länge. Die Häufung wird stark von frühen Videos getragen und ist auch mit gleitendem Wandel der Häufigkeiten vereinbar. Der Test misst gemeinsame Blockzugehörigkeit, keine nachgewiesenen Sprünge an Blockgrenzen. Die Zwölferfenster der lokalen Referenzen sind ebenfalls eine gewählte Vergleichsbedingung. Sie sind kein entziffertes Format.

Belege: [Blockprüfung](research/arcus_internal6_blocks_notes.txt) und [Abstände der Wiederholungen](research/arcus_internal6_duplicates_overview.png).

### Geometrie bleibt ein Modell

Die geometrischen Rechnungen verwenden die ausdrücklich angenommene Einbettung `x = Spalte 0..5`, `y = Zeile 0..5`, `z = ROYGBIV 0..6` und gerade Segmente von Morse nach Bild. Gleichabständige Farbhöhen und gerade Striche sind keine aus dem Material bewiesenen Eigenschaften.

Zwölf Ereignisse haben gleiche XY-Koordinaten in beiden Kanälen; alle liegen im inneren 4×4-Bereich und haben unterschiedliche Farben. Als XY-Marken sind davon acht isoliert und vier überdeckt. Im genannten 3D-Modell sind es zwölf vertikale Segmente. Exakte Schnittpunkte, bloße Projektionsüberdeckungen und gemeinsame Endpunkte werden getrennt geprüft.

Keine beliebige Umordnung der sechs Striche eines Videos ergibt eine vollständige exakte End-zu-Start-Kette, auch bei erlaubter Strichumkehr und konservativer Behandlung der Unsicherheiten. Das schließt mehrteilige Zeichen, Sprünge, andere Zeichenregeln und Zustandsmodelle nicht allgemein aus.

### Bisher keine direkte Token-zu-Schrift-Lösung

506 unterschiedliche vollständige Kantentypen passen nicht zu einer festen **Eins-zu-eins-Zuordnung** auf 16 Hexzeichen, 26 Buchstaben oder 64 Base64-Zeichen. Die Rechnungen schließen damit keine homophonen, zustandsabhängigen oder mehrstufigen Verfahren aus. Die englischen Vergleichstexte sind zwei illustrative Bücher, kein allgemeiner Sprachdetektor.

Belege: [Tokenprüfung](research/arcus_internal6_tokens_notes.txt) und [Sortier-/Pfadprüfung](research/arcus_internal6_sorting_notes.txt). Weitere eng abgegrenzte Ausschlüsse stehen im Hauptbericht und den zugehörigen Spezifikationen.

## Grafiken

| Ansicht | Datei |
|---|---|
| Welche Videos teilen vollständige Kanten? | [96×96-Heatmap mit Vergrößerung des Anfangs](research/arcus_internal6_video_heatmap.png) |
| Videoabstände und absolute Indizes wiederholter Kanten | [Lag-Histogramm und Positionsübersicht](research/arcus_internal6_duplicates_overview.png) |
| Ranghäufigkeiten vollständiger Kanten und zweier Textbeispiele | [Token-Rangkurven](research/arcus_internal6_tokens_rank_frequency.png) |
| Alle strengen Segmente gemeinsam in XY, XZ und YZ | [Gesamtprojektionen](research/arcus_internal6_network_projections.png) |
| Sechs gerichtete XY-Striche je Video, einschließlich Punktmarken | [Kontaktbogen mit 96 Panels](research/arcus_internal6_glyph_contact.png) |
| Orthogonale Farbprojektionen je Video | [XZ](research/arcus_internal6_glyph_xz_contact.png) · [YZ](research/arcus_internal6_glyph_yz_contact.png) |

## Reproduzieren

Die folgenden Befehle werden **im Repository-Hauptverzeichnis** ausgeführt. Die ausgewählten Skripte suchen ihre Eingaben relativ zu ihrer eigenen Datei. Sie schreiben Ausgaben in `research/`; für Wiederholungen deshalb eine Arbeitskopie verwenden und den archivierten Stand samt Manifest behalten.

### Schneller Abschlussaudit ohne neue Zufallsziehungen

Python 3.12 wurde verwendet. Dieser Audit benötigt nur die Standardbibliothek und prüft Quelldaten, Marginalerwartungen, gespeicherte Simulationsstatistiken sowie die Blockzahlen:

```bash
python3 research/arcus_internal6_finalaudit.py
```

Die genaue Sortier- und Endpunktkettenprüfung verwendet ebenfalls nur die Standardbibliothek:

```bash
python3 research/arcus_internal6_sorting_analysis.py
```

### Statistische Rechnungen und Grafiken

Für die nachstehenden Beispiele wurden NumPy **2.3.5** und Matplotlib **3.10.8** verwendet. Eine mögliche isolierte Umgebung unter Bash:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5 matplotlib==3.10.8
```

Die drei zentralen Übersichten lassen sich aus den gespeicherten Ergebnissen zeichnen:

```bash
python research/arcus_internal6_heatmap_plot.py
python research/arcus_internal6_duplicates_plot.py
python research/arcus_internal6_network_projections.py
```

Diese Befehle führen die jeweiligen statistischen Prüfungen einschließlich ihrer festgelegten Simulationen erneut aus; Seeds und Vergleichsmodelle stehen in den passenden `*_spec.json`-Dateien:

```bash
python research/arcus_internal6_duplicates_analysis.py
python research/arcus_internal6_dupnull_analysis.py
python research/arcus_internal6_blocks_analysis.py
python research/arcus_internal6_tokens_analysis.py
```

Das Token-Skript benutzt die mitgelieferten und per Hash geprüften Textbeispiele und erzeugt auch die Ranggrafik. Die Befehle oben sind Beispiele für die JSON-basierten Analysen, keine Zusage, dass sämtliche historischen Skripte unverändert in jeder Umgebung laufen. Eine erneute Audio-/Videoextraktion benötigt die tatsächlichen Quelldateien sowie separat geprüfte Pfade und Werkzeuge.

## Fortsetzung

Neue Arbeit sollte eine einheitliche, überprüfbare Regel mit offen dokumentierten Freiheitsgraden liefern und an den unveränderten Ereignispositionen geprüft werden. Einen Ausschluss immer an die konkret getestete Modellfamilie binden. Einzelne ähnlich aussehende Zeichen, nachträglich angepasste Alphabete oder eine günstige Ergänzung unbekannter Farben sind noch keine Entschlüsselung.

Der dokumentierte Stand bewahrt auch erfolglose Ansätze, damit kommende Untersuchungen auf den vorhandenen Belegen aufbauen können. Die ältere Chronologie beginnt in [Arcus_Arbeitsstand_2026-11-30.txt](research/Arcus_Arbeitsstand_2026-11-30.txt); maßgeblich für die aktuelle Datenqualifikation bleibt die oben verlinkte vollständige Validierung.
