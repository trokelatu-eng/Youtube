# Arcus Grid – Forschungsstand zu 96 YouTube-Videos

**Kein bestätigter Klartext und keine nachgewiesene Entschlüsselungsregel.**

## Einstieg

- [GEMINI.md](GEMINI.md): Arbeitsregeln für die Fortsetzung.
- [Validierter Datensatz](research/recording_all_validation.json): 576 Ereignisse, 563 streng gestützte Paare; Unsicherheiten bleiben ausdrücklich markiert.
- [Community-Transkript](research/arcus_source.csv): dokumentierte Vergleichsquelle, nicht automatisch gleichbedeutend mit validierten Beobachtungen.
- [Kai, Runde 9 – Vorhersagen mit Farbpaaren, Spiegelung und Komponentenmodellen](research/kai_2026-12-01_round9/README.md): neue Folgeprüfungen von Geminis Runde 8 mit ausschließlich früherem Training und unabhängiger Nachrechnung; kleiner Farbgewinn, weiterhin kein bestätigter Klartext.
- [Kai, Runde 8 – zeitliche Änderungen und Vorhersagen](research/kai_2026-12-01_round8/README.md): eigene Folgeprüfungen mit ausschließlich früherem Training, zeitlich kontrollierten Farbtests und korrigierter Schnittsuche; kein bestätigter Klartext.
- [Gemini, Runde 9 – zusätzliche Vorhersage-, Farb- und Graphprüfungen](research/round9/Arcus_Runde_9_Bericht.txt): während Kais aktueller Runde eingegangener und vor Veröffentlichung übernommener Stand.
- [Gemini, Runde 8 – Gitter, Zustände und Farbkanäle](research/round8/Arcus_Runde_8_Bericht.txt): Ausgangsbefunde der aktuellen Folgeprüfung.
- [Gemini, Runde 7 – Strukturanatomie und Modelltests](research/round7/Arcus_Runde_7_Bericht.txt): Ausgangsbefunde dieser Fortsetzung.
- [Runde 6 – Ergebnisstand](research/Arcus_Geometrie_Runde_6.txt): übernommene Befunde und erneut geprüfte Kernzahlen.
- [Recheck-Skript](research/round6_recheck.py): erzeugt JSON mit Wiederholungen, Abständen, Blockzahlen und Matrix sowie SVG-Heatmap.
- [Frühere Chronologie](research/Arcus_Arbeitsstand_2026-11-30.txt).

## Vollständiger verfügbarer Archivstand

Der erhaltene ZIP-Checkpoint umfasst **199 Dateien** (Originalmanifest: [manifest.json](research/manifest.json)). Er ist bytegetreu in neun Teilen unter [archive/parts](archive/parts/) gesichert. 141 seiner Dateien sind zusätzlich direkt in `research/` lesbar, einschließlich aller ursprünglichen Textdateien; die größeren bzw. binären Dateien befinden sich im Archiv. Nach dem Klonen `python3 archive/unpack.py` ausführen, um das ZIP zu rekonstruieren, SHA-256 und Integrität zu prüfen und sämtliche 199 Dateien unter `archive/extracted/` zu entpacken. Historische Skripte können von dort mit ihren ursprünglichen Eingaben verwendet werden.

Die ursprünglich angekündigte 290-Dateien-Fassung liegt beim Transfer nicht vollständig vor; die zusätzlichen Originaldateien der letzten Runde sind daher nicht als hochgeladen ausgewiesen. Stattdessen sind der dokumentierte Ergebnisstand und ein neuer deterministischer Recheck enthalten. Die privaten Screenrecording-Quelldateien sind nicht im Repository enthalten; das Archiv enthält die tatsächlich gesicherten abgeleiteten Belege.

## Datenschema und belegte Struktur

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



## Weiterarbeiten

1. `python3 research/round6_recheck.py` für die zentralen deterministischen Befunde.
2. `python3 archive/unpack.py` für die ursprünglichen großen Dateien und Grafiken.
3. Neue Hypothesen mit festgelegten Freiheitsgraden, sauberen Unsicherheitsmasken und geeigneten Nullmodellen prüfen. Vor jeder neuen Runde den Repository-Stand lesen und negative Ergebnisse dokumentieren.
