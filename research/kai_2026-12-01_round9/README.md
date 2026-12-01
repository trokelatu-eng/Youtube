# Arcus Grid – Kai, Runde 9: Regeln müssen spätere Videos vorhersagen

**Stand: 1. Dezember 2026. Kein bestätigter Klartext und keine nachgewiesene
Entschlüsselungsregel.**

Diese Runde setzt auf [Geminis Runde 8](../round8/Arcus_Runde_8_Bericht.txt)
am Commit [`64f69cb5`](https://github.com/trokelatu-eng/Youtube/commit/64f69cb5253b9aa8d401eb2971d708c7004159f1)
auf. Sie prüft drei hervorgehobene Spuren: die natürlichen Spiegelpartner
des Gitters, die Paare der Bildfarben und die vermuteten verborgenen
Komponenten. Die neue Leistung sind **konkrete Vorhersagen mit ausschließlich
früherem Training**, ergänzt um eine unabhängige Nachrechnung und eine
Einordnung der bisherigen Verfahren.

Während dieser Arbeit veröffentlichte Gemini zusätzlich
[Runde 9, Commit `2dcbaef9`](https://github.com/trokelatu-eng/Youtube/commit/2dcbaef9259547b442fb4e036fbb2d2560ba0415).
Dieser Stand wurde vor unserer Veröffentlichung vollständig übernommen und
sein Bericht gelesen. Dort ist der Farbnummerierungsrang bereits auf Rang 1
mit 48 gleichwertigen Kodierungen berichtigt; unser untenstehender Audit
bezieht sich auf den vorherigen Runde-8-Stand. Die zusätzliche Runde enthält
unter anderem weitere Vorwärtsmodelle, Positionskontrollen der Farben und
Graphanalysen. Ihre übrigen numerischen Ergebnisse wurden hier nicht erneut
gerechnet. Unsere Methoden und Parameter wurden nach diesem Abgleich nicht
verändert. Die validierte Quelle bleibt identisch.

Die neue Gemini-XY-Referenz verwendet eine andere Glättung. Trotz derselben
258/504 Treffer sind ihre 2,24220 Bit und unsere seit Kai-Runde 8 unveränderten
2,11470 Bit deshalb Werte unterschiedlicher Referenzmodelle. Die jeweiligen
Zusatzfeature-Gewinne dürfen nicht als Verbesserungen derselben Baseline
zusammengestellt werden. Alle Modellvergleiche dieser Runde verwenden unsere
ausdrücklich festgelegte gemeinsame Referenz.

## Ergebnis und Entscheidung für die weitere Arbeit

- **Die Farbpaare bleiben eine brauchbare, kleine Spur.** Wenn auch die
  Paarung ausschließlich aus früheren Videos gewählt wird, trifft das
  Modell 79 von 420 nächsten Farben statt 62 ohne Übergangsinformation.
  Der mittlere Log-Verlust verbessert sich um 0,00935 Bit je Übergang.
  Die historisch schon ausgewählte Paarung OY/GB/IV schneidet besser ab,
  ist aber keine unabhängig neu entdeckte Regel.
- **Die Bildfelder sollten zunächst getrennt bleiben.** Das Zusammenlegen
  natürlicher Spiegelpartner verschlechtert die Spaltenvorhersage von
  258/504 auf 229/504. Ein weicher Partnerprior gewinnt vier Treffer,
  verschlechtert aber den Log-Verlust. Eine feste Spiegelgleichheit ist
  damit keine gute Ersatzregel für die vorhandene XY-Tabelle.
- **Sechs reale Chiffrierzustände sind weiterhin nicht belegt.** Keine der
  geprüften Mischungen mit 1, 2, 4, 6, 8 oder 12 Komponenten schlägt die
  einfache XY-Tabelle im gesamten festgelegten Vorwärtsvergleich. Nach
  der ersten kleinen Trainingsphase nähern sie sich der Referenz an;
  teilweise bleiben geringe Vorteile im Log-Verlust. Das ist kein Grund,
  jede Zustandsidee auszuschließen, aber auch kein Nachweis einer konkreten
  Zustandszahl oder eines Schlüssels.

Die Suche hat damit eine klarere Arbeitsgrundlage: einzelne XY-Felder und
eine schwache Farb-Übergangsstruktur. Es ist noch keine Regel gefunden, die
daraus einen überprüfbaren Text erzeugt. Die genannten Trefferquoten messen
beobachtete Spalten oder Farben; sie sind **kein Prozentsatz der Rätsellösung**.

## Gemeinsame Eingabe und Prüfkonvention

Die [validierte Quelle](../recording_all_validation.json) bleibt unverändert:
96 Videos mit je sechs Positionen, 576 Ereignisse und 563 vollständig streng
gestützte Paare. Datei-SHA-256:
`64e07582d15a85b095e4e04a7041617cd098e117655c3c749291104d2773b98f`;
Git-Blob `7057ea078ad304d7dabf4018ac5fbd8e25eee8dd`.

Für Spaltenvorhersagen sind alle 576 Morse-Spalten und Bildfelder einzeln
identifiziert. Unsichere Morsezeilen und -farben werden dabei nicht benutzt.
Für Bildfarbfolgen sind ebenfalls sämtliche Bildfarben bekannt. Es werden
nur die fünf tatsächlichen Übergänge innerhalb jedes Videos gebildet;
Videogrenzen werden nicht überbrückt. Die Spiegelprüfung wiederholt ihren
Ablauf zusätzlich mit der strengen 563er-Maske.

Unverändert gelten die sieben zwölf Videos langen Prüfblöcke aus
[Kai-Runde 8](../kai_2026-12-01_round8/README.md): 13–24, 25–36, …, 85–96.
Das Training umfasst ausschließlich frühere Videos; das Modell bleibt
während eines ganzen Blocks eingefroren. Damit entstehen **504**
Spaltenprognosen beziehungsweise **420** Farb-Übergangsprognosen.

Hauptmaß ist der mittlere negative Logarithmus der Wahrscheinlichkeit des
tatsächlich beobachteten Zeichens, angegeben in Bit. Ein kleinerer Wert
ist besser. Ergänzend wird das jeweils wahrscheinlichste Zeichen gewertet.
Diese zwei Maße können auseinanderlaufen: Ein Modell kann etwas häufiger
das richtige Zeichen an die erste Stelle setzen, bei seinen übrigen
Prognosen aber zu sicher falsch liegen.

Alle Verfahren und Parameter sind in den drei Notizen vor ihren jeweiligen
Rechnungen festgehalten. Da der Datensatz bereits untersucht wurde, bleibt
dies weitere Exploration. Zeitlich saubere Parameteranpassung schafft keine
neuen, bisher unbekannten Beobachtungen.

## 1. Bildfarben: kleiner Prognosegewinn, keine identifizierte Bitkodierung

Das Paarmodell erhöht die Wahrscheinlichkeit der Partnerfarbe mit einem
einzigen gemeinsamen, im Training geschätzten Gewicht. Bei der festen
Variante gelten `O↔Y`, `G↔B`, `I↔V`; `R` hat in diesem Modell keinen Partner.
Die adaptive Variante passt jede der 105 möglichen Paarungen im Training
an und wählt dort die beste. Regularisierung und Vergleichsmodelle wurden
vorab festgelegt.

| Modell für die nächste Bildfarbe | Treffer / 420 | Log-Verlust, Bit |
|---|---:|---:|
| Trainingshäufigkeiten ohne vorherige Farbe | 62 | 2,824850 |
| Eigene Übergangstabelle für jede vorherige Farbe | 79 | 2,860651 |
| Historisch bekannte Paarung; Stärke aus früherem Training | **89** | **2,789036** |
| Paarung und Stärke ausschließlich aus früherem Training | 79 | 2,815497 |

Es handelt sich um **Ein-Schritt-Prognosen mit bereits beobachteter vorheriger
Farbe**, nicht um die Vorhersage eines vollständigen Videos aus dessen Nummer.
Der feste Kandidat gewinnt 0,03581 Bit je Übergang; die Variante mit sauberer
Paarungsauswahl gewinnt nur 0,00935 Bit. Das spricht für eine begrenzte
Übergangsstruktur. Die Auswahl des adaptiven Modells fällt erst für die
letzten beiden Prüfblöcke auf die bekannte Paarung OY/GB/IV.

### Was hinter „XOR = 1“ steckt

Unter der Nummerierung `ROYGBIV = 1..7` verbindet XOR=1 genau die drei Paare
`2↔3`, `4↔5`, `6↔7`; die 1 bleibt allein. Alle 5.040 Farbnummerierungen
reduzieren sich daher auf **105 unterschiedliche Paarungen**, mit jeweils
**48 gleichwertigen Kodierungen**. Die beste Paarung ist eindeutig OY/GB/IV
mit 101 von 480 Übergängen. Die natürliche Nummerierung steht auf **geteiltem
Rang 1** mit 47 äquivalenten Nummerierungen. Der frühere „Rang 22“ benennt
lediglich ihre Sortierposition innerhalb dieses Gleichstands.

Die drei Paare haben zusammen exakt 68 erwartete Übergänge unter unabhängigen
Umordnungen der sechs Positionen innerhalb jedes Videos. Eine erneute
Maximalsuche über alle 105 Paarungen in jeder von 9.999 solchen Umordnungen
erreicht höchstens 100 statt der beobachteten 101. Der Plus-eins-Schwanzwert
ist 0,0001, die Auflösungsgrenze dieser Rechnung. Dieses Nullmodell erhält
das genaue Farbinventar jedes Videos, jedoch keine positionsspezifischen
Farbverteilungen; es setzt Austauschbarkeit der Positionen voraus.

**Dieser Maximalvergleich war bereits in Runde 3 enthalten.** Die aktuelle
Rechnung ist ausdrücklich eine Replikation anhand der validierten Quelle.
Die neue Vorhersageprüfung ist davon getrennt. Weder der Gleichstand der
Nummerierungen noch der Permutationsvergleich bestimmt Bitbedeutungen,
Paarorientierung, eine Rolle der Einzelfarbe oder eine Entschlüsselungsregel.

Methoden, alle gerichteten Zählungen und Prüfblöcke:
[color_sequence_notes.md](color_sequence_notes.md),
[color_sequence_results.json](color_sequence_results.json),
[color_sequence.py](color_sequence.py).

## 2. Gitterspiegelung: Ähnlichkeit rechtfertigt keine Gleichsetzung

Die natürliche Spiegelung `A↔F`, `B↔E`, `C↔D` erzielt weiterhin den höchsten
mittleren Kosinus unter den 15 vollständigen Spaltenpaarungen: 0,593918.
Bei kohärenter Umbenennung der Spalten, die die Zeilenstruktur erhält, ist
ihre Rangschwanzgröße daher 1/15. Der frühere Vergleich mit zufällig
umbenannten 36 Feldern zerstört dagegen auch die bekannte Zeilenstruktur.
Der neue Rang ist eine explorative Beschreibung innerhalb der 15 Paarungen,
kein nach sämtlichen historischen Geometriesuchen korrigierter Nachweis.

| Modell für die Morse-Spalte | Treffer / 504 | Log-Verlust, Bit |
|---|---:|---:|
| Nur Bildzeile | 162 | 2,410666 |
| **Einzelnes Bildfeld XY** | **258** | **2,114700** |
| Natürliche Spiegelpartner zusammengelegt | 229 | 2,203802 |
| Eigene Zählung mit geglättetem Partnerprior | 262 | 2,156409 |
| Im Training ähnlichste Paarung zusammengelegt | 224 | 2,230689 |

Der Partnerprior wird nur aus dem anderen Feld und der globalen
Trainingsverteilung gebildet; eigene Feldzählungen gehen erst danach ein.
Alle bedingten Tabellen verwenden die festgelegte Prior-Gesamtmasse 6.
Die vier zusätzlichen Treffer des weichen Modells sind angesichts seines
schlechteren Log-Verlusts kein eindeutiger Fortschritt. Die strenge Maske
liefert dieselbe qualitative Schlussfolgerung.

Details und unabhängige Nachrechnung aller 504 beziehungsweise 492
Vorhersagen: [mirror_prediction_notes.md](mirror_prediction_notes.md),
[mirror_prediction_results.json](mirror_prediction_results.json),
[mirror_prediction.py](mirror_prediction.py).

## 3. Verborgene Komponenten: vergleichbare Prognosen statt Zustandsbehauptung

Die frühere Mischung wählt ihren besten Zufallsstart anhand des Prüfwerts.
Außerdem stammt ihr K=6-Maximum aus dem Vergleich zweier vollständiger
Koordinatenmerkmale, während die dargestellten K=6-Profile aus sechs
Einzelmerkmalen stammen. Dort war K=36 das beste untersuchte K. Diese
Ergebnisse dürfen nicht zu einem Nachweis von sechs realen Zuständen
zusammengezogen werden.

Die neue Rechnung modelliert `(Morse-Spalte, Bild-XY)` und leitet daraus
`P(Morse-Spalte | Bild-XY)` ab. Vier Zufallsstarts werden ausschließlich
nach dem Trainingsziel ausgewählt. Die Glättung entspricht je Parameter
einem Dirichlet-MAP-Pseudozähler von 0,5. Alle festgelegten K werden berichtet;
zusätzlich wählt eine verschachtelte Prüfung K nur anhand der letzten zwölf
bereits im Training verfügbaren Videos. Danach wird mit allen früheren
Videos neu angepasst.

| Modell | Treffer / 504 | Log-Verlust, Bit |
|---|---:|---:|
| **XY-Referenz** | **258** | **2,114700** |
| Mischung K=1 | 102 | 2,592651 |
| Mischung K=2 | 135 | 2,472547 |
| Mischung K=4 | 203 | 2,256450 |
| Mischung K=6 | 241 | 2,124317 |
| Mischung K=8 | 242 | 2,122419 |
| Mischung K=12 | 244 | 2,125378 |
| K ausschließlich innerhalb früherer Trainingsdaten gewählt | 228 | 2,196572 |

Keine Mischung übertrifft die Referenz im gesamten vorher festgelegten
Vergleich. Ein Teil des Defizits entsteht im ersten Block mit nur zwölf
Trainingsvideos. **Deskriptiv ab Video 25** erreicht K=6 dieselben 215/432
Treffer wie XY und einen etwas besseren Log-Verlust: 2,12178 statt 2,13576 Bit.
Das erhält die Mischung als mögliche statistische Näherung, zeigt aber
keinen eindeutigen allgemeinen Vorteil und keine reale Zustandszahl.

Für das hier geprüfte 6×36-Problem lässt sich jede gemeinsame Tabelle schon
mit höchstens sechs Komponenten darstellen, wenn jede Komponente eine
Morse-Spalte festhält. Ein günstiges K=6 wäre daher für sich genommen keine
Entdeckung von sechs tatsächlichen Chiffrierzuständen. Die positive Glättung
unserer angepassten Modelle ist eine zusätzliche Einschränkung.

40 von 42 ausgewählten Anpassungen erfüllen die festgelegte Konvergenzschwelle
vor 200 Schritten; zwei K=2-Anpassungen erreichen das feste Schrittlimit.
Es wurde kein neues HMM gerechnet. Der frühere HMM-Vergleich besitzt
ungleiche Anpassungsbudgets und bevorzugt die Mischung durch ihre
Prüfsatz-Auswahl; daraus folgt kein allgemeiner Ausschluss zeitlicher Zustände.

Alle Parameter, Ziele je Zufallsstart und Prüfblöcke:
[latent_prediction_notes.md](latent_prediction_notes.md),
[latent_prediction_results.json](latent_prediction_results.json),
[latent_prediction.py](latent_prediction.py).

## 4. Weitere Einordnung: der Hill-Treffer

Der Reviewer hat den früheren besten globalen Treffer von 73/576 unabhängig
nachgerechnet. Seine Matrix `[[2,0],[1,0]]` ist singulär und ignoriert die
Morsezeile. Zusammen mit der Translation `(2,4)` bildet sie nur die sechs
Morse-Spalten auf `C5, E6, A1, C2, E3, A4` ab. Das ist keine invertierbare
zweidimensionale Hill-Entschlüsselung.

Die frühere Nullrechnung passt die Matrizen und Translationen tatsächlich
neu an; hier wurde kein fälschlicher Vergleich eines optimierten Ergebnisses
mit einem festen Nullmodell gefunden. Ihr z-Wert von etwa 41 beschreibt
aber nur Abstand und Streuung von 30 Nullmaxima und ist kein kalibrierter
41-Sigma-Nachweis. Die globale Feldmischung entfernt außerdem die bereits
bekannte Beziehung zur Morse-Spalte. Quelle und Rechnung stehen in der
[unabhängigen Prüfung](independent_review.md).

## Reproduktion und Lieferumfang

Ausgeführt mit Python 3.12.14 und NumPy 2.3.5. Der Spiegelcode benötigt nur
die Standardbibliothek; die Abhängigkeit der anderen beiden Rechnungen steht
in [requirements.txt](requirements.txt).

```bash
python research/kai_2026-12-01_round9/mirror_prediction.py
python research/kai_2026-12-01_round9/color_sequence.py
python research/kai_2026-12-01_round9/latent_prediction.py
python research/kai_2026-12-01_round9/reviewer_checks.py
```

Die Quellen werden nicht verändert. Ein [Manifest](manifest.json) hält die
ausgelieferten Dateien und ihre SHA-256-Werte fest, ohne sich selbst zu hashen.
Die gespeicherten Tabellen und Mischungsparameter ermöglichen eine gesonderte
Nachrechnung ohne Import der Analyseprogramme.

Die [Reviewer-Notiz](independent_review.md) benennt genau, was unabhängig
nachgerechnet wurde und was eine Quellcodeprüfung blieb. Insbesondere sind
unabhängig nachgerechnete Vorhersagewerte nicht gleichbedeutend mit einer
unabhängig neu implementierten gesamten EM-Optimierung oder einer neuen
Bestätigung am Rätsel selbst.

## Nächster sinnvoller mechanistischer Test

Ein Decoder-Kandidat sollte einzelne XY-Felder erhalten, die nachgewiesene
Farb-Übergangsstruktur mit einer konkreten Regel erklären und daraus
Vorhersagen mit festgelegten Freiheitsgraden ableiten. Die vorhandenen
Vorwärtsblöcke und Referenzmodelle sind dafür unmittelbar wiederverwendbar.
Eine weitere Nummerierung, Kosinusähnlichkeit oder günstige Komponentenanzahl
reicht nicht als Lösung. Benötigt wird eine konsistente Regel mit überprüfbarem
Ergebnis über die verfügbaren Videos und ausdrücklich behandelten Unsicherheiten.
