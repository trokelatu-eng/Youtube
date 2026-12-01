# Unabhängige Prüfung der Kai-Runde 9

**Stand: 1. Dezember 2026. Die nachgerechneten Zahlen sind konsistent. Eine
Rätsellösung, Klartext oder ein bestimmtes reales Chiffrierverfahren ist
damit weiterhin nicht nachgewiesen.**

Ein separater Prüfer hat die Methoden gelesen und zentrale Rechnungen in
[reviewer_checks.py](reviewer_checks.py) eigenständig umgesetzt. Dieses
Prüfskript importiert keinen Code aus den drei Forschungsimplementierungen.
[reviewer_checks.json](reviewer_checks.json) enthält die Ergebnisse und die
SHA-256-Werte der geprüften Skripte und Ergebnisdateien. Die Unabhängigkeit
bezieht sich auf die numerische Umsetzung; alle Rechnungen verwenden
denselben bereits intensiv untersuchten Datensatz.

## Eingabe und Auswahl

Der Hash der unveränderten validierten Quelle lautet
`64e07582d15a85b095e4e04a7041617cd098e117655c3c749291104d2773b98f`.
Der Prüfer bestätigt 576 Originalpositionen in der Reihenfolge 96 Videos
mit jeweils sechs Ereignissen, 563 vollständige strenge Paare und 576
einzeln identifizierte Morse-Spalten. Von den Morsezeilen sind 575 gewöhnlich
identifiziert; eine Zeile bleibt timingqualifiziert.

Spiegelungs- und Mischungsmodelle verwenden ausschließlich die sichere
Morse-Spalte und Bildkoordinaten. Die Farbfolgenprüfung benötigt ausschließlich
die bekannten Bildfarben. Die zusätzlichen Unsicherheiten in Morsezeile
und Morsefarbe werden daher für diese Fragen nicht durch Annahmen ersetzt.
Die Spiegelungsprüfung führt zusätzlich die vollständige strenge Maske
separat durch. Bei Farben zählen nur echte benachbarte Positionen desselben
Videos: insgesamt 480 Übergänge, davon 420 in den Prüfblöcken.

## Numerische Prüfung der neuen Vorhersagen

Alle Verfahren verwenden die sieben unveränderten Prüfblöcke 13–24, 25–36,
…, 85–96. Ihre Parameter werden nur aus jeweils früheren Videos bestimmt
und bleiben während des Prüfblocks fest. Der Quellcodezugriff auf die
Trainingsdaten und die jeweiligen Auswahlregeln wurden geprüft. Die
Forschungsimplementierungen enthalten zusätzlich gezielte Änderungen an
späteren Zielwerten, bei denen bereits eingefrorene Vorhersagen unverändert
bleiben müssen.

### Spiegelung

Der Prüfer hat für jeden Block die Trainingszählungen, Priorverteilungen,
alle 15 Spaltenpaarungen und sämtliche sechs Vorhersagemodelle neu aufgebaut.
Für **504 Ereignisse** der Hauptprüfung und **492 Ereignisse** der strengen
Sensitivität stimmen sämtliche Gesamt-, Block- und Videoscores bis auf
eine Toleranz von `1e-12` überein. Auch jede nur im Training gewählte Paarung
wird reproduziert.

Die wesentlichen Hauptwerte sind:

| Modell | Treffer / 504 | Log-Verlust, Bit |
|---|---:|---:|
| XY-Referenz | 258 | 2,114700 |
| Natürliche Spiegelpartner zusammengezählt | 229 | 2,203802 |
| Partnerverteilung als geglätteter Prior | 262 | 2,156409 |
| Paarung nur im Training gewählt, zusammengezählt | 224 | 2,230689 |

Die vier zusätzlichen Treffer des Partnerpriors sind kein eindeutiger
Modellfortschritt: Sein mittlerer Log-Verlust ist zugleich schlechter als
derjenige der XY-Referenz. Das direkte Zusammenlegen spiegelbildlicher
Felder verliert im gesamten Prüfbereich 29 Treffer. Diese Ergebnisse
betreffen die festgelegten Modelle und Glättungen; sie schließen andere
räumliche Regeln nicht allgemein aus.

### Mischungsmodelle

Alle **42 gespeicherten Anpassungen** wurden aus ihren Mischungsgewichten
und beiden Komponentenverteilungen erneut ausgewertet. Der Prüfer hat
die gemeinsame Trainings-Likelihood und das MAP-Ziel unabhängig berechnet
und jeweils die Auswahl des höchsten Trainingsziels unter vier Starts
kontrolliert. Die größte Abweichung im MAP-Ziel beträgt weniger als
`5e-13`.

Die bedingte Verteilung wird aus den Faktoren berechnet als
`P(Mcol=m | Vxy=v) = Summe_k[pi_k * p_k(m) * p_k(v)] / Summe_k[pi_k * p_k(v)]`.
Mit dieser Rechnung stimmen sämtliche Gesamt-, Block- und Videoscores
aller **504 Ereignisse und neun Varianten** innerhalb von `1e-12` überein.
Auch alle inneren Prüfwerte und die ausschließlich aus früheren Daten
gewählte K-Folge `1, 8, 6, 12, 6, 6, 12` sind reproduziert.

K=6 erzielt 241 Treffer bei 2,124317 Bit; XY erzielt 258 bei 2,114700 Bit.
Keines der sechs festgelegten K verbessert den Gesamtscore. Die nachträglich
beschriebenen späteren Teilbereiche wurden ebenfalls nachgerechnet:
Ab Video 25 erzielt K=6 dieselben 215/432 Treffer wie XY und einen kleinen
Log-Verlust-Vorteil. Deshalb wäre eine allgemeine Verwerfung latenter
Modelle durch diese Runde nicht gerechtfertigt.

Die EM-Optimierung selbst wurde nicht in einer zweiten Optimierungsbibliothek
vollständig neu implementiert. Die verwendeten E-/M-Schritte und das zu den
Pseudoereignissen passende MAP-Ziel wurden im Quellcode geprüft. Zwei
ausgewählte K=2-Anpassungen erreichen die Grenze von 200 Schritten; dies
ist in den Notizen ausgewiesen. Die gespeicherten K=6-, K=8- und
K=12-Anpassungen erreichen ihre festgelegte Toleranz. Weder Konvergenz noch
vier Starts garantieren ein globales Optimum.

### Farbfolgen

Der Prüfer hat alle sieben Trainingszählmatrizen und Ziel-Priorverteilungen
neu berechnet. Für jede der 105 Paarungen wurde in jedem Block der gemeinsame
nichtnegative Gewichtszuschlag unabhängig durch eine skalare konkave
Optimierung angepasst: **735 Anpassungen** insgesamt. Alle sieben gewählten
Paarungen stimmen überein. Die größte Abweichung einer Vorhersagewahrscheinlichkeit
beträgt etwa `1,1e-16`; sämtliche Gesamt-, Block- und Videoscores der
**420 Übergänge und vier Modelle** stimmen innerhalb von `1e-12` überein.

Die bekannte feste Paarung erzielt 89/420 Treffer bei 2,789036 Bit, die
allein im jeweiligen Training ausgewählte Paarung 79/420 bei 2,815497 Bit.
Das Marginalmodell erzielt 62/420 bei 2,824850 Bit. Der stärkere Vorteil
der festen Paarung ist durch ihre frühere Auswahl anhand des gesamten
Datensatzes eingeschränkt. Die kleinere Verbesserung der trainierten
Auswahl ist kein unabhängig bestätigter Populationseffekt.

Diese Modelle sehen jeweils die tatsächlich beobachtete vorherige Farbe.
Es handelt sich um Ein-Schritt-Vorhersagen, nicht um die Erzeugung eines
ganzen unbekannten Videos. Der zusätzliche Softwaretest verändert nur
Zielwerte bei festgehaltenen Prädiktoreingaben; dies wird ausdrücklich
nicht als alternative physisch konsistente Farbfolge ausgegeben.

Die neue Monte-Carlo-Replikation wurde im Quellcode kontrolliert, aber
nicht unabhängig mit einem zweiten Zufallsgenerator nachgerechnet. Sie
wiederholt einen bereits in
[Runde 3](../Arcus_Farbpaare_und_Originalton_Runde_3.txt)
beschriebenen Maximalwertvergleich über 105 Paarungen. Die Enumeration und
alle Vorhersagen sind dagegen unabhängig nachgerechnet.

## Einordnung der Ausgangsbefunde aus Gemini-Runde 8

### Farbnumerierung

Eine vollständige eigene Enumeration der **5.040 Nummerierungen** ergibt
105 unterschiedliche Paarhypothesen, jede mit genau 48 äquivalenten
Nummerierungen. Für OY/GB/IV mit R ungepaart gibt es 101/480 passende
Übergänge. Keine Nummerierung ist besser; 48 sind gleich gut. Die natürliche
Nummerierung liegt damit auf geteiltem Rang 1, mit Gleichstandspositionen
1 bis 48. Die in Runde 8 angegebene Position 22 ist eine Folge der
lexikografischen Sortierung, keine zusätzliche statistische Unterscheidung.
Diese Auswertung identifiziert keine Orientierung der Codepaare und kein
tatsächlich bedeutungstragendes Bit.

### Gitterspiegelung

Die mittlere Kosinusähnlichkeit der natürlichen Spiegelung wird unabhängig
reproduziert. Unter den 15 kohärenten Umbenennungen der Spalten hat diese
Paarung den höchsten Wert; der bedingte Rangschwanz beträgt 1/15. Der
frühere Nullvergleich vertauscht dagegen alle 36 Felder und zerstört damit
auch die bekannte Zeilenstruktur. Diese beiden Referenzen beantworten
verschiedene Fragen. Der Rang unter 15 Paarungen ist weiterhin eine
explorative Beschreibung nach früherer Auswahl der Geometrie.

### Hill-/Affine-Modell

Der Prüfer hat unabhängig alle **1.296 Matrizen modulo 6** mit jeweils
bester Translation durchgerechnet und bestätigt das Maximum 73/576.
Der berichtete Gewinner `[[2,0],[1,0]]` hat Determinante 0, ignoriert die
Morsezeile und verwendet die Translation `(2,4)` in nullbasierten Koordinaten.
Er bildet lediglich die sechs Morse-Spalten auf folgende Bildfelder ab:

| Morse-Spalte | Erwartetes Bildfeld | Treffer / Ereignisse dieser Spalte |
|---|---|---:|
| A | C5 | 23/118 |
| B | E6 | 2/98 |
| C | A1 | 6/93 |
| D | C2 | 11/87 |
| E | E3 | 20/85 |
| F | A4 | 11/95 |

Der historische Nullcode wiederholt die vollständige Matrix- und
Translationssuche in jeder seiner 30 Mischungen. Es liegt hier **kein**
Vergleich eines optimierten beobachteten Werts mit einem bloß festgehaltenen
Gewinner im Nullmodell vor. Dass der Nullcode die zusätzliche Achsenvertauschung
nicht nochmals durchläuft, ändert die untersuchte vollständige Funktionsfamilie
nicht. Die globale Vertauschung der Bildfelder beseitigt aber die bereits
vorhandene Beziehung zur Morse-Spalte. Der angegebene z-Wert ist lediglich
eine Standardisierung anhand von 30 diskreten Nullmaxima und keine
kalibrierte 41-Sigma-Wahrscheinlichkeit. Der singuläre, teilweise passende
Gewinner belegt keinen invertierbaren Hill-Entschlüssler.

### Auswahl verborgener Komponenten

Der frühere Mischungsfit wählt den besten Neustart nach der Likelihood auf
dem äußeren Prüfsatz und gibt diesen höchsten Prüfwert zurück. Der Prüfsatz
wird damit zur Auswahl verwendet. Außerdem gehört das berichtete K=6-Optimum
zur Prüfung zweier vollständiger XY-Merkmale, während die dargestellten
K=6-Profile aus sechs Einzelmerkmalen stammen. Für Letztere war K=36 das
beste untersuchte K. Der frühere HMM-Vergleich verwendet zusätzlich
unterschiedliche Zahlen an Starts und Iterationen. Diese Tatsachen sind
durch den Quellcode belegt; die Größe des daraus entstehenden Optimismus
wurde hier nicht geschätzt. Die neue Vorhersageprüfung verwendet eine
andere, ausdrücklich dokumentierte Zielgröße und ist kein exakter Ersatz
aller historischen Experimente.

## Reproduktion und praktische Grenze

```bash
python research/kai_2026-12-01_round9/reviewer_checks.py
```

Das Prüfskript benötigt nur die Python-Standardbibliothek und die drei
erzeugten Ergebnisdateien. Die Nachrechnung bestätigt die angegebenen
Wahrscheinlichkeiten, Auswahlregeln und Scores. Sie begründet weiterhin
keinen Prozentsatz bis zur Lösung und keinen erwarteten Lösungstermin.
Für neue mechanistische Kandidaten bleibt die einfache XY-Tabelle die
nachvollziehbare Referenz. Die Farbpaare liefern eine kleine zusätzliche
Vorhersagespur, aber noch keine vollständige Chiffrierregel.
