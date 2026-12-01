# Spiegelung: vorab festgelegte Folgeprüfung

## Plan vor der Rechnung

Ausgangspunkt ist Geminis Runde 8 am Commit
`64f69cb5253b9aa8d401eb2971d708c7004159f1`. Sie findet bei den
Morse-Spaltenverteilungen die stärkste Ähnlichkeit für die Bildspaltenpaare
`AF / BE / CD`. Der bisherige Vergleich mit zufällig vertauschten 36 Feldern
zerstört zugleich die bereits bekannte Zeilenstruktur.

Diese Folgeprüfung verwendet sämtliche 576 einzeln identifizierten
Morse-Spalten. Bildkoordinaten sind überall bekannt. Die vollständige strenge
563er-Maske wird als Sensitivität durch denselben Ablauf geführt. Kein
unbekanntes Zeichen wird ergänzt; ursprüngliche Video-/Positionsindizes
bleiben erhalten.

1. Alle 15 vollständigen Paarungen von sechs Bildspalten werden mit derselben
   mittleren Kosinusähnlichkeit über die 18 gleichzeiligen Feldpaare bewertet.
   Die exakte Rangschwanzgröße der natürlichen Spiegelung unter diesen 15
   kohärenten Umbenennungen wird angegeben. Das ist eine bedingte,
   explorative Rangbeschreibung, kein Beweis nach allen historischen Suchen.
2. Es gelten unverändert die sieben Vorwärtsblöcke aus Kai-Runde 8:
   Videos 13–24, 25–36, …, 85–96. Das Training umfasst ausschließlich frühere
   Videos; Modelle und eine eventuell ausgewählte Paarung bleiben während
   jedes Prüfblocks eingefroren.
3. Verglichen werden sechs vorab festgelegte Modelle für `P(Mcol | Vxy)`:
   globale Morse-Spaltenhäufigkeit; Bildzeile; vollständiges Bildfeld XY;
   gemeinsame Zählung natürlicher Spiegelpartner; ein XY-Modell mit einer
   aus dem Partnerfeld geschätzten Priorverteilung; und gemeinsame Zählung
   der im jeweiligen Training kosinusähnlichsten Spaltenpaarung.
4. Die globale Priorverteilung verwendet ein Pseudoereignis je Morse-Spalte.
   Alle bedingten Tabellen verwenden Prior-Gesamtmasse 6. Bei der weichen
   Spiegelung wird zuerst ausschließlich die Partnerfeld-Tabelle mit Masse 6
   zur globalen Verteilung geglättet, danach die eigene Feld-Tabelle mit
   Masse 6 zu dieser Partnerverteilung. Eigene Feldzählungen gehen nicht in
   den Partnerprior ein. Es gibt keine Abstimmung dieser Massen am Prüfergebnis.
5. Wahrscheinlichkeiten werden durch mittleren Log-Verlust in Bit und durch
   Treffer des wahrscheinlichsten Zeichens bewertet. Gleiche maximale
   Wahrscheinlichkeiten werden alphabetisch aufgelöst. Die Kosinusauswahl
   verwendet alphabetische Paarungsreihenfolge bei numerischen Gleichständen.
   Unbeobachtete Felder erhalten für die Kosinusberechnung eine uniforme
   Verteilung, entsprechend dem Ausgangsvergleich; die Vorhersage verwendet
   dagegen ausschließlich den geschätzten Trainingsprior.
6. Zusätzlich werden die sieben Blöcke und zuvor ungesehene Bildfelder bzw.
   vollständige Bildtripel getrennt beschrieben. Das sind diagnostische
   Unterteilungen, keine zusätzlichen Signifikanztests. Ein perturbierter
   zukünftiger Zielkanal muss die früher berechneten Wahrscheinlichkeiten
   unverändert lassen.

Die natürliche Spiegelung ist nach früheren Analysen ausgewählt. Ein sauberer
Vorwärtsablauf macht aus diesem bereits intensiv untersuchten Datensatz keine
neue unabhängige Bestätigung. Auch ein Prognosegewinn würde zunächst eine
statistische Regularität, keine Entschlüsselung oder tatsächliche Spiegelung
im Erzeugungsverfahren belegen.

## Ergebnisse

Die Eingabe-SHA-256 stimmt unverändert mit
`64e07582d15a85b095e4e04a7041617cd098e117655c3c749291104d2773b98f`
überein. Alle Zahlen stammen aus [mirror_prediction_results.json](mirror_prediction_results.json).

### Ähnlichkeit ist noch keine brauchbare Zusammenlegung

Über alle 576 Ereignisse liegt `AF/BE/CD` mit mittlerem Kosinus
**0,593918** weiterhin vorn. `AB/CD/EF` folgt mit 0,560580,
`AB/CE/DF` mit 0,517214. Die natürliche Spiegelung ist eindeutig Erste
unter den **15** möglichen Paarungen. Eine gleichverteilte kohärente
Umbenennung der sechs Spalten liefert daher eine Rangschwanzgröße von
**1/15 = 0,06667**. Alle 720 Spaltenpermutationen verteilen sich gleichmäßig
auf diese 15 Paarungen. Anders als beim 36-Felder-Vergleich bleiben dabei
die ursprünglichen Zeilenbeziehungen erhalten.

Dieser Vergleich bewertet nur die besondere natürliche Paarung innerhalb
dieser Familie. Er belegt weder, dass sämtliche Spaltenbeziehungen zufällig
sind, noch widerlegt er eine geometrische Erzeugung. Da die Spiegelung bereits
aus demselben Datensatz hervorgehoben wurde, ist der Rang kein neuer
bestätigender Signifikanznachweis.

### Zeitlich saubere Vorhersage

| Modell | Treffer / 504 | Trefferquote | Log-Verlust, Bit | Gewinn gegenüber XY, Bit |
|---|---:|---:|---:|---:|
| Globale Häufigkeiten | 102 | 20,24 % | 2,592158 | −0,477457 |
| Nur Bildzeile | 162 | 32,14 % | 2,410666 | −0,295966 |
| **Bildfeld XY** | **258** | **51,19 %** | **2,114700** | **0** |
| Spiegelpartner zusammengelegt | 229 | 45,44 % | 2,203802 | −0,089102 |
| Partner als geglätteter Prior | 262 | 51,98 % | 2,156409 | −0,041709 |
| Im Training ähnlichste Paarung zusammengelegt | 224 | 44,44 % | 2,230689 | −0,115988 |

Ein kleinerer Log-Verlust ist besser. Die feste Zusammenlegung verliert
**29 Treffer** gegenüber dem einfachen XY-Modell. Die weiche Variante
gewinnt vier Treffer, verschlechtert aber die Wahrscheinlichkeiten der
tatsächlich beobachteten Zeichen im Mittel. Sie ist damit kein eindeutiger
Prognosefortschritt. Das XY-Modell verwendet exakt dieselbe Schätzung wie
Kai-Runde 8 und reproduziert deren 258/504 und 2,114700 Bit.

| Prüfvideos | XY: Treffer | Spiegelpool: Treffer | Partnerprior: Treffer | Im Training gewählte Paarung |
|---|---:|---:|---:|---|
| 13–24 | 43/72 | 31/72 | 37/72 | AB/CF/DE |
| 25–36 | 34/72 | 32/72 | 35/72 | AB/CF/DE |
| 37–48 | 31/72 | 36/72 | 35/72 | AB/CD/EF |
| 49–60 | 43/72 | 38/72 | 45/72 | AF/BE/CD |
| 61–72 | 42/72 | 35/72 | 44/72 | AF/BE/CD |
| 73–84 | 38/72 | 30/72 | 39/72 | AF/BE/CD |
| 85–96 | 27/72 | 27/72 | 27/72 | AF/BE/CD |

Die auf allen Daten auffälligste Paarung war also bei frühem Training noch
nicht die ähnlichste. Die obige Tabelle benennt jeweils die Auswahl für
das separate Modell `training_selected_pool`; sie verändert nicht die feste
natürliche Paarung der beiden anderen Spiegelmodelle.

### Sensitivität und Grenzen

Bei der strengen 563er-Maske verbleiben 492 Testereignisse. XY trifft
**255/492** bei 2,103496 Bit, der feste Spiegelpool **223/492** bei
2,204602 Bit und der Partnerprior **258/492** bei 2,154404 Bit.
Die qualitative Schlussfolgerung bleibt gleich.

Unter den 167 zuvor ungesehenen vollständigen Bildtripeln trifft XY 71,
der Spiegelpool 73 und der Partnerprior 78. Trotzdem liegen auch hier beide
Spiegelmodelle im Log-Verlust etwas schlechter. Nur acht Testereignisse
betreffen vollständig neue XY-Felder: XY trifft eines, beide festen
Spiegelvarianten drei. Diese kleine Teilmenge rechtfertigt keine allgemeine
Übertragungsbehauptung.

Die stärkere Prognose des XY-Modells gegenüber der reinen Bildzeile spricht
dafür, die einzelnen Bildfelder zunächst getrennt zu behalten. Die getestete
Spiegelung könnte eine ungefähre Ähnlichkeit beschreiben; sie ersetzt keine
brauchbare Feldzuordnung. Die Tests schließen weder jede denkbare geometrische
Transformation noch andere vorab festgelegte Glättungen aus. Es wurde nach
Sichtung dieser Ergebnisse keine weitere Glättungsmasse gesucht.

### Kontrollen und Reproduktion

`python research/kai_2026-12-01_round9/mirror_prediction.py` erzeugt die JSON-Datei
ohne zusätzliche Pakete. Prüfungen bestätigen alle 15 verschiedenen Paarungen,
positive normierte Wahrscheinlichkeiten, uniforme Vorhersagen ohne Training
und die erwartete Gleichheit in einem künstlichen symmetrischen Datensatz.

Werden sämtliche Morse-Spalten ab Video 61 zu `F` geändert, bleiben alle
**360 Vorhersagen für Videos 13–72** einschließlich der im Training gewählten
Paarungen unverändert. Der Block 61–72 wurde vollständig vor Video 61
trainiert. Trefferzahlen dürfen sich bei diesem Test natürlich ändern;
geprüft werden ausschließlich vorher berechnete Wahrscheinlichkeiten.
