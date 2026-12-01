# Runde 7 – Vollständige Strukturanalyse & Modellprüfung (Arcus Grid)

**Stand:** 1. Dezember 2026  
**Datenbasis:** [`../recording_all_validation.json`](../recording_all_validation.json) (576 Ereignisse über 96 Videos, 563 streng gestützte Paare), [`../recording_all_audio_video_summary.tsv`](../recording_all_audio_video_summary.tsv), [`../arcus_source.csv`](../arcus_source.csv) und [`../arcus_sourcecheck_verified.json`](../arcus_sourcecheck_verified.json).  
**Datenintegrität:** Keine der validierten Quelldateien außerhalb von `research/round7/` wurde verändert (`git diff --name-only 75e4307 -- ':!research/round7'` ist leer).

---

## Gesamtfazit

Es gibt **weiterhin keinen bestätigten Klartext und keinen nachgewiesenen Entschlüsselungsschlüssel**. Die 96 Videos lassen sich ohne externen Schlüssel bzw. ohne ein nicht-lineares, mehrstufiges oder geschlüsseltes Codebuch nicht direkt in Klartext auflösen.  

Runde 7 hat jedoch **vier bislang undokumentierte statistische Strukturgesetze** im validierten Datensatz nachgewiesen und zugleich **neun breite Modellfamilien** sauber falsifiziert.

---

## 1. Vier neu entdeckte, reproduzierte Strukturgesetze

| Befund | Kernkennzahlen (exakt aus JSON-Outputs) | Datei / Nachweis |
|---|---|---|
| **Vollrang-6-Wege-Partition `Mcol <-> Vxy`** | `MI(Mcol; Vxy) = 1,0291 Bit` (**`z = +30,96`** über 576; `z = +30,57` über 563 strenge Paare). Alle 5 nicht-trivialen Singulärwerte der `6×36`-Pearson-Residuenmatrix liegen bei **`z = +17,33; +19,55; +18,83; +17,40; +15,88`**. Besteht auch nach Deduplizierung eindeutiger `M`-Tripel (`n = 204`, `z = +11,44`). Strikt balancierte `6×6`-Hungarian-Zuordnung (6 Bildzellen je Morse-Spalte `A–F`) erreicht **`339/576`** (`58,9 %`) gegenüber `346/576` (`60,1 %`) unbeschränkt. Signal existiert ausschließlich bei `lag = 0` (`z = +29,97`). | `arcus_r7_anatomy.py`, `arcus_r7_phase5_period23_and_meta.py` |
| **Gedächtnislose verborgene Variable (`K_eff ≈ 16–26`) in V25–96** | Selbst kontrolliert auf `Mcol <-> Vxy` treten exakte `(M, V)`-Wiederholungen in **V25–96** mit **`26 / 447` (`5,82 %`)** deutlich über Erwartung (`5,48`, **`z = +9,00`**) auf (V01–24: `33/86 = 38,37 %`). In V25–96 sind aufeinanderfolgende (`5,9 %`) und nicht-aufeinanderfolgende (`5,7 %`) Wiederholungen gleich häufig; nach einem Wechsel `V1 → V2` kehrt `M` `8×` zu `V1` zurück vs. `7×` bei `V2`. Monte-Carlo-Vergleich passt zu `English_26` (`z = -0,62`) und `Uniform_K16` (`z = -0,51`), während `Uniform_K8` (`z = -4,28`), `K26` (`z = +2,26`) und `K36` (`z = +4,05`) abweichen. | `arcus_r7_combiners_and_channels.py` |
| **Gleichzeitiger Regime-Wechsel exakt bei Video 37** | Ungebundener Change-Point-Scan (`V02–V96`) findet den schärfsten Bruch auf **beiden Kanälen exakt bei Video 37**: `Mrow` (`2·ΔLL = 63,87`, `df = 5`, `p < 10⁻¹¹`; Zirkulärshift V01–36 → V49–72 um `+4 mod 6` mit `r = +0,898`) und `Vcol` (`2·ΔLL = 22,87`, `df = 5`, `p = 0,0004`). Gleichzeitig verschwindet ab V37 `Mrow <-> Vxy` und `Mrow <-> Vcol` (`z = +4,90` in V01–36 → `z = +1,02` in V37–96). `Mcol <-> Vxy` bleibt bis V84 stabil (`V85–96` sinkt auf `27/72`, Identität `ABCDEF` bleibt jedoch bestmöglich). | `arcus_r7_anatomy.py`, `arcus_r7_phase4_deep.py` |
| **Audio-Timing als physikalische 6-Sekunden-Kompression** | `unit_ms` korreliert mit der theoretischen Morse-Länge in Punkteinheiten mit **`r = -0,8125`** (`audio_dur` mit `r = +0,9018`, gedeckelt bei ~5,9 s). Das erklärt sowohl die scheinbare Korrelation mit `Mrow` als auch die sechs abgeschnittenen Schlussfarben als feste Clipdauer-Begrenzung, nicht als Timing-Seitenkanal. | `arcus_r7_combiners_and_channels.py` |

---

## 2. Falsifizierte Modellfamilien in Runde 7

1. **Zyklische Shifts, lineare Rotoren & `6!`-Spaltenpermutationen (Phase 2):** In V85–96 ist `s = 0` / Identität `ABCDEF` (`27/72`) besser als alle Shifts (`7..11/72`) und alle 719 anderen Permutationen (`z = +3,07`). Pro-Video-Shifts `(s_row, s_clr)` gegen `V01–12`/`V01–24` bleiben auf Null-Niveau (`z = +0,31` bis `+1,72`).
2. **Pro-Video-Dieder-Symmetrien `D4` auf dem Bildgitter (Phase 2):** `66/432` vs. Null `52,71` (`z = +2,66`) – keine Wiederherstellung einer festen Tabelle.
3. **Einfache Swap-Diffusion & statische `K`-Tabellen-Zuordnung (Phase 2):** 12 Videopaare zeigen zugleich exakte Übereinstimmung auf einem `M` und Konflikt auf einem anderen `M`; auf `V25–96` fehlt jede zeitliche Zustands-Persistenz (`consec 5,9 %` vs. `nonconsec 5,7 %`).
4. **3D-Farbgewinn `(Vxy, Vclr) -> Mcol` nach Deduplizierung (Phase 3):** Roh `z = +5,59` (`V25–96` `z = +3,05`), sinkt nach Deduplizierung exakter `(M, V)`-Kanten (`n = 506`) auf `z = +1,62` (`p = 0,056`).
5. **252- & 36-Zustands-Modular-Kombinatoren nach Deduplizierung (Phase 4):** `diff252` (`z = +5,37`) und `sum256` (`z = +5,39`) brechen auf deduplizierten späten Kanten (`V25–96`, `n = 395`) vollständig auf Null-Niveau ein (`z = -0,13` bzw. `z = +1,13`).
6. **Lineare Bit-Paritätsmasken via Walsh-Hadamard-Transformation (Phase 4):** Vollständiger FWHT-Scan über alle `65.025` `8-Bit×8-Bit`-Masken (`z = -1,81` gesamt, `-0,19` dedupliziert) und `32.256` `6-Bit×9-Bit`-Masken (`z = +0,88` / `+0,68`) findet keinen Bias über die `Mcol`-Nullverteilung hinaus.
7. **Pro-Video-Moduswechsel / Überdispersion (Phase 4):** Varianz der pro-Video-Treffer `H_v` von `Vxy -> dom_Mcol` entspricht exakt IID-Ziehungen (`z = +0,65` gesamt, `z = +0,12` in `V25–84`, `z = +0,09` in `V85–96`).
8. **Periodizität `L = 23` (Phase 5):** Konfirmatorischer Kreuz-Halb-Spaltenabgleich (`H1` vs. `H2` mod 23) fällt auf `z = +1,61` (`Vfull`, `p = 0,0695`) bzw. `z = +0,29` (`Vxy`) und `z = -1,15` (`Mfull`); nach Look-Elsewhere-Korrektur über `L = 2..60` liegt `p = 0,123–0,206`.
9. **Versteckte Metadaten / `I/O/V`-Abhängigkeit (Phase 5):** `arcus_sourcecheck_verified.json` (36 Videos) zeigt durchgängig `lengthSeconds='6'`, `status='OK'`. `I/O/V` vs. `Y/G/R/B` schrumpft nach Stratifizierung innerhalb von 12er-Videoblöcken auf `z = +2,18` (`p = 0,021`).

---

## 3. Reproduzieren (reine Python-3-Standardbibliothek)

Aus dem Repository-Hauptverzeichnis:

```bash
python3 research/round7/arcus_r7_anatomy.py
python3 research/round7/arcus_r7_shifts_and_tables.py
python3 research/round7/arcus_r7_combiners_and_channels.py
python3 research/round7/arcus_r7_phase4_deep.py
python3 research/round7/arcus_r7_phase5_period23_and_meta.py
```

Alle Ergebnisse sind zusätzlich im fortlaufenden Arbeitsprotokoll [`Arcus_Runde_7_Bericht.txt`](Arcus_Runde_7_Bericht.txt) sowie den zugehörigen `*.json`-Dateien in `research/round7/` dokumentiert.
