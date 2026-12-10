# Daten

Die Rohdaten liegen nicht im Repository, sie werden mit `python -m src.data.download` geladen.
Im Repository liegen nur zwei kleine, von Hand bewertete Stichproben (`sample/`).

## Datenquelle
- Datensatz: Züri wie neu 
- Quelle: Stadt Zürich
- URL: https://www.stadt-zuerich.ch/geodaten/download/Zueri_wie_neu
- Lizenz: Creative-Commons-Zero-Lizenz (CC-0)


## Snapshot
- Datei: data/raw/data-zuerich_2026-10-29.csv (nicht im Repo)
- Metadaten: data/raw/metadaten.pdf (vom Portal, nicht im Repo)
- Bereitstellung: CSV und Metadaten als Assets im Release [`data-2026-10-29`](https://github.com/elisab-code/data-analysis-zueri/releases/tag/data-2026-10-29); `python -m src.data.download` lädt die CSV und prüft die Prüfsumme
- Download: 2026-10-29 10:48:05 (MEZ, UTC+1)
- Größe: 61.682.136 Bytes (ca. 61,7 MB)
- SHA-256: 45ee2bc7d5c793d3ee32f2191d86ba8c5aa41551105811b3a432714de6efc5cc
- Umfang: 79.159 Meldungen, 19 Spalten
- Zeitraum (`requested_datetime`): 2013-03-14 15:16:15 bis 2026-10-28 15:25:28

Prüfen: `sha256sum data/raw/data-zuerich_2026-10-29.csv`

## Format
- CSV, Trennzeichen Komma, UTF-8 mit BOM (einlesen mit `encoding="utf-8-sig"`)
- Die Datei nicht in Excel öffnen und speichern: Das verändert Trennzeichen, Kodierung und Prüfsumme.
- Bekannter Mangel der Quelle: Textfelder enthalten Mojibake (z. B. `Ã¼` statt `ü`), siehe `notebooks/01_data-review.ipynb`.

## Stichproben (`sample/`)

Beide Stichproben sind reproduzierbar gezogen (Seed aus der Config) und von Hand bewertet.

- `report_type_sample.csv`: 50 zufällige Meldungen mit der Art des Anliegens in der Spalte `label`
  (`defect` = Schaden oder Mangel, `complaint` = Kritik an Verwaltung oder Untätigkeit, `other` =
  sonstiges). Auswertung in `notebooks/01_data-review.ipynb` (Abschnitt B1).
- `state_marker_sample.csv`: je 50 Treffer der Zustandsmerkmale Dauer, Wiederholung und Gefährdung
  (Spalte `state`) mit dem gefundenen Ausdruck (`match`), dem Text, der Bewertung, ob der Treffer den
  Zustand tatsächlich beschreibt (`correct`: `yes`/`no`), und einer Begründung bei Grenzfällen
  (`note`). Namen von Personen und private Hausnummern sind durch [Name] und [Nr.] ersetzt.
  Auswertung in `notebooks/04_state_markers.ipynb`.
