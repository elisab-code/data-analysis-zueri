# Themenextraktion aus Bürgermeldungen der Stadt Zürich

Über das Portal [Züri wie neu](https://www.zueriwieneu.ch) melden Bürgerinnen und Bürger der
Stadt Zürich Schäden und Mängel, etwa an Strassen, Beleuchtung oder Abfallsammelstellen.
Dieses Projekt untersucht rund 80.000 dieser Meldungen mit NLP-Methoden und ermittelt, welche
Themen am häufigsten angesprochen werden.

Die Meldungen sind zwar Kategorien zugeordnet, diese richten sich aber nach der Zuständigkeit
in der Verwaltung. Ein nicht durchgesetztes Halteverbot steht zum Beispiel unter
„Signalisation/Lichtsignal“. Aus dem Freitext gewonnene Themen können zeigen, was die
Meldenden tatsächlich beschäftigt.

Hochschulprojekt im Kurs *Projekt: Data Analysis* (IU Internationale Hochschule).
Stand: Umsetzung abgeschlossen, Finalisierung folgt.

## Daten

| | |
|---|---|
| Quelle | Stadt Zürich, Open Data: [Züri wie neu](https://www.stadt-zuerich.ch/geodaten/download/Zueri_wie_neu) |
| Lizenz | CC0 |
| Datenstand | 29.10.2026, 79.159 Meldungen von 2013 bis 2026 |
| Analysiertes Feld | `detail` (Freitext der Meldung) |

Die Rohdaten liegen nicht im Repository. Datenstand und Prüfsumme sind in
[data/README.md](data/README.md) dokumentiert.

## Befunde aus der Datensichtung

- 57 % der Texte enthalten Kodierungsfehler (`Ã¼` statt `ü`). Sie sind systematisch und lassen
  sich vollständig reparieren.
- Die Texte sind kurz: Der Median liegt bei 8 Wörtern.
- Viele gleichlautende Texte sind keine Duplikate, sondern eigenständige Kurzmeldungen wie
  „Abfall“. Sie werden daher nicht entfernt.

## Vorverarbeitung

| Schritt | Meldungen |
|---|---|
| Rohdaten | 79.159 |
| ohne Text entfernt | −2 |
| nach leichter Bereinigung leer (nur Grussformeln) entfernt | −21 |
| **verarbeitet** | **79.136** |

- **Leichte Bereinigung** (für Sentence Embeddings): Kodierung reparieren, Zeilenumbrüche
  (`<br/>`) entfernen, E-Mail-Adressen entfernen, Grussformeln entfernen, Leerraum vereinheitlichen.
- **Starke Bereinigung** (für TF-IDF): zusätzlich Lemmatisierung mit spaCy, Stoppwörter und
  Satzzeichen entfernen. Zahlen bleiben erhalten („Tempo 30“, „seit 3 Wochen“), ebenso
  Verneinungen und Zeitangaben wie „nicht“, „kein“, „seit“ und „wieder“.
- 48 Meldungen bestehen nur aus Stoppwörtern und sind nach der starken Bereinigung leer. Sie
  bleiben im Datensatz, damit beide Themenverfahren dieselben Meldungen auswerten.
- Das spaCy-Modell ist auf Texten aus deutschen Zeitungen trainiert und kennt Schweizer
  Schreibweisen nur teilweise. Deshalb wird „ß“ in den Lemmata zu „ss“, und häufige
  Fehllemmata und Tippfehler werden in [configs/config.yaml](configs/config.yaml) korrigiert
  (`lemma_fixes`, z. B. „velos“ → „velo“, „grafitti“ → „graffiti“).
- Synonyme, die dasselbe Ding bezeichnen, werden auf ein Wort abgebildet (`synonyms`, z. B.
  „müll“ und „littering“ → „abfall“, „fahrrad“ → „velo“). Zusammensetzungen behalten ihr
  Grundwort („müllsack“ → „abfallsack“), weil Abfallsäcke, Abfalleimer und Abfallhaufen
  verschiedene Anliegen sind. Ersetzt werden nur ganze Wörter, „müllerstrasse“ bleibt erhalten.
- Die Kategorie `service_code` hat nach der Kodierungsreparatur 11 Werte. Das
  Kategoriensystem hat sich über die Jahre verändert.

## Vorgehen

```mermaid
flowchart LR
    A[Roh-CSV] --> B[Bereinigung]
    B --> C1[stark bereinigt] --> D1[TF-IDF] --> E1[NMF]
    B --> C2[leicht bereinigt] --> D2[Sentence Embeddings] --> E2[KMeans]
    E1 --> F[Vergleich und Evaluation]
    E2 --> F
```

Nach der Bereinigung entstehen zwei Textfassungen. Die stark bereinigte (Lemmata, ohne
Stoppwörter) wird mit TF-IDF vektorisiert und mit NMF in Themen zerlegt. Die leicht bereinigte
wird mit einem mehrsprachigen Sentence-Transformer eingebettet und mit KMeans geclustert. Die
Themenzahl wird über Kohärenz, Stabilität und Abdeckung gewählt, die Häufigkeit eines Themas
ergibt sich aus dem Anteil der zugeordneten Meldungen.

Verwendet werden Python 3.12, pandas, ftfy, spaCy, scikit-learn, sentence-transformers, gensim,
matplotlib und seaborn.

## Ergebnisse

**Themenzahl k = 10:** Bei zehn Themen erreicht NMF die höchste Kohärenz, und beide Verfahren
bilden auf verschiedenen Stichproben fast dieselben Gruppen (Stabilität 0,95 und 0,97). Ab
k = 15 sinkt die Stabilität von KMeans auf etwa 0,7, feinere Cluster hängen also stark davon ab,
welche Meldungen in der Stichprobe sind. Die Kohärenz schwankt zwischen den k nur um etwa
0,05 und spricht deshalb allein für kein bestimmtes k.

![k-Scan: Kohärenz, Themenvielfalt, Stabilität, größtes Thema und Anteil ohne eindeutiges Thema für k = 5 bis 40](results/figures/k_scan.png)

**Häufigste Themen:** Das häufigste Anliegen, das beide Verfahren finden, ist Abfall. Mindestens
jede achte Meldung betrifft illegal entsorgten oder deponierten Abfall (12,6 % bei NMF, 13,2 % bei
KMeans). Insgesamt beschreiben die zehn NMF-Themen 42 % der Meldungen eindeutig.

Die Anteile der beiden Verfahren sind unterschiedlich zu lesen. Bei NMF zählen nur eindeutig
zugeordnete Meldungen, die Werte sind also Untergrenzen. KMeans ordnet jede Meldung zu, seine
Werte enthalten deshalb auch Meldungen, die nur ungefähr passen. Die Abbildung zeigt die Anteile
an allen 79.136 Meldungen, zusammengefasst zu Oberthemen:

![Anteil der Meldungen je Oberthema, NMF und KMeans nebeneinander](results/figures/topic_groups_k10.png)

### Themenübersicht

Jedes Thema mit seinen zehn wichtigsten Begriffen (Top-Keywords), seinem Anteil an allen Meldungen
und dem Anteil seiner Meldungen mit den drei Zustandsmerkmalen (siehe unten). Themen, die
inhaltlich dasselbe meinen, sind zu Oberthemen zusammengefasst. Die Namen sind eine Deutung der
Begriffe und der Beispielmeldungen ([Notebook 03](notebooks/03_topics.ipynb), Abschnitt E5) und
stehen in [configs/config.yaml](configs/config.yaml) (`overview`). Wortpaare wie „abfall trottoir“
sind Bigramme aus TF-IDF. Als Tabelle: [topic_overview_k10.csv](results/tables/topic_overview_k10.csv).

#### NMF

| Oberthema | Thema | Anteil | Top-10-Keywords | Dauer / Wiederholung / Gefahr |
|---|---|---|---|---|
| **Abfall** (12,6 %) | Abfall | 8,7 % | abfall, deponieren, abfall trottoir, abfall deponieren, abfall liegen, abfall strasse, abfall entsorgen, liegen, illegal abfall, liegen abfall | 9 % / 7 % / 1 % |
|  | Illegale Entsorgung | 3,9 % | illegal, entsorgen, illegal entsorgen, entsorgung, entsorgen abfall, abfallentsorgung, illegal abfallentsorgung, illegal entsorgung, sperrmüll, illegal abfall | 9 % / 7 % / 1 % |
| **Herumliegende Gegenstände** (8,4 %) | Herumliegende Gegenstände | 8,4 % | trottoir, liegen, strasse, stehen, loch, baum, abfall trottoir, fehlen, weg, karton | 19 % / 6 % / 11 % |
| **Velos** (6,1 %) | Velos | 5,3 % | velo, kaputt, stehen, kaputt velo, velo stehen, defekt velo, velo liegen, herrenlos, anketten, weg | 24 % / 4 % / 12 % |
|  | Schrottvelos (Einwortmeldungen) | 0,8 % | schrottvelo, schrottvelo stehen, weg, stehen, deponieren, rum, gemeldet, entsorgen, haufen, markieren | 5 % / 0 % / 0 % |
| **Graffiti** (4,2 %) | Graffiti | 4,2 % | graffiti, entfernen, fcz, fcz graffiti, mauer, wand, graffiti entfernen, graffiti mauer, unterführung, kleber | 3 % / 2 % / 0 % |
| **Signalisation** (3,6 %) | Verklebte oder verdrehte Tafeln | 3,6 % | tafel, verkleben, schräg, tafel verkleben, tafel schräg, verdrehen, abdrehen, sichtbar, hv, hv tafel | 5 % / 1 % / 2 % |
| **Schäden** (3,4 %) | Etwas ist defekt | 3,4 % | defekt, lampe defekt, defekt velo, strassenbeleuchtung, beleuchtung, kandelaber, strassenbeleuchtung defekt, leuchtmittel, led, defekt lampe | 10 % / 2 % / 5 % |
| **Beleuchtung** (2,7 %) | Lampe leuchtet nicht | 2,7 % | lampe, lampe defekt, leuchten, brennen, funktionieren, kaputt, dunkel, lampe leuchten, lampe brennen, lampe funktionieren | 12 % / 2 % / 3 % |
| **Möbel und Sperrgut** (1,0 %) | Möbel und Sperrgut | 1,0 % | möbel, möbel abfall, möbel entsorgen, deponieren, entsorgen möbel, möbel trottoir, entsorgen, abfall möbel, möbel deponieren, matratze | 7 % / 4 % / 0 % |
| **kein eindeutiges Thema** (58,0 %) | kein eindeutiges Thema | 58,0 % | – | 8 % / 4 % / 7 % |

#### KMeans

| Oberthema | Thema | Anteil | Top-10-Keywords | Dauer / Wiederholung / Gefahr |
|---|---|---|---|---|
| **Verkehr und Sicherheit** (17,7 %) | Verkehr und Sicherheit | 17,7 % | auto, strasse, velo, fahren, fussgänger, trottoir, gefährlich, richtung, stehen, fahrzeug | 10 % / 7 % / 19 % |
| **Abfall** (13,2 %) | Abfall | 13,2 % | abfall, illegal, abfalleimer, entsorgen, liegen, container, abfallhaufen, deponieren, abfallentsorgung, abfallsack | 8 % / 7 % / 1 % |
| **Schäden** (12,7 %) | Schäden und Löcher | 12,7 % | defekt, loch, fehlen, kaputt, tafel, beschädigen, boden, liegen, gefährlich, velo | 7 % / 2 % / 10 % |
| **Beleuchtung** (8,2 %) | Beleuchtung und Lichtsignale | 8,2 % | lampe, defekt, dunkel, beleuchtung, leuchten, licht, lichtsignal, strassenbeleuchtung, ampel, brennen | 7 % / 2 % / 4 % |
| **Wasser** (5,4 %) | Wasser und Abfluss | 5,4 % | wasser, laufen, brunnen, verstopfen, regen, abfluss, versprayt, hydrant, wasser laufen, stark | 9 % / 4 % / 5 % |
| **Bäume und Grünanlagen** (4,8 %) | Bäume und Grünanlagen | 4,8 % | baum, ast, wachsen, pflanze, weg, liegen, wald, hängen, baumscheibe, trottoir | 9 % / 4 % / 6 % |
| **Graffiti** (4,4 %) | Graffiti | 4,4 % | graffiti, entfernen, wand, mauer, fcz, kleber, fcz graffiti, vandalismus, graffiti mauer, graffiti entfernen | 3 % / 2 % / 0 % |
| **Möbel und Sperrgut** (3,8 %) | Möbel und Sperrgut | 3,8 % | möbel, sofa, stuhl, entsorgen, sessel, tisch, bürostuhl, trottoir, teppich, illegal | 6 % / 1 % / 0 % |
| **gemischt** (29,8 %) | Gemischt: Kurzmeldungen (1–2 Wörter) | 15,0 % | schrottvelo, tafel, velo, verkleben, tigermücke, sperrmüll, mobiliar, schräg, kaputt, matratze | 1 % / 1 % / 1 % |
|  | Gemischt: zurückgelassene Gegenstände und Nachmeldungen | 14,8 % | stehen, liegen, velo, entsorgen, karton, entfernen, fehlen, trottoir, abholen, schild | 26 % / 5 % / 2 % |

Beide Verfahren finden Abfall, Graffiti, Möbel und Beleuchtung. Bei diesen Themen landen 75 bis
89 % der Meldungen eines NMF-Themas im passenden KMeans-Cluster. Die Abbildung zeigt für jedes
NMF-Thema (Zeile), wie sich seine Meldungen auf die KMeans-Cluster (Spalten) verteilen. Jede
Zeile ergibt 100 %, leere Felder enthalten keine Meldung
([Tabelle](results/tables/nmf_vs_kmeans_k10.csv)):

![Verteilung der Meldungen jedes NMF-Themas auf die KMeans-Cluster](results/figures/nmf_vs_kmeans_k10.png)

Die Unterschiede folgen aus der Arbeitsweise:

- **NMF gruppiert nach gemeinsamen Wörtern:** Themen mit eigenem Wortschatz wie Graffiti oder
  Tafeln trennt es sauber. Ein gemeinsames Wort kann aber verschiedene Gegenstände verbinden: Das
  Thema „defekt“ enthält neben anderen Schäden auch viele Lampen. Umgekehrt trennt NMF
  Gleiches, wenn die Wörter verschieden sind: „Velo“ und „Schrottvelo“ bilden zwei Themen.
- **KMeans gruppiert nach Bedeutung:** Es findet Themen mit wechselndem Wortschatz wie Verkehr
  und Sicherheit, Wasser oder Bäume, die NMF bei k = 10 nicht zeigt. Dafür entstehen
  Sammelcluster: Einer (15,0 %) besteht vor allem aus sehr kurzen Meldungen zu verschiedenen
  Gegenständen (Median 2 Wörter). Ein zweiter (14,8 %) mischt zurückgelassene Gegenstände mit
  Nachmeldungen („immer noch nicht markiert“) und Anliegen ohne gemeinsamen Gegenstand.

**Wie Probleme beschrieben werden:** Eine lange Dauer („seit Wochen“) wird vor allem bei Velos
und herumstehenden Gegenständen genannt (24 % im NMF-Velothema, 26 % im KMeans-Cluster
„zurückgelassene Gegenstände und Nachmeldungen“, insgesamt 9,5 %). Gefährdung kommt am
häufigsten im KMeans-Cluster Verkehr und Sicherheit vor (19 %, insgesamt 6,0 %), bei Graffiti,
Abfall und Möbeln fast nie (unter 1 %). Wiederholung („immer wieder“) ist bei Abfall und
Verkehr mit 7 % am häufigsten (insgesamt 3,9 %).

**Grenzen:**

- Für 58 % der Meldungen gibt es kein NMF-Thema, das sie eindeutig beschreibt. Sie sind nicht
  kürzer als die übrigen, verwenden aber vermutlich einen vielfältigeren Wortschatz: KMeans ordnet
  sie vor allem Verkehr und Sicherheit, Schäden und den Sammelclustern zu. Auch mit 40 Themen
  bleiben es 33 %, mit einer halb so hohen Schwelle (0,05) noch 47 %.
- KMeans ordnet jede Meldung zu, auch wenn sie in kein Cluster gut passt. Die Anteile wirken
  dadurch genauer, als sie sind.
- Die Kohärenz misst nur, ob Themenwörter gemeinsam vorkommen. Ob ein Thema verständlich ist,
  zeigen erst Beispieltexte ([Notebook 03](notebooks/03_topics.ipynb), Abschnitt E5).
- Die Zustandsmerkmale beruhen auf Wortmustern, ihre Treffsicherheit ist noch nicht an einer
  Stichprobe geprüft.

## Projektstruktur

```
configs/      Konfiguration (Pfade, Parameter, Seed)
data/         Datendokumentation
notebooks/    Datensichtung und Ergebnisdarstellung
results/      Abbildungen und Tabellen
src/          Code für Daten, Vorverarbeitung, Vektorisierung, Themen, Evaluation
tests/        Tests
```

## Installation und Ausführung

Voraussetzung ist Python 3.12.

```bash
git clone https://github.com/elisab-code/data-analysis-zueri.git
cd data-analysis-zueri
py -3.12 -m venv .venv            # macOS/Linux: python3.12 -m venv .venv
source .venv/Scripts/activate     # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` legt die direkt verwendeten Pakete fest. Exakt dieselbe Umgebung wie bei
der Analyse, einschließlich aller indirekt installierten Pakete, ergibt
`pip install -r requirements-lock.txt` (erstellt mit `pip freeze`).

**Daten:** Der analysierte Datenstand vom 29.10.2026 liegt als
[Release](https://github.com/elisab-code/data-analysis-zueri/releases/tag/data-2026-10-29)
vor. Das Skript lädt ihn nach `data/raw/` und prüft die Prüfsumme:

```bash
python -m src.data.download
```

Neuere Daten gibt es über das Formular auf der
[Datenseite der Stadt Zürich](https://www.stadt-zuerich.ch/geodaten/download/Zueri_wie_neu).
Da der Datensatz täglich aktualisiert wird, weicht ihre Prüfsumme ab. Mit `--allow-mismatch`
lassen sie sich trotzdem verwenden, die Ergebnisse unterscheiden sich dann.

**Vorverarbeitung** (ca. 2 Minuten):

```bash
python -m src.preprocessing.pipeline
```

Das Skript schreibt die bereinigten Texte nach `data/processed/reports.parquet` und legt
in `data/processed/preview.csv` eine Stichprobe von 200 Meldungen zum Ansehen ab.

**Vektorisierung** (beim ersten Lauf ca. 15 Minuten auf der CPU):

```bash
python -m src.vectorization.pipeline
```

Das Skript berechnet die Sentence Embeddings und speichert sie in `results/cache/`. Spätere
Schritte laden sie von dort. Ändern sich die Texte oder das Modell, wird neu gerechnet. Der
Vergleich der beiden Vektorisierungen steht in
[notebooks/02_vectorization.ipynb](notebooks/02_vectorization.ipynb).

Das Embedding-Modell
[paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)
(Lizenz Apache 2.0) liegt nicht im Repository. Beim ersten Lauf lädt das Skript es vom
Hugging Face Hub herunter (ca. 460 MB, ohne Konto und kostenlos) und speichert es lokal unter
`~/.cache/huggingface/`. Die Modellversion ist in [configs/config.yaml](configs/config.yaml)
als Commit festgelegt (`revision`). Die Texte werden lokal verarbeitet und nicht übertragen.
Liegt das Modell bereits im lokalen Speicher, läuft das Skript mit `HF_HUB_OFFLINE=1` auch
ohne Internetverbindung.

**Themenextraktion** (ca. 1–2 Minuten):

```bash
python -m src.topics.pipeline            # Themenzahl aus der Config
python -m src.topics.pipeline --k 12     # andere Themenzahl
```

Das Skript extrahiert Themen mit NMF (auf TF-IDF) und KMeans (auf den Embeddings) und schreibt
pro Verfahren eine Tabelle mit Themenwörtern und Anteilen nach `results/tables/`. Ein erster
Blick auf die Themen steht in [notebooks/03_topics.ipynb](notebooks/03_topics.ipynb).

Themen beschreiben, *was* gemeldet wird (den Gegenstand). *Wie* ein Problem beschrieben wird,
erfassen drei Zustandsmerkmale (`states` in der Config): Dauer („seit 3 Wochen“, 9,5 % der
Meldungen), Wiederholung („immer wieder“, 3,9 %) und Gefährdung („gefährlich“, 6,0 %). Die
Tabellen zeigen pro Thema den Anteil der Meldungen mit dem jeweiligen Merkmal. Damit
Zustandswörter wie „seit“ oder „nicht“ keine eigenen Themen bilden, sind sie keine
TF-IDF-Merkmale, ebenso Wörter über die Meldung selbst („bitte“, „foto“) und reine Zahlen
(`tfidf.exclude_words`, `tfidf.exclude_numbers`). Wortpaare mit Zahl wie „tempo 30“ bleiben.

NMF ordnet eine Meldung nur dann einem Thema zu, wenn das Thema einen ausreichenden Teil ihres
TF-IDF-Vektors beschreibt (`topics.nmf.min_weight`). Die übrigen Meldungen erscheinen als
„kein eindeutiges Thema“. KMeans ordnet jede Meldung dem nächsten Cluster zu.

**Wahl der Themenzahl** (ca. 20 Minuten):

```bash
python -m src.evaluation.k_scan              # k = 5, 10, ..., 40 aus der Config
python -m src.evaluation.k_scan --k 10 20    # nur diese Werte
```

Das Skript berechnet für beide Verfahren und jedes k die Kohärenz (c_v), die Themenvielfalt,
die Stabilität über Stichproben (mittlerer ARI), den Anteil des größten Themas und den Anteil
der Meldungen ohne eindeutiges Thema. Ergebnis: `results/tables/k_scan.csv` und
`results/figures/k_scan.png`.

**Themenübersicht** (wenige Sekunden):

```bash
python -m src.evaluation.overview
```

Das Skript liest die Themen-Tabellen und die Themennamen aus der Config (`overview`) und schreibt
die Übersicht nach `results/tables/topic_overview_k10.md` und `.csv` sowie die Abbildung
`results/figures/topic_groups_k10.png`. Dazu kommt der Vergleich NMF/KMeans
(`nmf_vs_kmeans_k10.csv` und `.png`), der die Themenzuordnung jeder Meldung aus
`results/cache/topics.parquet` liest. Die Themennummern gehören zum analysierten Lauf. Ändert
sich die Pipeline, müssen die Namen neu geprüft werden. Passen Config und Tabellen nicht mehr
zusammen, bricht das Skript mit einer Fehlermeldung ab.

**Entwicklung und Tests:**

```bash
pip install -r requirements-dev.txt
nbstripout --install              # entfernt Notebook-Ausgaben beim Commit
pytest
```

## Stand

- [x] Datenquelle und Datensichtung
- [x] Konzept
- [x] Umgebung und Datendownload
- [x] Vorverarbeitung
- [x] Vektorisierung
- [x] Themenextraktion und Evaluation (k = 10)
- [x] Ergebnisse und Diskussion (erste Fassung)
- [x] Themenübersicht mit Top-Keywords
- [ ] Finalisierung
