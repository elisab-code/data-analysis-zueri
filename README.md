# Themenextraktion aus Bürgermeldungen der Stadt Zürich

[![Tests](https://github.com/elisab-code/data-analysis-zueri/actions/workflows/tests.yml/badge.svg)](https://github.com/elisab-code/data-analysis-zueri/actions/workflows/tests.yml)

Über das Portal [Züri wie neu](https://www.zueriwieneu.ch) melden Bürgerinnen und Bürger der
Stadt Zürich Schäden und Mängel, etwa an Straßen, Beleuchtung oder Abfallsammelstellen. Dieses
Projekt untersucht rund 80.000 dieser Meldungen mit NLP-Methoden und ermittelt, welche Themen am
häufigsten angesprochen werden.

Die Meldungen sind zwar Kategorien zugeordnet, diese richten sich aber nach der Zuständigkeit in
der Verwaltung. Ein nicht durchgesetztes Halteverbot steht zum Beispiel unter
„Signalisation/Lichtsignal“. Aus dem Freitext gewonnene Themen können zeigen, was die Meldenden
tatsächlich beschäftigt.

Hochschulprojekt im Kurs *Projekt: Data Analysis* (IU Internationale Hochschule).
Stand: abgeschlossen (Version 1.0).

## Kernergebnisse

- **Abfall** ist das häufigste Thema, das beide Verfahren finden (NMF 12,6 %, KMeans 13,2 % aller
  Meldungen). Dazu kommen **Möbel und Sperrgut** (NMF 1,0 %, KMeans 3,8 %).
- **Verkehr und Sicherheit** ist bei KMeans das größte Thema (17,7 %), mit dem höchsten Anteil
  an Gefährdungshinweisen (19 % seiner Meldungen).
- **Schäden** (NMF 3,4 %, KMeans 12,7 %) und **Beleuchtung** (NMF 2,7 %, KMeans 8,2 %) folgen.
- **Velos** und **herumliegende Gegenstände** werden oft als lange bestehend gemeldet: Etwa jede
  vierte bis fünfte dieser Meldungen nennt eine Dauer wie „seit Wochen“ (NMF: Velos 24 %,
  herumliegende Gegenstände 19 %).
- **Themen quer zu den Kategorien:** Etwas ist defekt, Verkehr und Sicherheit sowie Wasser und
  Abfluss verteilen sich auf mehrere Kategorien der Verwaltung
  ([Themen und Kategorien](#themen-und-kategorien)).
- **Grenze:** 58 % der Meldungen lassen sich keinem NMF-Thema eindeutig zuordnen, bei KMeans
  liegen 30 % in gemischten Clustern.

![Anteil der Meldungen je Oberthema, links NMF, rechts KMeans](results/figures/topic_groups_k10.png)

Alle Themen mit ihren zehn wichtigsten Begriffen stehen in der [Themenübersicht](#themenübersicht).

## Daten

| | |
|---|---|
| Quelle | Stadt Zürich, Open Data: [Züri wie neu](https://www.stadt-zuerich.ch/geodaten/download/Zueri_wie_neu) |
| Lizenz | CC0 |
| Datenstand | 29.10.2026, 79.159 Meldungen von 2013 bis 2026 |
| Analysiertes Feld | `detail` (Freitext der Meldung) |

Die Rohdaten liegen nicht im Repository. Datenstand und Prüfsumme sind in
[data/README.md](data/README.md) dokumentiert. Befunde aus der Datensichtung
([Notebook 01](notebooks/01_data-review.ipynb)):

- 57 % der Texte enthalten Kodierungsfehler (`Ã¼` statt `ü`). Sie sind systematisch und lassen
  sich vollständig reparieren.
- Die Texte sind kurz: Der Median liegt bei 8 Wörtern.
- Viele gleichlautende Texte sind keine Duplikate, sondern eigenständige Kurzmeldungen wie
  „Abfall“. Sie werden daher nicht entfernt.
- Die Kategorie `service_code` hat nach der Kodierungsreparatur 11 Werte. Das Kategoriensystem
  hat sich über die Jahre verändert.
- Eine einzige `userid` steht für 71 % aller Meldungen, vermutlich eine Sammel-ID. Wie viele
  Personen melden und ob wenige Personen viele Meldungen beitragen, lässt sich daher nicht
  feststellen. `userid` wird nicht verwendet.

## Vorgehen

```mermaid
flowchart LR
    A[Roh-CSV] --> B[Bereinigung]
    B --> C1[stark bereinigt] --> D1[TF-IDF] --> E1[NMF]
    B --> C2[leicht bereinigt] --> D2[Sentence Embeddings] --> E2[KMeans]
    E1 --> F[Vergleich und Evaluation]
    E2 --> F
```

Nach der Bereinigung entstehen zwei Textfassungen. Die stark bereinigte wird mit TF-IDF
vektorisiert und mit NMF in Themen zerlegt. Die leicht bereinigte wird mit einem mehrsprachigen
Sentence-Transformer eingebettet und mit KMeans geclustert. Die Themenzahl wird über Kohärenz,
Stabilität und Abdeckung gewählt, die Häufigkeit eines Themas ergibt sich aus dem Anteil der
zugeordneten Meldungen. Die Quellen der verwendeten Verfahren stehen in den Docstrings der
jeweiligen Funktionen in `src/`.

Verwendet werden Python 3.12, pandas, ftfy, spaCy, scikit-learn, sentence-transformers, gensim
und matplotlib.

### Vorverarbeitung

| Schritt | Meldungen |
|---|---|
| Rohdaten | 79.159 |
| ohne Text entfernt | −2 |
| nach leichter Bereinigung leer (nur Grußformeln) entfernt | −21 |
| **verarbeitet** | **79.136** |

- **Leichte Bereinigung** (für Sentence Embeddings): Kodierung reparieren, Zeilenumbrüche
  (`<br/>`), E-Mail-Adressen und Grußformeln entfernen, Leerraum vereinheitlichen.
- **Starke Bereinigung** (für TF-IDF): zusätzlich Lemmatisierung mit spaCy, Stoppwörter und
  Satzzeichen entfernen. Zahlen bleiben erhalten („Tempo 30“, „seit 3 Wochen“), ebenso
  Verneinungen und Zeitangaben wie „nicht“, „kein“, „seit“ und „wieder“. 48 Meldungen sind danach
  leer. Sie bleiben im Datensatz, damit beide Verfahren dieselben Meldungen auswerten.
- Das spaCy-Modell ist auf deutschen Zeitungstexten trainiert und kennt Schweizer Schreibweisen
  nur teilweise. Deshalb wird „ß“ in den Lemmata zu „ss“, und häufige Fehllemmata und Tippfehler
  werden in [configs/config.yaml](configs/config.yaml) korrigiert (`lemma_fixes`, z. B. „velos“ →
  „velo“, „grafitti“ → „graffiti“).
- Synonyme für dasselbe Ding werden auf ein Wort abgebildet (`synonyms`, z. B. „müll“ und
  „littering“ → „abfall“, „fahrrad“ → „velo“). Zusammensetzungen behalten ihr Grundwort
  („müllsack“ → „abfallsack“), weil Abfallsäcke, Abfalleimer und Abfallhaufen verschiedene
  Anliegen sind.

### Themen und Zustandsmerkmale

- **TF-IDF** verwendet einzelne Wörter und Wortpaare („tempo 30“, „lampe defekt“), die in
  mindestens 10 Meldungen vorkommen. Wörter, die bei jedem Gegenstand vorkommen, sind keine
  Merkmale: Zustandswörter wie „seit“ oder „nicht“, Wörter über die Meldung selbst („bitte“,
  „foto“) und reine Zahlen (`tfidf.exclude_words`, `tfidf.exclude_numbers`).
- **NMF** ordnet eine Meldung nur dann einem Thema zu, wenn das Thema einen ausreichenden Teil
  ihres TF-IDF-Vektors beschreibt (`topics.nmf.min_weight`). Die übrigen Meldungen erscheinen als
  „kein eindeutiges Thema“. Die Themenwörter sind die Begriffe mit dem höchsten Gewicht.
- **KMeans** ordnet jede Meldung dem nächsten Cluster zu. Die Themenwörter eines Clusters werden
  mit c-TF-IDF aus seinen Texten bestimmt.
- **Zustandsmerkmale** erfassen, *wie* ein Problem beschrieben wird, unabhängig vom Gegenstand:
  Dauer („seit 3 Wochen“, 9,5 % aller Meldungen), Wiederholung („immer wieder“, 3,9 %) und
  Gefährdung („gefährlich“, 6,0 %). Sie beruhen auf Wortmustern (`states` in der Config), deren
  Treffer an einer Stichprobe von Hand geprüft sind.

## Ergebnisse

### Vergleich der Vektorisierungen

TF-IDF beschreibt jede Meldung mit 8.761 Werten, einem pro Begriff, von denen fast alle 0 sind.
Sentence Embeddings beschreiben die Bedeutung des ganzen Textes mit 384 Werten
([Notebook 02](notebooks/02_vectorization.ipynb)):

| | TF-IDF | Sentence Embeddings |
|---|---|---|
| Themen lesbar? | ja, jeder Wert gehört zu einem Wort, NMF liefert direkt Wortlisten | nicht direkt, die Themenwörter werden nachträglich aus den Texten bestimmt |
| Wörter mit gleicher Bedeutung erkannt? | nur über die Synonymliste: „Müll“/„Abfall“ Ähnlichkeit 1, „Beleuchtung“/„Lampe“ 0 | ohne Liste: „Müll“/„Abfall“ Ähnlichkeit 0,85, „Beleuchtung“/„Lampe“ 0,88 |
| sehr kurze Texte | 1,9 % der Meldungen ohne Vektor (kein Begriff aus dem Wortschatz) | jede Meldung hat einen Vektor, 3,1 % der Texte werden gekürzt |

Die Ähnlichkeit reicht von 0 (nichts gemeinsam) bis 1 (gleicher Inhalt). Sucht man zu einer
Meldung die zehn ähnlichsten, stimmen nur 13 % der Treffer überein (500 zufällige Meldungen).
Beide Verfahren finden deshalb teils verschiedene Themen.

### Themenzahl

Bei k = 10 erreicht NMF die höchste Kohärenz, und beide Verfahren bilden auf verschiedenen
Stichproben fast dieselben Gruppen (Stabilität NMF 0,95, KMeans 0,97). Ab k = 15 sinkt die Stabilität
von KMeans auf etwa 0,7. Die Kohärenz schwankt zwischen den k nur um etwa 0,05 und spricht
deshalb allein für kein bestimmtes k.

![k-Scan: Kohärenz, Themenvielfalt, Stabilität, größtes Thema und Anteil ohne eindeutiges Thema für k = 5 bis 40](results/figures/k_scan.png)

### Themenübersicht

Jedes Thema mit seinen zehn wichtigsten Begriffen, seinem Anteil an allen 79.136 Meldungen und
dem Anteil seiner Meldungen mit den drei Zustandsmerkmalen. Themen, die inhaltlich dasselbe
meinen, sind zu Oberthemen zusammengefasst. Die Namen sind eine Deutung der Begriffe und der
Beispielmeldungen ([Notebook 03](notebooks/03_topics.ipynb), Abschnitt E5). Wortpaare wie
„abfall trottoir“ sind Bigramme aus TF-IDF.

Die Anteile sind unterschiedlich zu lesen: Bei NMF zählen nur eindeutig zugeordnete Meldungen,
die Werte sind Untergrenzen. KMeans ordnet jede Meldung zu, seine Werte enthalten auch Meldungen,
die nur ungefähr passen. Als Tabelle: [topic_overview_k10.csv](results/tables/topic_overview_k10.csv).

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

### NMF und KMeans im Vergleich

Beide Verfahren finden Abfall, Graffiti, Möbel und Beleuchtung: 75 bis 89 % der Meldungen dieser
NMF-Themen landen im passenden KMeans-Cluster. Die Abbildung zeigt für jedes NMF-Thema (Zeile),
wie sich seine Meldungen auf die KMeans-Cluster (Spalten) verteilen. Jede Zeile ergibt 100 %,
leere Felder enthalten keine Meldung ([Tabelle](results/tables/nmf_vs_kmeans_k10.csv)).

![Verteilung der Meldungen jedes NMF-Themas auf die KMeans-Cluster](results/figures/nmf_vs_kmeans_k10.png)

Die Unterschiede folgen aus der Arbeitsweise:

- **NMF gruppiert nach gemeinsamen Wörtern:** Themen mit eigenem Wortschatz wie Graffiti oder
  Tafeln trennt es sauber. Ein gemeinsames Wort kann aber verschiedene Gegenstände verbinden: Das
  Thema „Etwas ist defekt“ enthält neben anderen Schäden auch viele Lampen. Umgekehrt trennt NMF
  Gleiches, wenn die Wörter verschieden sind: „Velo“ und „Schrottvelo“ bilden zwei Themen.
- **KMeans gruppiert nach Bedeutung:** Es findet Themen mit wechselndem Wortschatz wie Verkehr
  und Sicherheit, Wasser oder Bäume und Grünanlagen, die NMF bei k = 10 nicht zeigt. Dafür
  entstehen zwei gemischte Cluster: Einer (15,0 %) besteht vor allem aus sehr kurzen Meldungen zu
  verschiedenen Gegenständen (Median 2 Wörter), der andere (14,8 %) mischt zurückgelassene
  Gegenstände mit Nachmeldungen („immer noch nicht markiert“) und Anliegen ohne gemeinsamen
  Gegenstand.

### Themen und Kategorien

Die Themen hängen mit den Kategorien (`service_code`) zusammen, decken sich aber nicht (NMI: NMF
0,36, KMeans 0,22, [Tabelle](results/tables/category_agreement_k10.csv)). NMF wird dabei nur mit
den Meldungen mit eindeutigem Thema verglichen.

- **Deckungsgleich:** Möbel und Sperrgut, Abfall und Lampe leuchtet nicht liegen zu über 90 % in
  einer Kategorie (NMF).
- **Quer zu den Kategorien:** **Etwas ist defekt** (NMF, höchstens 35 % in einer Kategorie) und
  **Verkehr und Sicherheit** (KMeans, 33 % Signalisation, 24 % Strasse, 16 % Allgemein). Für
  diese Anliegen sind mehrere Stellen zuständig.
- **Graffiti:** Gut ein Drittel der Meldungen steht in anderen Kategorien, z. B. VBZ/ÖV.
- **Wasser und Abfluss** (KMeans) richtet sich nach dem Ort, die Kategorie nach der Zuständigkeit:
  Abfall im Fluss oder am Ufer steht unter Abfall (33 %), verstopfte Abflüsse unter Strasse (19 %),
  nur 19 % unter Brunnen/Hydranten.

Jede Zeile ergibt 100 % ([NMF](results/tables/topics_vs_categories_nmf_k10.csv),
[KMeans](results/tables/topics_vs_categories_kmeans_k10.csv)).

![Verteilung der Meldungen jedes NMF-Themas auf die Kategorien](results/figures/topics_vs_categories_nmf_k10.png)

![Verteilung der Meldungen jedes KMeans-Clusters auf die Kategorien](results/figures/topics_vs_categories_kmeans_k10.png)

### Wie Probleme beschrieben werden

Eine lange Dauer („seit Wochen“) wird vor allem bei Velos und herumliegenden Gegenständen genannt
(24 % im NMF-Thema Velos, 26 % im KMeans-Cluster „zurückgelassene Gegenstände und
Nachmeldungen“, insgesamt 9,5 %). Gefährdung kommt am häufigsten bei Verkehr und Sicherheit vor
(19 %, insgesamt 6,0 %), bei Graffiti, Abfall und Möbeln fast nie (unter 1 %). Wiederholung
(„immer wieder“) ist bei Abfall und Verkehr mit 7 % am häufigsten (insgesamt 3,9 %).

### Grenzen

- Die Anteile zeigen, worüber gemeldet wird, nicht wie oft ein Problem tatsächlich auftritt.
  Probleme, die vielen Menschen auffallen, werden vermutlich häufiger gemeldet als solche, die nur
  wenige bemerken, etwa an wenig begangenen Orten.
- Die Anteile umfassen Meldungen aus den Jahren 2013 bis 2026. Ob einzelne Themen zu- oder
  abnehmen, wurde nicht untersucht.
- Für 58 % der Meldungen gibt es kein NMF-Thema, das sie eindeutig beschreibt. Sie sind nicht
  kürzer als die übrigen, verwenden aber vermutlich einen vielfältigeren Wortschatz: KMeans ordnet
  sie vor allem Verkehr und Sicherheit, Schäden und den gemischten Clustern zu. Auch mit 40
  Themen bleiben es 33 %, mit einer halb so hohen Schwelle (0,05) noch 47 %.
- KMeans ordnet jede Meldung zu, auch wenn sie in kein Cluster gut passt. Die Anteile wirken
  dadurch genauer, als sie sind.
- Jede Meldung erhält genau ein Thema, auch wenn sie mehrere Anliegen nennt. Tippfehler
  („Tafel verklbt“) erkennt TF-IDF nicht als bekannten Begriff.
- Die Kohärenz misst nur, ob Themenwörter gemeinsam vorkommen. Ob ein Thema verständlich ist,
  zeigen erst Beispieltexte ([Notebook 03](notebooks/03_topics.ipynb), Abschnitt E5).
- Die Zustandsmerkmale beruhen auf Wortmustern. In einer Stichprobe von je 50 Treffern
  beschreiben 100 % (Dauer), 94 % (Wiederholung) und 96 % (Gefährdung) tatsächlich das Merkmal
  ([Notebook 04](notebooks/04_state_markers.ipynb)). Wie viele Meldungen ein Merkmal beschreiben,
  ohne dass ein Muster greift, ist nicht geprüft. Die Anteile sind daher eher Untergrenzen.
- Themennamen, Oberthemen und die beiden Stichproben wurden durch eine Person bewertet. Eine
  zweite Bewertung und ein Maß für die Übereinstimmung fehlen.

## Installation und Ausführung

Voraussetzung ist Python 3.12.

```bash
git clone https://github.com/elisab-code/data-analysis-zueri.git
cd data-analysis-zueri
py -3.12 -m venv .venv            # macOS/Linux: python3.12 -m venv .venv
source .venv/Scripts/activate     # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` legt die direkt verwendeten Pakete fest. Exakt dieselbe Umgebung wie bei der
Analyse, einschließlich aller indirekt installierten Pakete, ergibt
`pip install -r requirements-lock.txt` (erstellt mit `pip freeze`).

Die ganze Pipeline läuft mit einem Befehl aus dem Projektordner:

```bash
python -m src.run                  # alle Schritte
python -m src.run --from topics    # ab einem späteren Schritt, z. B. nach Änderungen an k
python -m src.run --k-scan         # zusätzlich die Wahl der Themenzahl (ca. 20 Minuten)
```

Die Schritte laufen in fester Reihenfolge. Schlägt einer fehl, bricht die Pipeline ab, damit
spätere Schritte nicht mit veralteten Ergebnissen weiterarbeiten. Jeder Schritt lässt sich auch
einzeln ausführen. Gemessene Laufzeiten (Windows-Laptop, nur CPU):

| Schritt | Einzelbefehl | Dauer |
|---|---|---|
| Daten laden, Prüfsumme prüfen | `python -m src.data.download` | unter 1 Minute |
| Vorverarbeitung | `python -m src.preprocessing.pipeline` | 1–3,5 Minuten |
| Vektorisierung | `python -m src.vectorization.pipeline` | erster Lauf ca. 7 Minuten mit Modell-Download, danach Sekunden (Cache) |
| Themenextraktion | `python -m src.topics.pipeline` | ca. 1 Minute |
| Themenübersicht | `python -m src.evaluation.overview` | Sekunden |
| Abgleich mit den Kategorien | `python -m src.evaluation.categories` | Sekunden |
| Wahl der Themenzahl (optional) | `python -m src.evaluation.k_scan` | ca. 20 Minuten |

In einem frischen Klon dauerten die Installation rund 7 und der erste vollständige Lauf rund
9 Minuten, jeder weitere Lauf mit Embedding-Cache 2 bis 5 Minuten. Der Lauf im Klon lieferte
dieselben Tabellen und Abbildungen wie im Repository. Hinweise von Hugging Face zu `HF_TOKEN`
oder Symlinks beim Modell-Download sind harmlos und lassen sich ignorieren.

- **Daten:** Der analysierte Datenstand vom 29.10.2026 liegt als
  [Release](https://github.com/elisab-code/data-analysis-zueri/releases/tag/data-2026-10-29)
  vor und wird nach `data/raw/` geladen. Neuere Daten gibt es auf der
  [Datenseite der Stadt Zürich](https://www.stadt-zuerich.ch/geodaten/download/Zueri_wie_neu).
  Ihre Prüfsumme weicht ab, mit `--allow-mismatch` lassen sie sich trotzdem verwenden (auch bei
  `src.run`).
- **Vorverarbeitung:** schreibt `data/processed/reports.parquet` und eine Stichprobe von 200
  Meldungen zum Ansehen (`preview.csv`).
- **Vektorisierung:** speichert die Embeddings in `results/cache/`, spätere Schritte laden sie von
  dort. Das Modell
  [paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)
  (Apache 2.0, ca. 460 MB) wird beim ersten Lauf vom Hugging Face Hub geladen, ohne Konto. Die
  Version ist in der Config festgelegt (`revision`), die Texte werden nur lokal verarbeitet.
- **Themenextraktion:** schreibt pro Verfahren Themenwörter, Anteile und Zustandsmerkmale nach
  `results/tables/`. Mit `--k 12` lässt sich eine andere Themenzahl wählen.
- **Themenübersicht:** liest die Themennamen aus der Config (`overview`) und erzeugt die
  Übersicht und beide Abbildungen der Ergebnisse. Die Themennummern gehören zum analysierten Lauf:
  Passen Config und Tabellen nicht mehr zusammen, bricht das Skript mit einer Fehlermeldung ab.
- **Abgleich mit den Kategorien:** stellt die Themen beider Verfahren den Kategorien
  (`service_code`) gegenüber und berechnet NMI und ARI (`category_agreement_k10.csv`).
- **Wahl der Themenzahl:** berechnet Kohärenz (c_v), Themenvielfalt, Stabilität (mittlerer ARI
  über Stichproben) und Abdeckung für k = 5, 10, …, 40 (`--k 10 20` für einzelne Werte).

Die Notebooks in `notebooks/` zeigen Datensichtung, Vektorisierung, Themen und die Prüfung der
Zustandsmerkmale im Detail. Sie sind ohne Ausgaben gespeichert. Die Ergebnisse entstehen beim
Ausführen nach der Pipeline, die wichtigsten Tabellen und Abbildungen stehen in `results/` und in
diesem README.

**Entwicklung und Tests:**

```bash
pip install -r requirements-dev.txt
nbstripout --install              # entfernt Notebook-Ausgaben beim Commit
pytest
```

Die Tests laufen zusätzlich nach jedem Push auf GitHub (GitHub Actions, Linux, Python 3.12) in
einer frischen Umgebung aus `requirements-dev.txt` ([Workflow](.github/workflows/tests.yml)).

## Projektstruktur

```
.github/      Automatische Tests (GitHub Actions)
configs/      Konfiguration (Pfade, Parameter, Seed, Themennamen)
data/         Datendokumentation
notebooks/    Datensichtung und Ergebnisdarstellung
results/      Abbildungen und Tabellen
src/          Code für Daten, Vorverarbeitung, Vektorisierung, Themen, Evaluation
              (run.py führt alle Schritte nacheinander aus)
tests/        Tests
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
- [x] Abgleich mit den Kategorien
- [x] Workflow: ein Befehl für die Pipeline, automatische Tests
- [x] Finalisierung
