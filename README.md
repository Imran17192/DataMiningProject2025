# Data Mining Project (SoSe 2025)

End-to-end Data-Mining-Pipeline in Python: explorative Datenanalyse, Feature Engineering, Clustering und Klassifikation auf mehreren vorgegebenen Datensätzen. Entstanden im Teamprojekt des Moduls **Labor Data Mining und Maschinelles Lernen** an der Universität Kassel (Note 1,3).

![PCA-Projektion von Datensatz x0](plots/PCA_Scatter_x0.png)

## Übersicht

Die Pipeline ist in drei Teile gegliedert (`dm_part1`–`dm_part3` in `main.py`):

| Teil | Inhalt | Verfahren |
|---|---|---|
| **1 – Vorverarbeitung** | Explorative Datenanalyse, Bereinigung, Ausreißerentfernung, Dimensionsreduktion | Pandas, PCA |
| **2 – Unüberwachtes Lernen** | Clustering der Datensätze und Vergleich der Verfahren | Hierarchisches Clustering (single / complete / average linkage) mit Silhouette-Analyse, k-Means (Elbow-Methode), DBSCAN, Fuzzy C-Means, Mini-Batch k-Means, Gaussian Mixture (EM) |
| **3 – Klassifikation** | Training mehrerer Klassifikatoren und Vorhersage auf Testdaten | SVM, logistische Regression, Gaussian Naive Bayes, k-NN; Ensemble per Mehrheitsentscheid |

**Ergebnis:** Auf dem Validierungsdatensatz erreicht die SVM eine Genauigkeit von 98,05 %, gefolgt von logistischer Regression (97,44 %), Gaussian Naive Bayes (97,30 %) und k-NN (95,13 %).

**Team:** Marvin Fürstenberg, Arian Lojo, Imran Siddique – Analyse, Clustering und Klassifikation zu gleichen Teilen.

**Tech-Stack:** Python · NumPy · Pandas · scikit-learn · SciPy · scikit-fuzzy · Matplotlib · Seaborn

## Nutzung

Dieses Projekt wird mit JetBrains' IDE PyCharm entwickelt. Alles was getan werden muss, um durch den Code zu stöbern, ist es, die IDE zu installieren und das Projekt zu importieren. Fehlende Packages können durch Ausführung des Befehls `python3 -m pip install -r requirements.txt` installiert werden. Um die Datenanalyse zu starten genügt es, das Skript main.py mit dem Befehl `python3 main.py` auszuführen.

## Projektstruktur

### main.py

Die Datei main.py enthält den Haupt-Programmcode. Die einzelnen Schritte des Data Mining werden dabei durch jeweilige Funktionen (dm_part\[1,2,3\]) durchgeführt

### paths.py

Die Datei paths.py enthält einige Konstanten, welche die Projektstruktur repräsentieren, sowie eine Funktion, welche für einen gegebenen Pfad eine Liste aller darin enthaltenen json-Dateien zurückgibt.

### data

Der data-Ordner enthält vorgegebenen Daten für das Data Mining.

### plots

Der plots-Ordner enthält die bei der bzw. für die Datenanalyse generierten Plots.

### predictions

Der predictions-Ordner enthält die bei der Klassifikation generierten Predictions.

### scripts

Der scripts-Ordner ist modular aufgebaut und enthält für verschiedene Aspekte des Data Mining entsprechende Unterordner, welche py-Dateien enthalten, die von der Datei main.py importiert werden und die für das Data Mining benötigten Funktionen implementieren.

## Vorbereitung

Um die benötigten Packages zu installieren den Befehl `python3 -m pip install -r requirements.txt` ausführen.

## Ausführung
Ausführung des Codes über den Befehl `python3 main.py`.
