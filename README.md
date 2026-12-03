# Traccia ML-1 - Disdetta degli abbonamenti in palestra

Scrivere un programma Python che addestri e valuti un classificatore k-NN per prevedere se un socio di una palestra disdirà l'abbonamento. Il file `data/abbonamenti_palestra.csv` contiene le caratteristiche di 1500 soci e l'esito (disdetta sì/no). I dati sono sintetici.

L'obiettivo didattico è osservare quanto k-NN, basato sulle distanze, sia sensibile alla scala delle feature.

## Dataset

Il file contiene 1500 righe. Circa il 24% dei soci ha disdetto (`si`), il resto no.

| Campo | Descrizione |
|---|---|
| `member_id` | Identificativo del socio. Da escludere dalle feature |
| `age` | Età in anni |
| `months_active` | Mesi trascorsi dall'iscrizione |
| `visits_per_week` | Numero medio di accessi settimanali nell'ultimo mese (valori mancanti, circa 5%) |
| `last_visit_days` | Giorni trascorsi dall'ultimo accesso |
| `annual_fee` | Quota annuale in euro (da circa 300 a 900) |
| `distance_km` | Distanza casa-palestra in km (valori mancanti, circa 5%) |
| `contract_type` | Tipo di contratto: `mensile` o `annuale` (valori mancanti, circa 3%) |
| `group_classes` | Partecipazione ai corsi di gruppo: `si` o `no` |
| `disdetta` | Target: `si` se il socio ha disdetto, `no` altrimenti |

## Elaborazioni richieste

1. Caricare i dati e separare feature e target. Escludere `member_id` e `disdetta` dalle feature. Le feature numeriche sono, nell'ordine del dataset, `age`, `months_active`, `visits_per_week`, `last_visit_days`, `annual_fee`, `distance_km`; quelle categoriche sono `contract_type`, `group_classes`.
2. Suddividere i dati con hold-out: `train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)`.
3. Definire il preprocessing con un `ColumnTransformer` (prima le colonne numeriche, poi le categoriche, ciascuna nell'ordine del dataset):
   - numeriche: `SimpleImputer(strategy="median")` seguito da `StandardScaler`;
   - categoriche: `SimpleImputer(strategy="most_frequent")` seguito da `OneHotEncoder(handle_unknown="ignore")`.
4. Valutare sul test set una baseline `DummyClassifier(strategy="most_frequent")`.
5. Costruire una `Pipeline` (preprocessing + `KNeighborsClassifier`) e ottimizzarla con `GridSearchCV` sul solo training set:
   - griglia: `n_neighbors` = numeri dispari da 1 a 31 (`range(1, 32, 2)`), `weights` in `["uniform", "distance"]`;
   - validazione: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`;
   - scoring: `balanced_accuracy`, con `refit=True`.
6. Valutare il modello finale sul test set: accuracy, balanced accuracy e matrice di confusione. Indicare l'ordine delle etichette nella matrice (`no`, `si`).
7. Elaborazione specifica: ripetere la stessa `GridSearchCV` con una pipeline identica ma priva di `StandardScaler` (le colonne numeriche vengono solo imputate con la mediana; il resto resta invariato). Confrontare i punteggi di cross-validation e le metriche sul test set delle due versioni.
8. Stampare a terminale tutti i risultati e salvare `results.csv`.

## Organizzazione del codice

- `config.py`: costanti condivise (percorso del dataset, `RANDOM_STATE`, nomi delle colonne, parametri della griglia, ecc.).
- `preprocessing.py` (studente A): caricamento dei dati, suddivisione hold-out, costruzione del preprocessing. Funzioni suggerite: `load_data`, `split_data`, `build_preprocessor`. La funzione che costruisce il preprocessing deve poter produrre sia la versione con scaling sia quella senza.
- `models.py` (studente B): baseline Dummy, pipeline con k-NN, ricerca degli iperparametri e valutazione. Funzioni suggerite: `build_dummy`, `build_pipeline`, `tune_model`, `evaluate_model`.
- `main.py` (in comune): integra i moduli, esegue le tre valutazioni, stampa i risultati e scrive `results.csv`.

Nomi e firme delle funzioni devono essere concordati dalla coppia. `preprocessing.py` non addestra modelli. `models.py` non legge né scrive file e non interagisce con l'utente. L'output è su terminale e in `results.csv`, con le colonne `model`, `best_params`, `cv_balanced_accuracy`, `test_accuracy`, `test_balanced_accuracy` e una riga per ciascun modello (`dummy`, `knn_senza_scaling`, `knn_con_scaling`). Per `dummy` i campi `best_params` e `cv_balanced_accuracy` valgono `-`. Scrivere `best_params` nella forma `nome=valore`, separando più iperparametri con `; ` (ad esempio `n_neighbors=7; weights=uniform`). I numeri vanno scritti con 3 decimali.

## Relazione

Completare `REPORT.md` (già presente nel repository come modello), al massimo circa una pagina:

- tabella dei risultati;
- risposte brevi alle tre domande: (1) perché `member_id` deve essere escluso e cosa accadrebbe a k-NN se fosse incluso; (2) perché lo scaling cambia così tanto i risultati di k-NN in questo dataset e quale feature domina la distanza; (3) perché l'accuracy non è una metrica adatta, confrontando Dummy e k-NN;
- breve descrizione del conflitto risolto durante l'integrazione (file e modalità di risoluzione).

## Linee guida per lo svolgimento

- Svolgere l'esercitazione in coppia. Lo studente A sviluppa `preprocessing.py`, lo studente B sviluppa `models.py`; `config.py` e `main.py` sono in comune.
- Utilizzare Python con `pandas`, `scikit-learn` e, se utile, `matplotlib` (vedere `requirements.txt`). Il codice consegnato deve essere in file `.py`, non in notebook.
- È preferibile un programma eseguibile che svolga solo parte delle elaborazioni piuttosto che un programma completo ma non funzionante.

### Preparazione del repository

- Effettuare un fork del repository (un fork per coppia) e aggiungere il secondo studente come collaboratore. Clonare il fork su entrambi i computer.
- Prima di iniziare, concordare l'interfaccia dei due moduli: nomi delle funzioni, parametri, strutture dati e valori restituiti.
- Uno solo dei due studenti riporta l'interfaccia concordata nella sezione "Interfaccia concordata" di questo file, crea `config.py` con le costanti comuni (ad esempio `DATA_PATH` e `RANDOM_STATE = 42`), quindi effettua commit e push su `main`. L'altro studente esegue `git pull` prima di iniziare.

### Sviluppo

- Ciascuno studente crea il proprio branch a partire da `main` aggiornato: `preprocessing` per lo studente A, `modelling` per lo studente B.
- Lavorare per piccoli passi, con commit frequenti e messaggi descrittivi (ad esempio "Aggiunge imputazione dei valori mancanti", non "modifiche"). Effettuare push regolarmente.
- Ciascuno studente aggiunge in fondo a `config.py`, nel proprio branch, le costanti di cui ha bisogno (ad esempio `TEST_SIZE = 0.2` per A, `K_VALUES = list(range(1, 32, 2))` per B).
- Verificare il proprio modulo anche in modo indipendente, con dati di prova semplici, prima dell'integrazione.

### Integrazione

- Ciascuno studente apre sul fork una pull request dal proprio branch verso `main`. L'altro studente la rivede, lascia almeno un commento e, se è tutto corretto, effettua il merge.
- Dopo il primo merge, la seconda pull request presenterà con ogni probabilità un conflitto in `config.py`. Risolverlo mantenendo le costanti di entrambi (ad esempio aggiornando il branch con `git merge main`, correggendo il file e completando il merge con un commit), quindi effettuare push e completare la pull request.
- Sviluppare `main.py` in un branch `integration`, verificare il programma completo sui dati forniti e integrarlo in `main` con una pull request rivista dall'altro studente.
- Completare `REPORT.md` e marcare la versione finale con il tag `v1.0` (`git tag v1.0`, poi `git push origin v1.0`).

### Consegna

- Entro la scadenza indicata dal docente, aprire una pull request dal `main` del fork verso il `main` di questo repository, indicando nel titolo i cognomi dei due studenti.
- Non effettuare il merge della pull request e non modificare il branch consegnato dopo la scadenza.
- La valutazione considera il codice, la relazione e la storia del repository: entrambi gli studenti devono comparire con commit significativi e le pull request interne devono essere visibili nel fork.

## Esempio di risultato

```text
=== Dummy (most_frequent) ===
  accuracy:          0.760
  balanced accuracy: 0.500
  matrice di confusione (righe = reale, colonne = predetto; ordine: no, si)
[[228   0]
 [ 72   0]]

=== k-NN SENZA StandardScaler ===
  migliori iperparametri: {'n_neighbors': 5, 'weights': 'uniform'}
  balanced accuracy CV (media): 0.584
  accuracy:          0.783
  balanced accuracy: 0.572
  matrice di confusione (righe = reale, colonne = predetto; ordine: no, si)
[[223   5]
 [ 60  12]]

=== k-NN CON StandardScaler ===
  migliori iperparametri: {'n_neighbors': 7, 'weights': 'uniform'}
  balanced accuracy CV (media): 0.801
  accuracy:          0.893
  balanced accuracy: 0.816
  matrice di confusione (righe = reale, colonne = predetto; ordine: no, si)
[[220   8]
 [ 24  48]]
```

```csv
model,best_params,cv_balanced_accuracy,test_accuracy,test_balanced_accuracy
dummy,-,-,0.760,0.500
knn_senza_scaling,n_neighbors=5; weights=uniform,0.584,0.783,0.572
knn_con_scaling,n_neighbors=7; weights=uniform,0.801,0.893,0.816
```

Differenze minime (alla terza cifra decimale) possono dipendere dalla versione delle librerie.

## Estensioni facoltative

- Tracciare con `matplotlib` la balanced accuracy di cross-validation al variare di K (da `cv_results_`), per le due versioni.
- Sostituire `StandardScaler` con `MinMaxScaler` e confrontare i risultati.
- Utilizzare `predict_proba` e una soglia diversa da 0.5 per aumentare la recall della classe `si`.

## Interfaccia concordata

Da completare a cura della coppia (vedere "Linee guida per lo svolgimento").
