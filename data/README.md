# DQN —  Deep Q-Network
---

# Indice

- [Struttura della directory `data`](#struttura-della-directory-data)
- [Configurazione della simulazione](#configurazione-della-simulazione)
- [Configurazione dello scenario di simulazione](#Configurazione-dello-scenario-di-simulazione)
- [Configurazione della conoscenza](#Configurazione-della-conoscenza)

---

# Struttura della directory `data`

Questa sezione descrive l'organizzazione della directory `data` al termine della procedura di installazione del progetto.

```text
project_DQN/
│
└── data/
    │
    ├── input/
    │   │
    │   ├── config/
    │   │   ├── analysis_parameters.json
    │   │   ├── topology.json
    │   │   └── simulation_parameters.json
    │   │
    │   ├── scenario/
    │   │   ├── CITYNET.net.xml
    │   │   ├── CITYNET.rou.xml
    │   │   └── CITYNET.sumocfg
    │   │
    │   └── knowledge/
    │       └── knowledge.json
    │
    └── README.md
```

La directory `data` raccoglie i file necessari alla configurazione del sistema, alla definizione dello scenario e all'esecuzione della simulazione.

In particolare, la directory `data/input/config` contiene i file di configurazione del prototipo:

- `topology.json` definisce la topologia della rete FMAR, specificando i nodi, i collegamenti tra di essi e gli obiettivi (*goals*) assegnati agli agenti.
- `simulation_parameters.json` raccoglie i parametri utilizzati durante la simulazione, inclusa la definizione dei **Measured Parameters** e dei **Manipulated Parameters**.
- `analysis_parameters.json` contiene i parametri che regolano i processi di analisi, la validazione collaborativa e il meccanismo di Trust Management.

La directory `data/input/scenario` contiene invece i file necessari a definire lo scenario di traffico in SUMO:

- `CITYNET.net.xml` descrive la rete stradale utilizzata nella simulazione, inclusi gli incroci, i collegamenti e la configurazione dei semafori.
- `CITYNET.rou.xml` definisce i veicoli, i flussi di traffico e i relativi percorsi.
- `CITYNET.sumocfg` raccoglie i parametri e i riferimenti necessari per avviare la simulazione SUMO.

La directory `data/input/knowledge` contiene il file `knowledge.json`, che rappresenta un esempio di base di conoscenza iniziale. Questo file può essere utilizzato per caricare conoscenza preesistente all'avvio di una *Long Simulation*, anziché iniziare la simulazione con una base di conoscenza vuota.

# Configurazione della simulazione

Uno degli aspetti caratterizzanti del prototipo FMAR originale era l'elevato livello di configurabilità. Nella specializzazione `project_DQN`, questa flessibilità è stata parzialmente ridotta per garantire la compatibilità tra lo scenario di simulazione e i modelli DQN addestrati mediante le apposite utility.

L'utente può comunque intervenire su alcuni aspetti della configurazione, in particolare sulla topologia della rete e sui parametri di analisi. I parametri definiti in `simulation_parameters.json`, invece, **non devono essere modificati**, poiché sono strettamente legati alle caratteristiche degli agenti e ai modelli DQN ottenuti durante la fase di addestramento. Una loro modifica potrebbe compromettere la corrispondenza tra le osservazioni utilizzate dagli agenti durante l'addestramento e quelle fornite durante la simulazione.

È inoltre fondamentale mantenere la coerenza tra la topologia definita in `topology.json` e la rete stradale descritta nei file di configurazione SUMO. In particolare, qualsiasi modifica alla topologia FMAR deve essere riportata in modo corrispondente anche in `CITYNET.net.xml` e, quando necessario, in `CITYNET.rou.xml`.

L'applicazione richiede infatti una corrispondenza esatta tra gli identificativi dei nodi e dei collegamenti definiti in `topology.json` e le rispettive junction semaforiche e connessioni presenti in `CITYNET.net.xml`. Tale corrispondenza è indispensabile affinché gli agenti possano essere associati correttamente agli incroci e possano controllare i relativi semafori durante la simulazione. Analogamente, i percorsi e i flussi di traffico definiti in `CITYNET.rou.xml` devono essere compatibili con la rete stradale configurata in SUMO.

Di conseguenza, la modifica della topologia non può essere effettuata intervenendo esclusivamente su `topology.json`: è necessario aggiornare in modo coordinato anche i file dello scenario SUMO, preservando la coerenza tra la rappresentazione logica della rete FMAR e la rete effettivamente simulata.

**Selezione della configurazione**
Per impostazione predefinita, l'applicazione carica i file presenti in `data/input/config` denominati:
- `analysis_parameters.json`;
- `topology.json`;
- `simulation_parameters.json`.
Per utilizzare una configurazione differente, è sufficiente rinominare opportunamente i file desiderati prima dell'avvio dell'applicazione, in modo che assumano i nomi attesi dall'applicazione.

## `topology.json`

Il file `topology.json` definisce la struttura della rete su cui opera il prototipo FMAR. Contiene le informazioni identificative della rete, i suoi obiettivi (*goals*), i nodi che la compongono e i collegamenti tra di essi.

### Struttura attesa
Il file deve contenere un dizionario con la seguente struttura:

```json
{
    "network_id": "string",
    "network_name": "string",
    "network_description": "string",
    "network_goals": [
        {
            "goal_id": "string",
            "description": "string"
        }
    ],
    "nodes": [
        {
            "node_id": "string",
            "node_name": "string",
            "node_goals": [
                "string"
            ]
        }
    ],
    "links": [
        {
            "link_id": "string",
            "source": "string",
            "target": "string"
        }
    ]
}
```

### Descrizione dei campi
| Campo | Descrizione |
|---|---|
| `network_id` | Identificativo univoco della rete. |
| `network_name` | Nome assegnato alla rete. |
| `network_description` | Descrizione generale della rete. |
| `network_goals` | Lista degli obiettivi che caratterizzano la rete. |
| `goal_id` | Identificativo dell'obiettivo. |
| `description` | Descrizione dell'obiettivo. |
| `nodes` | Lista dei nodi che compongono la rete. |
| `node_id` | Identificativo del nodo. |
| `node_name` | Nome assegnato al nodo. |
| `node_goals` | Lista degli identificativi degli obiettivi associati al nodo. |
| `links` | Lista dei collegamenti tra i nodi. |
| `link_id` | Identificativo del collegamento. |
| `source` | Identificativo del nodo sorgente del collegamento. |
| `target` | Identificativo del nodo destinazione del collegamento. |

### Vincoli sui dati
Il file deve rispettare i seguenti requisiti:
- `network_id`, `network_name` e `network_description` devono essere stringhe non vuote.
- `network_goals` deve essere una lista non vuota di dizionari.
- Ogni elemento di `network_goals` deve contenere:
  - `goal_id`: stringa non vuota;
  - `description`: stringa non vuota.
- `nodes` deve essere una lista di dizionari. Ogni nodo deve contenere:
  - `node_id`: stringa non vuota;
  - `node_name`: stringa non vuota;
  - `node_goals`: lista non vuota di stringhe non vuote.
- `links` deve essere una lista di dizionari. Ogni collegamento deve contenere:
  - `link_id`: stringa non vuota;
  - `source`: stringa non vuota;
  - `target`: stringa non vuota.

Devono inoltre essere rispettati i seguenti vincoli di coerenza:
- Ogni `node_id` deve essere univoco all'interno della lista dei nodi.
- Ogni `link_id` deve essere univoco all'interno della lista dei collegamenti.
- Ogni `goal_id` deve essere univoco all'interno della lista degli obiettivi.
- I valori di `source` e `target` devono corrispondere a identificativi di nodi effettivamente presenti nella lista `nodes`.
- `source` e `target` non possono coincidere: un collegamento non può quindi avere lo stesso nodo come sorgente e destinazione.
- Ogni elemento di `node_goals` deve corrispondere a un `goal_id` effettivamente presente nella lista `network_goals`.

## Vincoli di compatibilità con il modello DQN e lo scenario SUMO

La configurazione degli obiettivi in topology.json deve essere coerente con i modelli DQN disponibili nel progetto. In particolare, gli obiettivi definiti a livello di rete (network_goals) costituiscono l'insieme di riferimento e devono essere mantenuti invariati, poiché i modelli DQN sono stati addestrati per specifiche combinazioni di soli quegli obiettivi.
È invece possibile modificare gli obiettivi assegnati ai singoli nodi attraverso il campo node_goals, purché vengano utilizzate esclusivamente le combinazioni supportate dal progetto:
- AVOID_CONGESTION_ONLY: AVOID_CONGESTION.
- THROUGHPUT_ORIENTED: AVOID_CONGESTION e THROUGHPUT_ORIENTED.
- WAITING_ORIENTED: AVOID_CONGESTION e WAITING_ORIENTED.
- TRAFFIC_BALANCING: AVOID_CONGESTION e TRAFFIC_BALANCING.
Non è quindi possibile assegnare arbitrariamente qualsiasi combinazione di obiettivi: ogni nodo deve utilizzare una delle configurazioni previste dai modelli DQN disponibili.

La modifica della struttura della rete è invece possibile, ma richiede particolare attenzione per garantire la coerenza con lo scenario SUMO. Come descritto nella sezione precedente, gli identificativi dei nodi e dei collegamenti definiti in topology.json devono corrispondere a quelli presenti nella rete stradale descritta in CITYNET.net.xml. Eventuali modifiche alla topologia devono pertanto essere riportate anche nei file di configurazione dello scenario, aggiornando, quando necessario, la rete stradale e i percorsi dei veicoli definiti rispettivamente in CITYNET.net.xml e CITYNET.rou.xml.

Di conseguenza, mentre la riassegnazione degli obiettivi ai nodi rappresenta un'operazione relativamente semplice, la modifica della topologia richiede un intervento coordinato su più file di configurazione e il rispetto dei vincoli di corrispondenza tra la rappresentazione logica della rete FMAR e quella utilizzata da SUMO.


## `simulation_parameters.json`
Il file `simulation_parameters.json` definisce i parametri che caratterizzano il comportamento della simulazione.
In particolare, distingue tra:
- **Measured parameters**: grandezze osservate dai nodi e utilizzate per descrivere lo stato della rete e individuare eventuali condizioni anomale.
- **Manipulated parameters**: grandezze che possono essere modificate dagli agenti attraverso gli insight generati durante il processo di reasoning.

### Struttura attesa
Il file deve contenere un dizionario con due chiavi principali:

```json
{
    "measured_parameters": [
        {
            "name": "string",
            "description": "string",
            "unit": "string",
            "min": 1,
            "max": 100,
            "weight": 10
        }
    ],
    "manipulated_parameters": [
        {
            "name": "string",
            "description": "string",
            "unit": "string",
            "min": 1,
            "max": 100,
            "delta": 1
        }
    ]
}
```
I valori dei parametri sono esemplificativi.

### Measured parameters
Ogni elemento della lista `measured_parameters` descrive un parametro osservato durante la simulazione.
| Campo | Descrizione |
|---|---|
| `name` | Nome del parametro misurato. |
| `description` | Descrizione del parametro e del suo significato. |
| `unit` | Unità di misura. |
| `min` | Valore minimo ammesso. |
| `max` | Valore massimo ammesso. |
| `weight` | Peso associato al parametro. |


Ogni elemento deve rispettare i seguenti vincoli:
- `name`, `description` e `unit` devono essere stringhe non vuote.
- `min`, `max` e `weight` devono essere valori numerici.
- `min` e `max` devono essere strettamente positivi.
- Deve valere `min < max`.
- `weight` deve essere strettamente positivo.

La lista `measured_parameters` deve essere non vuota.

### Manipulated parameters
Ogni elemento della lista `manipulated_parameters` descrive un parametro che può essere modificato dagli agenti attraverso gli insight.

| Campo | Descrizione |
|---|---|
| `name` | Nome del parametro manipolabile. |
| `description` | Descrizione del parametro e del suo significato. |
| `unit` | Unità di misura. |
| `min` | Valore minimo ammesso. |
| `max` | Valore massimo ammesso. |
| `delta` | Soglia percentuale utilizzata nel confronto tra valori del parametro. |

Ogni elemento deve rispettare i seguenti vincoli:
- `name`, `description` e `unit` devono essere stringhe non vuote.
- `min`, `max` e `delta` devono essere valori numerici.
- `min` e `max` devono essere strettamente positivi.
- Deve valere `min < max`.
- `delta` deve essere strettamente maggiore di 0 e minore o uguale a 100.

Anche la lista `manipulated_parameters` deve essere non vuota.

### Parametri utilizzati nel prototipo
Nel prototipo DQN, i parametri misurati e manipolabili descrivono le condizioni del traffico e consentono agli agenti di intervenire dinamicamente sulla gestione dei semafori.

I **Measured Parameters** comprendono parametri rilevati separatamente per ciascuna delle quattro direzioni dell'incrocio: est, nord, ovest e sud.
- **Code di ingresso (`incoming_queue`)**: indicano il numero stimato di veicoli in attesa di attraversare l'incrocio nella corrispondente direzione. Consentono di individuare accumuli di traffico e valutare dove sia necessario favorire il deflusso dei veicoli.
- **Tempo medio di attesa (`mean_waiting`)**: rappresenta il tempo medio trascorso dai veicoli in attesa del verde nella corrispondente direzione e permette di individuare situazioni di attesa prolungata.
- **Stato dei semafori (`state_red`, `state_yellow`, `state_green`)**: descrive il colore attualmente attivo per quella direzione, permettendo all'agente di conoscere la configurazione semaforica corrente.
- **Tempo trascorso (`elapsed_time`)**: indica da quanto tempo è attivo lo stato semaforico corrente per quella direzione.
- **Code in uscita (`outgoing_queue`)**: indicano il numero stimato di veicoli in coda sulle strade in uscita dall'incrocio verso quella direzione, consentendo di individuare eventuali congestioni a valle.
- **Occupazione delle strade in uscita (`outgoing_occupancy`)**: misura la percentuale di occupazione delle corsie in uscita verso quella direzione e permette di valutare la disponibilità di spazio per i veicoli in transito.
- **Natura degli agenti adiacenti (`known_nature`)**: indica se l'agente che controllano l' incrocio successivo in quella direzione è noto come benigno o malevolo, e permette all'agente di valutare dove sia necessario evitare di far defluire il traffico.

In particolare, gli stati dei semafori sono rappresentati mediante codifica *one-hot encoding*, secondo la seguente convenzione:

| Stato | Codifica |
|---|---|
| Rosso (`r`) | `[1, 0, 0]` |
| Giallo (`y`) | `[0, 1, 0]` |
| Verde (`G`) | `[0, 0, 1]` |

I **Manipulated Parameters** rappresentano invece le variabili sulle quali l'agente può intervenire direttamente. Sono costituiti da tre valori per ogni direzione, che codificano lo stato desiderato del semaforo in quella direzione, utilizzando la stessa convenzione *one-hot encoding* descritta sopra. 

Modificando questi parametri, l'agente può variare dinamicamente la distribuzione dei tempi di verde tra le diverse direzioni, regolando il flusso dei veicoli in funzione delle condizioni del traffico osservate. Ad esempio, può favorire una direzione caratterizzata da una coda più lunga oppure limitare il flusso in ingresso verso una strada che presenta già un'elevata occupazione a valle, contribuendo così a prevenire o ridurre la congestione.

## `analysis_parameters.json`
Il file `analysis_parameters.json` definisce i parametri che regolano i processi di analisi della conoscenza, validazione collaborativa e gestione della fiducia (*trust management*).

### Struttura attesa
Il file deve contenere un dizionario con la seguente struttura:

```json
{
    "measured_parameters_analysis": {
        "k_NN": 1,
        "max_distance": 1.0
    },
    "TTL": 1,
    "audit_parameters": {
        "damage_score": 1,
        "threshold": 50,
        "merit_score": 1
    }
}
```
I valori dei parametri sono esemplificativi.

### Analisi dei parametri misurati
La chiave `measured_parameters_analysis` contiene i parametri utilizzati per la ricerca di conoscenze locali simili allo scenario corrente, attraverso il metodo k-Nearest Neighbors (k-NN).

| Campo | Descrizione |
|---|---|
| `k_NN` | Numero di vicini da considerare durante la ricerca k-NN. |
| `max_distance` | Distanza massima ammessa per considerare una conoscenza locale sufficientemente simile allo scenario analizzato. |

Vincoli:
- `k_NN` deve essere un intero strettamente positivo.
- `max_distance` deve essere un numero strettamente positivo.

### TTL
Il campo `TTL` definisce il valore iniziale del *Time To Live* utilizzato per controllare la propagazione delle richieste di validazione collaborativa tra i nodi.
Vincoli:
- `TTL` deve essere un intero strettamente positivo.

### Parametri di Audit e Trust Management
La chiave `audit_parameters` contiene i parametri utilizzati dall'Audit per aggiornare e interpretare il livello di fiducia associato ai nodi.

| Campo | Descrizione |
|---|---|
| `damage_score` | Penalità applicata al trust score di un nodo in seguito a comportamenti considerati negativi. |
| `threshold` | Soglia utilizzata per classificare un nodo come benevolo o malevolo in base al suo trust score. |
| `merit_score` | Incremento applicato al trust score di un nodo in seguito a comportamenti considerati positivi. |

Vincoli:
- `damage_score` deve essere un intero compreso tra 0 e 100, estremi inclusi.
- `threshold` deve essere un intero compreso tra 0 e 100, estremi inclusi.
- `merit_score` deve essere un intero compreso tra 0 e 100, estremi inclusi.

A differenza dei parametri che devono essere strettamente positivi, questi tre valori possono anche essere pari a zero.

## Configurazione dello scenario di simulazione

La directory `data/input/scenario` contiene i file necessari a definire lo scenario stradale e il traffico simulato in SUMO. In particolare, comprende il file della rete stradale (`CITYNET.net.xml`), il file delle rotte e dei veicoli (`CITYNET.rou.xml`) e il file di configurazione della simulazione (`CITYNET.sumocfg`).

### File CITYNET.net.xml
Il file `CITYNET.net.xml` definisce la rete stradale utilizzata nella simulazione SUMO, specificandone gli incroci, le strade, le corsie e le relative connessioni.

**Non è consigliabile modificare o consultare direttamente questo file tramite un editor di testo**, poiché la sua struttura contiene numerose informazioni e relazioni che devono rimanere coerenti. Per visualizzare e modificare la rete si suggerisce di utilizzare **NETEDIT**, l'editor grafico messo a disposizione da SUMO.

Un aspetto importante riguarda la coerenza tra la rete SUMO e la topologia FMAR definita in `data/input/config/topology.json`. In particolare, gli identificativi dei nodi e dei collegamenti (link) che rappresentano gli incroci e le connessioni gestiti dagli agenti devono corrispondere in entrambi i file.

La rete `CITYNET.net.xml` contiene inoltre nodi e collegamenti aggiuntivi, non necessariamente associati ad agenti FMAR, introdotti per consentire la generazione e la gestione delle rotte dei veicoli. Pertanto, non tutti gli elementi presenti nella rete SUMO devono necessariamente comparire nella topologia FMAR.

### File CITYNET.rou.xml
Il file `CITYNET.rou.xml` definisce i veicoli utilizzati nello scenario di simulazione, le loro caratteristiche e le rotte che devono percorrere all'interno della rete stradale.

#### 1. Definizione dei veicoli
In particolare, attraverso l'elemento `vType` è possibile definire una tipologia di veicolo, specificandone le caratteristiche fisiche e comportamentali. Queste informazioni influenzano il modo in cui i veicoli si muovono, accelerano, frenano e mantengono le distanze dagli altri veicoli.

Di seguito è riportato un esempio di definizione della tipologia di veicolo `car`:

```xml
<vType id="car"
       vClass="passenger"
       probability="0.68"
       accel="3.0"
       decel="4.5"
       emergencyDecel="8.0"
       length="2.5"
       minGap="2.5"
       maxSpeed="13.9"
```

I parametri utilizzati hanno il seguente significato:

| Parametro | Descrizione |
|---|---|
| `id` | Identificativo della tipologia di veicolo, utilizzato per richiamarla nelle successive definizioni. |
| `vClass` | Categoria del veicolo, ad esempio veicolo passeggeri (`passenger`). |
| `probability` | Probabilità associata alla tipologia di veicolo durante la generazione casuale dei veicoli, rispetto alle altre tipologie definite. |
| `accel` | Accelerazione massima, espressa in m/s². |
| `decel` | Decelerazione ordinaria, espressa in m/s². |
| `emergencyDecel` | Decelerazione massima in situazioni di emergenza, espressa in m/s². |
| `length` | Lunghezza del veicolo, espressa in metri. |
| `minGap` | Distanza minima desiderata dal veicolo che precede, espressa in metri. |
| `maxSpeed` | Velocità massima del veicolo, espressa in m/s. |


#### 2. Definizione delle rotte

L'elemento `routeDistribution` consente di definire un insieme di rotte alternative che un veicolo può percorrere all'interno della rete stradale. Ogni rotta è identificata da un elemento `route` e specifica la sequenza di strade (*edges*) da attraversare.

Di seguito è riportato un esempio:

```xml
<routeDistribution id="RD_01">
    <route id="R_01_5_1" edges="ENTRY_01 L008_S2 L008_S3 L058 L056" probability="1"/>
    <route id="R_01_7_1" edges="ENTRY_01 L008_S2 L008_S3 L058 L056 L046 L042" probability="1"/>
    <route id="R_01_9_1" edges="ENTRY_01 L008_S2 L008_S3 L058 L056 L046 L042 L040 L030" probability="1"/>
    <route id="R_01_11_1" edges="ENTRY_01 L008_S2 L008_S3 L058 L056 L046 L042 L040 L030 L026 L022" probability="1"/>
    <route id="R_01_13_1" edges="ENTRY_01 L008_S2 L008_S3 L058 L056 L046 L042 L040 L030 L026 L022 L020 L010" probability="1"/>
</routeDistribution>
```

I principali attributi utilizzati sono:

| Elemento / parametro | Descrizione |
|---|---|
| `routeDistribution` | Definisce un insieme di rotte alternative associate a un identificativo. |
| `id` | Identificativo univoco della distribuzione di rotte. |
| `route` | Definisce una singola rotta alternativa. |
| `id` (di `route`) | Identificativo univoco della rotta. |
| `edges` | Elenco ordinato degli archi stradali che compongono la rotta, identificati tramite i rispettivi ID presenti in `CITYNET.net.xml`. |
| `probability` | Peso probabilistico associato alla selezione della singola rotta all'interno della distribuzione. |

Nel file CITYNET.rou.xml sono state definite molteplici distribuzioni di rotte, composte da varie rotte alternative. 
Tutte le rotte alternative appartenenti alla stessa distribuzione hanno lo stesso arco di partenza, condividono inizialmente lo stesso percorso, ma si differenziano progressivamente per il numero di archi attraversati e, quindi, per la loro destinazione. 
Tutte le rotte all'interno della stessa distribuzione hanno un valore di probability pari a 1, ovvero ciascuna rotta ha lo stesso peso probabilistico nell'eventuale selezione di una delle rotte della rispettiva distribuzione.


#### 3. Generazione dei veicoli
L'elemento `flow` consente di definire la generazione automatica di un insieme di veicoli durante un determinato intervallo temporale. Attraverso questo elemento è possibile specificare il numero di veicoli da generare, la tipologia, il percorso da seguire e le modalità di inserimento nella rete stradale.

I principali attributi utilizzati sono:

| Parametro | Descrizione |
|---|---|
| `id` | Identificativo univoco del flusso di veicoli. |
| `type` | Tipologia di veicolo da generare, che deve corrispondere all'identificativo di un `vType` definito nel file. |
| `route` | Identificativo della rotta o della distribuzione di rotte da assegnare ai veicoli generati. |
| `begin` | Istante della simulazione a partire dal quale il flusso può generare veicoli. |
| `end` | Istante oltre il quale il flusso non genera nuovi veicoli. |
| `number` | Numero totale di veicoli da generare nell'intervallo temporale definito da `begin` ed `end`. SUMO distribuisce le partenze nell'intervallo considerato. |
| `departLane` | Criterio utilizzato per scegliere la corsia di ingresso del veicolo. Il valore `best` seleziona una corsia compatibile con la rotta e con le condizioni di inserimento. |
| `departSpeed` | Criterio utilizzato per determinare la velocità iniziale del veicolo. Il valore `desired` utilizza la velocità desiderata dal veicolo, in funzione delle sue caratteristiche. |

**Organizzazione temporale dei flussi**

La simulazione è stata suddivisa in quattro periodi, ciascuno caratterizzato da una diversa intensità di traffico. Per ogni periodo sono stati definiti 15 flussi, corrispondenti alle 15 rotte presenti nella rete stradale.

| Periodo | Intervallo | `number` per rotta | Veicoli totali | Intensità di traffico |
|---|---:|---:|---:|---|
| P1 | 0–120 s | 20 | 300 | Elevata |
| P2 | 120–300 s | 3 | 45 | Bassa |
| P3 | 300–420 s | 15 | 225 | Moderata |
| P4 | 420–600 s | 3 | 45 | Bassa |

Questa configurazione permette di simulare condizioni di traffico variabili nel tempo, alternando una fase iniziale di intensità elevaya, una successiva riduzione del flusso veicolare, una fase intermedia di intensità moderata e una fase finale caratterizzata da traffico basso. In questo modo è possibile analizzare il comportamento della rete stradale in presenza di differenti livelli di domanda di traffico e valutare le variazioni delle condizioni di circolazione durante l'intera simulazione.lare condizioni di traffico dinamiche: inizialmente il flusso è elevato, poi è più contenuto, diventa moderato nel terzo periodo e diminuisce di nuovo nell'ultimo. La scelta di intensità differenti consente di valutare il comportamento degli agenti in condizioni di carico diverse, comprese quelle potenzialmente critiche.

**Come avviene effettivamente la generazione dei veicoli**
Durante la simulazione, SUMO gestisce autonomamente la generazione dei veicoli sulla base delle definizioni `flow`. Per ciascun flusso:
1. A partire dall'istante indicato da `begin`, SUMO programma la generazione dei veicoli fino al termine dell'intervallo indicato da `end`.
2. Per ogni nuovo veicolo viene utilizzata la tipologia specificata da `type` e viene assegnata la rotta indicata da `route`. Nel caso di una `routeDistribution`, viene selezionata una delle rotte alternative in base ai rispettivi pesi probabilistici.
3. Viene determinato l'intervallo temporale che separa la generazione del nuovo veicolo dalla precedente, secondo il valore di `period`.
4. SUMO individua una corsia compatibile con la rotta e determina la velocità iniziale secondo i criteri specificati da `departLane` e `departSpeed`.
5. Il veicolo viene inserito nella rete quando le condizioni di inserimento lo consentono. Se non è possibile inserirlo immediatamente, la partenza può essere ritardata in attesa che si creino le condizioni necessarie.
6. I veicoli generati rimangono nella rete fino a quando completano la rotta assegnata. Una volta raggiunto l'ultimo arco della propria rotta e completato il percorso, vengono rimossi automaticamente dalla simulazione.


**Dove si trova la componente casuale?**
Nello scenario la casualità è introdotta principalmente attraverso il parametro `period="exp(...)"`. La notazione `exp(X)` indica che gli intervalli tra le generazioni seguono una distribuzione esponenziale con valore medio pari a `X` secondi.
Di conseguenza, anche se è possibile stabilire l'intensità media del traffico, non è possibile conoscere in anticipo gli istanti esatti in cui verranno generati i singoli veicoli. Possono quindi verificarsi intervalli più brevi o più lunghi rispetto alla media, riproducendo una distribuzione degli arrivi meno regolare rispetto a quella ottenibile con un intervallo fisso.

Un'ulteriore componente di variabilità deriva dalla `routeDistribution`: quando sono presenti più rotte alternative con pesi differenti, SUMO ne seleziona una secondo le probabilità associate. Avendo assegnato `probability="1"` a tutte le rotte, queste hanno lo stesso peso relativo nella selezione.

### File CITYNET.sumocfg

Il file `CITYNET.sumocfg` definisce la configurazione generale della simulazione SUMO. In particolare, specifica i file da utilizzare per costruire lo scenario, l'intervallo temporale della simulazione e alcune impostazioni relative alla gestione dei veicoli.

I principali elementi e parametri sono:

| Elemento / parametro | Descrizione |
|---|---|
| `net-file` | Indica il file contenente la definizione della rete stradale, in questo caso `CITYNET.net.xml`. |
| `route-files` | Indica il file contenente le tipologie di veicolo, le rotte e i flussi di traffico, in questo caso `CITYNET.rou.xml`. |
| `begin` | Definisce l'istante iniziale della simulazione, espresso in secondi. Il valore `0` indica che la simulazione inizia dal tempo zero. |
| `end` | Definisce l'istante in cui termina la simulazione. Nel prototipo è impostato a `600` secondi, corrispondenti a 10 minuti di tempo simulato. |
| `step-length` | Definisce la durata di ciascun passo della simulazione, espressa in secondi simulati. Il valore `0.5` indica che SUMO avanza di mezzo secondo simulato a ogni passo. |
| `time-to-teleport` | Definisce il tempo massimo di attesa prima che SUMO possa intervenire su un veicolo bloccato attraverso il meccanismo di teletrasporto, spostandolo oltre la situazione di blocco. Il valore `-1` disabilita questo meccanismo basato sul tempo di attesa. |

Normalmente, SUMO monitora i veicoli che non riescono a proseguire, ad esempio perché sono fermi in una coda che non si risolve o perché non riescono a trovare spazio per avanzare. Se il blocco persiste oltre il tempo configurato da time-to-teleport, SUMO può rimuovere temporaneamente il veicolo dalla posizione in cui si trova e reinserirlo più avanti lungo il percorso, oppure gestirlo secondo le regole di teleport previste dalla simulazione.

Con il valore -1, questo intervento automatico viene disabilitato: un veicolo bloccato non viene rimosso dalla congestione solo perché è trascorso troppo tempo.
Disattivare tale opzione è fondamentale, in quanto permette ai veicoli di accumularsi nelle code, senza essere rimossi automaticamente da SUMO dopo un certo intervallo, e creare congestioni..

Nel prototipo, l'avanzamento temporale di SUMO è coordinato con l'esecuzione degli agenti e con l'applicazione delle relative strategie, in modo da mantenere coerenti le decisioni degli agenti e l'evoluzione dello scenario.
È importante quindi distinguere `step-length`, che stabilisce quanto tempo simulato avanza a ogni passo, dall'intervallo con cui gli agenti valutano le condizioni del traffico e aggiornano le proprie decisioni, che invece è fissato a 2s.
Step lenght è stato mantenuto a un valore inferiore rispetto alla durata reale di uno step per gli agenti, in quanto influenza direttamente la fluidità e accuratezza della simulazione: un valore più basso permette di ottenere una simulazione più realistica. 

# Configurazione della conoscenza
La directory `data/input/knowledge` contiene il file della knowledge base, generato tramite l'utility `create_knowledge_base`. 
Per maggiori informazioni sulla sua creazione, consultare il README presente nella directory `utils`.
