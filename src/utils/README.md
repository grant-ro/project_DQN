# DQN —  Deep Q-Network

---

# Indice

- [Struttura della directory `utils`](#struttura-della-directory-utils)
- [train_agent](#train_agent)
- [train_insight_evaluator](#train_insight_evaluator)
- [create_insight_evaluator_dataset](#create_insight_evaluator_dataset)
- [create_knowledge_base](#create_knowledge_base)

---

# Struttura della directory `utils`

Questa sezione descrive l'organizzazione della directory `utils`, contenente gli script di utilità utilizzati per la preparazione dei dataset, l'addestramento dei modelli e la generazione della knowledge base del progetto.

Al termine della procedura di installazione, la directory presenta la seguente struttura:

```text
project_DQN/
│
└── src/
    │
    ├── utils/
    │   ├── train_agent.py
    │   ├── create_insight_evaluator_dataset.py
    │   ├── train_insight_evaluator.py
    │   └── create_knowledge_base.py
    │
    └── README.md
```


# train_agent

Il modulo `train_agent.py` implementa la procedura di addestramento degli agenti basati su **Deep Q-Network (DQN)**, utilizzati nel prototipo FMAR per apprendere strategie di controllo degli impianti semaforici all'interno della simulazione del traffico gestita da SUMO.

## Deep Reinforcement Learning e Deep Q-Network (DQN)

Gli agenti utilizzati nel progetto si basano sul **Deep Reinforcement Learning (DRL)**, una famiglia di tecniche di apprendimento automatico che combina i principi del *Reinforcement Learning* (apprendimento per rinforzo) con le tecniche di *Deep Learning*, utilizzando reti neurali profonde per apprendere strategie decisionali.

Per comprendere il funzionamento del DQN è utile distinguere questi due concetti: il Reinforcement Learning rappresenta il paradigma di apprendimento, mentre il Deep Reinforcement Learning ne costituisce un'estensione che utilizza reti neurali profonde. Il **Deep Q-Network (DQN)** è lo specifico algoritmo di Deep Reinforcement Learning adottato nel progetto.

### Reinforcement Learning

A differenza degli approcci di apprendimento supervisionato, nei quali un modello viene addestrato a partire da un insieme di esempi etichettati, nel Reinforcement Learning non è necessario disporre di un dataset che indichi, per ogni possibile situazione, l'azione corretta da eseguire.

L'agente impara invece a prendere decisioni interagendo direttamente con un ambiente che riproduce il contesto in cui dovrà operare. A ogni decisione, l'ambiente restituisce informazioni sul nuovo stato raggiunto e una ricompensa (*reward*), che rappresenta una misura della qualità dell'azione eseguita rispetto all'obiettivo da perseguire.

Il processo di apprendimento si sviluppa in maniera iterativa:

1. **Osservazione:** l'agente riceve le informazioni che descrivono lo stato corrente dell'ambiente.
2. **Selezione dell'azione:** sulla base dello stato osservato, l'agente sceglie un'azione tra quelle disponibili.
3. **Transizione dell'ambiente:** l'azione viene applicata e determina una modifica dello stato dell'ambiente.
4. **Calcolo della ricompensa:** l'agente osserva le conseguenze dell'azione attraverso il nuovo stato dell'ambiente. Le informazioni raccolte vengono utilizzate per calcolare una ricompensa numerica (*reward*), che misura quanto la decisione sia stata vantaggiosa rispetto all'obiettivo assegnato.
5. **Aggiornamento dell'agente:** l'esperienza acquisita viene utilizzata per migliorare progressivamente il processo decisionale.

La definizione del processo di apprendimento richiede quindi che vengano stabiliti:
- lo **spazio degli stati**, ovvero le caratteristiche utilizzate per descrivere le condizioni dell'ambiente;
- lo **spazio delle azioni**, ovvero l'insieme delle decisioni che l'agente può eseguire;
- l'**obiettivo** da perseguire;
- la **funzione di reward**, che traduce tale obiettivo in un meccanismo quantitativo di ricompensa e penalizzazione.

L'obiettivo dell'agente è apprendere una strategia (*policy*) che massimizzi la ricompensa cumulativa attesa nel tempo. Un'azione viene quindi valutata non soltanto in funzione del risultato immediato, ma anche considerando le conseguenze che può produrre sugli stati successivi dell'ambiente.

Questo aspetto è particolarmente importante nel controllo del traffico: una configurazione semaforica può risultare vantaggiosa nell'immediato, ma provocare un accumulo di veicoli nelle fasi successive. L'agente deve quindi apprendere a considerare anche gli effetti delle proprie decisioni nel corso della simulazione.

### Deep Reinforcement Learning

Nel Reinforcement Learning tradizionale, una possibile modalità per rappresentare le conoscenze acquisite dall'agente consiste nell'utilizzare una tabella, denominata *Q-table*, che associa a ogni possibile stato dell'ambiente e a ciascuna azione disponibile un valore Q. Tale valore rappresenta la ricompensa cumulativa futura attesa eseguendo una determinata azione a partire da quello stato.

In questo approccio, ogni riga della tabella identifica uno specifico stato dell'ambiente, mentre le colonne rappresentano le azioni disponibili. Quando deve prendere una decisione, l'agente individua la riga corrispondente allo stato corrente e seleziona l'azione con il valore Q più elevato.

La rappresentazione tabellare presenta tuttavia importanti limitazioni quando lo spazio degli stati diventa particolarmente ampio. Il numero di possibili configurazioni cresce rapidamente all'aumentare delle variabili utilizzate per descrivere l'ambiente: anche considerando un numero limitato di valori per ciascuna variabile, la combinazione di tutte le configurazioni può generare una quantità molto elevata di stati da memorizzare.

Nel progetto, ogni agente deve prendere decisioni sulla base di numerose informazioni relative all'intersezione controllata. Per ciascuna delle quattro direzioni cardinali vengono considerate:
- il numero di veicoli in attesa di transitare nell'intersezione;
- il tempo medio di attesa dei veicoli;
- lo stato corrente del semaforo, rappresentato mediante *one-hot encoding*;
- il tempo trascorso dall'attivazione della configurazione semaforica corrente;
- le condizioni della strada in uscita, descritte dal numero di veicoli in coda e dal livello percentuale di occupazione;
- la natura nota, benevola o malevola, dell'agente che controlla l'impianto semaforico adiacente in quella direzione.

Inoltre, diverse caratteristiche dell'ambiente assumono valori continui o normalizzati. Per rappresentarle mediante una Q-table sarebbe quindi necessario discretizzare tali valori, introducendo una perdita di precisione senza risolvere il problema della crescita del numero di combinazioni possibili.

Un'ulteriore limitazione è rappresentata dalla difficoltà di gestire configurazioni dello stato non incontrate esattamente durante l'addestramento. Una Q-table memorizza infatti i valori associati agli stati specifici presenti nella propria rappresentazione, senza disporre di un meccanismo intrinseco per generalizzare le conoscenze acquisite a stati differenti ma simili.

Il Deep Reinforcement Learning supera queste limitazioni introducendo una **rete neurale profonda**, utilizzata per apprendere una funzione che approssima i valori Q a partire dalle caratteristiche dello stato osservato. Invece di memorizzare esplicitamente il valore di ogni possibile coppia stato-azione, la rete apprende le relazioni tra le variabili dell'ambiente e la convenienza delle azioni disponibili.

Una volta apprese tali relazioni, la rete può formulare stime anche per configurazioni dello stato non incontrate esattamente durante l'addestramento, ma sufficientemente simili a quelle già osservate. Questo consente all'agente di generalizzare le conoscenze acquisite senza dover memorizzare ogni possibile configurazione dell'ambiente.

### Deep Q-Network (DQN)

La tecnica di Deep Reinforcement Learning adottata nel progetto è il **Deep Q-Network (DQN)**, un algoritmo che utilizza una rete neurale per approssimare la funzione Q.

La funzione Q associa a una coppia composta da uno stato s e da un'azione a un valore numerico, denominato *Q-value*. Tale valore rappresenta la ricompensa cumulativa futura attesa quando l'agente esegue l'azione a nello stato s e successivamente continua a comportarsi secondo la strategia appresa.

Nel DQN, la rete neurale riceve in ingresso la rappresentazione dello stato corrente e restituisce una stima del valore Q per ciascuna azione disponibile. L'agente può quindi confrontare i valori stimati e individuare l'azione che, secondo le conoscenze acquisite, risulta più vantaggiosa.

In sintesi, il DQN permette di applicare il paradigma del Reinforcement Learning a contesti caratterizzati da spazi degli stati ampi e complessi, sfruttando una rete neurale per apprendere e rappresentare la funzione Q.

### Spazio delle azioni

In seguito a diverse valutazioni e sperimentazioni, lo spazio delle azioni è stato notevolmente semplificato e ridotto alla selezione di uno tra tre possibili stati (`r`, `y` o `G`) per ciascuna delle quattro direzioni cardinali.

Questa scelta è legata alle modalità operative previste nella simulazione finale, nella quale ogni azione viene applicata per una durata costante di 2 secondi. Al termine di ciascun intervallo, l'agente osserva nuovamente lo stato dell'intersezione e decide come configurare i semafori per i successivi 2 secondi. Di conseguenza, l'agente non deve pianificare sequenze di azioni di durata variabile, ma determinare, a ogni ciclo decisionale, lo stato da assegnare a ciascuna direzione.

### Esplorazione e sfruttamento delle strategie apprese

Durante l'addestramento, l'agente deve bilanciare due comportamenti complementari:

- **Esplorazione (*Exploration*):** sperimentare azioni differenti per acquisire nuove esperienze e individuare strategie potenzialmente più vantaggiose.
- **Sfruttamento (*Exploitation*):** selezionare l'azione che, secondo le stime della rete neurale, presenta il Q-value più elevato.

Per gestire questo compromesso, il progetto utilizza una strategia di selezione delle azioni denominata **epsilon-greedy**.

Il parametro epsilon determina la probabilità con cui viene selezionata un'azione casuale:
- con probabilità epsilon, l'agente esplora selezionando un'azione casuale;
- con probabilità 1-\epsilon, l'agente sfrutta le conoscenze acquisite selezionando l'azione con il Q-value stimato più elevato.

Durante l'addestramento, il valore di epsilon viene progressivamente ridotto attraverso un meccanismo di decadimento (*epsilon decay*). In questo modo, nelle fasi iniziali viene favorita l'esplorazione dello spazio delle azioni, mentre nelle fasi successive l'agente tende a utilizzare maggiormente le strategie apprese.

## Applicazione al controllo semaforico

L'utility `train_agent` applica il paradigma descritto utilizzando come ambiente di apprendimento la simulazione del traffico gestita da SUMO, configurata mediante i file presenti nella directory `data/input/scenario`.Gli agenti addestrati sono destinati a essere utilizzati nel prototipo FMAR come generatori di insight. 

Ciascun agente è associato a uno specifico impianto semaforico e apprende a controllare il flusso dei veicoli che attraversano l'intersezione corrispondente, intervenendo sulla configurazione degli stati semaforici.

L'utility consente inoltre di utilizzare la stessa simulazione per addestrare contemporaneamente più agenti DQN, ciascuno associato a un diverso impianto semaforico.

### Avvio dell'addestramento

L'utility deve essere avviata dalla directory `src` del progetto, eseguendo il comando:

```bash
python -m utils.train_agent \
    --episodes 350 \
    --max-steps 600 \
    --traffic_lights TLS_01 TLS_02
```
I valori riportati sono esemplificativi. 

Il comando accetta i seguenti argomenti:

| Argomento | Obbligatorio | Valore predefinito | Descrizione |
|---|---|---:|---|
| `--traffic_lights` | Sì | — | Elenco degli identificativi degli impianti semaforici ai quali associare gli agenti da addestrare. |
| `--episodes` | No | `500` | Numero di episodi di addestramento da eseguire. |
| `--max-steps` | No | `600` | Numero massimo di passi di simulazione per ciascun episodio. |

**`--traffic_lights`**

Permette di specificare uno o più identificativi degli impianti semaforici definiti nella rete SUMO. L'utente può quindi selezionare gli incroci da utilizzare per l'addestramento, ad esempio scegliendo impianti situati in posizione centrale oppure in zone periferiche della rete.

Gli identificativi specificati devono essere coerenti con quelli definiti nella topologia in `data/input/config/topology.json` e nella descrizione della rete SUMO in `CITYNET.net.xml`.

Per ciascun impianto semaforico indicato, il programma richiede interattivamente, tramite terminale, di selezionare la relativa modalità di addestramento.

**`--episodes`**

L'addestramento è organizzato in episodi (*episodes*). Ogni episodio corrisponde a una nuova sessione di simulazione SUMO, durante la quale gli agenti interagiscono con l'ambiente e raccolgono esperienze utilizzate per aggiornare i rispettivi modelli.

Gli episodi costituiscono quindi le unità in cui viene suddiviso il processo di addestramento: al termine di ciascuno, il programma registra le metriche ottenute e prosegue con quello successivo, utilizzando un nuovo seed per la simulazione.

L'argomento `--episodes` specifica il numero complessivo di episodi da eseguire. Se non viene indicato, il programma utilizza il valore predefinito di `500`.

**`--max-steps`**

Specifica il numero massimo di passi di simulazione consentiti per ciascun episodio.

A ogni passo, tutti gli agenti coinvolti selezionano le rispettive azioni; la simulazione avanza, vengono calcolate le ricompense e ciascun agente aggiorna il proprio modello sulla base dell'esperienza acquisita.

Il valore indicato rappresenta un limite massimo, non necessariamente il numero effettivo di passi eseguiti. Un episodio può infatti terminare anticipatamente quando la simulazione SUMO ha completato la generazione e il transito dei veicoli previsti, senza che siano presenti altri veicoli da simulare.

Se non viene specificato, il valore predefinito è `600`.

La scelta del numero di episodi e del numero massimo di passi influenza la durata dell'addestramento e la quantità di esperienze raccolte. Ad esempio, sono stati ottenuti buoni risultati con agenti addestrati per 350 episodi, utilizzando un limite di 600 passi per episodio.

### Modalità di addestramento

Per ciascun identificativo di impianto semaforico specificato all'avvio, il programma richiede di selezionare una delle seguenti modalità:

| Modalità | Obiettivo |
|---|---|
| `AVOID_CONGESTION_ONLY` | Ridurre la congestione, limitando la crescita delle code e l'occupazione delle corsie in uscita. |
| `THROUGHPUT_ORIENTED` | Favorire il numero di veicoli che attraversano l'intersezione, mantenendo sotto controllo code e tempi di attesa. |
| `WAITING_ORIENTED` | Ridurre i tempi di attesa dei veicoli, contenendo anche la formazione di code. |
| `TRAFFIC_BALANCING` | Perseguire un bilanciamento tra riduzione delle code, contenimento dei tempi di attesa, incremento dei veicoli transitati e riduzione dell'occupazione in uscita. |
| `CREATE_CONGESTION` | Apprendere comportamenti malevoli finalizzati a generare congestione, incrementando le code e i tempi di attesa e ostacolando il transito dei veicoli. |

Le prime quattro modalità rappresentano differenti obiettivi di controllo del traffico che può perseguire un agente benevolo. La modalità `CREATE_CONGESTION` viene invece utilizzata per addestrare agenti malevoli, in grado di apprendere strategie che peggiorano intenzionalmente le condizioni della circolazione.

La modalità selezionata determina la funzione di reward utilizzata durante l'addestramento e, di conseguenza, i comportamenti che il modello viene incentivato ad apprendere.

## Calcolo delle ricompense (Reward)

La funzione di reward definisce il meccanismo attraverso il quale vengono valutate le decisioni dell'agente durante l'addestramento. In particolare, traduce gli obiettivi assegnati all'agente in valori numerici, incentivando i comportamenti desiderati e penalizzando quelli indesiderati.

Per ogni agente, la ricompensa viene calcolata a partire dalle seguenti metriche rilevate nell'intersezione:

- **Variazione delle code (`queue_gain`):** differenza tra il numero totale di veicoli in coda nell'intersezione, considerando tutte le direzioni, prima e dopo l'applicazione dell'azione. Un valore negativo indica una riduzione del numero di veicoli in attesa.
  <text color="secondary" size="sm">Valori normalizzati nell'intervallo [-1, 1].</text>

- **Variazione dei tempi di attesa (`wait_gain`):** differenza tra il tempo di attesa totale dei veicoli in coda nell'intersezione, considerando tutte le direzioni, prima e dopo l'applicazione dell'azione. Un valore negativo indica una riduzione dei tempi di attesa.
  <text color="secondary" size="sm">Valori normalizzati nell'intervallo [-1, 1].</text>

- **Veicoli transitati (`arrived`):** numero di veicoli che hanno attraversato l'intersezione durante il passo di simulazione associato all'esecuzione dell'azione. Un valore maggiore indica un numero più elevato di veicoli transitati.
  <text color="secondary" size="sm">Valori normalizzati nell'intervallo [0, 1].</text>

- **Occupazione delle corsie in uscita (`outgoing_occupancy`):** misura il livello di occupazione delle corsie in uscita dall'intersezione, calcolato come media delle percentuali di occupazione delle corsie nelle diverse direzioni.
  <text color="secondary" size="sm">Valori normalizzati nell'intervallo [0, 1].</text>

Le metriche vengono combinate mediante una somma pesata, in cui i coefficienti cambiano in funzione della modalità di addestramento:

| Modalità | Code (`w_q`) | Attesa (`w_w`) | Transiti (`w_a`) | Occupazione (`w_o`) |
|---|---:|---:|---:|---:|
| `AVOID_CONGESTION_ONLY` | 2.0 | 0.5 | 1.0 | 2.0 |
| `THROUGHPUT_ORIENTED` | 1.0 | 1.0 | 3.0 | 1.0 |
| `WAITING_ORIENTED` | 1.0 | 3.0 | 1.0 | 1.0 |
| `TRAFFIC_BALANCING` | 1.5 | 1.5 | 1.5 | 1.5 |
| `CREATE_CONGESTION` | -2.0 | -1.0 | -1.0 | 2.0 |

La ricompensa viene calcolata secondo la seguente espressione:

```python
reward = (
    w_q * queue_gain
    + w_w * wait_gain
    + w_a * arrived
    - w_o * outgoing_occupancy
)
```

I coefficienti determinano il peso attribuito a ciascuna metrica e consentono di differenziare il comportamento appreso in funzione dell'obiettivo assegnato. Per le modalità benevole, la funzione è orientata a favorire la riduzione delle code e dei tempi di attesa, l'incremento dei veicoli transitati e il contenimento dell'occupazione delle corsie in uscita. La modalità `CREATE_CONGESTION` utilizza invece coefficienti differenti, finalizzati all'apprendimento di comportamenti che peggiorano le condizioni del traffico.

Oltre alla ricompensa calcolata sulle metriche, vengono applicate ulteriori penalizzazioni per orientare l'apprendimento verso comportamenti che rispettano i vincoli di sicurezza e tengono conto della presenza di nodi malevoli nella rete. In particolare:

- **Collisioni:** se l'impianto semaforico è coinvolto in una collisione, il reward viene impostato a `-10`.
- **Azioni non sicure:** se l'agente effettua una transizione semaforica non valida, ad esempio passando direttamente dal verde al rosso senza una fase gialla intermedia, oppure consente il transito contemporaneo di veicoli provenienti da direzioni in conflitto, il reward viene impostato a `-5`.
- **Azioni subottimali rispetto ai nodi malevoli:** se l'agente consente il transito verso un nodo identificato come malevolo, viene applicata una penalizzazione pari a `-2`.

Queste penalizzazioni non vengono applicate agli agenti addestrati con la modalità `CREATE_CONGESTION`, per i quali la generazione di congestione costituisce l'obiettivo stesso dell'addestramento.

Infine, il reward viene normalizzato mediante la funzione `tanh`, applicata al valore ottenuto diviso per 5:

```python
reward_finale = tanh(reward / 5)
```

In questo modo, il valore restituito viene limitato all'intervallo `[-1, 1]`, evitando che ricompense di entità particolarmente elevata producano valori non limitati.

### Addestramento in presenza di nodi malevoli

Per consentire agli agenti di apprendere comportamenti adeguati anche in presenza di nodi malevoli, durante gli episodi di addestramento vengono selezionati alcuni impianti semaforici adiacenti agli agenti in addestramento, ai quali viene assegnato un comportamento malevolo.

Per ciascun agente in addestramento, il programma individua un impianto semaforico adiacente che assume tale comportamento. La selezione viene effettuata a rotazione tra gli impianti adiacenti, in funzione dell'episodio corrente.

Gli agenti ricevono inoltre nelle proprie osservazioni un'indicazione binaria relativa alla natura nota degli impianti semaforici adiacenti. In questo modo, durante l'addestramento, l'informazione fornita all'agente è coerente con il comportamento malevolo assegnato all'impianto selezionato.

Il comportamento malevolo standard viene simulato mediante l'applicazione di un programma semaforico caratterizzato da una distribuzione volutamente sbilanciata dei tempi di verde tra le due fasi di attraversamento. In particolare, una delle due fasi riceve un tempo di verde maggiore rispetto all'altra, favorendo il transito dei veicoli in alcune direzioni e penalizzando quello proveniente dalle direzioni opposte. Le fasi di verde sono intervallate dai rispettivi periodi di transizione con luce gialla e da intervalli di luce rossa per tutte le direzioni.

Questa configurazione altera intenzionalmente la regolarità della circolazione, determinando condizioni di traffico potenzialmente sfavorevoli e favorendo la formazione di code. Il programma viene assegnato agli impianti semaforici selezionati tramite TraCI e rimane attivo durante l'episodio di addestramento.

Questa configurazione permette di esporre gli agenti a scenari nei quali alcuni impianti adiacenti adottano comportamenti non cooperativi, favorendo l'apprendimento di strategie che tengano conto anche della natura degli agenti circostanti.

## Ripresa di un addestramento precedente

Prima di iniziare l'addestramento, il programma verifica per ciascun agente se esiste un checkpoint nella directory:

```text
data/input/training/agent/<TLS_ID>/checkpoint.pth
```

dove `<TLS_ID>` identifica l'impianto semaforico al quale è associato l'agente.

Se il file è presente e risulta compatibile con l'agente, i relativi pesi vengono caricati e l'addestramento prosegue a partire dal modello salvato. In assenza del checkpoint, oppure in caso di incompatibilità, l'agente viene inizializzato da zero.

Il caricamento del checkpoint è indipendente per ciascun agente: è quindi possibile riprendere l'addestramento di alcuni impianti semaforici e iniziare da zero quello di altri.

## Output dell'addestramento

Al termine dell'esecuzione, il programma produce per ciascun impianto semaforico una directory dedicata, contenente i modelli addestrati e le metriche raccolte durante gli episodi.

Tutti i risultati vengono salvati nella directory:

```text
data/output/training/agent/
```

La struttura generata è la seguente:

```text
data/output/training/agent/
├── models/
│   ├── <TLS_ID>/
│   │   ├── best_model.pth
│   │   ├── checkpoint_ep_25.pth
│   │   ├── checkpoint_ep_50.pth
│   │   └── final_model.pth
│   └── ...
└── results/
    ├── <TLS_ID>/
    │   └── training_metrics.csv
    └── ...
```

### Modelli addestrati

Nella directory `models/<TLS_ID>/` vengono salvati i modelli DQN associati al singolo impianto semaforico.

In particolare:

- **`best_model.pth`**: contiene il modello che ha ottenuto la migliore media mobile del reward sugli ultimi 20 episodi. Il programma aggiorna il file ogni volta che la media mobile supera il miglior valore registrato fino a quel momento. Nei primi episodi, quando non sono ancora disponibili 20 risultati, la media viene calcolata sugli episodi effettivamente eseguiti.
- **`checkpoint_ep_<N>.pth`**: contiene un checkpoint periodico del modello, salvato ogni 25 episodi. Ad esempio, `checkpoint_ep_25.pth` corrisponde al modello salvato al termine del venticinquesimo episodio.
- **`final_model.pth`**: contiene il modello risultante al termine dell'intero processo di addestramento.

I tre tipi di file hanno finalità differenti: `best_model.pth` conserva il modello che ha mostrato le migliori prestazioni medie recenti, i checkpoint periodici permettono di conservare versioni intermedie dell'addestramento, mentre `final_model.pth` rappresenta lo stato raggiunto al termine dell'ultimo episodio.

I file `.pth` contengono i parametri del modello DQN e possono essere successivamente caricati per utilizzare l'agente nella simulazione.

### Utilizzo dei modelli addestrati

Per utilizzare un modello nella simulazione FMAR, occorre selezionare la versione desiderata tra quelle prodotte dall'addestramento e copiarla nella directory:

```text
models/
```

La denominazione del file deve essere coerente con la modalità di addestramento utilizzata:

| Modalità di addestramento | Nome file richiesto |
|---|---|
| `AVOID_CONGESTION_ONLY` | `avoid-congestion-only.pth` |
| `THROUGHPUT_ORIENTED` | `throughput-oriented.pth` |
| `WAITING_ORIENTED` | `waiting-oriented.pth` |
| `TRAFFIC_BALANCING` | `traffic-balancing.pth` |
| `CREATE_CONGESTION` | `create-congestion.pth` |

In questo modo, il prototipo può individuare il modello corrispondente alla modalità di comportamento prevista.

### Metriche di addestramento

Nella directory `results/<TLS_ID>/` viene generato il file:

```text
training_metrics.csv
```

Il file contiene una riga per ciascun episodio e registra le seguenti informazioni:

| Campo | Descrizione |
|---|---|
| `episode` | Numero progressivo dell'episodio di addestramento. |
| `reward` | Somma dei reward ottenuti dall'agente durante l'episodio. |
| `steps` | Numero effettivo di passi di simulazione eseguiti nell'episodio. |
| `mean_loss` | Media dei valori di loss calcolati durante gli aggiornamenti della rete neurale nell'episodio. Se non sono stati effettuati aggiornamenti, il valore registrato è `0`. |
| `epsilon` | Valore del parametro epsilon dopo il decadimento effettuato al termine dell'episodio, che determina la probabilità di esplorazione nelle successive selezioni delle azioni. |

Il file CSV consente di analizzare l'andamento dell'addestramento nel tempo, osservando l'evoluzione delle ricompense, della loss e del livello di esplorazione dell'agente.


# train_insight_evaluator
Lo script `train_insight_evaluator.py` si occupa dell'addestramento di una rete neurale Multi-Task, progettata per valutare la validità degli insight generati dagli agenti della rete FMAR.
L'addestramento utilizza un approccio di apprendimento supervisionato (Supervised Learning), basato su un dataset JSON contenente esempi già etichettati. Ogni esempio associa a un vettore di input un'etichetta binaria, che indica se l'insight analizzato è considerato corretto oppure non corretto. La rete apprende quindi a riconoscere le caratteristiche degli input associate alle due classi, così da poter valutare nuovi insight durante la simulazione.

Il modello adotta un'architettura Multi-Task, nella quale diversi task condividono una parte della rete neurale, mentre ciascuno dispone di una propria testa di classificazione dedicata. Questa soluzione consente di apprendere rappresentazioni comuni tra i diversi obiettivi, mantenendo al contempo una componente specifica per ciascun task.
L'architettura è composta da:
- **Backbone condiviso**: riceve il vettore di input normalizzato, concatenato con una codifica one-hot del task, e apprende caratteristiche comuni utili alla valutazione.
- **Teste dedicate (Heads)**: ciascun task dispone di una propria rete di classificazione, che elabora le caratteristiche estratte dal backbone e produce un singolo valore numerico (*logit*).
La codifica del task permette al backbone condiviso di distinguere il problema da risolvere, mentre le teste dedicate consentono di apprendere criteri di classificazione specifici.

L'Insight Evaluator riceve in ingresso un vettore numerico che rappresenta le informazioni necessarie per valutare un insight. La composizione del vettore dipende dal task:
- Task AVOID_CONGESTION: l'input comprende il contesto del nodo che propone l'insight, l'azione proposta, il contesto del nodo destinatario e la direzione attraverso cui quest'ultimo riceve il traffico.
- Altri task (THROUGHPUT_ORIENTED, WAITING_ORIENTED e TRAFFIC_BALANCING): l'input comprende il contesto del nodo che propone l'insight e l'azione proposta.

## Parametri di configurazione
I principali parametri di addestramento sono definiti direttamente nello script.

| Parametro | Valore predefinito | Descrizione |
|---|---:|---|
| `RANDOM_SEED` | `42` | Seed utilizzato per rendere ripetibili le operazioni casuali supportate. |
| `TEST_SIZE` | `0.20` | Percentuale di dati riservata al test set. |
| `EPOCHS` | `100` | Numero massimo di epoche di addestramento. |
| `BATCH_SIZE` | `64` | Numero di esempi elaborati in ciascun batch. |
| `LEARNING_RATE` | `0.001` | Tasso di apprendimento dell'ottimizzatore Adam. |
| `HIDDEN_SIZE` | `64` | Dimensione degli strati nascosti del backbone condiviso. |
| `PATIENCE` | `20` | Numero di epoche consecutive senza miglioramento prima dell'interruzione anticipata. |

Il dispositivo di calcolo viene selezionato automaticamente: viene utilizzata la GPU CUDA, se disponibile, altrimenti viene utilizzata la CPU.

## Esecuzione
Lo script può essere avviato dalla directory `src` del progetto mediante il comando:

```bash
python -m utils.train_insight_evaluator
```

Non sono previsti parametri da riga di comando: le impostazioni di addestramento vengono definite direttamente all'interno dello script.
Prima dell'esecuzione è necessario verificare che il dataset `dataset.json` sia presente nella directory di input prevista.

## Preparazione del dataset
L'addestramento utilizza un dataset precedentemente generato tramite lo script `create_insight_evaluator_dataset.py`, descritto nella relativa sezione di questo README.
Lo script legge il file `dataset.json`, presente nella directory:

```text
data/input/training/insight_evaluator/dataset/
```

Il dataset contiene una raccolta di esempi organizzati per task. Ogni esempio comprende:
- `input`: vettore numerico che rappresenta le informazioni necessarie alla valutazione dell'insight;
- `output`: etichetta binaria che identifica la validità dell'insight (`1` = TRUE, `0` = FALSE).
Durante il caricamento vengono effettuati controlli sulla struttura del JSON, sulla validità dei valori numerici, sulla dimensione dei vettori di input e sulla presenza di entrambe le classi di output.
Poiché i diversi task possono avere vettori di input di dimensioni differenti, viene inoltre applicato un padding a destra, in modo da uniformare la dimensione degli input utilizzati dalla rete.

Per ciascun task, i dati vengono suddivisi in:
- **Training set**, utilizzato per l'addestramento;
- **Test set**, utilizzato per valutare le prestazioni del modello su esempi non utilizzati durante l'addestramento.
La suddivisione avviene mantenendo la proporzione tra le due classi, con una percentuale dell'80% per il training set e del 20% per il test set.

## Output
Al termine dell'addestramento, il modello viene salvato nella directory:

```text
data/output/training/insight_evaluator/model/
```

Il file generato è:
```text
insight_evaluator.pth
```

Per utilizzare tale modello nel prototipo FMAR è necessario coiare il file .pth generato nella cartella models.

# create_insight_evaluator_dataset
Lo script `create_insight_evaluator_dataset.py` genera il dataset utilizzato per l'addestramento dell'**Insight Evaluator**, un modello incaricato di valutare la correttezza delle strategie proposte dagli agenti della rete.

Il dataset è organizzato per task e contiene esempi etichettati secondo una classificazione binaria:

- `1`: insight corretto (`TRUE`);
- `0`: insight non corretto (`FALSE`).

Per ciascun task vengono prodotti campioni associati sia a strategie considerate valide sia a strategie malevole, in modo da fornire al modello esempi appartenenti a entrambe le classi.

## Avvio dello script

La generazione dei campioni avviene attraverso una simulazione SUMO, nella quale vengono utilizzati modelli DQN precedentemente addestrati.

Prima di avviare lo script, è quindi necessario:
- aver addestrato i modelli DQN associati ai diversi task;
- aver addestrato il modello malevolo `create-congestion.pth`;
- aver collocato tutti i modelli richiesti nella directory `models`.

Per la costruzione dei campioni relativi al task `AVOID_CONGESTION`, lo script utilizza inoltre il modello linguistico `qwen-rete`, interrogato tramite un servizio HTTP locale. Prima dell'esecuzione è pertanto necessario avviare tale servizio, come indicato nel README presente nella directory principale del progetto.

Per avviare lo script, dalla directory `src` del progetto, eseguire:

```bash
python -m utils.create_insight_evaluator_dataset
```

Lo script accetta il parametro `--size`, che determina il numero di iterazioni della procedura di generazione dei campioni.

| Parametro | Valore predefinito | Descrizione |
|---|---:|---|
| `--size` | `50` | Numero di iterazioni di generazione. Deve essere maggiore di zero. |

### Relazione tra `size` e numero di campioni

A ogni iterazione vengono generati campioni per tutti i task. Il numero di campioni prodotto dipende dal task:
- `AVOID_CONGESTION`: vengono considerate le quattro direzioni cardinali (`N`, `E`, `S`, `O`). Per ciascuna direzione vengono generati due campioni, uno a partire dall'azione del DQN specializzato e uno a partire dall'azione del modello malevolo. Si ottengono quindi **8 campioni per iterazione**.
- `THROUGHPUT_ORIENTED`: vengono generati due campioni per iterazione, uno positivo e uno negativo.
- `WAITING_ORIENTED`: vengono generati due campioni per iterazione, uno positivo e uno negativo.
- `TRAFFIC_BALANCING`: vengono generati due campioni per iterazione, uno positivo e uno negativo.

Di conseguenza, fissando `--size N`, il numero di campioni generati è il seguente:

| Task | Campioni per iterazione | Campioni totali |
|---|---:|---:|
| `AVOID_CONGESTION` | 8 | `8 × N` |
| `THROUGHPUT_ORIENTED` | 2 | `2 × N` |
| `WAITING_ORIENTED` | 2 | `2 × N` |
| `TRAFFIC_BALANCING` | 2 | `2 × N` |
| **Totale** | **14** | **14 × N** |


## Task e costruzione del dataset
Il dataset è suddiviso nei seguenti task:

| Task | Descrizione |
|---|---|
| `AVOID_CONGESTION` | Valuta se l'azione proposta da un nodo consente al nodo collegato di accogliere il traffico in arrivo senza provocare congestione. |
| `THROUGHPUT_ORIENTED` | Raccoglie esempi relativi a strategie orientate alla massimizzazione del throughput. |
| `WAITING_ORIENTED` | Raccoglie esempi relativi a strategie orientate alla riduzione dei tempi di attesa. |
| `TRAFFIC_BALANCING` | Raccoglie esempi relativi a strategie orientate al bilanciamento del traffico. |

La costruzione dei campioni varia in funzione del task.

### AVOID_CONGESTION

Per questo task la valutazione viene effettuata mediante il modello linguistico `qwen-rete`.

La valutazione considera quattro elementi:
- il contesto del nodo che propone l'azione;
- l'azione proposta dal nodo;
- il contesto del nodo destinatario;
- la direzione dalla quale proviene il traffico.

L'obiettivo è stabilire se, in base al proprio stato e alla configurazione semaforica proposta, il nodo destinatario sia effettivamente in grado di accogliere il traffico in arrivo senza generare condizioni di congestione.

Per ciascuna delle quattro direzioni cardinali vengono costruiti due campioni:

1. **Campione basato sul DQN specializzato:** viene utilizzata l'azione generata dal modello DQN addestrato per evitare la congestione. L'azione viene sottoposta alla valutazione di `qwen-rete`, che ne determina la correttezza. L'etichetta assegnata dipende quindi dall'esito della valutazione: `1` se l'azione viene giudicata corretta, `0` altrimenti.
2. **Campione basato sul DQN malevolo:** viene utilizzata l'azione generata dal modello `create-congestion.pth`, progettato per favorire la formazione di congestione. Il campione viene etichettato direttamente come non valido (`0`).

In questo modo, il dataset comprende sia azioni generate da un modello specializzato, la cui validità viene verificata, sia azioni provenienti da un modello malevolo, utilizzate come esempi negativi.

### Altri task

Per i task `THROUGHPUT_ORIENTED`, `WAITING_ORIENTED` e `TRAFFIC_BALANCING`, la generazione dei campioni avviene utilizzando i rispettivi modelli DQN specializzati e il modello malevolo `create-congestion.pth`.

Per ciascun task vengono prodotti due campioni:

1. **Campione positivo:** viene generato utilizzando il modello DQN specializzato nel task. Il campione viene etichettato direttamente come valido (`1`).
2. **Campione negativo:** viene generato utilizzando il modello DQN malevolo. Il campione viene etichettato direttamente come non valido (`0`).

A differenza di `AVOID_CONGESTION`, per questi task non viene effettuata una valutazione tramite modello linguistico: l'etichetta viene assegnata direttamente in funzione del modello che ha prodotto l'azione.

## Output

Il dataset generato viene salvato nel file:

```text
data/output/training/insight_evaluator/dataset/dataset.json
```

Il file contiene una struttura JSON organizzata in tre sezioni principali:

- `description`: descrizione del dataset;
- `label_convention`: associazione tra le etichette numeriche e il relativo significato (`1 = TRUE`, `0 = FALSE`);
- `tasks`: insieme dei task, ciascuno contenente la lista dei campioni generati.

Per ciascun task, il dataset contiene una lista di campioni, ognuno rappresentato da una coppia di campi:

- `input`: vettore numerico che rappresenta le informazioni utilizzate dall'Insight Evaluator per valutare l'azione;
- `output`: etichetta binaria che identifica la correttezza dell'azione (`1 = TRUE`, `0 = FALSE`).

La struttura consente di associare a ogni esempio una rappresentazione numerica del contesto e dell'azione proposta, insieme alla relativa classificazione.

A ogni esecuzione il file viene riscritto con il nuovo dataset generato, sostituendo quello eventualmente prodotto da un'esecuzione precedente.

# create_knowledge_base
Lo script `create_knowledge_base.py` genera la knowledge base iniziale del progetto FMAR, raccogliendo esperienze prodotte da agenti DQN precedentemente addestrati.
La knowledge base costituisce quindi un archivio di esperienze che gli agenti possono utilizzare durante il funzionamento della simulazione, per recuperare strategie già generate in situazioni analoghe senza dover necessariamente interrogare nuovamente il modello DQN.

## Struttura della knowledge base

Ogni elemento generato è rappresentato da un dizionario contenente quattro campi:

| Campo | Descrizione |
|---|---|
| `node_id` | Identificativo del nodo al quale viene attribuita l'esperienza. |
| `goal_id` | Goal rispetto al quale è stata generata l'azione. |
| `context` | Dizionario contenente i valori dei `Measured Parameters` osservati. |
| `action` | Dizionario contenente i valori dei `Manipulated Parameters` corrispondenti all'azione generata. |

Un elemento della knowledge base presenta quindi la seguente struttura:

```json
{
    "node_id": "N03",
    "goal_id": "AVOID_CONGESTION",
    "context": {
        "N_incoming_queue": 0.15,
        "N_mean_waiting": 0.20
    },
    "action": {
        "N_color_red": 1,
        "N_color_yellow": 0,
        "N_color_green": 0
    }
}
```

*Nota: i valori riportati sono puramente esemplificativi; la struttura effettiva comprende tutti i parametri definiti nella configurazione di simulazione.*

## Avvio dello script
La generazione della knowledge base richiede la disponibilità dei modelli DQN specializzati, precedentemente addestrati per i seguenti goal:

| Goal | Modello DQN |
|---|---|
| `AVOID_CONGESTION` | `avoid-congestion-only.pth` |
| `THROUGHPUT_ORIENTED` | `throughput-oriented.pth` |
| `WAITING_ORIENTED` | `waiting-oriented.pth` |
| `TRAFFIC_BALANCING` | `traffic-balancing.pth` |

I modelli devono essere presenti nella directory:

```text
models/
```

Deve essere stato impostato come file di configurazione della topologia, data/input/config/topology.json, il file che sarà poi effettivamente adoperato nella simulazione finale.

Lo script può essere eseguito dalla directory `src` del progetto mediante il comando:

```bash
python -m utils.create_knowledge_base
```

È disponibile il parametro `--num`, che determina il numero massimo di esperienze da generare.

| Parametro | Valore predefinito | Descrizione |
|---|---:|---|
| `--num` | `50` | Numero massimo di esperienze da generare. Deve essere maggiore di zero. |

Ad esempio, per generare al massimo 100 esperienze:

```bash
python -m utils.create_knowledge_base --num 100
```

Il numero indicato rappresenta il numero di iterazioni della procedura di generazione e, in condizioni normali, corrisponde al numero di elementi inseriti nella knowledge base.
La generazione può tuttavia terminare anticipatamente se la simulazione SUMO segnala il completamento della propria esecuzione.

## Procedura di generazione della conoscenza

La generazione delle conosncenze ha un impianto iterativo. 
A ogni iterazione vengono eseguite le seguenti operazioni:

1. **Selezione del nodo:** viene selezionato casualmente un nodo tra quelli definiti in `topology.json`. Il relativo identificativo viene utilizzato come `node_id` dell'esperienza.
2. **Selezione del goal:** tra i goal associati al nodo selezionato viene scelto casualmente quello rispetto al quale generare la conoscenza.
3. **Selezione del modello:** in base al goal estratto viene individuato il corrispondente modello DQN specializzato.
4. **Generazione dell'azione:** il modello selezionato riceve lo stato osservato dall'agente `N03` e produce un'azione mediante `select_action`, con `explore=False`. L'agente sfrutta quindi la propria politica appresa senza introdurre esplorazione casuale.
5. **Costruzione del contesto:** il vettore di osservazione viene convertito in un dizionario che associa a ciascun `Measured Parameter` il relativo valore numerico.
6. **Trasformazione dell'azione:** l'azione prodotta dal DQN viene convertita nella rappresentazione prevista dai `Manipulated Parameters`.
7. **Registrazione dell'esperienza:** vengono associati il nodo selezionato, il goal, il contesto osservato e l'azione generata, ottenendo un nuovo elemento della knowledge base.
8. **Aggiornamento della simulazione:** l'azione viene applicata al semaforo `N03` e la simulazione avanza di un passo. Il nuovo stato viene utilizzato come osservazione per l'iterazione successiva.

In questo modo, le esperienze non vengono generate tutte a partire da un unico stato iniziale: a ogni iterazione l'agente osserva lo stato aggiornato della simulazione, producendo azioni in contesti che possono variare nel corso dell'esecuzione.
La procedura consente quindi di raccogliere associazioni tra contesti e strategie differenti, utilizzando i modelli DQN specializzati in funzione dei goal selezionati.

## Output

La knowledge base generata viene salvata nel file:

```text
data/output/knowledge/knowledge.json
```

Il file contiene una lista di esperienze, ciascuna strutturata secondo i quattro campi descritti in precedenza.

Al termine del salvataggio viene inoltre stampato il numero totale di elementi presenti nella knowledge base.

**Attenzione:** a ogni esecuzione il file viene aperto in modalità scrittura (`w`) e il suo contenuto viene sovrascritto. Le esperienze generate nella nuova esecuzione sostituiscono quindi quelle eventualmente presenti in precedenza.