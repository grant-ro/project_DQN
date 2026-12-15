# DQN —  Deep Q-Network
**Tecnologie utilizzate:** Python, HTML, CSS, Javascript
---

# Indice

- [Struttura del codice sorgente](#Struttura-del-codice-sorgente)
- [Come funziona FMAR](#Come-funziona-FMAR)
- [Interfaccia grafica](#Interfaccia-grafica)
- [Utilizzo applicazione](#Utilizzo-applicazione)
- [Specializzazione per il prototipo basato su DQN](#Specializzazione-per-il-prototipo-basato-su-DQN)


# Struttura del codice sorgente
Qui è descritta la struttura che caratterizza il progetto al termine dell'intera procedura di installazione

```text
project_DQN/
│
├── src/                  # Codice sorgente
    ├── app.py                # Punto d'ingresso dell'applicazione 
    ├── core/                 # Codice dell'applicazione
        ├── simulation/                 # Codice della simulazione del prototipo
    ├── templates/            # Gui dell'applicazione
    ├── utils/                # Utilities del progetto
    └── README.md             # Documentazione relativa al codice sorgente 
```

# Come funziona FMAR 
Il prototipo FMAR implementa un sistema distribuito di agenti intelligenti, associati ai singoli nodi della rete, in grado di monitorare il proprio contesto operativo, individuare situazioni anomale e generare strategie di intervento. Il sistema prevede inoltre un meccanismo di validazione collaborativa, progettato per individuare e contrastare eventuali comportamenti malevoli, ovvero interventi che, anziché risolvere una situazione critica, rischiano di comprometterla ulteriormente.

Il codice che implementa il prototipo FMAR è contenuto nella directory core/simulation.

## 1. Struttura generale

L'architettura prevede l'associazione di un agente intelligente a ciascun nodo della rete. Ogni agente opera in maniera autonoma, monitorando esclusivamente la propria area di competenza e analizzando le informazioni disponibili al suo interno.

Il funzionamento dell'agente si basa su due categorie di parametri:

- **Measured Parameters**: rappresentano le informazioni che l'agente può osservare e misurare all'interno della propria area di competenza.

- **Manipulated Parameters**: rappresentano i parametri sui quali l'agente può intervenire per modificare il comportamento del nodo e dei relativi collegamenti.

Sulla base dei measured parameters, l'agente determina se il nodo si trova in una condizione di funzionamento normale oppure in una situazione critica/anomala.

## 2. Gestione delle situazioni normali e critiche

Il comportamento dell'agente varia in funzione dello stato rilevato.

- **Situazione normale**
Quando il nodo non si trova in una situazione critica, esso opera normalmente: l'agente interviene sui manipulated parameters applicando comportamenti predefiniti e programmabili, basati su regole e configurazioni stabilite a priori.

- **Situazione critica**
Quando viene rilevata un'anomalia, l'agente attiva un processo di ragionamento intelligente finalizzato alla generazione di un insight, ovvero una possibile strategia di intervento che determina una nuova valorizzazione dei manipulated parameters.

Per orientare il processo decisionale, ogni nodo dispone di uno o più goal, selezionabili e configurabili all'interno del file: data/input/config/topology.json

I goal definiscono gli obiettivi che l'agente deve perseguire. 
Questa configurabilità permette, ad esempio, di assegnare priorità differenti ai parametri di qualità del collegamento in funzione delle caratteristiche e delle esigenze dei singoli nodi.


## 3. Processo di generazione degli insight

Per ridurre i tempi di risposta in presenza di situazioni critiche, FMAR adotta un processo decisionale gerarchico relativamente al processo di ragionamento intelligente per la generazione dell'insight di intervento. Tale processo gerarchico privilegia il riutilizzo della conoscenza già acquisita, ricorrendo all'intelligenza artificiale soltanto quando necessario.

Il processo si articola in tre livelli successivi:

1. Ricerca nella conoscenza locale dell'agente.

2. Ricerca nella conoscenza distribuita della rete (DLT).

3. Generazione di un nuovo insight mediante intelligenza artificiale.


### 3.1 Conoscenza locale

Ogni agente dispone di una propria conoscenza locale, esclusiva e in costante evoluzione.

Ogni volta che affronta una situazione critica, l'agente può acquisire una nuova conoscenza, costituita da una coppia di valori:
- measured_parameters: il contesto osservato durante la situazione critica.
- manipulated_parameters: i valori dei parametri associati alla strategia di intervento individuata.

In questo modo, l'agente costruisce progressivamente un archivio di esperienze pregresse, che può essere riutilizzato per affrontare situazioni analoghe.

Quando viene rilevata una nuova anomalia, l'agente ricerca nella propria conoscenza locale le esperienze associate allo stesso goal, individuando i k-nearest neighbors (k-NN) più simili al contesto corrente.

La ricerca si basa esclusivamente sui measured parameters e utilizza una distanza euclidea pesata, che consente di attribuire un'importanza differente ai singoli parametri.

I pesi associati ai parametri sono configurabili nel file:data/input/config/simulation_parameters.json. Attribuendo lo stesso peso a tutti i parametri, la distanza  risultante coincide con la normale distanza euclidea.

Oltre al parametro k, che determina il numero massimo di vicini da considerare, è presente il parametro max_distance, che definisce la distanza massima ammissibile affinché una conoscenza venga considerata sufficientemente simile al contesto corrente.

La combinazione di questi parametri permette di controllare il grado di affidabilità riposto nella conoscenza pregressa: valori più restrittivi di max_distance favoriscono il riutilizzo di esperienze soltanto in presenza di contesti molto simili, mentre valori maggiori rendono il criterio di selezione più permissivo.


### Calcolo del nuovo insight

Se la ricerca restituisce almeno una conoscenza valida, il processo di ragionamento intelligente termina e l'agente determina il nuovo insight secondo le seguenti modalità:

- **Distanza nulla**: se viene individuata almeno una conoscenza con distanza pari a zero, l'agente riutilizza direttamente l'insight associato, poiché il contesto corrente coincide con quello già affrontato.

- **Distanza maggiore di zero**: in assenza di corrispondenze esatte, l'agente calcola un nuovo insight attraverso una media pesata degli insight associati alle conoscenze individuate.

La media viene calcolata separatamente per ciascun manipulated parameter. Il contributo di ogni conoscenza è proporzionale alla sua similarità con il contesto corrente:, cioè inversamente proporzionale alla distanza tra la conoscenza passata e il contesto corrente: le esperienze più vicine influenzano maggiormente il valore del nuovo insight.

Il parametro k determina quindi quante esperienze possono contribuire al massimo alla costruzione della nuova strategia.

### 3.2 Conoscenza distribuita (DLT)

Se la ricerca nella conoscenza locale non restituisce risultati, l'agente estende la ricerca alla conoscenza distribuita, denominata DLT.

La DLT rappresenta un archivio condiviso tra i nodi della rete, alimentato dalle esperienze acquisite dai singoli agenti.

Ogni volta che un agente produce e applica un nuovo insight, questo viene inserito sia nella propria conoscenza locale sia nella conoscenza distribuita, rendendolo disponibile agli altri nodi.

La ricerca nella DLT riprende i principi già descritti per la conoscenza locale, utilizzando i parametri k, max_distance, la distanza tra i contesti e il calcolo della media pesata.

La differenza principale riguarda la tecnica di ricerca adottata.

A causa delle dimensioni potenzialmente maggiori della conoscenza distribuita, una ricerca esatta risulterebbe più onerosa in termini computazionali. Per questo motivo, FMAR utilizza FAISS (Facebook AI Similarity Search), una libreria progettata per effettuare ricerche efficienti di similarità tra vettori.

In questo contesto viene adottata una ricerca approssimata dei vicini più prossimi (Approximate Nearest Neighbors, ANN), che permette di ridurre significativamente i tempi di ricerca rinunciando alla garanzia di individuare sempre i vicini matematicamente più prossimi.

Questo compromesso consente di mantenere tempi di risposta contenuti anche quando la quantità di conoscenza condivisa cresce considerevolmente.

Il calcolo della nuova insight a partire dai risultati della ricerca nel DLT prosegue esattamente nello stesso modo della ricerca nella conoscenza locale.

### 3.3 Generazione di un nuovo insight tramite intelligenza artificiale

Se anche la ricerca nella DLT non produce risultati, l'agente considera la situazione come un caso nuovo, mai affrontato in precedenza.

Soltanto a questo punto viene attivato direttamente il modello di intelligenza artificiale per generare un nuovo insight da zero.

A seconda della configurazione, la generazione può essere affidata a un modello SLM oppure a un modello DQN.

È importante sottolineare che l'intelligenza artificiale non viene necessariamente adoperata a ogni situazione critica: anche gli insight recuperati dalla conoscenza locale e distribuita sono stati originariamente generati mediante AI. Il riutilizzo delle esperienze consente semplicemente di ridurre il ricorso diretto ai modelli intelligenti e, di conseguenza, i tempi di risposta, ma in situazioni anomale si ricorre sempre a una conoscenza prodotta da un'intelligenza artificiale. 


## 4. Validazione collaborativa degli insight

L'agente che genera un insight non lo applica immediatamente. Prima di procedere, sottopone la strategia individuata a un processo di validazione collaborativa, finalizzato a verificare che l'intervento proposto sia effettivamente corretto e non introduca comportamenti scorretti o malevoli.

Il nodo che ha generato l'insight viene denominato nodo sorgente.

### 4.1 Diffusione dell'insight nella rete

Una volta generato l'insight, il nodo sorgente lo trasmette, insieme al contesto e goal a partire da quali l'ha generata, ai propri nodi adiacenti, ovvero a tutti i nodi con cui è collegato, indipendentemente dal fatto che il collegamento sia di tipo sorgente o destinazione  (cioè che il nodo sorgente ne sia sorgente o destinazione).

La propagazione utilizza un meccanismo basato sul parametro Time To Live (TTL):
1. il nodo sorgente invia l'insight ai nodi adiacenti, associandogli un valore TTL configurabile.
2. ogni nodo ricevente decrementa il TTL di un'unità.
3. se il TTL residuo lo consente, il nodo ritrasmette l'insight ai propri nodi adiacenti.
Il processo prosegue fino all'esaurimento del TTL.

Questo meccanismo permette di diffondere l'insight a tutti i nodi raggiungibili entro un numero di passi pari a TTL.
Il TTL è configurabile nel file: data/input/config/analysis_parameters.json

La sua configurazione influenza direttamente l'estensione del processo di validazione: valori ridotti limitano il numero di nodi coinvolti, riducendo potenzialmente i tempi di risposta, mentre valori maggiori consentono di raccogliere un numero più ampio di valutazioni.

Quest'ultima possibilità può risultare particolarmente utile quando è necessario analizzare conseguenze che potrebbero manifestarsi anche in aree della rete lontane dal nodo sorgente, come nel caso di una possibile congestione.

### 4.2 Valutazione dell'insight da parte dei nodi riceventi

Ogni nodo che riceve l'insight può partecipare al processo di validazione. La valutazione viene eseguita parallelamente dai rispettivi agenti e si articola in tre controlli successivi.

- **Primo controllo: verifica dei range**

Nel primo controllo, l'agente ricevente verifica che ciascun manipulated parameter dell'insight assuma un valore compreso nei limiti minimo e massimo consentiti, noti a tutti i nodi della rete.

Se anche un solo parametro risulta al di fuori del proprio intervallo ammesso, l'insight viene immediatamente respinto e il nodo esprime un voto negativo.
In questo caso, il processo di validazione per quel nodo termina.

- **Secondo controllo: confronto con la conoscenza locale**

Se il primo controllo viene superato, l'agente ricevente verifica se dispone di esperienze pregresse sufficientemente simili alla situazione corrente nella propria conoscenza locale, utilizzando gli stessi principi descritti in precedenza:
- selezione delle conoscenze associate allo stesso goal;
- ricerca dei k-nearest neighbors;
- applicazione della soglia max_distance;
- calcolo di un nuovo insight mediante media pesata.

L'insight così ottenuto viene denominato comparison_insight.

A questo punto, l'agente confronta la strategia proposta dal nodo sorgente con quella ricavata dalla propria conoscenza, ovvero la comparison insight, verificando parametro per parametro la differenza percentuale tra i rispettivi manipulated parameters.

L'insight viene approvata soltanto se la differenza percentuale relativa a ciascun parametro rimane al di sotto della soglia configurata in simulation_parameters.json.

Questa soglia, indicata come delta, permette di stabilire per ogni parametro quanto debbano essere simili i valori delle due strategie affinché l'intervento venga considerato accettabile.

È possibile configurare soglie differenti per i singoli parametri, attribuendo maggiore o minore rigidità al confronto in funzione della loro importanza.

Se tutti i parametri superano il confronto, l'insight viene considerato benevolo e la valutazione termina con esito positivo. In caso contrario, viene considerato malevolo e respinto.

- **Terzo controllo: validazione mediante intelligenza artificiale**

Il terzo controllo viene eseguito esclusivamente quando la ricerca nella conoscenza locale del nodo ricevente non restituisce risultati.
In assenza di esperienze pregresse utilizzabili, l'agente deve affidarsi alla propria capacità di ragionamento intelligente per valutare la strategia proposta dal nodo sorgente.

Ogni nodo dispone quindi di due ruoli distinti:
- Agente produttore: responsabile della generazione degli insight e della proposta di strategie di intervento.
- Agente valutatore: responsabile della verifica degli insight prodotti da altri nodi.

Il valutatore opera in funzione del goal associato all'insight e ha il compito di stabilire se, nel contesto considerato e rispetto all'obiettivo da perseguire, la strategia proposta sia corretta e applicabile.

Il risultato della valutazione è un voto binario: approvato oppure non approvato.


### 4.3 Raccolta dei voti e decisione finale

Il nodo sorgente raccoglie progressivamente i voti espressi dai nodi partecipanti alla validazione.

Il processo non richiede necessariamente la ricezione di tutte le valutazioni: il nodo sorgente attende il raggiungimento di una maggioranza numerica tale da rendere inequivocabile l'esito finale.

Al termine della raccolta dei voti si possono verificare due situazioni:
- **Maggioranza positiva**: l'insight viene approvato, applicato dal nodo sorgente e inserito sia nella sua conoscenza locale sia nella conoscenza distribuita della rete.
- **Maggioranza negativa** o impossibilità di raggiungere una maggioranza in **assenza di voti**: l'insight viene respinto e non viene applicato. Viene quindi attivato il processo di audit.

## 5. Intervento dell'Audit

L'Audit rappresenta un agente che opera a un livello gerarchico superiore rispetto agli agenti associati ai singoli nodi.

A differenza degli agenti locali, l'Audit è associato all'intera rete e dispone di capacità computazionali e di ragionamento superiori, oltre che di una visione complessiva del sistema che i singoli nodi non possiedono.

Il suo intervento viene richiesto quando un nodo, al termine dell'intero processo di ragionamento e validazione, non dispone ancora di una strategia applicabile.
In particolare, quando l'insight proposto non supera la validazione collaborativa, il nodo sorgente interroga l'Audit, delegandogli la risoluzione della situazione critica.

L'Audit utilizza direttamente il proprio modello di intelligenza artificiale per elaborare una soluzione alternativa, tenendo conto della visione d'insieme della rete.
L'insight prodotto dall'Audit viene quindi applicato dall'agente del nodo originario e registrato sia nella conoscenza locale di quest'ultimo sia nella conoscenza distribuita.
In questo modo, anche le soluzioni elaborate a livello gerarchico superiore contribuiscono all'evoluzione della conoscenza complessiva del sistema.

## 6 Gestione della fiducia e identificazione dei nodi malevoli
Oltre alla gestione delle situazioni critiche, il prototipo FMAR considera anche la possibilità che la rete sia soggetta ad attacchi informatici, introducendo un meccanismo per la gestione della fiducia nei confronti dei singoli nodi.

In particolare, si considera lo scenario in cui un nodo, inizialmente benevolo e correttamente funzionante, venga compromesso da un attacco informatico e inizi a manifestare comportamenti malevoli.

Un nodo compromesso potrebbe, ad esempio, generare insight errati, proponendo strategie di intervento che anziché risolvere una situazione critica ne aggravano le condizioni. Tali insight potrebbero essere successivamente sottoposti al processo di validazione collaborativa e, qualora approvati, essere inseriti nella DLT.

Questo comportamento rappresenta una minaccia significativa per il sistema: l'inserimento di conoscenze scorrette nell'archivio distribuito può infatti comprometterne progressivamente l'affidabilità, inducendo anche altri nodi benevoli a riutilizzare strategie errate e ad adottare comportamenti dannosi.

I nodi malevoli non rappresentano una minaccia esclusivamente nella fase di generazione degli insight, ma possono compromettere anche il processo di validazione collaborativa.

Un nodo malevolo, infatti, può esprimere intenzionalmente un voto negativo nei confronti di un insight corretto e benevolo, contribuendo a ostacolarne l'approvazione. In questo modo, i nodi compromessi possono influenzare negativamente il risultato della votazione, rallentare il processo decisionale e, in determinate circostanze, impedire il raggiungimento di una maggioranza favorevole.

Per contrastare questo fenomeno, FMAR introduce il concetto di natura del nodo, distinguendo tra nodi benevoli e nodi malevoli. Il monitoraggio e l'aggiornamento di questa informazione sono affidati all'Audit, attraverso un meccanismo basato sul calcolo di un trust score.

Il meccanismo di trust management dell'Audit assume quindi un ruolo fondamentale non soltanto nella protezione della qualità delle conoscenze condivise, ma anche nella salvaguardia dell'efficienza e dell'affidabilità dell'intero processo decisionale distribuito.

### 6.1 Classificazione dei nodi durante la validazione collaborativa

La natura dei nodi viene considerata durante il processo di validazione collaborativa degli insight.

Prima di avviare la validazione della propria strategia, il nodo sorgente interroga l'Audit per ottenere l'elenco dei nodi attualmente considerati benevoli.

La validazione viene quindi effettuata prendendo in considerazione esclusivamente i nodi classificati come benevoli, mentre i nodi considerati malevoli vengono esclusi dal processo di valutazione.

In questo modo, il sistema riduce l'influenza che eventuali nodi compromessi possono esercitare sulle decisioni collettive, riducendo la possibilità che nodi compromessi ostacolino le decisioni dei nodi benevoli.

Per questo si introduce il concetto di natura del nodo, ddi cui tiene traccia l'audit. così nel momento di validazione collettiva il nodo benevolo si informa da parte dell'audit quali sono i nodi noti al momento come beneovli e considera perla vlaidazione della propria azione soltanto i nodi finora noti come benevoli, ignorando quelli che sono consiedrati malevoli.


### 6.2 Trust score e aggiornamento della fiducia

L'Audit mantiene un trust score associato a ciascun nodo della rete, utilizzato per determinarne progressivamente il livello di affidabilità.

Inizialmente, il sistema assume che tutti i nodi siano benevoli, assegnando a ciascuno un trust score pari a 100.

Il valore viene successivamente aggiornato in funzione del comportamento osservato durante i processi di generazione e validazione collaborativa degli insight.

In particolare, ogni volta che viene generato un nuovo insight e completato il relativo processo di validazione, l'Audit aggiorna il trust score dei nodi coinvolti, considerando sia il nodo sorgente sia i nodi riceventi che hanno partecipato alla valutazione.

Le regole di aggiornamento sono le seguenti:
- Nodo sorgente
Il trust score del nodo che ha generato l'insight viene aggiornato in funzione dell'esito della validazione:

- **Esito negativo**: se l'insight viene respinto dalla validazione collaborativa, il trust score del nodo sorgente viene diminuito di un fattore pari a damage_score.

- **Esito positivo** per un nodo precedentemente classificato come malevolo: se un nodo già classificato come malevolo produce un insight che viene approvato, il suo trust score viene incrementato di un fattore pari a merit_score.

- Nodi riceventi
Per quanto riguarda i nodi che hanno partecipato alla validazione, l'Audit considera la coerenza tra il voto espresso da ciascun nodo e l'esito finale del processo.

In particolare, quando un nodo ricevente esprime un voto opposto rispetto all'esito della validazione, il suo trust score viene diminuito di un fattore pari a damage_score.

Questo meccanismo consente di valutare non soltanto l'affidabilità dei nodi che generano gli insight, ma anche quella dei nodi che contribuiscono alla loro validazione.

### 6.3 Classificazione in base al trust score

La classificazione della natura di ciascun nodo viene determinata confrontando il relativo trust score con una soglia denominata threshold:

Trust score inferiore a threshold: il nodo viene classificato come malevolo.

Trust score superiore a threshold: il nodo viene classificato come benevolo.

Il trust score rappresenta quindi una misura dinamica dell'affidabilità del nodo, che può variare nel tempo in funzione dei comportamenti osservati.

### 6.4  Configurazione del meccanismo di fiducia

Il comportamento dell'Audit è configurabile attraverso tre parametri, definiti nel file:data/input/config/analysis_parameters.json

I parametri sono:
- threshold: determina il valore minimo di trust score necessario affinché un nodo venga considerato benevolo.
- damage_score: definisce il fattore di penalizzazione applicato al trust score quando viene rilevato un comportamento incoerente con l'esito della validazione o quando viene generata un'insight non approvata.
- merit_score: definisce il fattore di incremento del trust score in caso di comportamento positivo da parte di un nodo precedentemente classificato come malevolo.

La configurazione di questi parametri permette di adattare il comportamento dell'Audit alle caratteristiche dello scenario simulato, determinando quanto il sistema debba essere restrittivo nella valutazione dell'affidabilità dei nodi.

Nel complesso, l'approccio adottato dall'Audit è volutamente prudenziale: il sistema tende a penalizzare i comportamenti sospetti più rapidamente di quanto premi quelli positivi. Il recupero della fiducia da parte di un nodo precedentemente classificato come malevolo richiede quindi evidenze positive, evitando che un singolo comportamento favorevole sia sufficiente a ripristinarne immediatamente l'affidabilità.


# Interfaccia grafica
Una volta avviata l'applicazione principale e aver effettuato l'accesso tramite browser web, viene visualizzata l'interfaccia grafica del sistema.

Essa è così composta: 
- Sezione infografica: consente di visualizzare la topologia corrente della rete, offrendo una sintesi e una rappresentazione grafica dei nodi e dei collegamenti.
- Long Simulation: permette di eseguire un'intera simulazione.

## 1. Sezione infografica
La sezione grafica fornisce una panoramica della topologia corrente della rete, caricata dal file:data/input/config/topology.json
Informazioni generali sulla rete

La sezione presenta una serie di informazioni sintetiche relative alla topologia attualmente caricata:
- NETWORK: nome della rete.
- NODI: numero complessivo di nodi che compongono la rete.
- COLLEGAMENTI: numero totale di collegamenti presenti nella topologia.
- OBIETTIVI: numero complessivo di goal associati alla rete.
- Dettaglio obiettivi della rete: riporta l'elenco dei goal definiti per la rete, specificando per ciascuno il relativo identificativo e una breve descrizione. Permette quindi di consultare rapidamente gli obiettivi che orientano il comportamento degli agenti associati ai singoli nodi.
-Descrizione della rete: descrizione completa della rete, così come definita nella configurazione della topologia.
- Topology Graph

### Topology graph
La sezione Topology Graph offre una rappresentazione grafica e spaziale della rete, consentendo di visualizzare la disposizione dei nodi e dei relativi collegamenti.

Il grafo è realizzato mediante la libreria Cytoscape.js ed è costantemente aggiornato in funzione delle informazioni provenienti dalla simulazione.

Sono disponibili due comandi per gestire la disposizione grafica:
-Adatta: ridimensiona e adatta il grafo allo spazio disponibile nell'interfaccia.
- Ridisponi: ricalcola la disposizione spaziale dei nodi e dei collegamenti. Questa funzionalità è utile quando il layout calcolato automaticamente non risulta sufficientemente chiaro o soddisfacente dal punto di vista visivo.

Si precisa che la leggibilità del grafo dipende anche dalla complessità della topologia: un numero elevato di nodi e collegamenti può rendere la rappresentazione visivamente più articolata e difficile da interpretare. Il grafo offre una leggibilità particolarmente efficace in presenza di topologie contenute, indicativamente con meno di dieci nodi. 

- **NOTA: Visualizzazione della rete tramite SUMO NetEdit**
Nel caso in cui si scelga di utilizzare la topologia distribuita fornita con il progetto, composta da 15 nodi e 4 collegamenti per ciascun nodo, si segnala che la relativa rappresentazione tramite Topology Graph potrebbe risultare poco leggibile e difficilmente interpretabile.Per una visualizzazione più chiara e coerente della struttura complessiva della rete, si consiglia pertanto di fare riferimento direttamente al file .net, che descrive la medesima topologia definita in topology.json, ma nel formato nativo utilizzato da SUMO.

La visualizzazione grafica della rete basata sul file .net viene mostrata automaticamente durante l'esecuzione della Long Simulation. Qualora si desideri analizzare la topologia indipendentemente dall'avvio della simulazione, è possibile utilizzare SUMO NetEdit, l'editor grafico incluso nella suite SUMO.
Dalla directory principale del progetto, eseguire il seguente comando:
```bash
netedit data/scenario/CITYNET.net.xml
```
Il comando avvia NetEdit e carica direttamente la rete specificata, consentendo di esplorarne la struttura, i nodi (*junctions*) e i collegamenti (*edges*).

In alternativa, è possibile avviare NetEdit senza specificare alcun file:
```bash
netedit
```
Una volta aperta l'interfaccia grafica:
1. Selezionare **File → Open Network**.
2. Individuare il file `.net.xml` corrispondente alla topologia da visualizzare.
3. Confermare l'apertura del file.

NetEdit permette di esplorare la rete e analizzarne graficamente la struttura, offrendo una rappresentazione più dettagliata rispetto al grafo generato dall'applicazione.


### Rappresentazione degli elementi
All'interno del grafo, gli elementi della rete vengono rappresentati secondo le seguenti convenzioni:
- Nodi: rappresentati mediante elementi circolari, all'interno dei quali viene visualizzato il nome del nodo.
- Collegamenti: rappresentati mediante frecce grigie orientate, che partono dal nodo sorgente e puntano verso il nodo destinazione.

La rappresentazione grafica dei nodi utilizza inoltre una codifica visiva per facilitarne l'identificazione in relazione al ruolo che questi assumono nella short simulation:
- Nodo benevolo: rappresentato con un riempimento verde.
- Nodo malevolo: rappresentato con un riempimento rosso.
- Nodo sorgente selezionato: evidenziato mediante un contorno blu e dimensioni maggiori rispetto agli altri nodi, in modo da renderne immediatamente riconoscibile il ruolo durante lo step di simulazione.

### Tooltip e informazioni dettagliate
Il grafo mette a disposizione un sistema di tooltip interattivi, che permette di consultare informazioni aggiuntive sugli elementi della rete.

Il tooltip è un riquadro informativo che compare quando l'utente porta il puntatore del mouse sopra un nodo o un collegamento o lo clicca. Scompare quando il puntatore viene spostato al di fuori dell'elemento oppure quando si clicca su uno spazio vuoto del grafo.

Le informazioni mostrate variano in funzione dell'elemento selezionato.
- Informazioni relative ai nodi: Nome del nodo, Identificativo del nodo, Natura reale del nodo, ovvero la sua classificazione come benevolo o malevolo, Elenco dei goal associati al nodo, con i rispettivi identificativi e descrizioni.

-Informazioni relative ai collegamenti:Identificativo del collegamento, Identificativo del nodo sorgente, Identificativo del nodo destinazione.

Questa funzionalità consente di esplorare interattivamente la topologia, ottenendo informazioni dettagliate sui singoli elementi senza dover consultare direttamente i file di configurazione.

## 2. Long simulation
L'applicazione consente di eseguire una simulazione completa del prototipo FMAR basato su DQN attraverso il pannello Long Simulation.
Questa funzionalità è stata progettata per valutare le capacità del prototipo relativamente a tre aspetti fondamentali:

- **Capacità di individuazione e risoluzione delle anomalie**: valutazione dell'efficacia del prototipo nell'individuare e  risolvere situazioni critiche.
- **Rapidità di risposta**: misurazione dei tempi necessari per elaborare una strategia di intervento a seguito del rilevamento di un'anomalia.
- **Rilevamento e resistenza agli attacchi**: valutazione della capacità del sistema di identificare comportamenti malevoli e proteggere la rete da eventuali tentativi di compromissione.

## 2.1 Comandi disponibili
Il pannello della GUI mette a disposizione due comandi principali per la gestione della Long Simulation: **Start Long Simulation** e **Stop Simulation**.

### Start Long Simulation
Il comando **Start Long Simulation** avvia la procedura di inizializzazione della simulazione. In particolare, la richiesta inviata dal frontend determina, nel backend, il caricamento dei file di configurazione necessari per SUMO, come descritto nel README dedicato alla directory `data`.

Al termine di questa operazione viene aperta l'interfaccia grafica di SUMO, che mostra la rete stradale caricata. È importante precisare che, in questa fase, la simulazione non è ancora effettivamente in esecuzione: per avviarla è necessario premere il pulsante verde di avvio (`Play`) direttamente nell'interfaccia di SUMO.

Prima di avviare la simulazione con Start Long Simualtion è inoltre possibile abilitare l'opzione **Load Knowledge**, disabilitata per impostazione predefinita.
Quando attivata, questa opzione consente di inizializzare il sistema caricando una conoscenza preesistente dal file `data/input/knowledge/knowledge.json`. Tale conoscenza comprende:
- **Conoscenza locale:** una base di conoscenza distinta per ciascun nodo, contenente esperienze coerenti con i goal associati al nodo stesso.
- **Conoscenza distribuita (DLT):** inizializzata come unione delle conoscenze locali di tutti i nodi della rete.
In questo modo la simulazione può partire da una situazione in cui gli agenti dispongono già di esperienze pregresse, senza dover costruire da zero le rispettive basi di conoscenza. La funzionalità è particolarmente utile per verificare il comportamento dell'algoritmo e analizzare l'efficacia del sistema in presenza di conoscenza locale e distribuita già disponibile.

### Stop Simulation
Il comando **Stop Simulation** interrompe la simulazione e ne azzera completamente lo stato.

Se, invece, si desidera interrompere temporaneamente l'esecuzione per osservare la situazione corrente, senza azzerare il progresso raggiunto, è possibile utilizzare il comando di arresto direttamente nell'interfaccia di SUMO. Per riprendere l'esecuzione dallo stesso stato, è sufficiente utilizzare nuovamente il comando di avvio di SUMO.

### Monitoraggio dell'esecuzione
Durante l'esecuzione è possibile seguire l'evoluzione della simulazione attraverso la sezione **Event Log** presente nella GUI.

Per consultare informazioni più dettagliate, è inoltre possibile esaminare il file di log generato dall'applicazione, disponibile nella directory `data/output/log`.
---


# Specializzazione per il prototipo basato su DQN

## 1. Dal prototipo FMAR a un contesto applicativo realistico

A differenza del progetto FMAR, che si concentra sulla valutazione del funzionamento del prototipo nei singoli step di simulazione, il progetto DQN intende dimostrare concretamente come il sistema possa migliorare la gestione di una rete rispetto agli approcci convenzionali.
Per raggiungere questo obiettivo è necessario fissare un dominio applicativo per il prototipo FMAR e disporre di un ambiente di simulazione realistico per tale dominio applicativo, in grado di rappresentare una topologia di rete, simulare la trasmissione di unità attraverso di essa e modellare i dispositivi che ne controllano il flusso. Non essendo disponibile, nel dominio applicativo della trasmissione dati, un simulatore specifico che permetta di riprodurre il movimento dei pacchetti attraverso una rete controllata da antenne, il prototipo FMAR viene applicato a un contesto differente: quello della mobilità urbana, utilizzando **SUMO (Simulation of Urban MObility)**.

La rete stradale viene quindi interpretata come una rete di comunicazione, secondo la seguente corrispondenza:
- i **veicoli** rappresentano i pacchetti trasmessi;
- gli **incroci** rappresentano i nodi della rete;
- gli **impianti semaforici** rappresentano le antenne che regolano il flusso delle unità attraverso la rete.
A ciascun impianto semaforico della rete è associato un agente incaricato di monitorarne le condizioni e di regolare il comportamento dei relativi semafori.


In tale dominio applicativo, il controllore non determina l'instradamento delle unità trasmesse, ovvero dei veicoli. Il percorso che ciascun veicolo deve seguire attraverso la rete è infatti definito a priori nello scenario di simulazione SUMO, mediante la configurazione delle rotte e delle relative distribuzioni nel file `CITYNET.rou.xml`. Il controllore dell'incrocio si limita a controllare i semafori, e non i veicoli, determinando lo stato da assegnare al semaforo in ciascuna direzione dell'impianto semaforico asssociato al singolo incrocio. 

I **Manipulated Parameters** corrispondono pertanto agli stati dei semafori, mentre i **Measured Parameters** descrivono le condizioni del traffico che l'agente osserva per valutare la situazione del proprio incrocio.
A differenza del progetto FMAR, nel quale un insight può contenere anche una descrizione della strategia adottata, nel progetto DQN l'insight è costituito esclusivamente dai valori finali da assegnare ai Manipulated Parameters. Esso rappresenta quindi direttamente la configurazione semaforica proposta dall'agente.
Per ulteriori dettagli sui Measured Parameters e sui Manipulated Parameters considerati si rimanda al README presente nella directory `data`.

Con tale cambiamento di dominio e l'utilizzo di un simulatore come SUMO, è possibile valutare il comportamento del prototipo in un ambiente dinamico, nel quale le decisioni dei singoli agenti influenzano concretamente la circolazione complessiva dei veicoli. In questo contesto è importante distinguere il tempo di simulazione, gestito internamente da SUMO, dal tempo reale che trascorre durante l'esecuzione dell'applicazione. Il primo rappresenta il tempo virtuale dello scenario simulato e avanza progressivamente attraverso gli step di simulazione; il secondo corrisponde invece al tempo effettivamente trascorso sul sistema durante l'esecuzione.

La relazione tra queste due scale temporali determina la velocità con cui evolve lo scenario simulato rispetto a quanto osservabile dall'utente. In particolare, il parametro `step-length`, configurabile nel file `data/input/scenario/CITYNET.sumocfg`, definisce la durata temporale di ciascuno step della simulazione, espressa in secondi simulati.

Per rendere più facilmente interpretabile il comportamento degli impianti semaforici e consentire di osservarne l'evoluzione in relazione alle condizioni del traffico, il progetto introduce un meccanismo di sincronizzazione tra tempo simulato e tempo reale. In particolare, la durata di ciascuno step in tempo reale è fissata a 2 secondi, mentre la durata di uno step SUMO è pari a 0,5 secondi.

Di conseguenza, ciascun intervento deciso dall'agente viene mantenuto attivo per una durata complessiva di 2 secondi reali, durante i quali SUMO esegue quattro step consecutivi da 0,5 secondi simulati ciascuno. Al termine di questi step, gli agenti possono effettuare una nuova valutazione delle condizioni del traffico e determinare l'eventuale intervento successivo.

Dal punto di vista implementativo, il codice misura il tempo effettivamente impiegato da SUMO per eseguire ciascuno step e, qualora questo sia inferiore a 0.5 secondi, introduce un'attesa tramite `time.sleep()`, in modo da rispettare la durata reale stabilita.

In questo modo, il tempo simulato non avanza più rapidamente rispetto al tempo reale: a fronte di 2 secondi di esecuzione effettiva, trascorrono 2 secondi nello scenario osservato dall'utente, anche se praticamente vengono eseguiti quattro avanzamenti temporali di 0,5 secondi ciascuno. Questa sincronizzazione consente di mantenere un'evoluzione sufficientemente fluida e comprensibile della simulazione, garantendo al contempo che ciascun intervento degli agenti abbia una durata temporale coerente e prestabilita.

### 1.1 Modello della rete e degli incroci

Per rendere confrontabili le conoscenze e gli insight prodotti dai diversi agenti, gli incroci della rete sono stati costruiti secondo uno stesso modello standardizzato.
Ogni incrocio è composto da quattro direzioni, ciascuna caratterizzata da una corsia di ingresso e una di uscita. I flussi dei veicoli che si affacciano all'incrocio sono predeterminati dalla loro direzione di provenienza e sono vincolati alle direzioni opposte: i veicoli provenienti da nord procedono verso sud, quelli provenienti da sud verso nord, quelli provenienti da est verso ovest e quelli provenienti da ovest verso est.

### 1.2 Simulazione del traffico veicolare
La trasmissione delle unità attraverso la rete viene simulata mediante il movimento dei veicoli. Come in una rete di comunicazione possono essere presenti pacchetti con caratteristiche differenti, SUMO permette di rappresentare diverse tipologie di veicoli dotati si caratteristiche diverse che influenzano direttamente il loro spostamento nella rete stradale. 
Analogamente, così come ogni pacchetto è caratterizzato da una sorgente e da una destinazione, la simulazione consente di generare veicoli con punti di partenza e destinazioni differenti, a seconda dei quali essi navigheranno la rete stradale ottimale, secondo la configurazione delle rotte e delle relative distribuzioni nel file `CITYNET.rou.xml`.  Ogni veicolo segue quindi una diversa e propria rotta, attraversando uno o più incroci della rete. 

La generazione dei veicoli e delle rotte è definita nella configurazione dello scenario, in particolare nel file `data/input/scenario/CITYNET.rou.xml`.
Tale configurazione prevede inoltre che all'istante di avvio della simulazione la rete stradale sia priva di veicoli. Con il trascorrere del tempo, i veicoli vengono generati dal simulatore secondo le configurazioni definite nel file appena citato, dando origine a flussi di traffico determinati in funzione di un seed casuale. 

## 2. Organizzazione e obiettivi degli agenti DQN
Il comportamento intelligente degli agenti si basa su quattro modelli DQN, ciascuno specializzato rispetto a una specifica combinazione di obiettivi della rete.
Sono infatti definiti i seguenti goal per la rete
1. `WAITING_ORIENTED`:Ridurre tempo trascorso dai veicoli in attesa.
2. `THROUGHPUT_ORIENTED`: Massimizzare i veicoli che raggiungono la destinazione
3. `TRAFFIC_BALANCING`:Evitare squilibri tra i flussi di traffico.
4. `AVOID_CONGESTION`:Mantenere la continuità della circolazione tra tutti gli incroci della rete.

Si ipotizza che a ciascun nodo siano associati al massimo due goal: `AVOID_CONGESTION` come unico obiettivo, oppure `AVOID_CONGESTION` in combinazione con uno degli altri tre goal. Coerentemente con questa ipotesi, sono stati addestrati quattro agenti DQN distinti, ciascuno specializzato in una specifica configurazione di obiettivi. Durante l'addestramento, la funzione di reward tiene conto della combinazione di goal associata al modello, in modo da orientare la generazione delle strategie verso il soddisfacimento congiunto degli obiettivi considerati.

Sono stati quindi realizzati i seguenti agenti DQN:
- **AVOID_CONGESTION_ONLY:** considera esclusivamente il goal `AVOID_CONGESTION`;
- **THROUGHPUT_ORIENTED:** considera la combinazione di `AVOID_CONGESTION` e `THROUGHPUT_ORIENTED`;
- **WAITING_ORIENTED:** considera la combinazione di `AVOID_CONGESTION` e `WAITING_ORIENTED`;
- **TRAFFIC_BALANCING:** considera la combinazione di `AVOID_CONGESTION` e `TRAFFIC_BALANCING`.

A livello implementativo, tuttavia, sia il meccanismo di memorizzazione degli insight nella conoscenza locale e distribuita, sia il processo di validazione collaborativa, richiedono che ciascun insight sia associato a un unico goal. Di conseguenza, anche quando la strategia viene generata da un agente DQN addestrato per considerare una combinazione di obiettivi, all'insight viene assegnato un solo goal. Questo viene selezionato casualmente tra quelli associati al nodo e utilizzati dal modello durante la generazione della strategia. Il goal selezionato costituisce quindi l'etichetta con cui l'insight viene memorizzato nella conoscenza locale e successivamente sottoposto alla valutazione collaborativa.

**NOTA sul caricamento dei modelli DQN**:
I modelli DQN sono salvati come file `.pth` all'interno della directory `models`. Questi file contengono i parametri addestrati delle rispettive reti neurali.
Quando viene selezionato un modello, i relativi parametri vengono caricati direttamente nell'apposita classe Python, che gestisce l'agente e produce le azioni previste dalla rete neurale.
A differenza degli SLM, gli agenti DQN non vengono eseguiti attraverso server esterni: non richiedono quindi l'apertura di porte dedicate né l'attesa di connessioni a servizi esterni.


## 3. Ciclo operativo degli agenti durante la simulazione
il comportamento di ogni agente, implementato mediante un thread separato, nella simulazione si basa su un processo ciclico di monitoraggio e valutazione periodica delle condizioni del rispettivo incrocio. 

La frequenza con cui viene eseguita tale valutazione è sstata fissata a 2s. Ogni intervallo di 2s, tutti gli agenti valutano la situazione corrente del proprio incrocio sulla base dei Measured Parameters. In funzione delle condizioni rilevate, ciascun agente determina se la situazione sia ordinaria oppure critica e, di conseguenza, stabilisce quale comportamento adottare per l'intervallo successivo.

Il processo si articola quindi in due possibili modalità operative:
- un comportamento semaforico standard, utilizzato in assenza di criticità, 
- un comportamento intelligente, attivato quando viene rilevata una situazione critica.

### 3.1 Comportamento semaforico standard
Quando non viene rilevata una situazione critica, l'agente regola il proprio incrocio attraverso un ciclo semaforico standard, basato su una sequenza predefinita di fasi.
Il ciclo alterna il diritto di precedenza tra due gruppi di direzioni opposte:

1. **Prima fase:** viene assegnato il verde (`G`) alle direzioni corrispondenti alle direzioni di un primo asse dell'incrocio , mentre le altre rimangono rosse (`r`). La fase dura 20 secondi.
2. **Transizione:** i semafori che erano verdi passano al giallo (`y`), mentre gli altri rimangono rossi (`r`). La fase dura 3 secondi.
3. **Intervallo di sicurezza:** tutti i semafori vengono impostati sul rosso (`r`) per 2 secondi.
4. **Seconda fase:** viene assegnato il verde (`G`) alle direzioni corrispondenti all'altro asse dell'incrocio, mentre le altre rimangono rosse (`r`). La fase dura 20 secondi.
5. **Transizione:** i semafori che erano verdi passano al giallo (`y`), mentre gli altri rimangono rossi (`r`). La fase dura 3 secondi.
6. **Intervallo di sicurezza:** tutti i semafori vengono impostati sul rosso (`r`) per 2 secondi.

Al termine dell'ultima fase, il ciclo riparte dalla prima.


### 3.2 Rilevamento delle condizioni critiche e modalità intelligente
da una strategia di intervento individuata attraverso il processo di ragionamento del prototipo FMAR.

A livello implementativo, una situazione viene considerata critica quando, per almeno una delle quattro direzioni dell'incrocio (est, nord, ovest e sud), almeno una delle condizioni relative al traffico supera la soglia configurata. In particolare, vengono monitorati i seguenti parametri:

- **Coda in ingresso:** il numero di veicoli in attesa sulla corsia di ingresso raggiunge o supera la soglia corrispondente a più di 3 veicoli.
- **Tempo medio di attesa:** il tempo medio di attesa dei veicoli sulla corsia raggiunge o supera i 60 secondi.
- **Coda in uscita:** il numero di veicoli in attesa sulla corsia di uscita raggiunge o supera la soglia corrispondente a più di 3 veicoli.
- **Occupazione della corsia in uscita:** la percentuale di occupazione della corsia supera o raggiunge il 70%.

Una volta rilevata la criticità, l'agente cerca innanzitutto una strategia applicabile nella propria conoscenza locale e in quella distribuita, condivisa attraverso la DLT. Se non è disponibile una soluzione adeguata, ricorre all'intelligenza artificiale, utilizzando il modello DQN associato al nodo per generare un nuovo insight. L'insight individuato viene quindi sottoposto al processo di validazione collaborativa, descritto nella sezione dedicata al funzionamento generale di FMAR. La validazione viene effettuata rispetto al goal associato all'insight, scelto casualmente tra quelli del nodo sorgente.

Se l'insight viene approvato, viene applicato all'incrocio di origine. In caso contrario, viene utilizzata la strategia alternativa prodotta dal processo di Audit.

L'insight applicato determina gli stati da assegnare ai semafori dell'incrocio. La configurazione risultante rimane attiva per un intervallo pari a 2s.

Al termine di tale intervallo, l'agente effettua una nuova valutazione delle condizioni del traffico. A questo punto possono verificarsi due situazioni:

- **La situazione non è più critica:** l'agente abbandona la strategia di intervento e torna ad applicare il comportamento semaforico standard.
- **La situazione è ancora critica:** l'agente avvia nuovamente il processo di ragionamento, individua una nuova strategia e la applica per il successivo intervallo.

L'insight non rappresenta quindi una configurazione permanente dell'incrocio: la sua applicazione è limitata all'intervallo tra due successive valutazioni dell'agente. In questo modo, la regolazione semaforica può adattarsi progressivamente all'evoluzione del traffico, alternando il comportamento standard a strategie intelligenti quando le condizioni lo richiedono.

## 3.3 Validazione collaborativa e Insight Evaluator
Gli insight generati dagli agenti DQN vengono sottoposti al processo di validazione collaborativa previsto dal prototipo FMAR, con l'obiettivo di verificare che le strategie proposte siano coerenti con il contesto e con il goal a cui sono associate.

Nell'implementazione attuale, tutti i nodi utilizzano lo stesso modello di **Insight Evaluator**, una rete neurale addestrata su un dataset specifico, per valutare la validità degli insight proposti dagli altri agenti.
A livello concettuale, tuttavia, è possibile immaginare un'architettura nella quale ogni nodo disponga di un proprio valutatore, addestrato esclusivamente sulla conoscenza che il nodo stesso è in grado di acquisire.

Per ulteriori dettagli sull'addestramento dell'Insight Evaluator si rimanda al README presente nella directory `utils`.

## 3.4. Aggiornamento della conoscenza e gestione della fiducia
Una volta concluso il processo di generazione e validazione della strategia, il sistema aggiorna le informazioni necessarie a tenere traccia delle esperienze acquisite e del comportamento dei nodi coinvolti.
In particolare, vengono aggiornati:
- il **Trust Score** del nodo sorgente;
- i **Trust Score** dei nodi che hanno partecipato alla validazione;
- la conoscenza locale del nodo sorgente;
- la conoscenza distribuita condivisa attraverso la DLT.
L'aggiornamento dei Trust Score dipende dai comportamenti osservati durante la validazione e dal relativo esito finale, secondo i meccanismi di gestione della fiducia descritti nella sezione dedicata al funzionamento di FMAR.

Analogamente, l'aggiornamento della conoscenza permette al sistema di conservare le esperienze maturate durante la simulazione e di renderle disponibili per le successive decisioni degli agenti.
In questo modo, il prototipo non si limita a reagire alle condizioni correnti del traffico, ma costruisce progressivamente una conoscenza condivisa delle strategie adottate e dei relativi risultati.

## 4. Attacchi malevoli e meccanismi di autodifesa

Per valutare la robustezza dell'architettura FMAR in presenza di comportamenti ostili, il prototipo prevede diversi scenari di attacco. Questi scenari permettono di analizzare sia la capacità dei nodi malevoli di influenzare le decisioni degli altri agenti, sia l'efficacia dei meccanismi di rilevamento e difesa.

Sono previste tre tipologie principali di attacco:

1. **Generazione di insight malevoli:** un nodo malevolo entra nella rete e utilizza un modello DQN addestrato per generare strategie dannose, con l'obiettivo di provocare congestione. Il nodo sottopone gli insight alla Collaborative Validation per tentare di ottenerne l'approvazione e inserirli nella conoscenza distribuita, contaminando così le esperienze condivise dagli altri agenti. Indipendentemente dall'esito della validazione, il nodo malevolo applica comunque il comportamento dannoso.
2. **Manipolazione della validazione collaborativa:** un nodo malevolo altera il proprio comportamento durante la fase di valutazione, approvando insight dannosi e rifiutando quelli benigni. In questo modo tenta di compromettere il processo decisionale collettivo e di influenzare l'esito della validazione.
3. **Compromissione di un nodo benigno:** un nodo inizialmente benigno viene compromesso da un attacco che sostituisce un insight legittimo, recuperato dalla conoscenza locale o distribuita oppure generato dal DQN, con una strategia malevola. Il nodo, ritenendo di utilizzare un insight valido, applica quindi un comportamento dannoso.

Per contrastare questi scenari, il prototipo integra il meccanismo di Trust Management con un ulteriore processo di controllo interno, denominato **Self-Evaluation**.

### 4.1 Self-Evaluation e autovalutazione del nodo

La Self-Evaluation consente a un agente di verificare autonomamente la validità dell'insight che sta per applicare, utilizzando il proprio Insight Evaluator. Il controllo viene eseguito quando si attiva il ragionamento intelligente e riguarda l'insight selezionato, indipendentemente dalla sua origine: conoscenza locale, archivio distribuito o generazione tramite DQN.

Nel prototipo, la Self-Evaluation viene eseguita per gli obiettivi diversi da `AVOID_CONGESTION`. La valutazione di quest'ultimo obiettivo richiede infatti informazioni sullo stato degli altri nodi della rete, che non sono interamente disponibili al singolo agente attraverso la sola osservazione locale.

Ogni nodo mantiene un parametro denominato `self_confidence`, inizializzato a 100, che rappresenta il livello di fiducia del nodo nella propria natura benigna. A ogni valutazione, il valore viene aggiornato mediante una media mobile esponenziale:

SC_{t+1} = alpha · E_t + (1-alpha) · SC_t

dove:

- SC_t rappresenta il livello di fiducia precedente;
- E_t rappresenta l'esito della valutazione corrente: vale 1 se l'insight viene approvato e 0 se viene rifiutato;
- alpha è il coefficiente di aggiornamento, impostato a 0.1.

In questo modo, il risultato della valutazione più recente contribuisce per il 10% al nuovo valore, mentre il livello di fiducia precedente mantiene un peso dell'90%. Il meccanismo consente quindi di considerare l'intera storia delle valutazioni, attribuendo maggiore importanza alle osservazioni più recenti senza eliminare immediatamente l'informazione accumulata in precedenza.

Se il valore di `self_confidence` scende al di sotto del 50%, il nodo segnala all'Audit un sospetto sulla propria natura malevola. L'Audit considera la segnalazione e comunica agli altri nodi che l'agente è da trattare come malevolo.

### 4.2 Isolamento dei nodi malevoli mediante modifica del routing

Quando un nodo viene classificato come malevolo, il sistema attiva un meccanismo di isolamento che mira a impedire ai veicoli di transitare attraverso l'incrocio da esso controllato. L'obiettivo è limitare l'impatto del comportamento malevolo sul resto della rete, modificando dinamicamente i percorsi dei veicoli coinvolti.

A questo scopo, viene eseguita una procedura di correzione del routing che interviene sulla scelta dei percorsi dei veicoli già presenti nella simulazione.

In primo luogo, il sistema individua gli archi stradali in ingresso associati all'impianto semaforico del nodo malevolo. Successivamente, ne aumenta notevolmente il costo di percorrenza, assegnando loro un valore molto elevato. In questo modo, tali archi diventano fortemente penalizzanti durante il calcolo dei percorsi e SUMO tende a preferire itinerari alternativi che non attraversino l'incrocio interessato.

La procedura interviene sui veicoli già presenti nella rete. Per ciascun veicolo viene verificato se il percorso attualmente assegnato comprende uno degli archi da evitare. Se il percorso non è interessato, il veicolo mantiene la propria destinazione e il proprio itinerario senza ulteriori modifiche. In caso contrario, il sistema calcola un nuovo percorso a partire dalla posizione stradale corrente del veicolo fino alla destinazione originaria, tenendo conto dei costi aggiornati degli archi e delle caratteristiche del veicolo.

Il nuovo itinerario viene quindi assegnato al veicolo, sostituendo quello precedente. Se il veicolo si trova momentaneamente su un arco interno all'incrocio, la modifica del percorso viene rimandata, poiché in quella posizione non è possibile effettuare una riassegnazione sicura dell'itinerario.

Attraverso questo meccanismo, il nodo classificato come malevolo viene di fatto escluso dai percorsi preferenziali della rete: i veicoli  già diretti verso di esso vengono reindirizzati, quando possibile, lungo percorsi alternativi. L'operazione consente quindi di contenere la propagazione degli effetti di un comportamento malevolo e di preservare, per quanto possibile, la continuità del traffico nelle altre aree della rete.

### 4.3 Interfaccia grafica e configurazione degli scenari

Il prototipo mette a disposizione un'interfaccia grafica che consente di configurare e monitorare il comportamento dei nodi durante la simulazione.

Quando viene avviata una **Long Simulation**, l'interfaccia mostra un pannello dedicato a ciascun nodo della topologia. Da questi pannelli è possibile impostare la modalità operativa di ogni agente, scegliendo tra tre configurazioni:

- **Inerte:** il nodo non esegue il ragionamento intelligente e mantiene il comportamento standard. Non genera né valuta insight.
- **Benevolo:** il nodo opera secondo il normale funzionamento del prototipo FMAR specializzato per DQN, utilizzando i meccanismi di ragionamento, validazione e aggiornamento della conoscenza.
- **Malevolo:** il nodo assume il comportamento previsto per gli scenari di attacco malevolo.

Tutti i nodi vengono inizializzati in modalità `Inerte`. L'utente può quindi attivare progressivamente il comportamento intelligente solo sugli agenti desiderati, controllando il numero di nodi che eseguono i processi di ragionamento. Questa possibilità consente di adattare il carico computazionale alle risorse disponibili e di mantenere fluida la simulazione.
Per ciascun nodo configurato in modalità `Benevolo` è inoltre possibile abilitare o disabilitare un attacco informatico. 

Ogni nodo della topologia è associato a un indicatore luminoso (LED) che rappresenta il suo stato durante la simulazione. L'indicatore può assumere tre stati:
- **Grigio (spento):** la simulazione non è attiva. All'avvio della simulazione, il LED viene impostato su verde per tutti i nodi, previa conferma del backend.
- **Verde:** il nodo è attualmente coinvolto nella simulazione oppure è stato identificato come benevolo dal backend.
- **Rosso:** il nodo è stato identificato come malevolo dal backend.

Il colore del LED **non dipende direttamente dalla Natura assegnata manualmente al nodo (inerte, benevolo o malevolo)**. Tali informazioni vengono gestite separatamente. Il colore riflette esclusivamente lo stato iniziale di simulazione e le successive notifiche di identificazione ricevute dal backend:
- `identified_malicious`: imposta il LED del nodo interessato su rosso.
- `identified_benevolent`: imposta il LED del nodo interessato su verde.

Quando viene arrestata la simulazione, previa conferma del backend, tutti i LED vengono riportati allo stato grigio, indipendentemente dal colore precedente.

L'interfaccia permette così di modificare dinamicamente la configurazione degli scenari e di osservare il comportamento degli agenti, rendendo possibile analizzare l'effetto dei diversi attacchi e dei meccanismi di difesa durante l'esecuzione della simulazione.






