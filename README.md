# DQN —  Deep Q-Network
Prototipo di un'architettura di ragionamento distribuito multi-agente per gli ambienti di rete del futuro, mediante Deep Q-Network (DQN).
**Ambiente di sviluppo:** Ubuntu Linux / WSL2  
**Linguaggio principale:** Python 3  
**Ultimo aggiornamento:** Dicembre 2026

---
# Indice
- [Premessa](#Premessa)
- [Panoramica del progetto](#Panoramica-del-progetto)
- [Struttura del progetto](#Struttura-del-progetto)
- [Installazione](#-Installazione)
- [Utilizzo](#-Utilizzo)
- [Note](#-Note)
- [Autori](#-Autori)

# Premessa
Il progetto `project_DQN` rappresenta l'evoluzione del prototipo FMAR (*Federated Multi-Agent Reasoning*), sviluppato con l'obiettivo di studiare e realizzare un'architettura di ragionamento distribuito multi-agente per la gestione intelligente e autonoma delle reti di comunicazione di nuova generazione.

A differenza di FMAR, che ha affrontato inizialmente il problema attraverso un'architettura generale basata su agenti autonomi e modelli linguistici, `project_DQN` si sviluppa a partire dai risultati raggiunti nella fase conclusiva di tale progetto.
In particolare, le sperimentazioni condotte con FMAR hanno portato all'introduzione di agenti basati su Deep Q-Network (DQN) come alternativa ai modelli linguistici per la generazione degli insight. `project_DQN` riprende e approfondisce questo approccio, concentrandosi sullo sviluppo, sull'addestramento e sulla valutazione di agenti basati su Reinforcement Learning.

L'obiettivo principale del progetto è dimostrare l'efficacia dell'architettura FMAR basata su agenti DQN, sperimentandone l'applicazione in un ambiente di simulazione realistico. A tal fine, si intende confrontare le prestazioni nella gestione della rete ottenute adottando tale architettura multi-agente con quelle conseguibili in assenza di essa, valutando i benefici introdotti dal modello proposto. L'obiettivo finale è quindi verificare sperimentalmente se e in quale misura l'impiego di un'architettura di ragionamento distribuito multi-agente basata su DQN possa migliorare l'efficienza e l'efficacia della gestione della rete.

# Panoramica del progetto
Il progetto si propone di sperimentare e valutare l'efficacia del prototipo FMAR, basato sul **ragionamento distribuito multi-agente** per la gestione intelligente e autonoma delle reti di comunicazione di nuova generazione.

Con la crescente diffusione di tecnologie come il 5G, il futuro 6G, l'Internet of Things (IoT) e l'Edge Computing, gli ambienti di rete stanno diventando sempre più complessi, dinamici e distribuiti.
Per rispondere a questi cambiamenti e le relative crescenti esigenze in termini di tempi di risposta, flessibilità e capacità di adattamento, le attuali architetture di rete hanno progressivamente integrato meccanismi di monitoraggio, automazione e tecniche di Intelligenza Artificiale (AI) e Machine Learning (ML), consentendo di rilevare anomalie e adattare la configurazione delle risorse di rete in funzione delle condizioni operative in maniera tempestiva ed intelligente.

Un esempio è rappresentato dall'architettura O-RAN (Open Radio Access Network), che introduce componenti intelligenti (RAN Intelligent Controllers) organizzati secondo diversi livelli di controllo, che operano su scale temporali differenti e con responsabilità e politiche differenti. Questa distribuzione funzionale tra i diversi componenti sui diversi livelli della rete è affiancata da un coordinamento delle decisioni di tali componenti secondo una struttura gerarchica, che regola lo scambio di informazioni tra i vari componenti e gestisce anche un'eventuale mitigazione dei conflitti tra le azioni di intervento proposte.

In questo contesto, FMAR costituisce un approccio complementare: riprende principi presenti nell'architettura ORAN ma li declina in una nuova ottica.
FMAR introduce un modello di gestione della rete in cui autonomia locale, ragionamento basato sulla conoscenza e intelligenza artificiale si combinano con un meccanismo selettivo di validazione collaborativa, consentendo agli agenti di sviluppare, verificare e condividere nuovi comportamenti per affrontare situazioni anomale e impreviste. 


## I cinque pilastri di FMAR 
1.  AI distribuita direttamente all'Edge: la cappacità di ragionamento viene collocata vicino ai componenti di rete da controllare. Questo riduce la dipendenza da elaborazioni remote e permette di reagire localmente e tempestivamente alle anomalie.
1.  Maggiore autonomia decisionale a livello locale: Una gestione locale dei problemi comporta una maggiore capacità di adattamento delle soluzioni alle caratteristiche specifiche delle singole zone.
3.  Knowledge-based reasoning: Un agente può utilizzare conoscenze già possedute, recuperando comportamenti già sperimentati da esso stesso e validati da altri agenti, riducendo i tempi medi decisionali, altrimenti gonfiati dalla alternativa necessità di continue inferenze all'AI. 
4.  Ragionamento federato e evoluzione della conoscenza collettiva: Un agente può utilizzare conoscenze che non possiede direttamente, recuperando comportamenti generati e validati in precedenza da altri agenti, con ovvi guadagni nei tempi di risposta per situazioni già affrontate da altri agenti
5.  Validazione collettiva di nuovi comportamenti: quando non è già nota il comportamento ideale per una nuova situazione, l'agente può collaborare con gli agenti limitrofi per valutare il nuovo comportamento, producendo conoscenza validata collettivamente.

## Le novità che introduce
| Aspetto | Architetture come O-RAN | FMAR |
|---|---|---|
| Organizzazione | Componenti distribuiti con ruoli e livelli di controllo definiti | Agenti autonomi associati a specifiche zone locali |
| Informazioni | I componenti operano su informazioni e dati resi disponibili attraverso l'architettura | Ogni agente possiede una conoscenza specifica della propria zona, oltre alla conoscenza collettiva |
| Gestione delle anomalie | Algoritmi e applicazioni intelligenti supportano il controllo e l'ottimizzazione | L'agente cerca prima soluzioni nella conoscenza esistente specifica della propria zona e in quella collettiva, e solo laddove necessario genera una nuova soluzione con la propria AI |
| Collaborazione | Coordinamento attraverso componenti, interfacce e politiche di controllo tra i vari livelli della gerarchia | Validazione distribuita delle nuove soluzioni attraverso il voto degli agenti vicini |

## Obiettivi del progetto
Un obiettivo centrale del progetto è dimostrare la capacità di realizzare un ciclo di rilevamento e remediation delle anomalie con tempi di risposta inferiori a 20 millisecondi, attraverso l'esecuzione del ragionamento direttamente all'Edge e il recupero tempestivo di comportamenti già disponibili nella conoscenza federata. La generazione e la validazione collettiva di nuovi comportamenti costituiscono invece un processo di evoluzione e consolidazione della conoscenza che si integra pienamente con le esigenze di tempestività e continuità operativa.


##  Struttura del progetto
Il progetto è organizzato in diverse directory, mantenendo un buon livello di coesione e accoppiamento e garantendo, così, un buon livello di manutenibilità.
Qui è descritta la struttura che caratterizza il progetto al termine dell'intera procedura di installazione

```text
project_FMAR/
│
├── src/                  # Codice sorgente
├── data/                 # Dati di input e output
├── models/               # modelli di intelligenza artificiale
├── docs/                 # Documentazione tecnica
├── requirements.txt      # Dipendenze 
├── .gitignore            # File esclusi dal versionamento
└── README.md             # Documentazione principale
```

# Installazione
Qui sono descritte le procedure necessarie per installare l'ambiente di sviluppo del progetto FMAR

- Configurazione di Ubuntu attraverso WSL2.
- Installazione degli strumenti di sviluppo.
- Clonazione del repository GitHub.
- Creazione dell'ambiente virtuale Python.
- Installazione delle dipendenze.
- Installazione di SUMO
- Download dei modelli AI

## Architettura generale
L'ambiente di lavoro è organizzato secondo questa struttura logica:

```text
Windows
   |
   +-- WSL2     #Ambiente Linux integrato in Windows 
        |
        +-- Ubuntu 24.04        #Sistema operativo Linux 
             |
             +-- Workspace
                  |
                  +-- project_DQN
                 
```

## 1. Configurazione di Ubuntu attraverso WSL2.
WSL2 consente di utilizzare un ambiente Linux direttamente all'interno di Windows, senza dover installare una macchina virtuale tradizionale.

Aprire PowerShell di Windows ed eseguire:
```powershell
wsl --install Ubuntu-24.04 --name Ubuntu-DQN
```

Per impostare Ubuntu-DQN come distribuzione predefinita:
```powershell
wsl --set-default Ubuntu-DQN
```
Ciò significa che Windows avvierà questa distribuzione, quando esegui semplicemente wsl in powershell,
o ancora più rapidamente, quando apri WSL dal menu Start di Windows.

Se non si vuole impostare Ubuntu-FMAR come distribuzione predefinita, per avviare e accedere a questa distribuzione bisogna eseguire: 
```powershell
wsl -d Ubuntu-DQN
```


## 2. Installazione degli strumenti di sviluppo.
All'interno del terminale Ubuntu, per aggiornare l'elenco dei pacchetti e installare i pacchetti:
 - python3.12-venv (permette di creare ambienti virtuali Python)

```bash
sudo apt update
sudo apt install -y \
    python3.12-venv \
```

## 3. Clonazione del repositoy GitHub

Per mantenere ordinato l'ambiente di sviluppo, si utilizza una directory principale denominata `workspace`.

Creare la directory:

```bash
cd /
mkdir -p /workspace
```

Accedere alla directory:

```bash
cd /workspace
```

Per scaricare i progetti da GitHub è necessario aver installato Git, in modo da utilizzare git clone.
Il comandore per clonare il repository del progetto FMAR è: 
```bash
git clone https://github.com/grant-ro/project_DQN.git
```

##  4. Creazione dell'ambiente virtuale Python.

Ogni progetto Python dovrebbe utilizzare un ambiente virtuale indipendente.
Per fare ciò: 

-si accede alla cartella di progetto
```bash
cd /workspace/project_DQN
```
-si crea l'ambiente virtuale python ".env"
```bash
python3 -m venv .env
```
Il comando crea una directory denominata `.env`, che contiene l'ambiente Python isolato.

-si attiva l'ambiente virtuale python ".env"
```bash
source .env/bin/activate
```
Il terminale mostrerà un prefisso `(.env)`, il che indica che l'ambiente virtuale è attivo.


## 5. Installazione delle dipendenze.
Prima di procedere con la configurazione dell'ambiente di simulazione, è necessario aggiornare `pip` all'ultima versione disponibile.
Con l'ambiente virtuale attivo, eseguire:

```bash
python -m pip install --upgrade pip
```

Il file `requirements.txt` contiene l'elenco delle librerie necessarie all'applicazione.
Dopo aver attivato l'ambiente virtuale, esegui il seguentee comando per installare automaticamente tali librerie.

```bash
python3 -m pip install -r requirements.txt
```

## 6. Installazione di SUMO

Il progetto utilizza **SUMO (Simulation of Urban MObility)** come ambiente di simulazione, sfruttando le funzionalità di TraCI (*Traffic Control Interface*) per consentire a Python di interagire con la simulazione e controllarne dinamicamente il comportamento.

L'installazione comprende:
- **SUMO:** motore di simulazione.
- **SUMO Tools:** insieme di strumenti e librerie di supporto, tra cui TraCI.
- **SUMO Documentation:** documentazione ufficiale del software.

Per installare SUMO e i relativi strumenti, procedere con i seguenti comandi:
```bash
sudo apt install software-properties-common
sudo apt update
sudo apt install sumo sumo-tools sumo-doc
```

Una volta completata l'installazione, è necessario configurare la variabile d'ambiente `SUMO_HOME`, che consente a Python di individuare l'installazione di SUMO e accedere ai relativi strumenti e alle librerie, tra cui TraCI.
```bash
export SUMO_HOME=/usr/share/sumo
export PYTHONPATH="$SUMO_HOME/tools${PYTHONPATH:+:$PYTHONPATH}"
```

Per evitare di dover ripetere i comandi `export` a ogni apertura del terminale, è possibile rendere permanente la configurazione modificando il file `.bashrc`.
Basta eseguire il seguente comando:
```bash
cat >> ~/.bashrc <<'EOF'
# SUMO configuration
export SUMO_HOME=/usr/share/sumo
export PYTHONPATH="$SUMO_HOME/tools${PYTHONPATH:+:$PYTHONPATH}"
EOF
```

Per applicare immediatamente le modifiche alla sessione corrente, eseguire:
```bash
source ~/.bashrc
```

In questo modo, le variabili d'ambiente verranno configurate automaticamente a ogni nuova sessione Bash.


## 7. Download dei modelli AI.
Il progetto prevede l'utilizzo di diverse tipologie di modelli di Intelligenza Artificiale, ciascuno con uno specifico ruolo all'interno dell'architettura:
- **Agenti DQN:** è previsto un agente DQN per ciascun goal contemplato dalla rete, responsabile dell'apprendimento e della gestione delle decisioni relative al proprio obiettivo.
- **Agente DQN malevolo:** utilizzato per simulare il comportamento di un agente compromesso o sotto attacco, consentendo di sperimentare e valutare il funzionamento dell'architettura in scenari avversi.
- **Insight Evaluator:** modello impiegato durante le fasi di validazione autonoma e collaborativa degli insight generati dagli agenti DQN, al fine di valutarne la validità.
- **Audit** modello SLM che rappresenta una capacità di ragionamento superiore. 

Alcuni di questi sono stati scaricati da piattaforme online e direttamente utilizzati: 
- qwen3.5:4b, SLM da 4 miliardi di parametri, per l'audit che rappresenta una soluzione intermedia in termini di dimensioni e requisiti computazionali. - scaricato tramite Ollama

Altri sono stati ottenuti mediante addestramento effettuato in locale:
- agenti DQN, agenti intelligenti addestrati da zero mediante Deep Reinforcement Learning (DRL), utilizzando l'algoritmo Deep Q-Network (DQN).
-Insight Evaluator, rete neurale multi-task addestrata a partire da un dataset opportunamente costruito

### Distribuzione dei modelli
I modelli preaddestrati per gli agenti DQN, benevoli o malevoli, e l'insight evaluator, non sono disponibili online e non vengono distribuiti attraverso il repository GitHub. La loro distribuzione è riservata agli utenti autorizzati del progetto e avviene esclusivamente tramite supporto USB, contenente un archivio in formato `.tar`.

In alternativa, gli utenti interessati possono procedere autonomamente all'addestramento dei modelli, utilizzando le utility messe a disposizione all'interno del progetto.
Per ulteriori informazioni sulle procedure di addestramento e sulle utility disponibili, consultare la documentazione dedicata: [README – Utility di progetto](src/utils/README.md)

Una volta ottenuti i modelli, è necessario caricarli all'interno di una directory `models/`, situata nella directory principale del progetto, che può essere creata mediante il comando:

```bash
mkdir -p models
```
Una volta copiati i modelli nella directory `models/`, non è necessario avviarli manualmente: sarà l'applicazione stessa a caricarli automaticamente nei rispettivi componenti durante l'esecuzione, secondo le modalità previste dall'architettura.

### Installazione e configurazione di Ollama
Ollama permette di scaricare, gestire ed eseguire  modelli di intelligenza artificiale ospitati in un catalogo.
Per installarlo bisogna eseguire:
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Dopodichè bisogna modificare la configurazione del servizio Ollama gestito da Linux, in modo da personalizzarne il comportamento. 
In particolare vogliamo configurare ollama in modo che usi una directory personalizzata: la nostra cartella 'models/'
Lo si fa mediante systemctl, un programma di Linux che permette di controllare systemd, il sistema di inizializzazione e gestione dei servizi di Linux.
In particolare il seguente comando apre un editor di testo, tramite cui è possibile modificare la configurazione di Ollama.

```bash
sudo systemctl edit ollama
```

Bisogna quindi inserire nell'editor:
```text
[Service]
Environment="OLLAMA_MODELS=/workspace/project_DQN/models"
```
NOTA: 
| Parametro | Funzione |
|---|---|
| [Service] | Indica che le impostazioni successive riguardano il servizio. |
|Environment | Permette di definire una variabile d'ambiente che sarà disponibile al processo Ollama. |
| OLLAMA_MODELS | È una variabile d'ambiente riconosciuta da Ollama, che indica dove conservare i modelli AI scaricati. |
| '/workspace/project/models` | È il percorso della cartella in cui vogliamo conservare i modelli. |

Salvare il file e uscire dall'editor:
1. Premi CTRL + X per uscire.
2. Premi Y per confermare di voler salvare
3. Premi INVIO.

Applicare le modifiche:
-fa rileggere a systemd le modifiche appena salvate.
-riavvia Ollama e applica la nuova variabile OLLAMA_MODELS al servizio.

```bash
sudo systemctl daemon-reload
sudo systemctl restart ollama
```

Ollama è ora attivo. D'ora in poi puoi:
- Fermarlo quando hai finito:
```bash
sudo systemctl stop ollama
```

- Avviarlo nuovamente quando ti serve:
```bash
sudo systemctl start ollama
```

### Qwen3.5:4b
#### Download e configurazione del modello
Per scaricare il modello dal catalogo Ollama, eseguire: 
```bash
ollama pull qwen3.5:4b
```

Creare un file denominato `Modelfile` che contiene le informazioni di configurazione del modello:
```bash
cat > ~/Modelfile <<'EOF'
FROM qwen3.5:4b
PARAMETER num_ctx 8192
PARAMETER temperature 0.2
PARAMETER top_p 0.9
EOF
```

NOTA:
| Parametro | Descrizione |
|---|---|
| `FROM` | Modello di partenza |
| `num_ctx` | Dimensione del contesto |
| `temperature` | Livello di variabilità delle risposte |
| `top_p` | Parametro di campionamento |

Creare il modello personalizzato:
```bash
ollama create qwen-rete -f ~/Modelfile
```

#### Avviare il server
Per avviare il modello su un server locale, disponibile in modo predefinito sulla porta `11434`.
```bash
ollama run qwen-rete
```
Prima dell'avvio dell'applicazione principale è necessario avviare tale server.


# Utilizzo
Per avviare il programma principale è sufficiente entrare nella cartella src ed eseguire il comando
```bash
python app.py
```

Una volta avviato il programma, l'applicazione sarà accessibile tramite browser web, collegandosi al seguente indirizzo:

http://localhost:5000

L'interfaccia dell'applicazione verrà quindi visualizzata direttamente nel browser.

Per ulteriori informazioni relative all'utilizzo del programma principale, consultare il seguente [README](src/README.md)

# Note
Per ulteriori informazioni relative alla gestione e formato dei dati in input del progetto, consultare il seguente [README](data/README.md):
Per ulteriori informazioni relative alle utilities che affiancano il programma principale, consultare il seguente [README](src/utils/README.md)

# Autori
Granturco Roberta

