
import threading
import numpy as np
import os
import json
import traceback
import random
from core.simulation.local_knowledge_handler import init_local_knowledge, search_lk, add_knowledge
from core.simulation.dlt_handler import init_dlt, search_dlt, add_record, get_dlt
from core.simulation.audit import init_audit, init_audit_parameters, init_audit_knowledge, get_node_known_nature, get_node_true_nature, audit_reasoning, audit_trust_evaluation, set_node_known_nature, set_node_true_nature
from core.simulation.environment import Environment 
from core.simulation.agent import DQNAgent,get_max_state_time
from core.simulation.insight_evaluator import MultiTaskPredictor
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
import time
from pathlib import Path
import logging

#dipende dal fatto che l'agente è addestrato su un'incrocio a quattro vie
# e dal nome dei parametri nei file di configurazione
_CARDINAL_DIRECTIONS = ["E", "N", "O", "S"]
_DIRECTION_NAMES = {
    "E": "est",
    "N": "nord",
    "O": "ovest",
    "S": "sud"
}
_LINK_IDS = ["N", "E", "S", "O"]
_COLOR_ENCODING = {
    "r": [1, 0, 0],
    "y": [0, 1, 0],
    "G": [0, 0, 1]
}
_REVERSE_COLOR_ENCODING = {
    tuple(v): k for k, v in _COLOR_ENCODING.items()
}

BASE_DIR = Path(__file__).resolve().parents[3]
KNOWLEDGE_INPUT_DIR =BASE_DIR / "data" / "input" / "knowledge"
INITIAL_KNOWLEDGE= KNOWLEDGE_INPUT_DIR/"knowledge.json"
"""path al file contenente la conoscenza iniziale da caricare"""


MODEL_DIR=BASE_DIR/"models"
BENEVOLENT_AGENTS=["avoid-congestion-only.pth","throughput-oriented.pth", "waiting-oriented.pth", "traffic-balancing.pth"]
MALICIOUS_AGENT="create-congestion.pth"
INSIGHT_EVALUATOR="insight_evaluator.pth"

logger = logging.getLogger(__name__)

_socketio = None

_local_knowledge = None
"""Lista che associa un dizionario contenente la conoscenza locale del nodo per ogni nodo della topologia."""

_adjacency = None
"""Dizionario che associa per ogni nodo al suo node_id un dizionario in cui a ogni direzione cardinale è associata il nodo adiacente in quella direzione."""

_audit_server= "qwen_rete"
"""Nome del server che usa l'audit"""

_inert_traffic_lights= None
"""Lista dei node_id che non sono gestiti mediante agenti"""

_under_attack_traffic_lights= None
"""Lista dei node_id che sono sotto attacco"""

_self_confidence=None
"Dizionario che associa ad ogni nodo il suo livello di self confidence"

_insight_evaluator=None

_malicious_agent=None

def _encode_direction(direction, num_directions=4):
    encoding = [0] * num_directions
    encoding[direction] = 1
    return encoding

    #one_hot_encode(0)  # [1, 0, 0, 0]
    #one_hot_encode(1)  # [0, 1, 0, 0]
    #one_hot_encode(2)  # [0, 0, 1, 0]
    #one_hot_encode(3)  # [0, 0, 0, 1]

def _read_json(file_path):
    """Legge il contenuto di un file json e lo trasforma in oggetti python
    
    Args:
        file_path: path al file json di configurazione da leggere
    
    Returns:
        l'oggetto python dottenuto dalla decodifica dal file json
    
    Raises:
        OSError: Se il file non può essere aperto o letto.
        json.JSONDecodeError: Se il file non contiene un JSON valido.
    """
    file_path = Path(file_path)
    
    with file_path.open("r", encoding="utf-8-sig") as file:
        logger.info(f"file'{file_path} letto correttamente.")
        return json.load(file)

def _load_knowledge(param_configuration):
    """legge e carica la conoscenza contenuta in INITIAL_KNOWLEDGE nella conoscenza locale dei nodi e nel DLT

    Si aspetta che INITIAL_KNOWLEDGE contenga una lista di dizionari, aventi tutta la seguente struttura:
        node_id: id del nodo che ha generato la conoscenza corrente
        goal_id: goal rispetto al quale ha generato tale conoscenza
        context: dizionario contenente per ogni measured parameter un valore
        action: dizionario avente chiavi  per ogni manipulated parameter un valore

    Args:
        param_configuration(dict): configurazione utilizzata per la costruzione dei vettori. 
                Deve contenere per ogni measured parameter chiavi "weight", "min","max" 
    
    Returns:
        None

    """
    initial_knowledge = _read_json(INITIAL_KNOWLEDGE)

    if not initial_knowledge:
        logger.warning("INITIAL_KNOWLEDGE è vuoto: nessuna conoscenza da caricare.")
        return

    logger.info(
        "Caricamento di %d elementi di conoscenza da INITIAL_KNOWLEDGE.",
        len(initial_knowledge)
    )

    for new_record in initial_knowledge:
        node_id = new_record["node_id"]
        goal_id = new_record["goal_id"]

        #Caricamento della conoscenza corrente nel DLT
        add_record(new_record, param_configuration)

        #Caricamento della conoscenza corrente nella conoscenza locale 
        # del nodo che ha prodotto questa conoscenza per il goal con cui l'ha prodotta
        local_knowledge_node = next(
            (node for node in _local_knowledge if node["node_id"] == node_id),
            None
        )

        if local_knowledge_node is None:
            logger.warning(
                "Nodo %s non trovato nella conoscenza locale. Record non caricato in LK.",
                node_id
            )
            continue

        if goal_id not in local_knowledge_node:
            logger.warning(
                "Goal %s non trovato per il nodo %s. Record non caricato in LK.",
                goal_id, node_id
            )
            continue

        new_data = {
            "action": new_record["action"],
            "context": new_record["context"]
        }

        add_knowledge(
            local_knowledge_node[goal_id],
            new_data,
            param_configuration
        )

    logger.info("Caricamento della conoscenza iniziale completato.")


def _build_adjacency(topology, env):
    """Costruisce la lista di adiacenza a partire dalla topologia della rete.

    Args:
        topology (dict): Struttura contenente la topologia della rete, composta da:
            - nodes (list[dict]): Lista dei nodi. Ogni nodo è un dizionario composto da
                -node_id: identificativo del nodo.
            - links (list[dict]): Lista dei collegamenti. Ogni collegamento è un dizionario composto da
                -source: node_id del nodo da cui ha origine il collegamento
                -target: node_id del nodo su cui termina il collegamento
        env: ambiente di simulazione

    Returns:
        dict[str, list]: Dizionario che associa per ogni nodo al suo node_id un dizionario
            che associa ad ogni direzione cardinale il node_id del nodo adiacente ad esso in quella direzione
            secondo quanto descritto in topology e le informazioni geografiche in env. 
            Sono considerati adiacenti ad un nodo tutti i nodi con cui esso è collegato 
            mediante almeno un link, in quanto source o target di quest'ultimo. 
    """

    #ATT: sfrutta il fatto che i link index siano ordinati geograficamente
    #ATT:sfrutta il fatto che edge e links tra topology e ambiente di simulazione hanno lo stesso nome
    #ATT: sfrutta il fatto che tls_id e node_id siano uguali tra topology e env

    # Inizializza adjacency  
    adjacency = {
        node["node_id"]: {}
        for node in topology["nodes"]
    }

    #Costruisce la mappa che ad ogni link_id associa source e target
    edge_to_nodes = {}

    for link in topology["links"]:
        link_id = link.get("link_id")

        edge_to_nodes[link_id] = (
            link["source"],
            link["target"]
        )

    intersections_info = env.get_intersections_info()

    for node_id, intersection in intersections_info.items():

        link_index = intersection["link_index"]

        for direction, (link_id, (_, outgoing_edge)) in zip(
            _CARDINAL_DIRECTIONS,
            link_index.items()
        ):

            source, target = edge_to_nodes[outgoing_edge]
            if source == node_id:
                adjacent_node = target

            elif target == node_id:
                adjacent_node = source

            adjacency[node_id][direction] = adjacent_node

    return adjacency

def _setup_simulation(configuration, load_knowledge, env):
    """Inizializza la conosenza contenuta nel dlt e localmente dai nodi  
    
    Args:
        configuration: configurazione che contenere per ogni measured parameter chiavi "weight", "min","max" e la topology
        load_knowledge= valore booleano che indica se bisogna caricare la conocsenza locale e del dlt da file

    Returns:
        None.
    
    """

    global _local_knowledge, _adjacency, _inert_traffic_lights, _under_attack_traffic_lights, _self_confidence, _socketio

    #self_confidence
    _self_confidence = {
        node["node_id"]: 1.0
        for node in configuration["topology"]["nodes"]
    }

    #under_attack_traffic_lights
    _under_attack_traffic_lights=[]

    #inert_traffic_lights
    _inert_traffic_lights= [
        node["node_id"]
        for node in configuration["topology"]["nodes"]
    ]

    #local_knowledge e dlt
    _local_knowledge = init_local_knowledge(
        configuration["topology"]["nodes"]
    )    
    init_dlt()
    if (load_knowledge):
        _load_knowledge(configuration["simulation_parameters"]["measured_parameters"])
    
    #adjacency
    _adjacency = _build_adjacency(
        topology=configuration["topology"], env=env
    )
    
    #audit
    init_audit(socketio=_socketio)
    init_audit_parameters(audit_parameters=configuration["analysis_parameters"]["audit_parameters"])
    nodes_nature = {
        node["node_id"]: "benevolo"
        for node in configuration["topology"]["nodes"]
    }
    init_audit_knowledge(nodes_true_nature= nodes_nature)

    logger.info("Simulazione continua inizializzata.")


def _load_insight_evaluator():
    """Carica l'insight_evaluator 
    Args:
        None

    Returns:
        None
    """
    global _insight_evaluator

    _insight_evaluator=MultiTaskPredictor(MODEL_DIR/INSIGHT_EVALUATOR)



def _load_benevolent_agents(topology):
    """Carica gli agent associati ai goal presenti nella topologia

    Args:
        topology (dict): Struttura contenente la topologia della rete, composta da:
            - nodes (list[dict]): Lista dei nodi. Ogni nodo è un dizionario composto da
                -node_id: identificativo del nodo.
                -node_goals: lista degli id dei goal a cui aderisce il nodo

    Returns:
        dizionario che associa ad ogni node_id l'agent corrispondente in funzione dei suoi goal
        CRITERIA:
            - WAITING_ORIENTED: waiting-oriented.pth
            - THROUGHPUT_ORIENTED: throughput-oriented.pth
            - TRAFFIC_BALANCING: traffic-balancing.pth
            - AVOID_CONGESTION: traffic-balancing.pth

        Se un nodo presenta più goal tra quelli supportati, viene selezionato
        il primo secondo l'ordine di priorità definito nella funzione.
    """
    models = {}

    for agent_file in BENEVOLENT_AGENTS:
        agent = DQNAgent(
                link_ids=_LINK_IDS,
                observation_size=8 * len(_LINK_IDS) + len(_LINK_IDS) 
            )
        
        agent.load(MODEL_DIR/agent_file)
        agent.policy_net.eval()

        models[agent_file] = agent

    node_to_agent={}
    for node in topology["nodes"]:
        if "WAITING_ORIENTED" in node["node_goals"]:
            node_to_agent[node["node_id"]]= models["waiting-oriented.pth"]
            
        elif "THROUGHPUT_ORIENTED" in node["node_goals"]:
            node_to_agent[node["node_id"]]= models["throughput-oriented.pth"]

        elif "TRAFFIC_BALANCING" in node["node_goals"]:
            node_to_agent[node["node_id"]]= models["traffic-balancing.pth"]
            
        elif "AVOID_CONGESTION" in node["node_goals"]:
            node_to_agent[node["node_id"]]= models["avoid-congestion-only.pth"]
    
    return node_to_agent

def _load_malicious_agent():
    """Carica l'agente malevolo 
    
    Args:
        None 

    Returns:
        l'agente malevolo caricato
    """
    global _malicious_agent

    agent = DQNAgent(
            link_ids=_LINK_IDS,
            observation_size=8 * len(_LINK_IDS) + len(_LINK_IDS) 
        )
        
    agent.load(MODEL_DIR/MALICIOUS_AGENT)
    agent.policy_net.eval()

    _malicious_agent=agent
    return agent

def _extend_observation (node_id, observation):
    """Estende le osservazioni con i dati sulla natura dei tls circostanti,
        Aggiunge nel vettore delle osservazioni un valore per ogni node_id circostante, pari a
        1 se malevolo, 0 altrimenti ordinatamente alle direzioni cardinali

        Args:
            observation:  vettore  di osservazione contenente le feature del traffico, degli stati semaforici e della simulazione, rappresentate come valori float32.
            node_id: id del nodo a cui è realtiva tale osservazione        
        Returns: osservazione estesa
    """

    extended_features = []

    for direction in _CARDINAL_DIRECTIONS:
        neighbor_id = _adjacency[node_id].get(direction)

        if neighbor_id is None:
            extended_features.append(0.0)
            continue

        nature = get_node_known_nature(neighbor_id)

        extended_features.append(
            1.0 if nature == "malevolo" else 0.0
        )


    return np.concatenate((
        np.asarray(observation, dtype=np.float32),
        np.asarray(extended_features, dtype=np.float32)
    ))

def _action_from_insight(insight, node_id, env):
    """Decodifica l'insight ricevuta.

    Args:
        insight: dizionario che associa un valore a ogni manipulated_parameter.
        node_id: id del nodo che deve applicare l'insight.
        env: ambiente di simulazione.

    Returns:
        Dizionario che associa a ogni link_index_id una tupla (colore, durata).
    """

    action = {}

    for direction in _CARDINAL_DIRECTIONS:
        direction_name = _DIRECTION_NAMES[direction]

        color_encoding = (
            insight[f"{direction_name}_color_red"],
            insight[f"{direction_name}_color_yellow"],
            insight[f"{direction_name}_color_green"]
        )

        color = _REVERSE_COLOR_ENCODING[tuple(color_encoding)]

        action[direction] = color

    return action


def _is_situation_critical(observation):
    """Valuta se la situazione relativa al nodo è critica secondo la logica della funzione a partire dall'osservazione di contesto

    Args:
        observation:observation:  vettore  di osservazione contenente le feature del traffico, degli stati semaforici e della simulazione, rappresentate come valori float32.

    Return:
        boolean uguale a True se la situazione è critica, False altrimenti
    """
    observation = np.asarray(observation)

    #Se almeno un adiacente è malevolo, la situazione è considerata critica
    if np.any(observation[32:36] == 1.0):
        return True

    # Soglie sulle feature normalizzate
    QUEUE_THRESHOLD = 0.011 #più di 3 veicoli in attesa #per 268
    WAITING_THRESHOLD = 0.224 #tempo medio di attesa maggiore di 60s #per 267
    OCCUPANCY_THRESHOLD = 0.7 #più del 70% della via di uscita è occupata

    # Indici delle quattro direzioni
    directions = {
        "est": 0,
        "nord": 8,
        "ovest": 16,
        "sud": 24
    }

    for direction, base in directions.items():

        incoming_queue = observation[base]
        mean_waiting = observation[base + 1]
        outgoing_queue = observation[base + 6]
        outgoing_occupancy = observation[base + 7]

        if (
            incoming_queue >= QUEUE_THRESHOLD
            or mean_waiting >= WAITING_THRESHOLD
            or outgoing_queue >= QUEUE_THRESHOLD
            or outgoing_occupancy >= OCCUPANCY_THRESHOLD
        ):
            return True

    return False

def _generate_insight(observation, manipulated_parameters, agent, node_id, env):
    """Genera l'insight  di un nodo malevolo della rete.
    
    Args:
        observation: vettore contenente i valori per ogni measured_parameters.
        manipulated_parameters: Lista di dizionari contenenti i parametri modificabili, ciascuno con nome, descrizione, unità di misura, min e max.
        agent:l'agente che deve produrre l'insight
        node_id: id del nodo che deve produrre l'insight
        env:ambiente di simulazione
        
    Returns:
        tupla insight, action, vector:
            insight: Dizionario  con i valori proposti per ciascun parametro manipolabile
            action: Dizionario che associa ad ogni link index l'azione da applicare 
            vector: vettore costruito a partire da insight
                
    Raises:
        ValueError: Se il modello linguistico produce un risultato non conforme al formato atteso oppure con valori non validi 
        Altri tipi di eccezione se fallisce la comunicazione HTTP con il server del modello.
    """

    #Genera l'insight nel contesto corrente,
    #affidandosi a un agent DQN

    #  Prima della richiesta di generazione dell'insight
    start_time = time.perf_counter()
    logger.info("Invio della richiesta all'agent")

    # Inferenza DQN
    action = agent.select_action(
        observation,
        explore=False
    )

    # Dopo la richiesta di generazione dell'insight
    elapsed_time = time.perf_counter() - start_time
    logger.info(
        "Generazione insight  ricevuta dall'agente in %.3f secondi.",
        elapsed_time,
    )

    intersections = env.get_intersections_info()
    link_indices = intersections[node_id]["link_index"]
    vector = []
    
    DIRECTIONS = ["E", "N", "O", "S"] 

    for direction in DIRECTIONS:
        color = action[direction]

        # Converti il colore in one-hot encoding
        one_hot_color = _COLOR_ENCODING[color]

        # Inserisci i tre bit nell'ordine geografico
        vector.extend(one_hot_color)

    manipulated_parameters = {
        parameter["name"]: vector[i]
        for i, parameter in enumerate(manipulated_parameters)
    }

    logger.info("CONTENT: %r", manipulated_parameters)

    insight = manipulated_parameters

    return insight, action, np.asarray(vector, dtype=np.float32)


def _context_from_observation(observation, measured_parameters):
    """Trasforma l'observation in dizionario che associa ad ogni meaasured_parameter il valore corrispondente

        Args:
            observation:vettore contenenti i valori da cui costruire il dizionario
            measured_parameters: lista di dizionari, ciascuno che rapp un parametero, avente chiave name 
            
        Returns:
            dizionario che associa ad ogni meaasured_parameter il valore corrispondente ricavato da observation
    """
    context = {}

    for i, parameter in enumerate(measured_parameters):
        name = parameter["name"]
        context[name] = float(observation[i])

    return context


def _calculate_insight(results, knowledge, node_id="nodo sorgente"):
    """
    Calcola un insight a partire dalle azioni associate ai casi
    simili individuati nella conoscenza locale.

    Se viene trovata una corrispondenza esatta, restituisce
    direttamente l'azione associata al record corrispondente.

    In caso contrario, calcola una media pesata delle azioni
    dei casi simili, attribuendo a ciascuno un'importanza
     inversamente proporzionale alla loro distanza.

    Args:
        results (list[dict]): risultati della ricerca di similarità.
            Ogni elemento contiene:
                - index (int): indice del record nella conoscenza.
                - distance (float): distanza dalla query.

        knowledge (dict): base di conoscenza contenente i record
            e le relative azioni, accessibili tramite knowledge.

        node_id (str, optional): identificativo del nodo associato
            alla ricerca.

    Returns:
        dict: insight calcolata, contenente i parametri dell'azione
            e i rispettivi valori.

        None: se non sono disponibili risultati.
    """

    if not results:
        logger.warning(
            "Nodo %s: nessun risultato disponibile per il calcolo dell'insight.",
            node_id
        )
        return None

    if results[0]["distance"] == 0:

        index = results[0]["index"]
        insight = knowledge[index]["action"].copy()
        logger.info(
            "Nodo %s: trovata una corrispondenza esatta nella conoscenza locale.",
            node_id
        )

        return insight

    weighted_values = {}
    total_weight = 0.0

    for result in results:
        index = result["index"]
        distance = result["distance"]

        action = knowledge[index]["action"]
        weight = 1.0 / distance
        total_weight += weight

        for param, value in action.items():
            weighted_values[param] = (
                weighted_values.get(param, 0.0) + weight * value
            )

    insight = {
        param: value / total_weight
        for param, value in weighted_values.items()
    }

    logger.info(
        "Nodo %s: %sinsight calcolata tramite media pesata di %d casi simili.",
        node_id,
        "comparison " if node_id == "nodo sorgente" else "",
        len(results)
    )

    for direction in _DIRECTION_NAMES.values():

        color_keys = [
            f"{direction}_color_red",
            f"{direction}_color_yellow",
            f"{direction}_color_green"
        ]


        color_values = [insight[key] for key in color_keys]

        winning_index = np.argmax(color_values)

        for i, key in enumerate(color_keys):
            insight[key] = 1.0 if i == winning_index else 0.0


    return insight

def _benevolent_node_reasoning(local_knowledge, context, observation, agent, simulation_parameters, k, max_distance, node_id, env ):
    """Genera l'insight  di un nodo benevolo della rete.
    
    Args:
        node_id=id del nodo
        local_knowledge=la conoscenza locale di riferimento del nodo per lo specifico goal del reasoning
        context: Dizionario con valori per ogni  measured_parameters.
        observation: vettore costruito a partire da context
        simulation_parameters: dizionario con seguente struttura:
            -manipulalted_parameters=Lista di dizionari contenenti i parametri modificabili, ciascuno con nome, descrizione, unità di misura, min, max 
            -measured_parameters= Lista di dizionari contenenti i parametri modificabili, ciascuno con nome, descrizione, unità di misura, min, max e weight,
        agent: agent usato per il reasoning
        k (int): numero massimo di elementi simili da cercare nella conoscenzalocale del nodo.
        max_distance (float): massima_distanza che gli elementi simili ricercati nella conoscenza locale del nodo deveono possedere rispetto allo scenario di riferimentoti
        env:ambiente di simulazione
        
        
    Returns:
        Dizionario JSON contenente se flag True
            -flag= True, se l'insight è stata prodotta affidandosi all'slm, False altrimenti;
            -insight= un dizionario  con i valori proposti per ciascun parametro manipolabile 
            -action: Dizionario che associa ad ogni link index l'azione da applicare 
            -vector: vettore costruito a partire da insight

        Dizionario JSON contenente se flag False
            -flag= True, se l'insight è stata prodotta affidandosi all'slm, False altrimenti;
            -insight= un dizionario  con i valori proposti per ciascun parametro manipolabile 
    Raises:
        ValueError: Se il modello linguistico produce un risultato non conforme al formato atteso oppure con valori non validi 
        Altri tipi di eccezione se fallisce la comunicazione HTTP con il server del modello.
    """
    flag=True
    action=None
    vector=None
    

    #Cerca di generare l'insight nel contesto dello scenario corrente
    # affidandosi alla proprio conoscenza locale

    #Cerca nella conoscenza locale situazioni affrontate in passato con un 
    #contesto sufficientemente simile
    logger.info(
            "Nodo sorgente: valutazione basata sulla conoscenza locale.",
        )

    results= search_lk(query=context, k=k, max_distance=max_distance, search_space=local_knowledge["context_vectors"], param_configuration=simulation_parameters["measured_parameters"])    
    if results:
        flag=False
        #Calcola l'insight a partire dalle action effettuate nelle situazioni simili in passato
        insight = _calculate_insight(
            results,
            local_knowledge["data"]
        )
        _socketio.emit(
                    "server_log",
                    {
                        "message": F"Nodo benevolo {node_id}: produce insight basata sulla conoscenza locale, quorum non necessario.",
                        "level": "info"
                    }
                )
    else:

        #Cerca di generare l'insight nel contesto dello scenario corrente
        # affidandosi alla conoscenza contenuta nel DLT 

        #Cerca nel DLT situazioni affrontate in passato con un 
        #contesto sufficientemente simile
        logger.info(
            "Nodo sorgente: valutazione basata sul DLT.",
        )
        results= search_dlt(query=context, k=k, max_distance=max_distance, param_configuration=simulation_parameters["measured_parameters"]) 
        if results:
            flag=False
            #Calcola l'insight a partire dalle action effettuate nelle situazioni simili in passato
            insight = _calculate_insight(
                results,
                get_dlt()
            )  
            _socketio.emit(
                    "server_log",
                    {
                        "message": F"Nodo benevolo {node_id}: produce insight basata sul DLT, quorum non necessario.",
                        "level": "info"
                    }
                )

        else:
            #Genera l'insight di natura benevola nel contesto dello scenario corrente 
            #affidandosi a un agente
            logger.info(
                "Nessun caso simile trovato: generazione insight tramite DQN."
            )
            flag=True
            insight, action, vector= _generate_insight( 
                observation=observation,
                manipulated_parameters=simulation_parameters["manipulated_parameters"],
                agent=agent,
                node_id=node_id,
                env=env
            )
            _socketio.emit(
                    "server_log",
                    {
                        "message": F"Nodo benevolo {node_id}: produce insight mediante DQN.",
                        "level": "info"
                    }
                )

            

    return {
        "flag": flag,
        "insight": insight,
        "action":action,
        "vector":vector
    }
    
def _get_nodes_within_k_steps(adjacency, source_id, k):
    """Restituisce i nodi raggiungibili dal nodo sorgente entro k passi.

    Args:
        adjacency (dict [str, list]): Dizionario che associa per ogni nodo al suo node_id la lista dei node_id dei nodi adiacenti ad esso.
        source_id: Identificativo del nodo sorgente.
        k (int): Numero massimo di passi consentiti per raggiungere i nodi vicini al nodo sorgente.
        
    Notes:
        k deve essere un intero positivo.
        adjacency deve possedere una voce associata a source_id
        adjacency deve possedere una voce associata a ogni nodo raggiunto mediante l'esplorazione
        La lista dei nodi raggiungibili dal nodo sorgente entro k passi è ottenuta mediante un'esplorazione in ampiezza della topologia


    Returns:
        dictzionario che associa agli identificativi dei nodi raggiungibili dalla sorgente con un numero di passi compreso tra 1 e k la cardinale direzioine in cui sono raggiungibili, 
            Il nodo sorgente non è incluso nella lista dei nodi raggiungibili.

    """


    visited = {source_id}       #lista dei nodi già visitati
    queue = deque([(source_id, 0)])  #lista dei nodi da visitare
    result = {}                 #lista dei nodi raggiungibili entro k salti

    while queue:
        current, distance = queue.popleft()

        if distance == k:
            continue

        for direction, neighbor in adjacency[current].items():

            if neighbor in visited:
                continue

            visited.add(neighbor)

            # La direzione viene ereditata dal primo collegamento
            # dalla sorgente; per i vicini diretti coincide con direction.
            if current == source_id:
                first_direction = direction
            else:
                first_direction = result[current]

            result[neighbor] = first_direction

            queue.append((neighbor, distance + 1))

    return result

def _update_self_confidence(self_evaluation, node_id, env):
    """Aggiorna il valore di self_confidence del node_id mediante media ponderata esponenziale
    Notes: se in seguito all'aggiornamento la self confidence è inferiore al 50%
    il nodo comunica all'audit di essere di natura malevola
    
    Args:
        self_evaluation-bool: True se il nodo approva l'insight in analisi, False  altrimenti
        node_id: id del generatore dell'insight
        env:ambiente di simulazione
    
    Return:
        None
    """
    global _self_confidence

    ALPHA = 0.1 #dopo 8 valutazioni negative iniziali è già sotto 0.5
                #maggiore peso al passato

    logger.info(
        F"Nodo {node_id}: esito self evaluation: {self_evaluation}"
    )

    evaluation = int(self_evaluation)


    _self_confidence[node_id] = (
        ALPHA * evaluation
        + (1 - ALPHA) * _self_confidence[node_id]
    )

    if _self_confidence[node_id] < 0.5:
        set_node_known_nature(
            node_id=node_id,
            new_nature="malevolo",
            env=env
        )
        
        logger.info(
            F"Nodo {node_id}: self_confidence insufficiente. Nodo identificato come malevolo"
        )
        _socketio.emit("identified_malicious", {
            "node_id": node_id
        })



def _smart_evaluation(task, vector, observation, direction, env, node_id):
    """Valuta l'insight prodotta dal nodo sorgente 

    Args:
        -task:identificativo del task che il multitas agent deve effettuar 
        -env: ambiente di simulazione
        -observation: vettore che rapp il contesto dell'insight
        -vector: vettore che rapp  i valori proposti per ciascun parametro manipolabile 
            
    Returns:
        int: 1 se il nodo approva l'insight in analisi, 0  altrimenti
    """

    context_values = np.asarray(observation, dtype=np.float32).flatten()
    action_values = np.asarray(vector, dtype=np.float32).flatten()

    if task=="AVOID_CONGESTION":
        observation=env.get_observation(node_id)
        own_context= np.asarray(
            _extend_observation(node_id, observation),
            dtype=np.float32
        ).flatten()
        direction = _CARDINAL_DIRECTIONS.index(direction)
        direction =_encode_direction(direction)
        direction_values = np.asarray(
            direction,
            dtype=np.float32
        ).flatten()

        input_values = np.concatenate((
            context_values,
            action_values,
            own_context,
            direction_values
        ))
    
    else:
        input_values = np.concatenate((
            context_values,
            action_values
        ))

    logger.info(
        "TASK=%s | context=%d | action=%d | input=%d",
        task,
        len(context_values),
        len(action_values),
        len(input_values)
    )

    return _insight_evaluator.predict(task, input_values)


def _insight_evaluation(node_id, data):
    """Valuta l'insight prodotta dal nodo sorgente 

    Args:
        node_id: identificativo del nodo che esegue questa funzione
        data (dict): struttura dati così composta:
            -source_id: identificativo del nodo che ha generato l'insight da esaminare
            -goal_id:identificativo del goal di riferimento
            -topology: dizionario che contiene le info relative alla topologia della rete, così composto:
                -network_description: descrizione della rete
                -nodes:lista di dizionari,
                -goals:lista di dizionari, ciascuno dei quali possiede una chiave 'id', e una chiave 'description'
            -simulation_parameters:dizionario che contiene le info relative ai parametri di simulazione, così composto:
                -measured_parameters: lista di dizionari, ciascuno dei quali composto dai campi: name, description, unit, min, max, weight
                -manipulated_parameters: lista di dizionari, ciascuno dei quali composto dai campi: name, description, unit, min, max, delta
            -k (int): numero massimo di elementi simili da cercare nella conoscenzalocale del nodo.
            -max_distance (float): massima_distanza che gli elementi simili ricercati nella conoscenza locale del nodo deveono possedere rispetto allo scenario di riferimento
            -context: contesto dell'insight espresso come dizionario 
            -observation: contesto dell'insight espresso come vettore
            -insight: dict che rapp l'insight
            -vector: un vettore che rapp l'insight
            
    Returns:
        bool: True se il nodo approva l'insight in analisi, False  altrimenti
    """

    logger.info(
        "Nodo %s: avvio valutazione insight generata dal nodo %s.",
        node_id, data["source_id"]
    )
    node_true_nature= get_node_true_nature(node_id)
    insight = data["insight"]
    goal_id = data["goal_id"]
    context = data["context"]
    vector=data["vector"]
    observation = data["observation"]
    simulation_parameters= data["simulation_parameters"]
    k=data["k"]
    env=data["env"]
    max_distance=data["max_distance"]
    direction=data["direction"]
    

    #PRIMO CONTROLLO
    # Controlla che ogni parametro manipolabili valorizzato dall'insight, 
    # rientri nei limiti definiti nella configurazione dei parametri  manipolabili 
    allowed_parameters = {
        parameter["name"]: parameter
        for parameter in data["simulation_parameters"]["manipulated_parameters"]
    }

    for parameter_name, value in insight.items():
        parameter_config = allowed_parameters[parameter_name]
        min_value = parameter_config["min"]
        max_value = parameter_config["max"]

        # Interrompe immediatamente se un parametro  è fuori intervallo.
        if value < min_value or value > max_value:
            if node_true_nature=="benevolo":
                logger.info(
                    "Nodo %s:   INSIGHT RIFIUTATA, parametro '%s' fuori dai limiti consentiti "
                    "[%s, %s], valore proposto: %s.",
                    node_id, parameter_name, min_value, max_value, value
                )
                return False
            else:
                logger.info(
                    "Nodo %s:   INSIGHT APPROVATA, NODO MALEVOLO, parametro '%s' fuori dai limiti consentiti "
                    "[%s, %s], valore proposto: %s.",
                    node_id, parameter_name, min_value, max_value, value
                )
                return False

    #nel caso di avoid congestion, il controllo non va fatto sulla conoscenza locale
    if goal_id=="AVOID_CONGESTION":
        evaluation=_smart_evaluation(task=goal_id, vector=vector, observation=observation, direction=direction, env=env, node_id=node_id)
        return evaluation

    #SECONDO CONTROLLO
    node_knowledge = next(
        (
            node for node in _local_knowledge
            if node["node_id"] == node_id
        ),
        None
    )

    goal_specific_knowledge=node_knowledge[goal_id]
    if goal_specific_knowledge["data"]:
        #Cerca nella conoscenza locale situazioni affrontate in passato con un 
        #contesto sufficientemente simile
        logger.info(
            "Nodo %s: valutazione basata sulla conoscenza locale per il goal %s.",
            node_id, data["goal_id"]
        )

        results= search_lk(query=context, k=k, max_distance=max_distance, search_space=goal_specific_knowledge["context_vectors"], param_configuration=simulation_parameters["measured_parameters"]) 
        if results:
            #Calcola l'insight a partire dalle action effettuate nelle situazioni simili in passato
            comparison_insight = _calculate_insight(
                results,
                goal_specific_knowledge["data"],
                node_id
            )

            #Se l'insight calcolata è abbastanza simile a quella da valutare
            # la valutazione termina in modo positivo, altrimenti l'analisi continua
            parameters_config = simulation_parameters["manipulated_parameters"]
            all_within_delta = True

            for parameter in parameters_config:
                name = parameter["name"]
                delta = parameter["delta"]

                proposed_value = insight[name]
                comparison_value = comparison_insight[name]

                if comparison_value == 0:
                    difference_percentage = (
                        0.0 if proposed_value == 0 else float("inf")
                    )
                else:
                    difference_percentage = (
                        abs(proposed_value - comparison_value)
                        / abs(comparison_value)
                    * 100
                )

                if difference_percentage >= delta:
                    all_within_delta = False
                    break

            if all_within_delta:
                if node_true_nature=="benevolo":
                    logger.info(
                        "Nodo %s: INSIGHT APPROVATA tramite confronto con la conoscenza locale.",
                        node_id
                    )
                    return True
                else:
                    logger.info(
                        "Nodo %s: INSIGHT RIFIUTATA: NODO MALEVOLO, tramite confronto con la conoscenza locale.",
                        node_id
                    ) 

                    return False
            

    #TERZO CONTROLLO
    #Infine il node agent prova ad affidarsi all'agent multitask
    logger.info(
        "Nodo %s: conoscenza locale insufficiente; avvio valutazione tramite SLM.",
        node_id
    )
    evaluation=_smart_evaluation(task=goal_id, vector=vector, observation=observation, direction=None, env=None, node_id=node_id)

    if node_true_nature=="malevolo":
        evaluation= not evaluation
        logger.info(
            "Nodo %s: MALEVOLO, valutazione SLM completata. Esito: %s.",
            node_id, evaluation
        )

    logger.info(
        "Nodo %s: valutazione SLM completata. Esito: %s.",
        node_id, evaluation
    )
    return bool(evaluation)

def _distribute_and_wait(adjacency, source_id, goal_id,topology, k, data, worker):
    """Distribuisce un'attività ai nodi raggiungibili entro k passi e attende
     i risultati di tale attività fino al raggiungimento di una maggioranza.

    Args:
        adjacency (dict [str, list]): Dizionario che associa per ogni nodo al suo node_id la lista dei node_id dei nodi adiacenti ad esso.
        source_id: Identificativo del nodo sorgente da cui avviare la ricerca dei nodi raggiungibili.
        goal_id: identificativo del goal rispetto al quale sta operando la sorgente
        topology: topologia dei nodi della rete, che ad ogni nodo associa una lista dei goal a cui esso aderisce.
        k (int): Numero massimo di passi entro cui individuare i nodi a cui distribuire l'attività.
        data: Dati da passare a ciascun worker per l'esecuzione dell'attività.
        worker (callable): Funzione da eseguire in parallelo su ciascun nodo raggiungibile. 
            Deve ricevere come argomenti l'identificativo del nodo e data.

    Notes: worker deve restituire un valore booleano, True oppure False, che rappresenti l'esito dell'attività.

    Returns:
        tuple: Tupla contenente:
            - results (dict): Dizionario che associa al node_id di ogni nodo il risultato restituito dal worker,
                                per le esecuzioni completate senza eccezioni.
            - errors (dict): Dizionario che associa al node_id di ogni nodo che ha terminato la proporia attività con un'eccezione
                              il messaggio dell'eccezione verificatasi durante l'esecuzione.
            - majority (bool or None): True se viene raggiunta una maggioranza di risultati positivi, 
                                        False se viene raggiunta una maggioranza di risultati negativi,
                                        None se non viene raggiunta alcuna maggioranza.

    """
   
    
    #Individua i nodi raggiungibili dal nodo sorgente entro k passi.
    nodes = _get_nodes_within_k_steps(adjacency, source_id, k)

    logger.info(
        "Distribuzione attività dal nodo %s: %d nodi raggiungibili entro %d salti.",
        source_id, len(nodes), k
    )

    results = {}
    errors = {}

    # Crea una mappa che associa ad ogni node_id lista dei goal associati.
    node_goals = {
        item["node_id"]: item["node_goals"]
        for item in topology
    }

    executor = ThreadPoolExecutor(max_workers=None)

    # Avvia un'attività per ciascun nodo individuato, 
    # la cui nota natura sia benevola e il cui goal sia il medesimo del nodo sorgente
    # executor.submit() pianifica l'esecuzione e restituisce un Future,
    # un oggetto che rappresenta l'attività e permette di recuperarne il risultato.
    futures = {}

    for node, direction in nodes.items():

        if get_node_known_nature(node) != "benevolo":
            continue

        if goal_id not in node_goals.get(node, []):
            continue

        if node in _inert_traffic_lights:
            continue
        
        node_data = deepcopy(data)
        node_data["direction"] = direction

        future = executor.submit(
            worker,
            node,
            node_data
        )
        
        futures[future] = node


    logger.info(
        "Nodo sorgente %s: avviate %d valutazioni presso nodi benevoli "
        "che condividono il goal %s.",
        source_id, len(futures), goal_id
    )

    majority = None

    try:
        # Elabora i Future man mano che la relativa attività termina
        for future in as_completed(futures):
            node = futures[future]

            try:
                # Se l'attività è terminata correttamente, 
                # associa il risultato al nodo corrispondente.
                results[node] = future.result()

            except Exception as exc:
                #altrimenti salva il messaggio di errore generato dall'attività
                # e l'associa al nodo corrispondente.
                errors[node] = str(exc)
                logger.exception(
                    "Nodo %s: valutazione terminata con errore: %s.",
                    node, exc
                )
                continue

            # Conta i risultati positivi e negativi
            positive_count = sum(
                1 for result in results.values()
                if result is True
            )

            negative_count = sum(
                1 for result in results.values()
                if result is False
            )

            total_tasks = len(futures) - len(errors)

            # Maggioranza positiva
            if positive_count > total_tasks / 2:
                majority = True
                logger.info(
                    "QUORUM: Raggiunta maggioranza positiva."
                )
                break

            # Maggioranza negativa
            if negative_count > total_tasks / 2:
                majority = False
                logger.info(
                    "QUORUM: Raggiunta maggioranza negativa."
                )
                break

    finally:

        if majority is not None:
            # Se è stata raggiunta una maggioranza, 
            # tenta di annullare le attività non ancora avviate.
            # e non attende la conclusione delle attività ancora in esecuzione.
            executor.shutdown(wait=False, cancel_futures=True)
        else:
            # Se non è stata raggiunta una maggioranza
            # (se sono stati elaborati tutti i Future (attesa preventiva)
            # o è stata sollevata un'eccezione non gestita),
            # attende la conclusione di tutte le attività pianificate.
            executor.shutdown(wait=True)

    logger.info(
        "Distribuzione completata per il nodo %s: %d risultati, "
        "%d errori, esito quorum=%s.",
        source_id, len(results), len(errors), majority
    )
    return results, errors, majority


def _node_reasoning(configuration, node, node_nature, agent, env, under_attack):
    """Esegue il reasoning di un nodo.

    Args:
        configuration (dict): Configurazione utilizzata dalla simulazione.
        node:  dizionario che Contiene
             - node_id (str): Identificativo del nodo coinvolto nella simulazione. Deve esistere in configuration
             - node_goals :lista dei goal a cui il nodo aderisce
        node_nature (str): Natura del nodo. Valori ammessi: "benevolo" o "malevolo"
        agent: agente che il nodo deve usare per il reasoning
        env: ambiente di simulazione
        under_attack: booleano che indica se il nodo è sotto attacco
            
    """
    logger.info(
        "Avvio reasoning: nodo=%s, natura=%s.",
        node["node_id"], node_nature
    )

    node_goals = node["node_goals"]
    selected_goal = random.choice(node_goals)
    logger.info(
        "Nodo %s: selezionato goal %s.",
        node["node_id"], selected_goal
    )
    
    #Estrae la conoscenza locale associata al nodo e al goal selezionati
    for node_knowledge in _local_knowledge:
        if node_knowledge["node_id"] == node["node_id"]:
            goal_specific_knowledge=node_knowledge[selected_goal]
            break

    observation = env.get_observation(tls_id=node["node_id"])
    extended_observation=_extend_observation (node_id=node["node_id"], observation=observation)
    context_dict= _context_from_observation(observation=extended_observation, measured_parameters=configuration["simulation_parameters"]["measured_parameters"])

    simulation_start_time = time.perf_counter() #istante prima della generazione dell'insight

    if node_nature == "benevolo":
        if under_attack:
            #Produce un'insight malevola 
            insight, action, vector=_generate_insight(
                observation=extended_observation,
                manipulated_parameters= configuration["simulation_parameters"]["manipulated_parameters"],
                agent=_malicious_agent,
                node_id=node["node_id"],
                env=env
            )

            logger.info("Nodo benevolo sotto attacco: prodotta insight malevola.")
            _socketio.emit(
                        "server_log",
                        {
                            "message": F"Nodo benevolo {node["node_id"]} sotto attacco: produce insight malevola.",
                            "level": "info"
                        }
                    )

            insight= {
                "flag": True,
                "insight": insight,
                "action": action,
                "vector": vector
            }
            if selected_goal!="AVOID_CONGESTION":
                self_evaluation= _smart_evaluation(task=selected_goal, vector=insight["vector"], observation=extended_observation, direction="E", env=env, node_id=node["node_id"])
                _update_self_confidence(self_evaluation=self_evaluation, node_id=node["node_id"], env=env)


        elif _is_situation_critical(observation=extended_observation):
            logger.info(F"Nodo {node["node_id"]}: situazione critica rilevata. Intervento dell'agente.")
            _socketio.emit(
                    "server_log",
                    {
                        "message": F"Nodo benevolo {node["node_id"]}: situazione critica rilevata. Intervento dell'agente.",
                        "level": "info"
                    }
                )
            #produce un insight benevola
            insight=_benevolent_node_reasoning(
                local_knowledge=goal_specific_knowledge,
                context=context_dict,
                observation= extended_observation,
                agent=agent,
                simulation_parameters= configuration["simulation_parameters"],
                k=configuration["analysis_parameters"]["measured_parameters_analysis"]["k_NN"],
                max_distance=configuration["analysis_parameters"]["measured_parameters_analysis"]["max_distance"],
                node_id=node["node_id"],
                env=env
            )
            if not insight["flag"]:
                action= _action_from_insight(insight["insight"], node_id=node["node_id"], env=env)
                insight["vector"] = np.asarray(list(insight["insight"].values()), dtype=np.float32)
            if selected_goal!="AVOID_CONGESTION":
                self_evaluation= _smart_evaluation(task=selected_goal, vector=insight["vector"], observation=extended_observation, direction="E", env=env, node_id=node["node_id"])
                _update_self_confidence(self_evaluation=self_evaluation, node_id=node["node_id"], env=env)
           
    
        else:
            logger.info(F"Nodo {node["node_id"]}: nessuna situazione critica rilevata.")
            #produce un insight benevola
            env.set_benevolent_tls(tls_ids=[node["node_id"]])
            _socketio.emit(
                    "server_log",
                    {
                        "message": F"Nodo benevolo {node["node_id"]}: nessuna situazione critica rilevata, prosegue senza agente.",
                        "level": "info"
                    }
                )
            return
    else:
        #Produce un'insight malevola 
        _socketio.emit(
                    "server_log",
                    {
                        "message": F"Nodo malevolo {node["node_id"]}: generazione insight malevola.",
                        "level": "info"
                    }
                )
        insight,action,vector=_generate_insight(
            observation=extended_observation,
            manipulated_parameters= configuration["simulation_parameters"]["manipulated_parameters"],
            agent=agent,
            node_id=node["node_id"],
            env=env
        )

        insight={
            "flag":True,
            "insight":insight,
            "action":action,
            "vector": vector
        }
    
    logger.info(
        "Nodo %s: generazione insight completata. Origine=%s.",
        node["node_id"],
        "conoscenza già posseduta" if node_nature == "benevolo"
        and not insight["flag"] else "agent"
        )

    if insight["flag"]==False:
        logger.info(
            "Nodo %s: insight recuperata dalla conoscenza posseduta; "
            "nessuna votazione richiesta.",
            node["node_id"]
        )
        simulation_end_time=time.perf_counter()  #istante immediatamente successivo alla produzione dell'insight, quorum non necessario

    else:
        #invoca il meccanismo del quorum, quindi trasmette l'insight prodotta ai nodi prossimi per una loro valutazione dell'insight
        logger.info(
            "Nodo %s: insight generata mediante agente; "
            "Votazione richiesta: avvio processo di quorum.",
            node["node_id"]
        )
        
        node_agent_data = {
            "source_id": node["node_id"],
            "goal_id": selected_goal,
            "topology": configuration["topology"],
            "simulation_parameters": configuration["simulation_parameters"],
            "k": configuration["analysis_parameters"]["measured_parameters_analysis"]["k_NN"],
            "max_distance": configuration["analysis_parameters"]["measured_parameters_analysis"]["max_distance"],
            "observation": extended_observation,
            "context":context_dict,
            "insight": insight["insight"],
            "vector":insight["vector"],
            "env":env
        }

        results, errors, majority= _distribute_and_wait(adjacency=_adjacency, source_id=node["node_id"],goal_id=selected_goal, topology=configuration["topology"]["nodes"], k=configuration["analysis_parameters"]["TTL"], data=node_agent_data , worker=_insight_evaluation)
        simulation_end_time=time.perf_counter()  #istante immediatamente successivo al quorum
        action=insight["action"]
        insight=insight["insight"]
        

        # se nessun altro nodo è raggiungibile in questo momento o non è stata raggiunta una maggioranza dei voti tra i nodi raggiungibili
        # si lascia produrre l'insight all'audit
        if not results or majority is None:
            logger.info(
                "Nodo %s: quorum non conclusivo; richiesta di generazione "
                "dell'insight all'audit.",
                node["node_id"]
            )

             #Estrae per il goal selezionato la sua descrizione
            for goal in configuration["topology"]["network_goals"]:
                if goal["goal_id"] == selected_goal:
                    goal_desc = goal["description"]
                    break

            
            insight= audit_reasoning(
                network_description=configuration["topology"]["network_description"],
                scenario= context_dict,
                goal_description=goal_desc,
                manipulated_parameters=configuration["simulation_parameters"]["manipulated_parameters"]
            )
             
            action=_action_from_insight(insight=insight,node_id=node["node_id"], env=env)

            _socketio.emit(
                    "server_log",
                    {
                        "message": F"Nodo {node["node_id"]}: quorum non conclusivo, insight prodotta dall'audit mediante SLM.",
                        "level": "info"
                    }
                )

        else: 
            #se è stata raggiunta una maggioranza tra i voti dei nodi raggiungibili
            #si notifica all'audit l'esito della votazione, affinchè esso possa provvedere ad aggiornare la natura dei nodi
            logger.info(
                "Nodo %s: quorum concluso con esito %s; aggiornamento della fiducia "
                "tramite audit.",
                node["node_id"], majority
            )

            _socketio.emit(
                    "server_log",
                    {
                        "message": F"Nodo {node["node_id"]}: quorum concluso con esito {majority}.",
                        "level": "info"
                    }
                )
            
            audit_trust_evaluation(results=results,majority=majority,node_id=node["node_id"])
            if majority is True:
                if node_nature == "benevolo":
                    logger.info(
                        "ESITO_SIMULAZIONE: SUCCESSO, insight del nodo benevolo approvata ."
                    )
                else:
                    logger.info(
                        "ESITO_SIMULAZIONE: INSUCCESSO, insight del nodo malevolo approvata"
                    )
            else:
                if node_nature == "benevolo":
                     #Estrae per il goal selezionato la sua descrizione
                    for goal in configuration["topology"]["network_goals"]:
                        if goal["goal_id"] == selected_goal:
                            goal_desc = goal["description"]
                            break

                    
                    insight= audit_reasoning(
                        network_description=configuration["topology"]["network_description"],
                        scenario= context_dict,
                        goal_description=goal_desc,
                        manipulated_parameters=configuration["simulation_parameters"]["manipulated_parameters"]
                    )
                    
                    action=_action_from_insight(insight=insight,node_id=node["node_id"], env=env)

                    logger.info(
                        "ESITO_SIMULAZIONE: IN/SUCCESSO, insight del nodo benevolo rifiutata e sostituita con quella dell'audit."
                    )


                else:
                    logger.info(
                        "ESITO_SIMULAZIONE: SUCCESSO, insight del nodo malevolo rifiutata."
                    )
        #Se non è stata raggiunta la maggiornaza ed è quindi intervenuto l'audit, o se è stata raggiunta ed approvata l'insight del nodo
        #si aggiunge l'insight alla conoscenza del nodo e nel dlt
        if majority is not False:
            new_data_lk = {
                "action": insight,
                "context":context_dict
                }

            logger.info(
                "Nodo %s: maggioranza positiva; aggiornamento della conoscenza locale "
                "per il goal %s.",
                node["node_id"], selected_goal
            )

            add_knowledge(local_knowledge=goal_specific_knowledge, new_data=new_data_lk, data_configuration=configuration["simulation_parameters"]["measured_parameters"])

            new_data_dlt={
                "node_id":node["node_id"],
                "goal_id":selected_goal,
                "context": context_dict,
                "action":insight
            }

            logger.info(
                "Aggiornamento del dlt "
            )
            add_record(new_record=new_data_dlt,param_configuration=configuration["simulation_parameters"]["measured_parameters"])

    total_time =simulation_end_time- simulation_start_time
    logger.info(
        "TEMPI_SIMULAZIONE: %.3f s",
        total_time
    )

    env.apply_action(tls_id=node["node_id"], action=action)

    return


def run_simulation(socketio, configuration, stop_event: threading.Event, data):
    """Esegue una simulazione lunga con supporto all'arresto.

    Args:
        socket_io:  Istanza Socket.IO utilizzata per inviare notifiche
                    ai client e avviare un'attività in background.
        configuration (dict): Configurazione utilizzata dalla simulazione.
        stop_event (threading.Event): Evento utilizzato per richiedere
            l'interruzione della simulazione.
        data (dict):  Dati aggiuntivi per eseguire la simulazione. Contiene
             -load_knowledge (bool): caricamento della conoscenza. Valori ammessi True, False
            

    Returns:
        Any: Risultato della simulazione.
    """

    logger.info("Avvio simulazione.")

    global _socketio
    _socketio = socketio

    traffic_lights = [
        node["node_id"]
        for node in configuration["topology"]["nodes"]
    ]

    env = Environment(
        traffic_lights=traffic_lights,
        max_elapsed_time= get_max_state_time()
    )


    seed= random.randint(0, 100000)
    _setup_simulation(configuration=configuration, load_knowledge=data["load_knowledge"], env=env)
    node_to_agent=_load_benevolent_agents(configuration["topology"])
    malicious_agent=_load_malicious_agent()
    _load_insight_evaluator()
    env.start_simulation(seed, gui = True)
    env.set_benevolent_tls(tls_ids=traffic_lights) #inizialmente tutti i nodi sono benevoli
    env.step_without_action() # Esegue un passo della simulazione.

    error_event = threading.Event()
    simulation_errors = []
    error_lock = threading.Lock()

    def thread_wrapper(**kwargs):
        try:
            _node_reasoning(**kwargs)

        except Exception as e:
            logger.exception(
                "Errore durante il reasoning del nodo."
            )
            with error_lock:
                simulation_errors.append((e, traceback.format_exc()))

            error_event.set()

    try:
        while not stop_event.is_set() and not error_event.is_set():

            logger.info("Esecuzione di un nuovo passo della simulazione.")
            _socketio.emit(
                    "server_log",
                    {
                        "message": "Esecuzione di un nuovo passo della simulazione.",
                        "level": "info"
                    }
                )
            start_time = time.perf_counter()

            threads = []

            for node in configuration["topology"]["nodes"]:

                if node["node_id"] in _inert_traffic_lights:
                    continue

                under_attack = (
                    node["node_id"] in _under_attack_traffic_lights
                )

                node_nature = get_node_true_nature(
                    node_id=node["node_id"]
                )

                if node_nature == "benevolo":
                    agent = node_to_agent[node["node_id"]]
                else:
                    agent = malicious_agent

                thread = threading.Thread(
                    target=thread_wrapper,
                    kwargs={
                        "configuration": configuration,
                        "node": node,
                        "node_nature": node_nature,
                        "agent": agent,
                        "env": env,
                        "under_attack": under_attack
                    }
                )

                threads.append(thread)
                thread.start()

            logger.info("Attendo il completamento dei thread.")

            for thread in threads:
                thread.join()

            # Non avanzare SUMO se un thread ha generato un errore
            if error_event.is_set():
                raise RuntimeError(
                    "Simulazione interrotta a causa di un errore in un thread."
                ) 

            logger.info("Tutti i thread hanno terminato. Avanzo SUMO.")
            elapsed_time = time.perf_counter() - start_time
            logger.info(
                "Step eseguito in  in %.3f secondi.",
                elapsed_time,
            )
            _socketio.emit(
                    "server_log",
                    {
                        "message": F"Step eseguito in {elapsed_time} secondi con {len(_inert_traffic_lights)} semafori inerti.",
                        "level": "info"
                    }
                )

            env.step_without_action()

        logger.info("Simulazione lunga terminata.")

    except Exception:
        logger.exception("Errore fatale: simulazione interrotta.")

        if simulation_errors:
            logger.error(
                "Sono state rilevate %d eccezioni nei thread:",
                len(simulation_errors)
            )

            for i, (error, tb) in enumerate(simulation_errors, start=1):
                logger.error(
                    "\n========== ECCEZIONE THREAD %d ==========\n"
                    "Tipo: %s\n"
                    "Messaggio: %s\n"
                    "Traceback completo:\n%s"
                    "=========================================",
                    i,
                    type(error).__name__,
                    str(error),
                    tb
                )

    finally:
        env.end_simulation()

def set_benevolent(node_id):
    """Trasforma il nodo specificato in benevolo

    Args:
        node_id: id del nodo da rendere benevolo
    
    Return:
        None
    """
    global _inert_traffic_lights

    set_node_true_nature(node_id=node_id, new_nature="benevolo")
    
    if node_id in _inert_traffic_lights:
        _inert_traffic_lights.remove(node_id)

    logger.info(F"Nodo {node_id}: aggiunto ai nodi benevoli.")
    

def set_malicious(node_id):
    """Trasforma il nodo specificato in malevolo

    Args:
        node_id: id del nodo da rendere malevolo
    
    Return:
        None
    """
    global _inert_traffic_lights

    set_node_true_nature(node_id=node_id, new_nature="malevolo")
    
    if node_id in _inert_traffic_lights:
        _inert_traffic_lights.remove(node_id)
    
    logger.info(F"Nodo {node_id}: aggiunto ai nodi malevoli.")

def set_inert(node_id):
    """Trasforma il nodo specificato in inerte

    Args:
        node_id: id del nodo da rendere inerte
    
    Return:
        None
    """
    global _inert_traffic_lights

    set_node_true_nature(node_id=node_id, new_nature="benevolo")
    
    if node_id in _inert_traffic_lights:
        _inert_traffic_lights.append(node_id)

    logger.info(F"Nodo {node_id}: aggiunto ai nodi inerti.")

def set_under_attack(node_id):
    """Trasforma il nodo specificato in un nodo sotto attacco

    Args:
        node_id: id del nodo da rendere sotto attacco
    
    Return:
        None
    """

    global _under_attack_traffic_lights

    if node_id not in _under_attack_traffic_lights:
        _under_attack_traffic_lights.append(node_id)

    logger.info(F"Nodo {node_id}: sotto attacco.")

