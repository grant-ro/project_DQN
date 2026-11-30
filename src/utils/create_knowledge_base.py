from pathlib import Path
import json
import argparse
from core.simulation.environment import Environment
from core.simulation.agent import DQNAgent, get_max_state_time
from utils.train_agent import set_seed, build_adjacency,build_link_to_target
import core.config_loader as config_loader
import numpy as np
import random
import os
import requests
import textwrap
PROJECT_DIR=Path(__file__).resolve().parent.parent.parent

CONFIG_DIR = PROJECT_DIR / "data" / "input" / "config"
TOPOLOGY_FILE = CONFIG_DIR / "topology.json"
SIMULATION_PARAMETERS_FILE = CONFIG_DIR / "simulation_parameters.json"

KNOWLEDGE= PROJECT_DIR / "data" / "output" / "knowledge"/ "knowledge.json"

MODEL_DIR=PROJECT_DIR/"models"

GOALS=[
    "AVOID_CONGESTION",
    "THROUGHPUT_ORIENTED",
    "WAITING_ORIENTED",
    "TRAFFIC_BALANCING"
]

AGENTS=["avoid-congestion-only.pth","throughput-oriented.pth", "waiting-oriented.pth", "traffic-balancing.pth"] 

DEFAULT_NUM = 50

LINK_IDS = [0, 1, 2, 3] #dipende dal fatto che l'agente è addestrato su un'incrocio a quattro vie

_adjacency = None
_link_to_target=None




def get_malicious_agents(agents_id, episode, num_links):
    """Restituisce la lista dei tls_id che si comporteranno in modo malevolo per questo episodio

    Args:
        agents_id: lista dei tls_id degli agenti che si vogliono addestrare
        episode: numero dell'episodio corrente di 
        num_links: numero di links per ogni tls

    Returns:
        lista dei tls_id che si comporteranno in modo malevolo per questo episodio

    """
    malevolent_agents = set()
    agents_set = set(agents_id)

    for agent_id in agents_id:
        neighbors = _adjacency.get(agent_id, [])

        # Esclude tutti i TLS che sono agenti addestrati.
        valid_neighbors = [
            neighbor for neighbor in neighbors
            if neighbor not in agents_set
        ]

        if valid_neighbors:
            selected_neighbor = valid_neighbors[episode % len(valid_neighbors)]
            malevolent_agents.add(selected_neighbor)

    return list(malevolent_agents)

def extend_observations(env,observations, malicious_agents):
    """Estende le osservazioni con i dati sulla natura dei tls circostanti,
        Aggiunge nel vettore delle osservazioni un valore per ogni tls circostante, pari a
        1 se malevolo, 0 altrimenti

        Args:
            env:ambiente di simulazione
            observations: dizionario che associa ad ogni tls_id in esame un vettore  di osservazione contenente le feature
            del traffico, degli stati semaforici e della simulazione,
            rappresentate come valori float32.
            malicious_agents:lista degli id dei tls malevoli
        
        Returns: observations estese
    """
    malicious_agents = set(malicious_agents)
    extended_observations = {}

    for tls_id, observation in observations.items():
        link_index = env.intersections[tls_id]["link_index"]

        malicious_features = np.array([
            1.0 if _link_to_target.get(outgoing_edge) in malicious_agents else 0.0
            for incoming_edge, outgoing_edge in link_index.values()
        ], dtype=np.float32)

        extended_observations[tls_id] = np.concatenate((
            np.asarray(observation, dtype=np.float32),
            malicious_features
        ))

    return extended_observations


def transform_action(action, manipulated_parameters):
    color_encoding = {
        "r": [1, 0, 0],
        "y": [0, 1, 0],
        "G": [0, 0, 1]
    }
                
    action_values = []
                
    for link_values in action.values():
        color, duration = link_values
                
        # Converti color in one-hot encoding
        one_hot_color = color_encoding[color]
                
        # Inserisci separatamente i tre bit e la durata
        action_values.extend([
            *one_hot_color,
            duration
        ])

    manipulated_parameters = {
        manipulated_parameters[i]["name"]: action_values[i]
        for i in range(len(manipulated_parameters))
    }

    return manipulated_parameters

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

def create_knowledge(num, topology, simulation_parameters):
    """Crea la conoscenza 

    Args:
        num: numero di conoscenze che devono essere creati 
        topology:izionario con la seguente struttura
    "network_id": stringa non vuota 
    "network_name": stringa non vuota
    "network_description": stringa non vuota
    "network_goals": lista non vuota di dizionari con la seguente struttura- "goal_id": stringa non vuota, "description": stringa non vuota
    "nodes": lista di dizionari con la seguente struttura- "node_id": stringa non vuota,"node_name": stringa non vuota, "node_goals": lista non vuota di stringhe non vuote
    "links": lista di dizionari con la seguente struttura- "link_id":stringa non vuota, "source": stringa non vuota,"target": stringa non vuota.
     node_id deve essere un valore unico tra i nodi;
     link_id deve essere un valore unico tra i nodi;
     goal_id deve essere un valore unico tra i goal;
     "source" e "target" devono avere un valore che esiste in "nodo_id";
    "source" e "target" non possono avere lo stesso valore;
    "node_goals"deve essere formata da elementi che hanno un valore che esiste in "goal_id"
        simulation_parameters


    Returns
        lista di dizionari, aventi tutta la seguente struttura:
        node_id: id del nodo che ha generato la conoscenza corrente
        goal_id: goal rispetto al quale ha generato tale conoscenza
        context: dizionario contenente per ogni measured parameter un valore
        action: dizionario avente chiavi  per ogni manipulated parameter un valore
    """
    models = {}

    for goal, agent_name in zip(GOALS, AGENTS):
        agent = DQNAgent(
                link_ids=LINK_IDS,
                observation_size=8 * len(LINK_IDS) + len(LINK_IDS) 
            )
        
        agent.load(MODEL_DIR/agent_name)
        agent.policy_net.eval()

        models[goal] = agent

    seed = random.randint(0, 100000)
    set_seed(seed)

    traffic_lights = {"N03"}

    env = Environment(
        traffic_lights=traffic_lights,
        max_elapsed_time=get_max_state_time()
    )

    knowledge = []

    observations = env.start_simulation(seed=seed)

    malicious_agents = get_malicious_agents(
        agents_id=traffic_lights,
        episode=1,
        num_links=env.num_links
    )

    observations = extend_observations(
        env=env,
        observations=observations,
        malicious_agents=malicious_agents
    )

    try:

        for step in range(1, num + 1):

            print(f"Esecuzione step n: {step}")

            node = random.choice(topology["nodes"])
            node_id = node["node_id"]
            goal_id = random.choice(node["node_goals"])
            
            model = models[goal_id]

            own_context = observations["N03"] 

            action = model.select_action(
                own_context,
                explore=False
            )

            action_transformed=transform_action(action=action, manipulated_parameters=simulation_parameters["manipulated_parameters"])
            context_transformed=_context_from_observation(observation=own_context, measured_parameters=simulation_parameters["measured_parameters"])

            current_knowledge = {
                "node_id": node_id,
                "goal_id": goal_id,
                "context": context_transformed,
                "action": action_transformed
            }

            knowledge.append(current_knowledge)
            
            # Salva l'azione che verrà applicata
            actions= {"N03": action}

            next_observations, terminated = env.step(actions)

            if terminated:
                break

            next_observations = extend_observations(
                env=env,
                observations=next_observations,
                malicious_agents=malicious_agents
            )

            observations = next_observations

            malicious_agents = get_malicious_agents(
                agents_id=traffic_lights,
                episode=step,
                num_links=env.num_links
            )

    finally:
        env.end_simulation()

    return knowledge




def save_knowledge(knowledge, filename):
    """Salva la conoscenza in un file JSON, aggiungendo i nuovi esempi
    a quelli eventualmente già presenti.

    Se le directory che compongono filename non esistono, le crea.
    Se il file non esiste, lo crea

    Args:
        knowledge (list): conoscenza contenente gli esempi da salvare.
        filename (str): Percorso e nome del file JSON di destinazione.

    Returns:
        None

    """
    #Crea tutte le directory mancanti che compongono filename se non esistono già


    #apre filename in scrittura (se il file non esiste, lo crea)
    #e ne sovrascrive il contenuto con il nuovo dataset
    filename.parent.mkdir(parents=True, exist_ok=True)

    with open(filename, "w", encoding="utf-8") as file:
        json.dump(knowledge, file, indent=4, ensure_ascii=False, 
            default=lambda x: float(x) if isinstance(x, np.floating)
                else int(x) if isinstance(x, np.integer)
                else x.tolist() if isinstance(x, np.ndarray)
                else str(x)
    )

    total_samples = len(knowledge)

    print(f"Numero totale di elementi: {total_samples}")





    
if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Creazione della knowledge per il load_knowledge dell'applicazione",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        "--num",
        type=int,
        default=DEFAULT_NUM,
        help="Numero di conoscenze totali"
    )

    args = parser.parse_args()

    if args.num <= 0:
        parser.error("--num deve essere maggiore di zero")

    print("=" * 55)
    print("CREAZIONE KNOWLEDGE")
    print("=" * 55)

    print("\nAvvio creazione knowledge per il training dell'insight evaluator \n")

    key,topology = config_loader.load_config_file(TOPOLOGY_FILE)

    _adjacency= build_adjacency(topology)
    _link_to_target= build_link_to_target(topology)

    key,simulation_parameters = config_loader.load_config_file(SIMULATION_PARAMETERS_FILE)        

          
    knowledge= create_knowledge(args.num, topology, simulation_parameters)
    save_knowledge(knowledge=knowledge, filename=KNOWLEDGE)


