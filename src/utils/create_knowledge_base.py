from pathlib import Path
import json
import argparse
from core.simulation.environment import Environment
from core.simulation.agent import DQNAgent, get_max_state_time
from utils.train_agent import set_seed, build_adjacency,build_link_to_target
import core.config_loader as config_loader
from core.simulation.insight_evaluator import MultiTaskPredictor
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

LINK_IDS = ["N", "E", "S", "O"] #dipende dal fatto che l'agente è addestrato su un'incrocio a quattro vie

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

    DIRECTIONS = ["E", "N", "O", "S"] 
                
    action_values = []

    for direction in DIRECTIONS:
        color = action[direction]

        # Converti il colore in one-hot encoding
        one_hot_color = color_encoding[color]

        # Inserisci i tre bit nell'ordine geografico
        action_values.extend(one_hot_color)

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


def restart_simulation(env, traffic_lights, episode, previous_seed=None):

    env.end_simulation()

    # Genera un seed diverso dal precedente
    new_seed = random.randint(0, 100000)

    while new_seed == previous_seed:
        new_seed = random.randint(0, 100000)

    print(f"\nRiavvio SUMO con seed: {new_seed}")

    observations = env.start_simulation(seed=new_seed)

    malicious_agents = get_malicious_agents(
        agents_id=traffic_lights,
        episode=episode,
        num_links=env.num_links
    )

    observations = extend_observations(
        env=env,
        observations=observations,
        malicious_agents=malicious_agents
    )

    return observations, malicious_agents, new_seed


def create_knowledge(num, topology, simulation_parameters):
    """Crea la conoscenza,  Genera num campioni per ciascun goal.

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

    Per tutti i goal tranne AVOID_CONGESTION:
        - valuta il campione con InsightEvaluator;
        - accetta il campione solo se predict() restituisce 1.

    AVOID_CONGESTION viene generato ma non valutato.

    Returns
        lista di dizionari, aventi tutta la seguente struttura:
        node_id: id del nodo che ha generato la conoscenza corrente
        goal_id: goal rispetto al quale ha generato tale conoscenza
        context: dizionario contenente per ogni measured parameter un valore
        action: dizionario avente chiavi  per ogni manipulated parameter un valore
    """

    models = {}

    # Caricamento dei quattro DQN
    for goal, agent_name in zip(GOALS, AGENTS):

        agent = DQNAgent(
            link_ids=LINK_IDS,
            observation_size=8 * len(LINK_IDS) + len(LINK_IDS)
        )

        agent.load(MODEL_DIR / agent_name)
        agent.policy_net.eval()

        models[goal] = agent

    # Caricamento Insight Evaluator
    insight_evaluator = MultiTaskPredictor(
        model_path=MODEL_DIR / "insight_evaluator.pth"
    )

    seed = random.randint(0, 100000)
    set_seed(seed)

    print(f"Seed iniziale: {seed}")

    traffic_lights = {"N03"}

    env = Environment(
        traffic_lights=traffic_lights,
        max_elapsed_time=get_max_state_time()
    )

    knowledge = []

    # Statistiche
    stats = {
        goal: {
            "generated": 0,
            "accepted": 0,
            "rejected": 0
        }
        for goal in GOALS
    }

    # Avvio prima simulazione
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

    # Goal da valutare con Insight Evaluator
    goals_to_evaluate = [
        goal for goal in GOALS
        if goal != "AVOID_CONGESTION"
    ]

    current_seed = seed
    attempt = 0

    try:

        # Generazione sequenziale per goal
        for goal_id in GOALS:

            print("\n" + "=" * 55)
            print(f"GENERAZIONE: {goal_id}")
            print("=" * 55)

            # Continua finché non raggiunge num campioni accettati
            while stats[goal_id]["accepted"] < num:

                attempt += 1

                print(
                    f"\n{goal_id}: "
                    f"{stats[goal_id]['accepted']}/{num} accettati"
                )

                # Selezione nodo compatibile
                valid_nodes = [
                    node for node in topology["nodes"]
                    if goal_id in node["node_goals"]
                ]

                if not valid_nodes:
                    raise ValueError(
                        f"Nessun nodo supporta il goal {goal_id}"
                    )

                node = random.choice(valid_nodes)
                node_id = node["node_id"]

                # Selezione DQN
                model = models[goal_id]

                own_context = observations["N03"]

                # Generazione azione
                action = model.select_action(
                    own_context,
                    explore=False
                )

                # Trasformazione action
                action_transformed = transform_action(
                    action=action,
                    manipulated_parameters=simulation_parameters[
                        "manipulated_parameters"
                    ]
                )

                # Trasformazione context
                context_transformed = _context_from_observation(
                    observation=own_context,
                    measured_parameters=simulation_parameters[
                        "measured_parameters"
                    ]
                )

                current_knowledge = {
                    "node_id": node_id,
                    "goal_id": goal_id,
                    "context": context_transformed,
                    "action": action_transformed
                }

                stats[goal_id]["generated"] += 1

                # Valutazione campione
                accepted = False

                if goal_id in goals_to_evaluate:

                    features = (
                        list(context_transformed.values()) +
                        list(action_transformed.values())
                    )

                    prediction = insight_evaluator.predict(
                        task_name=goal_id,
                        values=features
                    )

                    if prediction == 1:
                        accepted = True
                    else:
                        stats[goal_id]["rejected"] += 1

                else:
                    # AVOID_CONGESTION non viene valutato
                    accepted = True

                # Salvataggio solo dei campioni approvati
                if accepted:

                    knowledge.append(current_knowledge)
                    stats[goal_id]["accepted"] += 1

                    print(
                        f"{goal_id}: ACCETTATO "
                        f"({stats[goal_id]['accepted']}/{num})"
                    )

                else:

                    print(
                        f"{goal_id}: RIFIUTATO. "
                        "Genero un nuovo campione..."
                    )

                # Applicazione azione a SUMO
                actions = {"N03": action}

                next_observations, terminated = env.step(actions)

                # Se SUMO termina, riavvia con un nuovo seed
                if terminated:

                    print(
                        "\nSimulazione terminata. "
                        "Avvio una nuova simulazione..."
                    )

                    (
                        observations,
                        malicious_agents,
                        current_seed
                    ) = restart_simulation(
                        env=env,
                        traffic_lights=traffic_lights,
                        episode=attempt,
                        previous_seed=current_seed
                    )

                    continue

                # Aggiornamento osservazioni
                next_observations = extend_observations(
                    env=env,
                    observations=next_observations,
                    malicious_agents=malicious_agents
                )

                observations = next_observations

                # Aggiornamento agenti malevoli
                malicious_agents = get_malicious_agents(
                    agents_id=traffic_lights,
                    episode=attempt,
                    num_links=env.num_links
                )

    finally:
        env.end_simulation()

    # Report finale
    print("\n" + "=" * 55)
    print("RISULTATI GENERAZIONE KNOWLEDGE")
    print("=" * 55)

    for goal in GOALS:

        print(f"\nGoal: {goal}")
        print(f"  Generati:  {stats[goal]['generated']}")
        print(f"  Accettati: {stats[goal]['accepted']}")
        print(f"  Rifiutati: {stats[goal]['rejected']}")

    print("\nTotale conoscenze finali:", len(knowledge))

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
        help="Numero di conoscenze prodotte per ogni goal"
    )

    args = parser.parse_args()

    if args.num <= 0:
        parser.error("--num deve essere maggiore di zero")

    print("=" * 55)
    print("CREAZIONE KNOWLEDGE")
    print("=" * 55)

    print("\nAvvio creazione knowledge  \n")

    key,topology = config_loader.load_config_file(TOPOLOGY_FILE)

    _adjacency= build_adjacency(topology)
    _link_to_target= build_link_to_target(topology)

    key,simulation_parameters = config_loader.load_config_file(SIMULATION_PARAMETERS_FILE)        

          
    knowledge= create_knowledge(args.num, topology, simulation_parameters)
    save_knowledge(knowledge=knowledge, filename=KNOWLEDGE)


