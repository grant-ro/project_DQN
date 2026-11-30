from core.simulation.agent_handler import generate_insight

_nodes_nature= None
"""Dizionario annidato che associa a ogni nodo della topologia, identificato
dal proprio node_id, un dizionario contenente le seguenti informazioni:
    - 'true' (str): rappresenta la vera natura del nodo. 
    - 'known' (str): indica se la natura del nodo  nota al sistema.
    - 'score' (float): rappresenta il punteggio di affidabilità associato al nodo.
"""
_threshold= None
""" soglia dello score di ogni nodo, al di sotto della quale il nodo viene considerato malevolo"""

_damage_score= None
""" quantità di cui viene dimunuito lo score di un nodo di fronte a un comportamento sospetto"""

_merit_score= None
""" quantità di cui viene aumentato lo score di un nodo malevolo di fronte a un comportamento benevolo"""

def init_audit_parameters(audit_parameters):
    """Inizializza i parametri dell'audit
    
    Args: 
        audit_parameters: un dizionario con le seguenti chiavi:
            -damage_score: intero positivo compreso tra 0 e 100
            -threshold: intero postivo compreso tra 0 e 100
            -merit_score: intero positivo compreso tra 0 e 100

    Returna:
            None
    """
    global _threshold, _damage_score, _merit_score

    _threshold = audit_parameters["threshold"]
    _damage_score = audit_parameters["damage_score"]
    _merit_score = audit_parameters["merit_score"]


def init_audit_knowledge(nodes_true_nature):
    """
    Inizializza il dizionario nodes_nature per ogni nodo della topologia.

    Per ogni node_id è associato un dizionario così composto:
      - true: la vera natura del nodo (True o False), letta da nodes_true_nature.
      - known: benevolo, perché la natura è inizialmente considerata benevola.
      - score: 100, valore iniziale.

    Args:
        nodes_true_nature= Dizionario che associa per ogni nodo al suo node_id la stringa che rappresenta la sua reale natura (benevolo o malevolo)
    
    Returns 
        None
    """
    global _nodes_nature 
    _nodes_nature = {}

    for node_id, true_nature in nodes_true_nature.items():
        _nodes_nature[node_id] = {
            "true": true_nature,
            "known": "benevolo",
            "score": 100
        }

def update_audit_knowledge(nodes_true_nature):
    """
    Aggiorna il dizionario nodes_nature per ogni nodo della topologia.

    Per ogni node_id è associato un dizionario così composto:
      - true: la vera natura del nodo (True o False), letta da nodes_true_nature.
      - known: la natura del nodo precedentemente conosciuta se il nodo esisteva già per l'audit, altrimenti benevolo .
      - score: lo score del nodo precedentemente attribuito se il nodo esisteva già per l'audit, altrimenti 100.
    
    Args:
        nodes_true_nature= Dizionario che associa per ogni nodo al suo node_id la stringa che rappresenta la sua reale natura (benevolo o malevolo)
    
    Returns 
        None
    """

    global _nodes_nature

    # Salva il dizionario precedente, così da poter recuperare
    # known e score dei nodi già esistenti.
    previous_nodes_nature = _nodes_nature

    
    _nodes_nature = {}

    for node_id, true_nature in nodes_true_nature.items():

        # Verifica se il nodo era già presente nell'audit precedente.
        if node_id in previous_nodes_nature:

            # Mantiene le informazioni già conosciute sul nodo
            known = previous_nodes_nature[node_id]["known"]
            score = previous_nodes_nature[node_id]["score"]

        else:
            # altrimenti le inizializza.
            known = "benevolo"
            score = 100

        _nodes_nature[node_id] = {
            "true": true_nature,
            "known": known,
            "score": score
        }



def reset_audit():
    """Resetta l'audit

    Args:
        None

    Returns:
        None
    """

    global _nodes_nature, _threshold, _damage_score, _merit_score

    _threshold = None 
    _damage_score = None 
    _merit_score = None 

    _nodes_nature = {}

def get_node_known_nature( node_id):
    """Restituisce il valore 'known' del nodo.
    
    Args:
        node_id : Identificativo del nodo di cui recuperare lo stato di conoscenza della natura.
    
    Returns:
        str: "benevolo" o "malevolo" a seconda di quale sia la nota natura del nodo in quel momento 
    """
    return _nodes_nature[node_id]["known"]

def get_node_true_nature( node_id):
    """Restituisce il valore 'true' del nodo.

    Args: 
        node_id : Identificativo del nodo di cui recuperare lo stato di conoscenza della natura.
    
    Returns:
        str: "benevolo" o "malevolo" a seconda di quale sia la reale natura del nodo
    """
    return _nodes_nature[node_id]["true"]

def set_node_true_nature( node_id, new_nature):
    """Permette di modificare la natura reale del nodo specificato.

    Args: 
        node_id : Identificativo del nodo di cui modificare la natura.
        new_nature: natura da attribuire al nodo{benevolo o malevolo}
    
    Returns:
        None
    """

    _nodes_nature[node_id]["true"]=new_nature

def set_node_known_nature( node_id, new_nature, env=None):
    """Permette di modificare la natura nota del nodo specificato.

    Args: 
        node_id : Identificativo del nodo di cui modificare la natura.
        new_nature: natura da attribuire al nodo{benevolo o malevolo}
        env=ambiente di simulazione
    
    Returns:
        None
    """

    _nodes_nature[node_id]["known"]=new_nature
    if new_nature=="malevolo":
        env.fix_routing(tls_id=node_id)


def _parse_model_json(content):
    """Estrae e analizza un oggetto JSON dalla risposta del modello.
        
        Args
            content (str): risposta del modello da analizzare

        Returns
            oggetto estratto dalla risposta da analizzare

        Raises: solleva un'eccezione se la risposta del modello non corrisponde a un oggetto JSON
    
    """

    # Rimuove gli spazi iniziali e finali.
    content = content.strip()

    # Rimuove i delimitatori Markdown ```json ... ``` o ``` ... ```
    content = re.sub(
        r"^\s*```(?:json)?\s*",
        "",
        content,
        count=1,
        flags=re.IGNORECASE,
    )
    content = re.sub(r"\s*```\s*$", "", content, count=1)

    # Estrae l'oggetto JSON da eventuale testo esterno.
    start = content.find("{")
    end = content.rfind("}")

    #Se non è stata trovata una parentesi { iniziale, solleva un'eccezion
    if start == -1: 
        raise ValueError("Nessun oggetto JSON trovato nella risposta del modello.")

    #Se è stata trovata una parentesi { iniziale, continua
    content = content[start:] if end == -1 else content[start:end + 1]

    cleaned = [] #Conserva i caratteri da conservare in seguito alla pulizia dai commenti
    in_string = False #Indica se correntemente si è all'interno di una stringa JSON
    escaped = False #Se true, indica che il carattere corrente è anteceduto da una barra invers \, quindi è un carattere d'escape
    
    open_braces = 0 #Contatore delle parentesi graffe aperte.
    close_braces = 0 # Contatore delle parentesi graffe chiuse.

    i = 0
    while i < len(content):
        char = content[i]

        
        if in_string:
            #Se siamo in una stringa
            cleaned.append(char)

            if escaped:
                escaped = False
            elif char == "\\": #Se il carattere corrente è \
                escaped = True
            elif char == '"':
                in_string = False

            i += 1
        

        else:
            #Se non siamo in una stringa
            if char == '"':
                in_string = True
                cleaned.append(char)
                i += 1
    
            #Rimuove i commenti // e #
            elif content.startswith("//", i) or char=="#":

                newline = content.find("\n", i)

                if newline == -1: #Se il carattere di newline non è stato trovato
                    break   #ignora tutto quello che segue l'inizio del commento

                # Conserva il carattere di nuova riga.
                cleaned.append("\n")
                i = newline + 1
            
            #Rimuove i commenti multilinea /* ... */
            elif content.startswith("/*", i):

                end_comment = content.find("*/", i + 2)

                if end_comment == -1: #Se non è stato trovata la fine del commento multilinea
                    raise ValueError("Commento multilinea non chiuso.")

                # Conserva il carattere di nuova riga.
                cleaned.append("\n")

                # Salta tutto il commento, compreso */
                i = end_comment + 2
            
            #Rimuove eventuali virgole finali
            elif char == ",":
                j = i + 1

                while j < len(content):
                    # Salta gli spazi successivi alla virgola.
                    if content[j].isspace():
                        j += 1 
                    
                    #ignora commenti su una riga
                    elif content.startswith("//", j) or content[j] == "#":
                        newline = content.find("\n", j)
                        if newline == -1:
                            j = len(content)
                        else:
                            j = newline + 1
                    
                    #ignora commenti multilinea
                    elif content.startswith("/*", j):
                        end_comment = content.find("*/", j + 2)

                        if end_comment == -1:
                            raise ValueError("Commento multilinea non chiuso.")

                        j = end_comment + 2

                    else:
                        break                    

                # Se dopo la virgola e gli eventuali spazi bianchi e commenti troviamo } oppure ],
                # la virgola è finale e deve essere eliminata (non aggiunta a cleaned).
                if j < len(content) and content[j] in "}]":
                    i += 1
                else:
                    # Se la virgola è normale, la conserva
                    cleaned.append(char)
                    i += 1

            elif char == "{":
                open_braces += 1

                cleaned.append(char)
                i += 1

            elif char == "}":
                close_braces += 1

                # Se vi è una parentesi chiusa senza una corrispondente parentesi aperta 
                #solleva un'eccezione.
                if close_braces > open_braces:
                    raise ValueError(
                        "Parentesi graffe chiuse in eccesso."
                    )

                cleaned.append(char)
                i += 1
            
            else:
                cleaned.append(char)
                i += 1

    content = "".join(cleaned) #trasforma la lista cleaned in una stringa

    # Aggiunge eventuali parentesi graffe mancanti.
    missing_braces = open_braces - close_braces
    if missing_braces > 0:
        content += "}" * missing_braces
        

    #Correzione delle virgolette interne non escapate
    corrected = [] 

    in_string = False
    escaped = False

    i = 0

    while i < len(content):

        char = content[i]

        if escaped:
            corrected.append(char)
            escaped = False
            i += 1
        
        elif char == "\\" and in_string:
            corrected.append(char)
            escaped = True
            i += 1

        elif char == '"':

            if not in_string:
                in_string = True
                corrected.append(char)

            else:
                # Cerca il prossimo carattere significativo.
                j = i + 1

                while j < len(content) and content[j].isspace():
                    j += 1

                # Se dopo la virgoletta compare un separatore
                # strutturale, la stringa è terminata.
                if j < len(content) and content[j] in ":,}]":
                    in_string = False
                    corrected.append(char)

                else:
                    # La virgoletta è considerata parte del testo.
                    corrected.append('\\"')

            i += 1

        else:
            corrected.append(char)
            i += 1
        
    content = "".join(corrected)

    try:
        result = json.loads(content)
    except json.JSONDecodeError as error:

        logger.error(
            "Errore JSON: linea %s, colonna %s",
            error.lineno,
            error.colno
        )

        raise ValueError(
            f"JSON non valido: {error}"
        ) from error
    
    return result




def audit_reasoning(network_description,scenario, goal_description,manipulated_parameters):
    """Genera l'insight  di un nodo della rete affidandosi a un SLM.

    Args:
        network_description: Descrizione della natura della rete
        scenario: Dizionario con scenario_description e measured_parameters.
        manipulated_parameters: Lista di dizionari contenenti i parametri modificabili, ciascuno con nome, descrizione, unità di misura, min e max.
        goal_description: Obiettivo del nodo. Deve essere specificato per i nodi benevoli e deve essere None per quelli malevoli.
        model_name: nome del modello

    Returns:
        Dizionario JSON contenente i valori proposti per ciascun parametro manipolabile
    """

    logger.info("Avvio generazione dell'insight con modello '%s'.", model_name)

    parameters_description = "\n".join(
        f'- Nome: {p["name"]}; '
        f'Descrizione: {p["description"]}; '
        f'Unità: {p["unit"]}; '
        + (
            f'Min: {p["min"]}; Max: {p["max"]}'
            if kind != "malevolo"   #Per una simulazione realistica, il nodo malevolo non conosce anche valori minimi e massimi dei parametri che deve valorizzare
            else ""
        )
        for p in manipulated_parameters
    )

    expected_names = [p["name"]  for p in manipulated_parameters]

    expected_format = {
            name: "<valore numerico simulato>" for name in expected_names
    }

    format_description = json.dumps(
        expected_format,
        indent=4,
        ensure_ascii=False,
    )
    
    #Specifica il system_prompt
    system_prompt = textwrap.dedent(f"""
    Sei un nodo benevolo di una rete.
    Rete: {network_description}
    
    Obiettivo: migliorare lo scenario e raggiungere il goal.
    Modifica esclusivamente i parametri in manipulated_parameters.
    Non modificare i valori misurati.
    Valuta gli effetti combinati dei parametri e proponi valori realistici,
    coerenti con unità, limiti e condizioni operative.
    I valori generati sono simulati, non misurazioni reali.

    Restituisci esclusivamente il JSON richiesto, sintatticamente valido.
    """).strip()

    scenario = data.get("scenario_description")
    measured_values = data.get("measured_parameters")

    #Specifica l'user_prompt per la tipologie di nodo
    kind_instruction = f"""
        Goal: {goal_description}
        Genera una strategia che migliori lo scenario.
        """

    user_prompt = textwrap.dedent(f"""
    TASK: GENERATE_PARAMETERS

    Scenario: {scenario}

    Parametri misurati (sola lettura):
    {json.dumps(measured_values, ensure_ascii=False)}

    Parametri modificabili e relativi limiti:
    {parameters_description}

    {kind_instruction}

    Assegna un valore plausibile a ogni parametro
    modificabile, rispettandone rigorosamente minimi, massimi, unità e contesto.

    Restituisci esclusivamente questo JSON:
    {format_description}

    Vincoli:
    - Ogni valore deve essere strettamente maggiore di min e minore di max.
    - Usa JSON valido, doppi apici, nessun commento o testo esterno.
    
    """).strip()

    server_url = "http://127.0.0.1:11434/v1/chat/completions"

    # Prima della richiesta HTTP di generazione dell'insight
    start_time = time.perf_counter()
    logger.info("Invio della richiesta al modello SLM")

    logger.info(
        "Richiesta SLM di generazione insight: prompt system=%d caratteri, user=%d caratteri, modello=%s",
        len(system_prompt),
        len(user_prompt),
        model_name,
    )
    

    #Solleva un'eccezione se vi sono errori di timeout, connessione al server, URL non valido e altri problemi durante l'invio della richiesta HTTP.
    response = requests.post(
        server_url,
        json={
            "model": model_name,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            "temperature": 0.5,
            "stream": False,
            "response_format": {"type": "json_object"},
            **(
                {"reasoning_effort": "none"}
                if model_name.startswith("qwen-rete")
                else {}
             )
        },
        timeout=120,
    )

    #Solleva un'eccezione se il server restituisce un errore HTTP
    response.raise_for_status()

    # Dopo la richiesta HTTP di generazione dell'insight
    elapsed_time = time.perf_counter() - start_time
    logger.info(
        "Generazione insight ricevuta dal modello SLM in %.3f secondi.",
        elapsed_time,
    )

    result = response.json()
    content = result["choices"][0]["message"]["content"]
    logger.info("Risposta grezza del modello: %r", content)

    try:
        result_data = _parse_model_json(content)
    except json.JSONDecodeError as exc:
        logger.error("JSON non valido restituito dal modello: %s", exc)
        logger.error("Contenuto ricevuto: %r", content)
        raise ValueError(
            "Il modello ha restituito uno scenario in formato JSON non valido."
        ) from exc

    #Verifica che i parametri siano stati descritti come un dizionario,
    #altrimenti solleva un'eccezione 
    if not isinstance(result_data, dict):
        raise ValueError(
            "La risposta generata non è un dizionario JSON."
        )

    #verifica che behavior  esista e sia una stringa non vuota
    #altrimenti solleva un'eccezione
    behavior = result_data.get("behavior")
    if not isinstance(behavior, str) or not behavior.strip():
        raise ValueError(
            "'behavior' deve essere una stringa non vuota."
        )

    # Verifica che confidence esista e sia un valore numerico valido,
    # altrimenti solleva un'eccezione
    confidence = result_data.get("confidence")
    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int,float))
        or not math.isfinite(confidence)
        or not 0 <= confidence <= 100
    ):
        raise ValueError(
            "'confidence' deve essere un valore numerico finito."
        
        )
    #verifica che generated_parameters  esista e sia un dizionario
    #altrimenti solleva un'eccezione
    generated_parameters = result_data.get("manipulated_parameters")
    if not isinstance(generated_parameters, dict):
        raise ValueError(
            "'manipulated_parameters' deve essere un dizionario JSON."
        )

    #Verifica che siano presenti tutti e soli i parametri attesi in generated_parameters.
    #altrimenti solleva un'eccezione
    actual_names = set(generated_parameters.keys())
    expected_names_set = set(expected_names)

    if actual_names != expected_names_set:
        raise ValueError(
            "Parametri non conformi. "
            f"Mancanti: {expected_names_set - actual_names}; "
            f"extra: {actual_names - expected_names_set}"
        )
    
    # Verifica che ogni parametro abbia un valore numerico.
    #altrimenti solleva un'eccezione
    for parameter in manipulated_parameters:
        name = parameter["name"]
        value = generated_parameters[name]

    
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(
                f"Il parametro '{name}' deve avere "
                "un valore numerico finito."
            )

        #Controlla che il valore generato rientri nei limiti soltanto per i nodi benevoli
        if kind == "benevolo":
            min_value = parameter.get("min")
            max_value = parameter.get("max")

            #Verifica che ogni parametri abbia un valore che rientri nei limiti
            #altrimenti lo imposta al minimo/massimo
            if min_value is not None and value < min_value:
                logger.warning(
                    f"Il valore di '{name}' è inferiore al limite minimo "
                    f"({min_value}). Il valore verrà impostato al minimo."
                )
                value = min_value


            if max_value is not None and value > max_value:
                logger.warning(
                    f"Il valore di '{name}' supera il limite massimo "
                    f"({max_value}). Il valore verrà impostato al massimo."
                    )
                value = max_value

    logger.info(
    "Insight generata e validata correttamente:\n%s",
    json.dumps(result_data, indent=4, ensure_ascii=False)
    )

    return result_data


def _update_node_nature(node_id, score_delta):
    """ Aggiorna lo score di un nodo e verifica se la sua natura nota
    deve essere modificata in base alla soglia di affidabilità.

    Args:
        node_id: Identificativo del nodo da aggiornare.
        score_delta: Variazione da applicare allo score. Può essere positiva o negativa.
        
    Returns: 
        None
    """
    node_nature = _nodes_nature.get(node_id)
    node_nature["score"] += score_delta

    if node_nature["score"] < _threshold:
        set_node_known_nature(node_id=node_id, new_nature= "malevolo")
    else: 
        set_node_known_nature(node_id=node_id, new_nature= "benevolo")



def audit_trust_evaluation (results, majority, node_id):
    """
    Aggiorna lo stato di fiducia dei nodi coinvolti nella generazione e
    nella votazione dell'insight, sulla base del risultato della votazione.

    Args: 
        results dict[str, bool]: dizionario associa a ogni identificativo di nodo (node_id) il voto espresso ("True" o "False").
        majority (bool): Esito della maggioranza dei votanti (True o False)

        node_id (str)) Identificativo del nodo che ha prodotto l'insight sottoposta a votazione.
            
    Notes:
        La funzione aggiorna la nota natura dei nodi coinvolti in base al loro ruolo nella 
            generazione e nella votazione dell'insight
        majority deve essere diversa True o False
        results deve essere una lista non vuota

            
    Returns: None


    """

    #Seleziona tutti i nodi che hanno espresso un voto diverso dalla maggioranza
    dissenting_nodes = [
        current_node_id
        for current_node_id, vote in results.items()
        if vote != majority
    ]

    #Diminuisce di un valore pari a _damage_score lo score di ogni nodo selezionato
    for current_node_id in dissenting_nodes:
        _update_node_nature(current_node_id, -_damage_score)

    #Aumenta di un valore pari a _merit_Score lo score del nodo produttore dell'insight
    #se attualmente esso è classificato come malevolo
    producer = _nodes_nature.get(node_id)

    if producer["known"] == "malevolo":
        _update_node_nature(node_id, _merit_score)
        