"""Modulo principale dell'applicazione.

Inizializza i componenti necessari e avvia
l'esecuzione dell'applicazione.
"""

import logging
from pathlib import Path

from flask import Flask, render_template, request
from flask_socketio import SocketIO

import core.config_loader as config_loader
from core.operation_coordinator import (
    initialize,
    get_configuration_snapshot,
    request_start_simulation,
    request_update_simulation,
    request_stop_long_simulation
)

from core.simulation.simulation_runner import run_simulation, set_benevolent, set_malicious, set_inert,  set_under_attack

BASE_DIR = Path(__file__).resolve().parents[1]
LOG_DIR = BASE_DIR / "data" / "output" / "log"
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    filename=str(LOG_DIR / "app.log"),
    format="%(asctime)s.%(msecs)03d - %(levelname)s - %(name)s - %(message)s",
    encoding="utf-8")
logger = logging.getLogger(__name__)

app = Flask(__name__)

socketio = SocketIO(
    app, 
    async_mode="threading",
)


@app.route("/")
def index():
    """Gestisce la pagina principale dell'applicazione
    
    Carica il template HTML e lo restituisce al browser.

    Returns:
        Contenuto HTML renderizzato a partire dal template``index.html``.
    """
    return render_template("index.html")

@app.errorhandler(500)
def internal_server_error(error):
    app.logger.exception("Errore HTTP 500: %s", error)
    return "Errore interno del server. Controlla il log del terminale.", 500

@socketio.on("connect")
def handle_connect(auth=None):
    """Gestisce la connessione di un client Socket.IO.
    
    Invia la configurazione attuale al client appena connesso.
    
    Args:
        auth: Dati di autenticazione del client, se forniti. Può essere ``None``
    
    Returns:
        None
    
    Notes: Emette un evento ``topology_updated`` contenente la topologia
        attuale della rete, per notificare ai client la configurazione aggiornata.
    """

    logger.info("Client Socket.IO connesso.")

    configuration = get_configuration_snapshot()

    if not configuration:
        logger.error("Configurazione non disponibile.")
        return

    topology = configuration.get("topology")

    if topology is None:
        logger.error("Topologia non presente nella configurazione.")
        return

    logger.info(
        "Invio topologia al client: %d nodi e %d collegamenti",
        len(topology.get("nodes", [])),
        len(topology.get("links", []))
    )

    socketio.emit(
        "topology_updated",
        topology,
        to=request.sid
    )
    
@socketio.on("disconnect")
def handle_disconnect(reason=None):
    """Gestisce la sconnessione di un client Socket.IO.
    Args:
        reason: motivo della sconnessione
    
    Returns:
        None
    """
    
    logger.info("Client Socket.IO disconnesso.")

  

@socketio.on("set_benevolent")
def handle_set_benevolent(arg):
    """Gestisce la richiesta Socket.IO di impostare un nodo come benevolo.

    Returns:
        dict: Dizionario contenente:
            - ok (bool): Indica se l'operazione è stata avviata.
            - message (str): Messaggio descrittivo dell'esito.
    """

    logger.info("Richiesta di impostazione di un nodo come benevolo ricevuta.")

    ok, message = request_update_simulation(
        socketio=socketio,
        simulation_function=set_benevolent,
        function_argument=arg["node_id"]
    )

    return {
        "ok": ok,
        "message": message,
    }

@socketio.on("set_malicious")
def handle_set_malicious(arg):
    """Gestisce la richiesta Socket.IO di impostare un nodo come malevolo.

    Returns:
        dict: Dizionario contenente:
            - ok (bool): Indica se l'operazione è stata avviata.
            - message (str): Messaggio descrittivo dell'esito.
    """

    logger.info("Richiesta di impostazione di un nodo come malevolo ricevuta.")

    ok, message = request_update_simulation(
        socketio=socketio,
        simulation_function=set_malicious,
        function_argument=arg["node_id"]
    )

    return {
        "ok": ok,
        "message": message,
    }

@socketio.on("set_inert")
def handle_set_inert(arg):
    """Gestisce la richiesta Socket.IO di impostare un nodo come inert.

    Returns:
        dict: Dizionario contenente:
            - ok (bool): Indica se l'operazione è stata avviata.
            - message (str): Messaggio descrittivo dell'esito.
    """

    logger.info("Richiesta di impostazione di un nodo come inerte ricevuta.")

    ok, message = request_update_simulation(
        socketio=socketio,
        simulation_function=set_inert,
        function_argument=arg["node_id"]
    )

    return {
        "ok": ok,
        "message": message,
    }

@socketio.on("set_under_attack")
def handle_set_under_attack(arg):
    """Gestisce la richiesta Socket.IO di impostare un nodo come sotto attacco.

    Returns:
        dict: Dizionario contenente:
            - ok (bool): Indica se l'operazione è stata avviata.
            - message (str): Messaggio descrittivo dell'esito.
    """

    logger.info("Richiesta di impostazione di un nodo come sotto attacco ricevuta.")

    ok, message = request_update_simulation(
        socketio=socketio,
        simulation_function=set_under_attack,
        function_argument=arg["node_id"]
    )

    return {
        "ok": ok,
        "message": message,
    }



@socketio.on("start_long_simulation")
def handle_start_long_simulation(arg):
    """Gestisce la richiesta Socket.IO di avvio di una simulazione lunga.

    Returns:
        dict: Dizionario contenente:
            - ok (bool): Indica se l'operazione è stata avviata.
            - message (str): Messaggio descrittivo dell'esito.
    """

    logger.info("Richiesta di avvio di una simulazione lunga ricevuta.")

    ok, message = request_start_simulation(
        socketio=socketio,
        operation_kind="long_simulation",
        simulation_function=run_simulation,
        supports_stop=True,
        function_argument=arg
    )

    return {
        "ok": ok,
        "message": message,
    }

@socketio.on("stop_long_simulation")
def handle_stop_long_simulation(arg):
    """Gestisce la richiesta Socket.IO di stop di una simulazione lunga.

    Returns:
        dict: Dizionario contenente:
            - ok (bool): Indica se la richiesta di stop è stata inviata.
            - message (str): Messaggio descrittivo dell'esito.
    """

    logger.info("Richiesta di stop di una simulazione lunga ricevuta.")

    ok, message = request_stop_long_simulation(socketio, operation_kind = "long_simulation")

    return {
        "ok": ok,
        "message": message,
    }



def main():
    """Avvia l'applicazione"""

    # Caricamento iniziale della configurazione dell'applicazione
    initial_configuration = config_loader.load_configuration()
    initialize(initial_configuration)

    logger.info("Avvio del server su 127.0.0.1:5000.")
    
    socketio.run(
        app,
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False,
    )



if __name__ == "__main__":
    main()