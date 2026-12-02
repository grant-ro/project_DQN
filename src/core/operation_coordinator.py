import copy
import logging
import threading
from collections import deque 
from pathlib import Path
import core.config_loader as config_loader
from core.simulation.simulation_runner import run_simulation, set_benevolent, set_malicious, set_inert,  set_under_attack

"""
Coordinatore dell'operazioni di simulazione e di reloading dei file di configurazione:
- Accumula le richieste di reload in una coda.
- rinvia l'esecuzione di reload della configurazione al termine di op di simulazione in esecuzione al momento della richiesta di reload
- rifiuta la richiesta di esecuzione di un'operazione di simulazione se un'altra è già in corso
- mantiene la configurazione attuale dell'applicazione
"""

logger = logging.getLogger(__name__)

_state_lock = threading.Lock()

_active_configuration = None #configurazione attualmente usata dall'applicazione

_operation_active = False #stato di attivazione di una qualunque operazione di simulazione
_operation_kind = None #tipo di operazione di simulazione in esecuzione. Può assumere i seguenti valori "short_simulation" "long_simulation" "dataset_generation" "reset"
_stop_event=None




def initialize(configuration):
    """Inizializza la configurazione usata dall'applicazione."""
    global _active_configuration

    with _state_lock:
        _active_configuration = copy.deepcopy(configuration)


def get_configuration_snapshot():
    """Restituisce una copia della configurazione attiva."""
    with _state_lock:
        if _active_configuration is None:
            raise RuntimeError("Configurazione non inizializzata.")

        return copy.deepcopy(_active_configuration)


def _finish_operation(socketio, result=None, error=None):
    """Marca la fine effettiva dell'operazione e sblocca i reload.
    
    Args:
        socketio: Istanza Socket.IO utilizzata per inviare eventi al client.
        result: Risultato dell'operazione da comunicare al client in caso di completamento corretto dell'operazione. 
            Se None o vuoto, viene inviato un dizionario vuoto.
        error: Eccezione o errore verificatosi durante l'esecuzione dell'operazione.
            Se diverso da None, viene inviato il relativo messaggio al client.

    Returns:
        None
 
    """
    global _operation_active
    global _operation_kind
    global _stop_event

    with _state_lock:
        logger.info(
            "Simulazione %s terminata.",
            _operation_kind,
        )

        #riporta il coordinatore a uno stato coerente alla terminazione dell'operazione
        _operation_active = False 
        _operation_kind = None
        _stop_event = None

    if error is not None:
        #segnala al client l'avvenimento di un errore durante l'esescuzione dell'operazione
        socketio.emit(
            "operation_error",
            {"message": str(error)},
        )

        logger.warning(
            "Simulazione terminata con errore."
        )

    else:
        #comunica al client la terminazione con successo dell'operazione
        socketio.emit("operation_finished", result or {})

def request_start_simulation(
        socketio,
        operation_kind,
        simulation_function,
        function_argument=None,
        supports_stop=False,
    ):
    """ Avvia una simulazione in background se il coordinatore è libero, 
    altrimenti la richiesta di simulazione fallisce.
    
    Args:
        socketio:
            Istanza Socket.IO utilizzata per inviare notifiche
            ai client e avviare un'attività in background.

        operation_kind (str):
            Identificativo del tipo di simulazione: "short" per una simulazione breve o "long" per una simulazione lunga.

        simulation_function (callable):
            Funzione che esegue la simulazione:
            Callable[[dict], Any] Se supports_stop è False
            Callable[[dict, threading.Event], Any] Se supports_stop è True

        function_argumemt: 
            argomento da passare alla funzione da invocare. Nota: viene usato solo per la simulazione di tipo short.

        supports_stop (bool):
            Indica se la simulazione supporta una richiesta di arresto tramite threading.Event. 

    Returns:
        tuple[bool, str]: Una tupla contenente:
            - True e un messaggio descrittivo se l'operazione è stata avviata correttamente.
            - False e un messaggio di errore se il server è occupato oppure la configurazione non è inizializzata.

    """

    global _operation_active
    global _operation_kind
    global _stop_event

    with _state_lock:
        if (
            _operation_active #se un'altra operazione di simulazione è in esecuzione, la richiesta di avvio della simulazione fallisce
        ):
            return False, "Il server è occupato."

        if _active_configuration is None:   #se la configurazione non è stata ancora caricata, la simulazione non può essere eseguita e la richiesta di avvio fallisce
            return False, "Configurazione non inizializzata."

        configuration = copy.deepcopy(_active_configuration)

        # Crea l'evento solo per le operazioni interrompibili.
        if supports_stop:
            stop_event = threading.Event()
        else:
            _stop_event = None

        _operation_active = True
        _operation_kind = operation_kind
        _stop_event=stop_event

    def worker():
        try:
            #invoca la corretta funzione che esegue la simulazione a seconda del tipo di simulazione richiesta
            if supports_stop:
                result = simulation_function(
                    socketio, configuration, stop_event, function_argument
                )
            else:
                result = simulation_function(socketio,configuration, function_argument)

        except Exception as exc:
            logger.exception(
                "Errore nell'esecuzione della simulazione %s.",
                operation_kind,
            )
            _finish_operation(socketio, error=exc)

        else:
            _finish_operation(socketio, result=result)

    logger.info(
        "Simulazione %s avviata.",
        operation_kind,
    )

    socketio.start_background_task(worker)

    return True, f"Operazione {operation_kind} avviata."

def request_stop_long_simulation(socketio, operation_kind):
    """Richiede lo stop, senza dichiarare prematuramente la fine.
    
    Args:
        socketio:
            Istanza Socket.IO utilizzata per inviare notifiche
            ai client e avviare un'attività in background.
        operation_kind: stringa che specifica il tipo di operazione lunga da interrompere

    Returns:
        tuple[bool, str]: Una tupla contenente:
            - True e un messaggio descrittivo se la richiesta di stop è stata inviata correttamente.
            - False e un messaggio di errore se il server è occupato oppure la configurazione non è inizializzata.

    """

    with _state_lock:
        if (
            not _operation_active       #Se non c'è nessuna operazione attiva correntemente, la richiesta di stop operazione fallisce
            or operation_kind != _operation_kind    #se vi è un'op correntemente attiva, ma questa è  diversa da quella di cui si è richiesta l'interruzione, la richiesta di stop op fallisce
        ):
            return False, f"Non c'è un'operazione di tipo {operation_kind} attiva."

        
        stop_event = _stop_event
    
    stop_event.set()

    socketio.emit(
        "operation_stop_requested",
        {"operation": f"{operation_kind}"},
    )


    return True, "Richiesta di stop inviata."

def request_update_simulation(
        socketio,
        simulation_function,
        function_argument=None
    ):
    """ Avvia l'update di una simulazione in background se il coordinatore è libero, 
    e una simulazione è attiva.
    
    Args:
        socketio:
            Istanza Socket.IO utilizzata per inviare notifiche
            ai client e avviare un'attività in background.

        simulation_function (callable):
            Funzione che esegue la simulazione:
            Callable[[dict], Any] Se supports_stop è False
            Callable[[dict, threading.Event], Any] Se supports_stop è True

        function_argumemt: 
            argomento da passare alla funzione da invocare. 

        supports_stop (bool):
            Indica se la simulazione supporta una richiesta di arresto tramite threading.Event. 

    Returns:
        tuple[bool, str]: Una tupla contenente:
            - True e un messaggio descrittivo se l'operazione è stata avviata correttamente.
            - False e un messaggio di errore se il server è occupato oppure la configurazione non è inizializzata.

    """

    global _operation_active
    
    with _state_lock:
        if (
            not _operation_active #se un'altra operazione di simulazione non è in esecuzione, la richiesta di avvio della simulazione fallisce
        ):
            return False, "Nessuna simulazione in corso."
    
        if _active_configuration is None:   #se la configurazione non è stata ancora caricata, la simulazione non può essere eseguita e la richiesta di avvio fallisce
            return False, "Configurazione non inizializzata."
    
    
    def worker():
        #invoca la corretta funzione che esegue la simulazione a seconda del tipo di simulazione richiesta
        result = simulation_function(function_argument)
    
    socketio.start_background_task(worker)
    
    return True, f"Operazione di update della simulazione avviata."
    